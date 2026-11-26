"""Replay the corpus through the full pipeline and measure every turn.

    uv run python -m sva.harness.run                     # all 39 utterances
    uv run python -m sva.harness.run --tags clean --limit 5
    uv run python -m sva.harness.run --stt whisper --llm local --tts piper

Each run writes runs/<timestamp>_<rung>/:
    stereo.wav     user left, agent right, 16 kHz, on one wall clock
    turns.jsonl    per-turn stage breakdown (see sva.metrics)
    summary.json   P50/P95/P99/max per stage, timeouts, false cutoffs
    summary.md     the same, readable, plus the stereo-only cross-check
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

import sva  # noqa: F401  (DLL fix)

from loguru import logger
from pipecat.frames.frames import EndFrame
from pipecat.workers.runner import WorkerRunner

from sva.config import ROOT, load_profile
from sva.harness.corpus import CORPUS, load
from sva.harness.load import LoadSampler
from sva.metrics import (
    _in_any,
    continuer_metrics,
    context_fidelity,
    gaps_from_stereo,
    overlap_metrics,
    per_turn,
    percentile,
    summarize,
    user_speech_spans,
)
from sva.pipeline import IN_RATE, OUT_RATE, build_task
from sva.probe import StageObserver
from sva.replay import ReplayTransport, SimulatedUser


async def run_once(args) -> Path:
    profile = load_profile(
        stt=args.stt,
        llm=args.llm,
        tts=args.tts,
        whisper_model=args.whisper_model,
        turn_mode=args.turn_mode,
        confirm_secs=args.confirm_secs,
        first_clause=None if args.first_clause is None else args.first_clause == "on",
        overlap=None if args.overlap is None else args.overlap == "on",
        continuers=None if args.continuers is None else args.continuers == "on",
        barge_secs=args.barge_secs,
        speculation=args.speculation,
        stt_streaming=None if args.stt_streaming is None else args.stt_streaming == "on",
        branches=args.branches,
        llm_deadline_secs=args.llm_deadline,
        language=args.language,
        tone=None if args.tone is None else args.tone == "on",
        wellbeing=None if args.wellbeing is None else args.wellbeing == "on",
    )
    utterances = load(Path(args.corpus), tags=args.tags, limit=args.limit)
    if not utterances:
        raise SystemExit("no utterances matched")

    observer = StageObserver()
    task = None
    user = SimulatedUser(
        utterances,
        IN_RATE,
        response_gap=args.response_gap,
        reply_timeout=args.reply_timeout,
        reply_complete=observer.reply_complete,
        ready=lambda: task.sva_ready() if task is not None else False,
    )
    transport = ReplayTransport(user, IN_RATE, OUT_RATE)
    import os
    import tempfile

    wb_dir = None
    if profile.wellbeing:
        os.environ.setdefault("SVA_WELLBEING_PASSPHRASE", "replay-only")  # throwaway store, deleted below
        wb_dir = Path(tempfile.mkdtemp(prefix="sva_wb_"))
    task, context = build_task(transport, profile, observers=[observer], idle_timeout_secs=None,
                               wellbeing_data_dir=wb_dir)

    async def stop_when_done():
        await user.done.wait()
        await task.queue_frame(EndFrame())

    logger.info(f"replaying {len(utterances)} utterances, profile {profile.to_dict()}")
    t_wall = time.time()
    runner = WorkerRunner(handle_sigint=False)
    watcher = asyncio.create_task(stop_when_done())
    with LoadSampler() as sampler:
        try:
            await runner.add_workers(task)
            await asyncio.wait_for(runner.run(), timeout=args.max_minutes * 60)
        except asyncio.TimeoutError:
            logger.error("run hit --max-minutes; results are partial")
            await task.cancel()
        finally:
            watcher.cancel()

    playback = getattr(task, "sva_playback", None)
    cont_spans = list(playback.continuer_spans) if playback else []
    # Continuer audio is not a reply: keep it out of latency and stale-audio sums.
    reply_voice = [s for s in user.bot_voice if not _in_any(s[0], cont_spans, 0.03)]
    rows = per_turn(user.turns, observer.events, reply_voice)
    # Backchannels, noise and "wait" expect no reply; they are scored below.
    summary = summarize([r for r, t in zip(rows, user.turns) if t.expects_reply])
    turn_service = getattr(task, "sva_turn_service", None)
    if turn_service:
        summary["turn_service_stats"] = dict(turn_service.stats)
    ladder = getattr(getattr(task, "sva_llm", None), "stats", None)
    if ladder is not None and hasattr(ladder, "requests"):
        reqs = ladder.requests
        firsts = [r["first_token_s"] * 1000 for r in reqs]
        summary["ladder"] = {
            "requests": len(reqs),
            "won_by_primary": sum(r["winner"] == "primary" for r in reqs),
            "won_by_local": sum(r["winner"] == "local" for r in reqs),
            "local_raced": sum("local_started_s" in r for r in reqs),
            "breaker_opened": ladder.breaker_opened,
            "offline_notices": ladder.notices,
            "first_token_ms": {"p50": percentile(firsts, 50), "p95": percentile(firsts, 95), "max": max(firsts) if firsts else None},
            "rows": reqs,
        }
    relay = getattr(task, "sva_relay", None)
    if relay:
        summary["relay"] = {"cancels": relay.cancels, "dropped_frames": relay.dropped}
    messages = []
    for m in context.get_messages():
        if isinstance(m, dict) and m.get("role") == "assistant":
            c = m.get("content")
            messages.append(c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or []))
    summary["context_fidelity"] = context_fidelity(observer.events, messages)
    if profile.language == "fa":
        # Recognition on this run: committed transcript against the script (CER,
        # letters only), the primary Persian metric per the report.
        import importlib.util

        spec = importlib.util.spec_from_file_location("bench_fa_asr", ROOT / "scripts" / "bench_fa_asr.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        cers = [bench.cer(r.text, r.transcript) for r in rows if r.transcript]
        summary["recognition"] = {"turns": len(cers), "cer_mean": round(float(np.mean(cers)), 4) if cers else None,
                                  "per_turn": [round(c, 3) for c in cers]}
    if any(t.overlap for t in user.turns):
        summary["overlap"] = overlap_metrics(user.turns, observer.events, user.bot_voice,
                                             turn_service.decisions if turn_service else [], cont_spans)

    t0 = user.t0 or 0.0
    t_end = max([t for t, _ in transport.user_tape.chunks] + [t for t, _ in transport.bot_tape.chunks] + [t0])
    duration = t_end - t0 + 1.0
    left = transport.user_tape.render(t0, IN_RATE, duration)
    right = transport.bot_tape.render(t0, IN_RATE, duration)
    stereo = np.stack([left, right[: len(left)]], axis=1)
    vad_gaps = gaps_from_stereo(stereo, IN_RATE)
    user_spans = user_speech_spans(left, IN_RATE, t0)
    summary["continuers"] = continuer_metrics(user.turns, cont_spans, user_spans,
                                              sum(b - a for a, b in user_spans))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) / f"{stamp}_{profile.rung}_{args.label or profile.turn_mode}"
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "stereo.wav", stereo, IN_RATE, subtype="PCM_16")
    with open(out / "turns.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    # Raw stage timeline (seconds from the first input chunk), for debugging.
    with open(out / "events.jsonl", "w", encoding="utf-8") as f:
        timeline = [(e.t, e.kind, e.detail[:80]) for e in observer.events]
        timeline += [(t, "gate_" + a, "") for t, a in (playback.actions if playback else [])]
        timeline += [(t, "turn_" + d, "") for t, d in (turn_service.decisions if turn_service else [])]
        for t in user.turns:
            timeline.append((t.t_speech_end, "USER_SPEECH_END", t.id))
            if t.t_bot_onset:
                timeline.append((t.t_bot_onset, "BOT_ONSET", t.id))
        for t, kind, detail in sorted(timeline):
            f.write(json.dumps({"t": round(t - t0, 4), "kind": kind, "detail": detail}, ensure_ascii=False) + "\n")

    meta = {
        "profile": profile.to_dict(),
        "corpus": str(args.corpus),
        "tags": args.tags,
        "started": datetime.fromtimestamp(t_wall).isoformat(timespec="seconds"),
        "host": {"machine": platform.machine(), "processor": platform.processor(), "python": sys.version.split()[0]},
        "note": "In-process replay: no network or WebRTC jitter buffer in these numbers.",
        "background_load": sampler.summary(),
    }
    summary["stereo_vad_check"] = {
        "n": len(vad_gaps),
        "p50": percentile(vad_gaps, 50),
        "p95": percentile(vad_gaps, 95),
    }
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render_md(meta, summary, rows), encoding="utf-8")
    affect = getattr(task, "sva_affect", None)
    if affect is not None:
        aff = {"stats": affect.stats, "scripts": affect.scripts,
               "tone": {"enabled": affect.tone.enabled, "state": affect.tone.state, "log": affect.tone.log}
               if affect.tone else None,
               "wellbeing_turns": affect._wellbeing.turns if affect._wellbeing else None}
        (out / "affect.json").write_text(json.dumps(aff, indent=2, ensure_ascii=False), encoding="utf-8")
    if wb_dir is not None:
        import shutil

        shutil.rmtree(wb_dir, ignore_errors=True)
    tutor = getattr(task, "sva_tutor", None)
    if tutor is not None:
        summary_tutor = {"stats": tutor.stats, "profile": tutor.profile.effective(), "changes": tutor.profile.log,
                         "verbatim": tutor.verbatim}
        (out / "tutor.json").write_text(json.dumps(summary_tutor, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.tutor_report and tutor.verbatim:
            from sva.tutor.report import build_report, openai_asker
            from sva.tutor.report import render_md as render_tutor_md

            replies = [m for m in messages]
            report = build_report(tutor.profile, tutor.verbatim, replies, openai_asker(profile.local_llm_url))
            (out / "tutor_report.md").write_text(render_tutor_md(report), encoding="utf-8")
            (out / "tutor_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))
    return out


def _load_line(b: dict) -> str:
    verdict = "clean machine" if b["clean"] else "**CONTAMINATED: other work was using the CPU; do not treat as a baseline**"
    busy = ", ".join(f"{k} ({v} s)" for k, v in b["busy_foreign_processes"].items()) or "none"
    return (
        f"Background load from other processes: P50 {b['foreign_cpu_pct_p50']}% / P95 {b['foreign_cpu_pct_p95']}% "
        f"of the machine, minimum free memory {b.get('available_mem_mb_min', '?')} MB — {verdict}. Busy: {busy}."
    )


def _fmt(v) -> str:
    return "–" if v is None else f"{v:.0f}"


def render_md(meta: dict, s: dict, rows) -> str:
    p = meta["profile"]
    lines = [
        f"# Latency — {p['rung']} · turn mode `{p['turn_mode']}`",
        "",
        f"STT `{p['stt']}` · LLM `{p['llm']}` · TTS `{p['tts']}` · confirm window {p['confirm_secs']} s · "
        f"first-clause flush {'on' if p['first_clause'] else 'off'}  ",
        f"{s['turns']} turns · started {meta['started']} · {meta['note']}",
        "",
        _load_line(meta["background_load"]),
        "",
        "| Stage (ms) | n | P50 | P95 | P99 | max |",
        "|---|---|---|---|---|---|",
    ]
    names = {
        "v2v_ms": "**Voice-to-voice**",
        "endpoint_ms": "Endpointing (speech end → turn committed)",
        "stt_ms": "STT final (from speech end)",
        "llm_ttft_ms": "LLM first token (from commit)",
        "tts_ttfa_ms": "TTS first audio (from first token)",
        "playout_ms": "Playout (TTS audio → audible)",
    }
    for k, label in names.items():
        d = s[k]
        lines.append(f"| {label} | {d['n']} | {_fmt(d['p50'])} | {_fmt(d['p95'])} | {_fmt(d['p99'])} | {_fmt(d['max'])} |")
    chk = s["stereo_vad_check"]
    sp = s["speculation"]
    lines += _overlap_md(s)
    lines += [
        "",
        f"Timeouts (no reply in time): {s['timeouts']} · false cutoffs (turn committed before the user finished): "
        f"{s['false_cutoffs']} · turns slower than 1.5 s: {s['slow_turn_share']}",
        "",
        f"Speculation: {sp['launched']} launched, {sp['withdrawn']} withdrawn (hit rate {sp['hit_rate']}), "
        f"{sp['launches_per_turn']} per turn · agent audio before the turn was finished and committed: "
        f"{sp['stale_audio_ms_total']} ms in {sp['turns_with_stale_audio']} turns",
        "",
        f"Cross-check from the stereo file alone (energy VAD, Coval-style): n={chk['n']}, "
        f"P50 {_fmt(chk['p50'])} ms, P95 {_fmt(chk['p95'])} ms.",
        "",
        "| Turn | Tag | V2V | Endpoint | LLM | TTS | Spec | Stale ms | Heard as |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        flag = " (cut off)" if r.cut_off else (" (timeout)" if r.timed_out else "")
        lines.append(
            f"| {r.id.split('__')[0]} | {','.join(r.tags)} | {_fmt(r.v2v_ms)}{flag} | {_fmt(r.endpoint_ms)} | "
            f"{_fmt(r.llm_ttft_ms)} | {_fmt(r.tts_ttfa_ms)} | {r.eager_n}/{r.cancels_n} | {_fmt(r.stale_ms)} | "
            f"{r.transcript[:60]} |"
        )
    return "\n".join(lines) + "\n"


def _overlap_md(s: dict) -> list[str]:
    out = []
    lad = s.get("ladder")
    if lad:
        ft = lad["first_token_ms"]
        out += ["", f"Fallback ladder: {lad['requests']} inferences, primary won {lad['won_by_primary']}, on-device won "
                    f"{lad['won_by_local']} (raced {lad['local_raced']}), breaker opened {lad['breaker_opened']}x, "
                    f"offline notices {lad['offline_notices']}. First token P50 {_fmt(ft['p50'])} / P95 {_fmt(ft['p95'])} / "
                    f"max {_fmt(ft['max'])} ms."]
    c = s.get("continuers") or {}
    f = s.get("context_fidelity") or {}
    if f.get("fidelity") is not None:
        out += ["", f"Context fidelity (assistant messages equal the played text): {f['matching']} of "
                    f"{max(f['replies_with_audio'], f['assistant_messages'])} = {f['fidelity']}"]
    if c.get("count") is not None:
        out += [f"Continuers: {c['count']} ({c['per_minute']} per minute of user speech) · on hold-pause turns "
                f"{c['hold_pause_with_continuer']} of {c['hold_pause_turns']} · elsewhere {c['elsewhere']} · "
                f"started over user speech {c['started_over_user_speech']}"]
    o = s.get("overlap")
    if o:
        st, pa = o["stop_latency_ms"], o["pause_latency_ms"]
        out += [
            "",
            f"Overlap: {o['agent_was_playing']} of {o['events']} overlaps landed while the agent was talking. "
            f"Stop latency P50 {_fmt(st['p50'])} / P95 {_fmt(st['p95'])} ms (n={st['n']}); pause latency P50 "
            f"{_fmt(pa['p50'])} ms. Barge-in false negatives {o['false_negatives']} "
            f"({o['false_negative_rate']}), false positives {o['false_positives']} ({o['false_positive_rate']}), "
            f"takeovers {o['takeovers']}.",
            "",
            "| Overlap | Kind | Agent talking | Decision | Correct | Pause ms | Stop ms | Resume gap ms | Takeover |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in o["rows"]:
            out.append(f"| {r['id'].split('__')[0]} | {r['kind']} | {r['agent_was_playing']} | {r['decision']} | "
                       f"{'yes' if r['correct'] else '**no**'} | {_fmt(r['pause_ms'])} | {_fmt(r['stop_ms'])} | "
                       f"{_fmt(r['resume_gap_ms'])} | {r['takeover']} |")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--tags", nargs="*", help="clean / noisy / mid_pause")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--stt")
    ap.add_argument("--llm")
    ap.add_argument("--tts")
    ap.add_argument("--whisper-model")
    ap.add_argument("--turn-mode", choices=["smart_turn", "sequential", "eager"])
    ap.add_argument("--confirm-secs", type=float)
    ap.add_argument("--first-clause", choices=["on", "off"])
    ap.add_argument("--overlap", choices=["on", "off"], help="pause-decide-resume (milestone 3)")
    ap.add_argument("--continuers", choices=["on", "off"])
    ap.add_argument("--barge-secs", type=float)
    ap.add_argument("--stt-streaming", choices=["on", "off"])
    ap.add_argument("--branches", choices=["A", "AB"])
    ap.add_argument("--language", choices=["en", "fa"], help="fa: the Persian pipeline (milestone 8)")
    ap.add_argument("--tone", choices=["on", "off"], help="tone hint lane from the start (milestone 7)")
    ap.add_argument("--wellbeing", choices=["on", "off"],
                    help="wellbeing shadow channel; replays use a throwaway encrypted store in the run folder")
    ap.add_argument("--tutor-report", action="store_true",
                    help="after the run, write the practice report (grammar by vote on the local LLM)")
    ap.add_argument("--llm-deadline", type=float, help="ladder: first-token deadline before the local model races")
    ap.add_argument("--speculation", choices=["llm", "audio"], help="where an eager reply waits (milestone 4)")
    ap.add_argument("--label", help="suffix for the run folder, e.g. the arm name")
    ap.add_argument("--response-gap", type=float, default=0.8)
    ap.add_argument("--reply-timeout", type=float, default=15.0)
    ap.add_argument("--max-minutes", type=float, default=30)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level=args.log_level)
    asyncio.run(run_once(args))


if __name__ == "__main__":
    main()
