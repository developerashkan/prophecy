"""Paired replay: the same utterances through several pipeline arms, compared turn by turn.

    uv run python -m sva.harness.paired                 # all four arms, full corpus
    uv run python -m sva.harness.paired --limit 6       # quick check

Arms (milestone 2; milestone 4 adds m3_baseline, single_audio, multi_AB: run with --arms):
    m1_baseline     Smart Turn commits, sentence-level TTS     (milestone 1 as built)
    m1_first_clause Smart Turn commits, first-clause TTS       (isolates the TTS change)
    sequential      1.2 s confirmation, then LLM; first-clause (safe, no speculation)
    eager           LLM at provisional end, held until 1.2 s confirmation; first-clause

The decisive comparison is eager vs sequential: identical safety (same
confirmation window), so any difference is what speculation buys. Paired deltas
are computed per utterance id, so a slow LLM reply on one prompt does not hide
behind averages.

Writes runs/paired_<timestamp>/comparison.md and comparison.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from sva.config import ROOT
from sva.metrics import percentile

ARMS = {
    "m1_baseline": ["--turn-mode", "smart_turn", "--first-clause", "off"],
    "m1_first_clause": ["--turn-mode", "smart_turn", "--first-clause", "on"],
    "sequential": ["--turn-mode", "sequential", "--first-clause", "on"],
    "eager": ["--turn-mode", "eager", "--first-clause", "on"],
    # Milestone 4 keep-or-kill (all eager, first-clause on, milestone 3 features on).
    "m3_baseline": ["--turn-mode", "eager", "--speculation", "llm", "--stt-streaming", "off", "--branches", "A"],
    "single_audio": ["--turn-mode", "eager", "--speculation", "audio", "--stt-streaming", "on", "--branches", "A"],
    "multi_AB": ["--turn-mode", "eager", "--speculation", "audio", "--stt-streaming", "on", "--branches", "AB"],
}
M4_ARMS = ["m3_baseline", "single_audio", "multi_AB"]


def _latest(label: str, after: set[str]) -> Path:
    runs = sorted(p for p in (ROOT / "runs").glob(f"*_{label}") if p.name not in after)
    if not runs:
        raise SystemExit(f"no run folder for {label}")
    return runs[-1]


def _load(run: Path) -> tuple[dict, dict[str, dict]]:
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (run / "turns.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return s, {r["id"]: r for r in rows}


LLM_URL = "http://127.0.0.1:8081/v1/models"


def _stop_llm() -> None:
    import psutil

    for p in psutil.process_iter(["cmdline"]):
        try:
            if "local_llm.py" in " ".join(p.info["cmdline"] or []):
                p.kill()
        except psutil.Error:
            pass


def _start_llm(log: Path) -> subprocess.Popen:
    """A fresh server per arm.

    Every arm starts from the same server state (empty prompt-prefix cache,
    fresh heap), so one arm's history cannot help or hurt the next.
    """
    import urllib.request

    _stop_llm()
    time.sleep(2)
    proc = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "local_llm.py")], cwd=ROOT,
                            stdout=open(log, "ab"), stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            urllib.request.urlopen(LLM_URL, timeout=2).read()
            return proc
        except Exception:
            time.sleep(1)
    raise SystemExit("local LLM did not come up; see " + str(log))


def _wait_quiet(max_wait_min: float, limit_pct: float = 15.0) -> float:
    """Block until other work on the machine stops, so arms are comparable."""
    from sva.harness.load import foreign_load_now

    deadline = time.time() + max_wait_min * 60
    while True:
        p95 = foreign_load_now(10)
        if p95 < limit_pct or time.time() > deadline:
            return p95
        print(f"   machine busy ({p95}% foreign CPU), waiting…", flush=True)
        time.sleep(50)


def _f(v, d=0):
    return "–" if v is None else f"{v:.{d}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="*", default=["m1_baseline", "m1_first_clause", "sequential", "eager"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--confirm-secs", type=float, default=1.2)
    ap.add_argument("--no-restart-llm", action="store_true", help="use an already running local LLM as is")
    ap.add_argument("--max-wait-min", type=float, default=60, help="how long to wait for a quiet machine per arm")
    ap.add_argument("--compare-only", action="store_true",
                    help="run nothing; compare the newest existing run of each arm (arms run one at a time)")
    a = ap.parse_args(argv)

    before = {p.name for p in (ROOT / "runs").glob("*")} if (ROOT / "runs").exists() else set()
    results: dict[str, tuple[dict, dict]] = {}
    llm_log = ROOT / "runs" / "llm_server.log"
    for arm in a.arms:
        if a.compare_only:
            run = _latest(arm, set())
            results[arm] = (*_load(run),)
            results[arm][0]["run_dir"] = run.name
            continue
        if not a.no_restart_llm:
            _start_llm(llm_log)
        p95 = _wait_quiet(a.max_wait_min)
        print(f"   foreign CPU before start: {p95}%", flush=True)
        cmd = [sys.executable, "-m", "sva.harness.run", "--label", arm, "--confirm-secs", str(a.confirm_secs),
               "--max-minutes", "25", "--log-level", "WARNING", *ARMS[arm]]
        if a.limit:
            cmd += ["--limit", str(a.limit)]
        print(f"== {arm}: {' '.join(cmd[3:])}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        run = _latest(arm, before)
        results[arm] = (*_load(run),)
        results[arm][0]["run_dir"] = run.name
        v = results[arm][0]["summary"]["v2v_ms"]
        print(f"   v2v P50 {_f(v['p50'])} P95 {_f(v['p95'])} -> {run.name}", flush=True)

    if not (a.no_restart_llm or a.compare_only):
        _stop_llm()

    out = ROOT / "runs" / f"paired_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Paired replay",
        "",
        f"Same utterances through every arm; confirmation window {a.confirm_secs} s for the two safe arms.",
        "",
        "| Arm | V2V P50 | V2V P95 | Endpoint P50 | LLM first token P50 | TTS first audio P50 | False cutoffs | "
        "Stale audio ms | Spec launched / withdrawn | Timeouts | Background load P95 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    table = {}
    for arm, (s, _) in results.items():
        m = s["summary"]
        sp = m["speculation"]
        load = s["meta"]["background_load"]
        table[arm] = m
        lines.append(
            f"| {arm} | {_f(m['v2v_ms']['p50'])} | {_f(m['v2v_ms']['p95'])} | {_f(m['endpoint_ms']['p50'])} | "
            f"{_f(m['llm_ttft_ms']['p50'])} | {_f(m['tts_ttfa_ms']['p50'])} | {m['false_cutoffs']} | "
            f"{sp['stale_audio_ms_total']:.0f} | {sp['launched']} / {sp['withdrawn']} | {m['timeouts']} | "
            f"{load['foreign_cpu_pct_p95']}%{'' if load['clean'] else ' (contaminated)'} |"
        )

    pairs = [("eager", "sequential"), ("eager", "m1_baseline"), ("m1_first_clause", "m1_baseline"),
             ("multi_AB", "single_audio"), ("single_audio", "m3_baseline"), ("multi_AB", "m3_baseline")]
    deltas = {}
    lines += ["", "## Paired per-utterance deltas (negative = faster)", "",
              "| Comparison | n pairs | median Δ ms | P95-of-arm Δ ms | faster in | IQR of Δ |", "|---|---|---|---|---|---|"]
    for x, y in pairs:
        if x not in results or y not in results:
            continue
        rx, ry = results[x][1], results[y][1]
        d = [rx[k]["v2v_ms"] - ry[k]["v2v_ms"] for k in rx if k in ry and rx[k]["v2v_ms"] is not None and ry[k]["v2v_ms"] is not None]
        if not d:
            continue
        p95x = percentile([r["v2v_ms"] for r in rx.values()], 95)
        p95y = percentile([r["v2v_ms"] for r in ry.values()], 95)
        q1, q3 = np.percentile(d, [25, 75])
        deltas[f"{x}_vs_{y}"] = {"n": len(d), "median": float(np.median(d)), "p95_delta": (p95x or 0) - (p95y or 0),
                                 "faster_share": float(np.mean(np.array(d) < 0))}
        lines.append(
            f"| {x} vs {y} | {len(d)} | {np.median(d):+.0f} | {(p95x or 0) - (p95y or 0):+.0f} | "
            f"{np.mean(np.array(d) < 0):.0%} of turns | {q1:+.0f} … {q3:+.0f} |"
        )
    lines += ["", "Run folders: " + ", ".join(f"`{s['run_dir']}`" for s, _ in results.values()), ""]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps({"arms": table, "deltas": deltas}, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
