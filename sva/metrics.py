"""Per-turn latency breakdown and percentile summaries.

Definitions (all from the user's last speech sample, the report's
"end of user speech to first agent audio"):

    v2v_ms       first audible agent sample  - end of user speech
    endpoint_ms  turn committed (UserStopped) - end of user speech
    stt_ms       transcript emitted           - end of user speech
    llm_ttft_ms  first LLM token              - turn committed
    tts_ttfa_ms  first TTS audio frame        - first LLM token
    playout_ms   first audible sample         - first TTS audio frame

The stage terms add up to v2v_ms (endpoint + llm + tts + playout), up to
scheduling jitter. stt_ms overlaps endpointing and is reported separately.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from sva.probe import Event
from sva.replay import TurnRecord


@dataclass
class TurnMetrics:
    id: str
    text: str
    tags: list[str]
    transcript: str
    v2v_ms: float | None
    endpoint_ms: float | None
    stt_ms: float | None
    llm_ttft_ms: float | None
    tts_ttfa_ms: float | None
    playout_ms: float | None
    timed_out: bool
    # Turn committed before the user finished: a false cutoff.
    cut_off: bool
    # Speculation (eager mode): provisional ends and withdrawals in this turn.
    eager_n: int = 0
    cancels_n: int = 0
    # Agent audio audible before this turn was both finished by the user and
    # committed: a leaked speculation, or a reply talking over a user who was
    # cut off. Must be 0 with speculation.
    stale_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _first(events: list[Event], kind: str, lo: float, hi: float) -> Event | None:
    for e in events:
        if e.kind == kind and lo <= e.t < hi:
            return e
    return None


def _ms(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round((a - b) * 1000.0, 1)


def _overlap_ms(spans: list[tuple], lo: float, hi: float) -> float:
    total = 0.0
    for span in spans:
        a, b = span[0], span[1]
        total += max(0.0, float(min(b, hi)) - float(max(a, lo)))
    return round(float(total) * 1000.0, 1)


def per_turn(
    turns: list[TurnRecord], events: list[Event], bot_voice: list[tuple[float, float]] | None = None
) -> list[TurnMetrics]:
    events = sorted(events, key=lambda e: e.t)
    out: list[TurnMetrics] = []
    for i, turn in enumerate(turns):
        hi = turns[i + 1].t_start if i + 1 < len(turns) else math.inf
        # The turn can only be committed after the user starts this utterance.
        committed = _first(events, "user_turn_end", turn.t_start, hi)
        cut_off = committed is not None and committed.t < turn.t_speech_end - 0.05
        transcripts = [e for e in events if e.kind == "transcript" and turn.t_start <= e.t < hi]
        committed_text = [e for e in events if e.kind == "committed_transcript" and turn.t_start <= e.t < hi]
        transcript = " ".join(e.detail for e in (committed_text or transcripts)).strip()
        t_commit = committed.t if committed else None
        llm = _first(events, "llm_text", t_commit, hi) if t_commit else None
        tts = _first(events, "tts_audio", llm.t, hi) if llm else None
        out.append(
            TurnMetrics(
                id=turn.id,
                text=turn.text,
                tags=turn.tags,
                transcript=transcript,
                v2v_ms=_ms(turn.t_bot_onset, turn.t_speech_end),
                endpoint_ms=_ms(t_commit, turn.t_speech_end),
                stt_ms=_ms(transcripts[-1].t if transcripts else None, turn.t_speech_end),
                llm_ttft_ms=_ms(llm.t if llm else None, t_commit),
                tts_ttfa_ms=_ms(tts.t if tts else None, llm.t if llm else None),
                playout_ms=_ms(turn.t_bot_onset, tts.t if tts else None),
                timed_out=turn.timed_out or turn.t_bot_onset is None,
                cut_off=cut_off,
                eager_n=sum(1 for e in events if e.kind == "eager_eot" and turn.t_start <= e.t < hi),
                cancels_n=sum(1 for e in events if e.kind == "spec_cancel" and turn.t_start <= e.t < hi),
                # An overlap turn starts while the previous reply plays; that
                # audio is the point of the scenario, not a leak.
                stale_ms=0.0 if getattr(turn, "overlap", False) else _overlap_ms(
                    bot_voice or [], turn.t_start, min(max(t_commit or turn.t_speech_end, turn.t_speech_end), hi)
                ),
            )
        )
    return out


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile; with few samples it never invents a value."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = max(0, min(len(vals) - 1, math.ceil(q / 100.0 * len(vals)) - 1))
    return vals[k]


def summarize(rows: list[TurnMetrics], slow_ms: float = 1500.0) -> dict:
    fields = ["v2v_ms", "endpoint_ms", "stt_ms", "llm_ttft_ms", "tts_ttfa_ms", "playout_ms"]
    summary: dict = {"turns": len(rows)}
    for f in fields:
        vals = [getattr(r, f) for r in rows if getattr(r, f) is not None]
        summary[f] = {
            "n": len(vals),
            "p50": percentile(vals, 50),
            "p95": percentile(vals, 95),
            "p99": percentile(vals, 99),
            "max": max(vals) if vals else None,
            "mean": round(float(np.mean(vals)), 1) if vals else None,
        }
    v2v = [r.v2v_ms for r in rows if r.v2v_ms is not None]
    summary["timeouts"] = sum(r.timed_out for r in rows)
    summary["false_cutoffs"] = sum(r.cut_off for r in rows)
    summary["slow_turn_share"] = round(sum(v > slow_ms for v in v2v) / len(v2v), 3) if v2v else None
    eager = sum(r.eager_n for r in rows)
    cancels = sum(r.cancels_n for r in rows)
    summary["speculation"] = {
        "launched": eager,
        "withdrawn": cancels,
        "hit_rate": round((eager - cancels) / eager, 3) if eager else None,
        "launches_per_turn": round(eager / len(rows), 2) if rows else None,
        "stale_audio_ms_total": round(sum(r.stale_ms for r in rows), 1),
        "turns_with_stale_audio": sum(r.stale_ms > 0 for r in rows),
    }
    return summary


# --- Independent check: gaps measured on the stereo recording alone ---------


def _active(pcm: np.ndarray, sr: int, frame_ms: int = 10, thresh_db: float = -45.0) -> np.ndarray:
    n = sr * frame_ms // 1000
    frames = len(pcm) // n
    x = pcm[: frames * n].astype(np.float32).reshape(frames, n) / 32768.0
    rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
    return 20 * np.log10(rms) > thresh_db


def gaps_from_stereo(
    stereo: np.ndarray, sr: int, *, min_silence_ms: int = 600, frame_ms: int = 10
) -> list[float]:
    """Coval-style: from each end of user speech to the next agent speech onset.

    ``stereo`` is (n, 2) int16 with the user on the left and agent on the right.
    A user segment ends after ``min_silence_ms`` of user silence. Gaps are only
    counted when the agent starts after the user stopped (overlap is not a gap).
    """
    user = _active(stereo[:, 0], sr, frame_ms)
    bot = _active(stereo[:, 1], sr, frame_ms)
    hold = max(1, min_silence_ms // frame_ms)
    gaps: list[float] = []
    i, n = 0, len(user)
    while i < n:
        if not user[i]:
            i += 1
            continue
        j = i
        silent = 0
        while j < n and silent < hold:
            silent = silent + 1 if not user[j] else 0
            j += 1
        end = j - silent  # first silent frame after the segment
        k = end
        while k < n and not bot[k] and not user[k]:
            k += 1
        if k < n and bot[k] and not user[k]:
            gaps.append((k - end) * frame_ms)
        i = max(j, k)
        while i < n and bot[i]:
            i += 1
    return gaps


# --- Milestone 3: overlap and continuer metrics -------------------------------


def _merge(spans: list[tuple], gap: float = 0.03) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b, *_ in sorted(spans, key=lambda s: s[0]):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _in_any(t: float, spans: list[tuple[float, float]], tol: float = 0.05) -> bool:
    return any(a - tol <= t <= b + tol for a, b in spans)


# Acceptable final decisions per overlap kind.
EXPECTED = {
    "barge": {"barge"},
    "stop": {"stop_phrase", "barge"},  # stopped either way; "barge" then commits nothing (bare phrase)
    "backchannel": {"resume", "resume_blip", "none"},
    "noise": {"resume", "resume_blip", "none"},
}
FINAL = {"barge", "stop_phrase", "resume", "resume_blip"}


def overlap_metrics(
    turns: list[TurnRecord],
    events: list[Event],
    bot_voice: list[tuple],
    decisions: list[tuple[float, str]],
    continuer_spans: list[tuple[float, float]],
    assistant_messages: list[str] | None = None,
) -> dict:
    """Per overlap event: did the agent stop, how fast, and was the decision right.

    stop_ms         user speech onset -> the agent's audio actually stopped
                    (end of the audible stretch that was playing at onset)
    decision        barge | stop_phrase | resume | none (VAD never fired)
    takeover        a backchannel or noise led to a new LLM reply
    resume_gap_ms   for resumed replies, how long the agent was silent
    """
    events = sorted(events, key=lambda e: e.t)
    reply_voice = [s for s in bot_voice if not _in_any(s[0], continuer_spans, 0.03)]
    merged = _merge(reply_voice)
    rows = []
    for i, turn in enumerate(turns):
        if not turn.overlap:
            continue
        kind = next((k for k in EXPECTED if k in turn.tags), None)
        onset = turn.t_speech_start or turn.t_start
        hi = turns[i + 1].t_start if i + 1 < len(turns) else math.inf
        seg = next(((a, b) for a, b in merged if a - 0.03 <= onset <= b + 0.03), None)
        playing = seg is not None
        window = [(t, d) for t, d in decisions if onset - 0.1 <= t <= min(onset + 4.0, hi)]
        finals = [(t, d) for t, d in window if d in FINAL]
        t_dec, dec = finals[-1] if finals else (None, None)
        paused = any(d == "pause" and t <= onset + 1.0 for t, d in window)
        suppressed = any(d == "suppressed" for _, d in decisions if onset <= _ <= hi)
        if dec is None:
            dec = "none" if not paused else "pending"
        pause_ms = round((seg[1] - onset) * 1000, 1) if seg and paused else None
        stop_ms = None
        if seg and dec in ("barge", "stop_phrase") and t_dec is not None:
            # When the reply's audio ended for good: the last stretch that began
            # before the decision (the resumed one, for a late "wait").
            last = max((b for a, b in merged if a <= t_dec + 0.03 and b >= onset - 0.03), default=seg[1])
            stop_ms = round((last - onset) * 1000, 1)
        after = next((a for a, b in merged if a > (seg[1] if seg else onset) + 0.03), None)
        resume_gap = round((after - seg[1]) * 1000, 1) if (seg and after and dec in ("resume", "resume_blip")) else None
        takeover = any(e.kind == "llm_start" and onset <= e.t < hi for e in events) and kind in ("backchannel", "noise", "stop")
        rows.append({
            "id": turn.id, "kind": kind, "agent_was_playing": playing, "decision": dec, "suppressed": suppressed,
            "correct": playing and dec in EXPECTED[kind] and not takeover,
            "paused": paused, "pause_ms": pause_ms, "stop_ms": stop_ms, "resume_gap_ms": resume_gap,
            "takeover": takeover,
        })

    valid = [r for r in rows if r["agent_was_playing"]]
    should_stop = [r for r in valid if r["kind"] in ("barge", "stop")]
    should_keep = [r for r in valid if r["kind"] in ("backchannel", "noise")]
    stops = [r["stop_ms"] for r in should_stop if r["stop_ms"] is not None]
    pauses = [r["pause_ms"] for r in valid if r["pause_ms"] is not None]
    barge_only = [r["stop_ms"] for r in should_stop if r["kind"] == "barge" and r["stop_ms"] is not None]
    phrase_only = [r["stop_ms"] for r in should_stop if r["decision"] == "stop_phrase" and r["stop_ms"] is not None]

    fidelity = None
    if assistant_messages is not None:
        fidelity = context_fidelity(events, assistant_messages)

    return {
        "events": len(rows),
        "agent_was_playing": len(valid),
        "missed_scenarios": len(rows) - len(valid),
        "stop_latency_ms": {"n": len(stops), "p50": percentile(stops, 50), "p95": percentile(stops, 95)},
        "barge_stop_latency_ms": {"n": len(barge_only), "p50": percentile(barge_only, 50)},
        "stop_phrase_latency_ms": {"n": len(phrase_only), "p50": percentile(phrase_only, 50)},
        "pause_latency_ms": {"n": len(pauses), "p50": percentile(pauses, 50), "p95": percentile(pauses, 95)},
        "false_negatives": sum(not r["correct"] for r in should_stop),
        "false_negative_rate": round(sum(not r["correct"] for r in should_stop) / len(should_stop), 3) if should_stop else None,
        "false_positives": sum(not r["correct"] for r in should_keep),
        "false_positive_rate": round(sum(not r["correct"] for r in should_keep) / len(should_keep), 3) if should_keep else None,
        "takeovers": sum(r["takeover"] for r in rows),
        "context_fidelity": fidelity,
        "rows": rows,
    }


def context_fidelity(events: list[Event], assistant_messages: list[str]) -> dict:
    """Does each assistant message in the context equal the text that was played?

    Spoken text is what left the output transport, grouped per reply (llm_start
    boundaries). A reply that spoke nothing writes no message. The check is
    that the context holds exactly the played sentences, in order, for every
    reply, interrupted or not: never text the user did not hear.
    """
    replies: list[list[str]] = []
    for e in sorted(events, key=lambda e: e.t):
        if e.kind == "llm_start":
            replies.append([])
        elif e.kind == "spoken_text" and replies:
            replies[-1].append(e.detail)
    played = [" ".join(" ".join(r).split()) for r in replies if r]
    ctx = [" ".join(m.split()) for m in assistant_messages]
    n = min(len(played), len(ctx))
    matches = sum(played[i] == ctx[i] for i in range(n))
    return {
        "replies_with_audio": len(played),
        "assistant_messages": len(ctx),
        "matching": matches,
        "fidelity": round(matches / max(len(played), len(ctx)), 3) if (played or ctx) else None,
        "mismatches": [{"played": played[i], "context": ctx[i]} for i in range(n) if played[i] != ctx[i]][:5],
    }


def user_speech_spans(pcm, sr: int, t0: float, frame_ms: int = 10) -> list[tuple[float, float]]:
    """Wall-clock stretches where the user channel is active (energy VAD)."""
    act = _active(pcm, sr, frame_ms)
    spans, start = [], None
    for i, on in enumerate(act):
        if on and start is None:
            start = i
        elif not on and start is not None:
            spans.append((t0 + start * frame_ms / 1000, t0 + i * frame_ms / 1000))
            start = None
    if start is not None:
        spans.append((t0 + start * frame_ms / 1000, t0 + len(act) * frame_ms / 1000))
    return _merge(spans, gap=0.15)


def continuer_metrics(turns: list[TurnRecord], continuer_spans: list[tuple[float, float]],
                      user_spans: list[tuple[float, float]], user_tape_secs: float) -> dict:
    """How often continuers played, where, and whether any talked over the user."""
    over_start = sum(_in_any(a, user_spans, 0.0) for a, _ in continuer_spans)
    # The user resuming during a continuer is normal (it is cancelled then).
    cut_by_resume = sum(any(a < u0 < b for u0, _ in user_spans) for a, b in continuer_spans)
    per_min = round(len(continuer_spans) / (user_tape_secs / 60), 2) if user_tape_secs else None
    hold = [t for t in turns if "hold_pause" in t.tags]
    hold_hit = sum(any(t.t_start <= a <= t.t_speech_end for a, _ in continuer_spans) for t in hold)
    other = len(continuer_spans) - hold_hit
    return {
        "count": len(continuer_spans),
        "per_minute": per_min,
        "hold_pause_turns": len(hold),
        "hold_pause_with_continuer": hold_hit,
        "elsewhere": other,
        "started_over_user_speech": over_start,
        "user_resumed_during_continuer": cut_by_resume,
    }
