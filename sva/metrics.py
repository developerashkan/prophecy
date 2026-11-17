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
                stale_ms=_overlap_ms(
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
