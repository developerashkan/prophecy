"""VAP in shadow mode: what a Voice Activity Projection model would have done.

Runs MaAI (Kyoto University's VAP package, MIT code, MIT ``*_kyoto`` weights)
offline over a replay's ``stereo.wav`` (user left, agent right, 16 kHz) and
compares it with what the agent actually did, from the run's ``events.jsonl``
and ``turns.jsonl``. Nothing here touches the live pipeline: this is the
report's "VAP backchannel model in shadow mode, logging what it would have
done", evaluated on the same audio the rule-based system heard.

    envs/vap/.venv/Scripts/python.exe scripts/vap_shadow.py runs/<run folder>

Two questions:

1. Hold or shift at each user pause. VAP's ``p_now`` says who holds the floor
   in the next 0.6 s. At a mid-turn pause (the user goes on) it should favour
   the user; at the real end of a turn (the agent answers) the agent. Smart
   Turn made exactly this call, and got one hold-pause wrong in milestone 3.
2. Backchannel opportunities. Where VAP's backchannel head (``p_bc``, if the
   English model exists) or its hold signal would place a continuer, against
   where the pause-anchored rules placed one.

Writes <run>/vap_shadow.json and prints a summary.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np


def _dll_fix() -> None:
    scripts = Path(sys.prefix) / "Scripts"
    if os.name == "nt" and scripts.exists():
        os.add_dll_directory(str(scripts))
        os.environ["PATH"] = str(scripts) + os.pathsep + os.environ.get("PATH", "")


def _energy_active(x: np.ndarray, sr: int, frame_ms: int = 10, thresh_db: float = -45.0) -> np.ndarray:
    n = sr * frame_ms // 1000
    f = len(x) // n
    rms = np.sqrt(np.mean(x[: f * n].reshape(f, n) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms) > thresh_db


def pauses(user: np.ndarray, sr: int, min_gap: float = 0.25) -> list[tuple[float, float]]:
    """Silences inside or after user speech: (start, end) in seconds."""
    act = _energy_active(user, sr)
    t = np.arange(len(act)) * 0.01
    out, last_on, start = [], None, None
    for i, on in enumerate(act):
        if on:
            if start is not None and t[i] - start >= min_gap:
                out.append((start, t[i]))
            start, last_on = None, t[i]
        elif last_on is not None and start is None:
            start = t[i]
    if start is not None:
        out.append((start, t[-1]))
    return out


def main(run_dir: str, lang: str = "en", bc_threshold: float = 0.5) -> dict:
    _dll_fix()
    import soundfile as sf
    from maai import MaaiBatch

    run = Path(run_dir)
    stereo, sr = sf.read(run / "stereo.wav", dtype="float32")
    assert sr == 16000, sr
    user, agent = stereo[:, 0], stereo[:, 1]

    configs = [{"mode": "vap", "lang": lang}]
    try_bc = [{"mode": "bc", "lang": lang}]
    batch, has_bc = None, False
    try:
        batch = MaaiBatch(configs=configs + try_bc, device="cpu")
        has_bc = True
    except Exception as e:  # the backchannel model may not exist for this language
        print(f"no {lang} backchannel model ({type(e).__name__}: {str(e)[:120]}); VAP only")
        batch = MaaiBatch(configs=configs, device="cpu")
    res = batch.process(user, agent)
    vap = res.get("vap", res)
    times = np.asarray(vap["time_sec"])
    p_now = np.asarray(vap["p_now"])  # (n, 2): [user, agent]
    p_bc = np.asarray(res["bc"]["p_bc"]).reshape(-1) if has_bc and "bc" in res else None

    events = [json.loads(l) for l in (run / "events.jsonl").read_text(encoding="utf-8").splitlines() if l]
    turns = [json.loads(l) for l in (run / "turns.jsonl").read_text(encoding="utf-8").splitlines() if l]
    speech_end = {e["detail"]: e["t"] for e in events if e["kind"] == "USER_SPEECH_END"}
    commits = [e["t"] for e in events if e["kind"] == "user_turn_end"]
    continuers = [e["t"] for e in events if e["kind"] == "turn_continuer"]

    def at(t: float, arr: np.ndarray):
        i = int(np.clip(np.searchsorted(times, t), 0, len(times) - 1))
        return arr[i]

    # 1. Hold vs shift at each user pause. A pause that ends before the
    # utterance's speech end is a hold (the user continued); the one at the
    # speech end is a shift (the agent should answer). Sampled 300 ms in.
    rows = []
    agent_on = _energy_active(agent, sr)
    for t0, t1 in pauses(user, sr):
        # Ignore pauses while the agent is talking (the agent's turn).
        i0 = int(t0 / 0.01)
        if agent_on[max(0, i0 - 20) : i0].any():
            continue
        end_ids = [k for k, v in speech_end.items() if abs(v - t0) < 0.15]
        kind = "shift" if end_ids else "hold"
        probe = min(t0 + 0.3, t1)
        pu = float(at(probe, p_now)[0])
        rows.append({"t": round(t0, 2), "dur": round(t1 - t0, 2), "kind": kind, "turn": end_ids[0] if end_ids else None,
                     "p_user_holds": round(pu, 3), "vap_says": "hold" if pu > 0.5 else "shift"})
    holds = [r for r in rows if r["kind"] == "hold"]
    shifts = [r for r in rows if r["kind"] == "shift"]

    # 2. Backchannel opportunities: p_bc peaks (or, without a bc model, VAP
    # holds of the user during a pause) with an 8 s refractory period.
    opps = []
    if p_bc is not None:
        idx = np.flatnonzero(p_bc > bc_threshold)
        last = -1e9
        for i in idx:
            if times[i] - last >= 8.0 and not agent_on[min(len(agent_on) - 1, int(times[i] / 0.01))]:
                opps.append(float(times[i]))
                last = times[i]
    else:
        last = -1e9
        for r in holds:
            if r["p_user_holds"] > 0.7 and r["dur"] >= 0.4 and r["t"] - last >= 8.0:
                opps.append(r["t"] + 0.45)
                last = r["t"]

    def near(t, ts, tol=0.6):
        return any(abs(t - x) <= tol for x in ts)

    report = {
        "run": run.name,
        "has_bc_model": p_bc is not None,
        "hold_vs_shift": {
            "holds": len(holds), "holds_vap_correct": sum(r["vap_says"] == "hold" for r in holds),
            "shifts": len(shifts), "shifts_vap_correct": sum(r["vap_says"] == "shift" for r in shifts),
            "rows": rows,
        },
        "backchannels": {
            "rule_continuers": len(continuers),
            "vap_opportunities": len(opps),
            "agree": sum(near(t, opps) for t in continuers),
            "vap_only": sum(not near(t, continuers) for t in opps),
            "vap_opportunities_t": [round(t, 2) for t in opps],
            "rule_continuers_t": [round(t, 2) for t in continuers],
        },
        "commits": len(commits),
        "turns": len(turns),
    }
    (run / "vap_shadow.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    h = report["hold_vs_shift"]
    b = report["backchannels"]
    print(f"{run.name}: hold pauses {h['holds_vap_correct']}/{h['holds']} called hold by VAP, "
          f"turn ends {h['shifts_vap_correct']}/{h['shifts']} called shift")
    print(f"backchannels: rules {b['rule_continuers']}, VAP {b['vap_opportunities']} "
          f"({'bc model' if report['has_bc_model'] else 'from VAP hold'}), agree {b['agree']}, VAP-only {b['vap_only']}")
    return report


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3] or []))
