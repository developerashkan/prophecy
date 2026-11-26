"""Wellbeing worker: the voice-biomarker engine, fed by conversation turns. Shadow mode.

Runs with the voice-biomarker project's own venv
(C:\\Users\\Administrator\\Desktop\\rk\\voice-biomarker\\.venv) and imports its
``vb`` package, so the quality gate, the features, the encrypted store and the
baseline engine are exactly that project's. Started by sva.affect.wellbeing.

Per completed user turn (JSON line in, JSON line out):

    {"cmd": "turn", "sr": 16000, "pcm": "<base64 int16>"}
        -> quality gate (clipping, noise floor, SNR, speech activity; at least
           2.5 s), then the running-speech features free conversation supports:
           speaking rate, pause ratio, melody range (vb's speech features).
           Kept in memory only. The audio is dropped at once, never written.
    {"cmd": "flush", "date": "2026-11-26"}
        -> the day's turns become one "conversation session" (feature medians)
           in its own encrypted store, ``<user>-conversation``: a separate
           channel with its own baseline, because conversational audio (echo
           canceller, codec, emotion, a second language) differs from the
           daily protocol recording. Then the engine scores the history and the
           status is returned: calibrating, stable, minor change, sustained.

The status is logged and nothing else. The engine needs 14 days and 10 valid
sessions before it compares anything, and a sustained change still needs the
user's own confirmation. The agent never acts on it in shadow mode.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

VB_ROOT = Path(os.environ.get("SVA_VB_ROOT", r"C:\Users\Administrator\Desktop\rk\voice-biomarker"))
sys.path.insert(0, str(VB_ROOT))

MIN_SECS = 2.5
MAX_SECS = 60.0
MIN_TURNS_PER_DAY = 3
FEATURES = ("speech_rate", "speech_pause_ratio", "speech_f0_sd", "speech_articulation_rate", "speech_f0_mean")


def main() -> None:
    import sklearn  # noqa: F401  (parselmouth needs it loaded first on this box)
    import numpy as np

    from vb import config
    from vb.audio import quality
    from vb.baseline import engine
    from vb.features.pipeline import ExtractOptions, extract_clip
    from vb.service import history_frame
    from vb.storage import StorageError, UserStore

    user = os.environ.get("SVA_WELLBEING_USER", "me")
    passphrase = os.environ["SVA_WELLBEING_PASSPHRASE"]
    uid = f"{user}-conversation"
    try:
        store = UserStore.open(uid, passphrase)
    except (StorageError, FileNotFoundError, KeyError):
        store = UserStore.create(uid, passphrase)
        store.record_consent("conversation-shadow-v1")
        prof = store.load_profile()
        prof["keep_raw_audio"] = False
        store.save_profile(prof)
    opts = ExtractOptions(mfcc=False, embedding="none", egemaps=False)
    today: list[dict] = []
    print(json.dumps({"ready": True, "store": uid}), flush=True)

    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        if req["cmd"] == "turn":
            x = np.frombuffer(base64.b64decode(req["pcm"]), dtype=np.int16).astype(np.float64) / 32768.0
            sr = req.get("sr", 16000)
            dur = len(x) / sr
            q = quality.check(x, sr, "sentence")
            reasons = [r for r in q.reasons if r not in ("too_short", "too_long")]
            if dur < MIN_SECS:
                reasons.append("too_short")
            if dur > MAX_SECS:
                reasons.append("too_long")
            out = {"passed": not reasons, "reasons": reasons, "secs": round(dur, 2)}
            if not reasons:
                f = extract_clip(x, sr, "speech", opts, tag="speech")
                feats = {k: float(f[k]) for k in FEATURES if k in f and f[k] == f[k]}
                if feats:
                    today.append(feats)
                out["features"] = {k: round(v, 3) for k, v in feats.items()}
            del x  # never kept
            out["turns_today"] = len(today)
            print(json.dumps(out), flush=True)
        elif req["cmd"] == "flush":
            res = {"turns": len(today), "saved": False}
            if len(today) >= MIN_TURNS_PER_DAY:
                from datetime import datetime

                when = datetime.fromisoformat(req["date"]) if req.get("date") else datetime.now()
                med = {k: float(np.median([t[k] for t in today if k in t])) for k in FEATURES
                       if any(k in t for t in today)}
                sid = store.new_session_id(when)
                store.save_meta(sid, {"session_id": sid, "recorded_at": when.isoformat(timespec="seconds"),
                                      "date": when.date().isoformat(), "device": {"name": "conversation"},
                                      "sample_rate": config.SAMPLE_RATE, "protocol": ["conversation"],
                                      "quality_ok": True, "questionnaire": {}, "symptomatic": False,
                                      "turns": len(today)})
                store.save_features(sid, med)
                res["saved"] = True
            hist = history_frame(store)
            if not hist.empty:
                ev = engine.evaluate_history(hist, features=[c for c in FEATURES if c in hist.columns])
                if not ev.empty:
                    last = ev.iloc[-1]
                    res.update(status=str(last["status"]), label=str(last.get("label", "")),
                               days=int(len(ev)))
            today = []
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
