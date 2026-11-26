"""Benchmark the Persian streaming recognizer, and score every Persian voice by round trip.

Runs in its own venv (Transformers >= 5.18 and PyTorch, which the main pipeline
does not use):

    envs/fa_asr/.venv/Scripts/python.exe scripts/bench_fa_asr.py

Model: mehdi-hf/nemotron-asr-streaming-farsi (0.6B cache-aware FastConformer +
RNN-T, fine-tuned from nvidia/nemotron-3.5-asr-streaming-0.6b; OpenMDW-1.1,
commercial use allowed), downloaded to models/stt/nemotron-asr-streaming-farsi.

For each clip of the Persian listening test (listening/persian/clips, key.json)
it transcribes the audio and measures:

* real-time factor on this CPU, at 0.32 s and 1.12 s look-ahead;
* character error rate against the sentence the voice was asked to say.

CER per voice is an intelligibility check, not a naturalness score: a voice
can be clear and still sound robotic. It complements the blind MOS test.
Writes listening/persian/asr_roundtrip.json.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("SVA_MODELS_DIR", ROOT / "models")) / "stt" / "nemotron-asr-streaming-farsi"
OUT = ROOT / "listening" / "persian"


def _dll_fix() -> None:
    scripts = Path(sys.prefix) / "Scripts"
    if os.name == "nt" and scripts.exists():
        os.add_dll_directory(str(scripts))
        os.environ["PATH"] = str(scripts) + os.pathsep + os.environ.get("PATH", "")


_ARABIC = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "أ": "ا", "إ": "ا", "آ": "ا", "ۀ": "ه"})


def norm(text: str) -> str:
    """Compare letters only: unify Arabic/Persian forms, drop ZWNJ, diacritics, punctuation, spaces."""
    t = unicodedata.normalize("NFKC", text).translate(_ARABIC)
    t = "".join(c for c in t if not unicodedata.category(c).startswith("M"))
    t = t.replace("‌", "")
    return re.sub(r"[\W_]+", "", t)


def cer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    if not r:
        return 0.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i]
        for j, hc in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(r)


def main() -> None:
    _dll_fix()
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor

    sys.path.insert(0, str(ROOT))
    from sva.listening.persian_tts import SENTENCES  # text only; no Piper import at module level

    texts = {sid: text for sid, _, _, text in SENTENCES}
    key = json.loads((OUT / "key.json").read_text(encoding="utf-8"))

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    t = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForRNNT.from_pretrained(MODEL, dtype=torch.float32).eval()
    sr = processor.feature_extractor.sampling_rate
    load_s = time.perf_counter() - t
    print(f"loaded in {load_s:.1f} s, input rate {sr} Hz", flush=True)

    def transcribe(audio: np.ndarray, lookahead: int) -> tuple[str, float]:
        processor.set_num_lookahead_tokens(lookahead)
        inputs = processor(audio, sampling_rate=sr, language="fa-IR")
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inputs, return_dict_in_generate=True)
        wall = time.perf_counter() - t0
        return processor.decode(out.sequences, skip_special_tokens=True)[0], wall

    def load(path: Path) -> np.ndarray:
        audio, rate = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != sr:
            import librosa

            audio = librosa.resample(audio, orig_sr=rate, target_sr=sr)
        return audio

    clips = sorted(key.items())
    transcribe(load(OUT / "clips" / f"{clips[0][0]}.wav"), 3)  # warm-up

    rows = []
    for token, meta in clips:
        audio = load(OUT / "clips" / f"{token}.wav")
        dur = len(audio) / sr
        row = {"voice": meta["voice"], "sentence": meta["sentence"], "dur_s": round(dur, 2)}
        for la, tag in ((3, "la032"), (13, "la112")):
            hyp, wall = transcribe(audio, la)
            row[f"{tag}_text"] = hyp
            row[f"{tag}_cer"] = round(cer(texts[meta["sentence"]], hyp), 4)
            row[f"{tag}_rtf"] = round(wall / dur, 3)
        rows.append(row)
        print(f"{meta['voice']:18s} {meta['sentence']:11s} CER {row['la112_cer']:.3f}  {row['la112_text']}", flush=True)

    by_voice: dict[str, dict] = {}
    for v in sorted({r["voice"] for r in rows}):
        rs = [r for r in rows if r["voice"] == v]
        by_voice[v] = {
            "cer_la112": round(float(np.mean([r["la112_cer"] for r in rs])), 4),
            "cer_la032": round(float(np.mean([r["la032_cer"] for r in rs])), 4),
            "n": len(rs),
        }
    speed = {
        tag: {"rtf_p50": float(np.median([r[f"{tag}_rtf"] for r in rows])),
              "rtf_max": float(np.max([r[f"{tag}_rtf"] for r in rows]))}
        for tag in ("la032", "la112")
    }
    report = {"model": MODEL.name, "load_s": round(load_s, 1), "threads": torch.get_num_threads(),
              "speed": speed, "by_voice": by_voice, "clips": rows}
    (OUT / "asr_roundtrip.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nASR speed on this CPU: 0.32 s look-ahead RTF {speed['la032']['rtf_p50']:.3f}, "
          f"1.12 s look-ahead RTF {speed['la112']['rtf_p50']:.3f} (median)")
    print("Round-trip CER by voice (lower = clearer):")
    for v, d in sorted(by_voice.items(), key=lambda kv: kv[1]["cer_la112"]):
        print(f"  {v:18s} {d['cer_la112']:.3f}  (0.32 s look-ahead {d['cer_la032']:.3f})")


if __name__ == "__main__":
    main()
