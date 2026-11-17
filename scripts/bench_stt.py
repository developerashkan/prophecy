"""Time faster-whisper alone on corpus clips (no pipeline, no other load).

    uv run python scripts/bench_stt.py [model] [threads]
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sva  # noqa: E402,F401

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

model_id = sys.argv[1] if len(sys.argv) > 1 else "Systran/faster-whisper-base.en"
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 0
t = time.perf_counter()
model = WhisperModel(model_id, device="cpu", compute_type="int8", cpu_threads=threads)
print(f"load {time.perf_counter() - t:.2f}s  threads={threads or 'default'}")
clips = sorted((ROOT / "corpus" / "en").glob("*__clean.wav"))[:6]
times = []
for c in clips:
    x, sr = sf.read(c, dtype="float32")
    t = time.perf_counter()
    segs, _ = model.transcribe(x, language="en", beam_size=1, vad_filter=False)
    text = " ".join(s.text for s in segs)
    dt = time.perf_counter() - t
    times.append(dt)
    print(f"{c.stem:22s} {len(x) / sr:4.1f}s audio  {dt * 1000:6.0f} ms  {text.strip()[:50]}")
print(f"median {np.median(times) * 1000:.0f} ms")
