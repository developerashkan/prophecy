"""Persian STT worker: Nemotron 3.5 streaming, Persian fine-tune, in a side process.

Runs in envs/fa_asr/.venv (Transformers >= 5.18, PyTorch), started by
sva.persian.stt. One JSON line in, one out:

    in   {"id": 1, "sr": 16000, "pcm": "<base64 int16 mono>"}
    out  {"id": 1, "text": "...", "secs": 0.62}

Model: mehdi-hf/nemotron-asr-streaming-farsi (0.6B FastConformer + RNN-T,
OpenMDW-1.1). Whole segments are decoded with the 1.12 s look-ahead, the
model's most accurate setting; on this CPU it runs at about 0.3x real time.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path(os.environ.get("SVA_MODELS_DIR", ROOT / "models")) / "stt" / "nemotron-asr-streaming-farsi"


def _dll_fix() -> None:
    scripts = Path(sys.prefix) / "Scripts"
    if os.name == "nt" and scripts.exists():
        os.add_dll_directory(str(scripts))
        os.environ["PATH"] = str(scripts) + os.pathsep + os.environ.get("PATH", "")


def main() -> None:
    _dll_fix()
    import numpy as np
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor

    torch.set_num_threads(int(os.environ.get("SVA_FA_STT_THREADS", "3")))
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForRNNT.from_pretrained(MODEL, dtype=torch.float32).eval()
    if os.environ.get("SVA_FA_QUANT", "0") == "1":
        # Opt-in int8 linear layers. Measured on this box it does not help:
        # peak memory rose (2.8 -> 3.6 GB, quantizing copies the weights),
        # loading took twice as long, and CER on a held-pause clip went from
        # 0.07 to 0.18. Kept as a switch for machines where it might.
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    processor.set_num_lookahead_tokens(int(os.environ.get("SVA_FA_LOOKAHEAD", "13")))
    sr_model = processor.feature_extractor.sampling_rate
    # Warm-up: the first decode after loading took ~6 s in the smoke run, long
    # enough for a turn's transcript to miss the turn service's 3 s timeout.
    warm = (np.random.default_rng(0).standard_normal(sr_model) * 0.01).astype(np.float32)
    with torch.inference_mode():
        model.generate(**processor(warm, sampling_rate=sr_model, language="fa-IR"), return_dict_in_generate=True)
    print(json.dumps({"ready": True, "model": MODEL.name}), flush=True)

    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        t = time.perf_counter()
        x = np.frombuffer(base64.b64decode(req["pcm"]), dtype=np.int16).astype(np.float32) / 32768.0
        if req.get("sr", 16000) != sr_model:
            import librosa

            x = librosa.resample(x, orig_sr=req["sr"], target_sr=sr_model)
        text = ""
        if x.size >= sr_model // 5:  # under 0.2 s: nothing to decode
            inputs = processor(x, sampling_rate=sr_model, language="fa-IR")
            with torch.inference_mode():
                out = model.generate(**inputs, return_dict_in_generate=True)
            text = processor.decode(out.sequences, skip_special_tokens=True)[0].strip()
        print(json.dumps({"id": req["id"], "text": text, "secs": round(time.perf_counter() - t, 3)},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
