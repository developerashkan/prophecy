"""Tone worker: arousal / dominance / valence per user turn, in a side process.

Runs in envs/fa_asr/.venv (PyTorch + Transformers), started by sva.affect.tone
at below-normal priority with few threads, so it cannot take CPU from the
reply path. One JSON line in, one JSON line out:

    in   {"id": 3, "sr": 16000, "pcm": "<base64 int16 mono>"}
    out  {"id": 3, "arousal": 0.41, "dominance": 0.47, "valence": 0.38, "secs": 0.9}

Model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (MSP-Podcast,
CC BY-NC-SA 4.0: research / personal use), outputs roughly in [0, 1]. The head
below is the one published on the model card.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path(os.environ.get("SVA_MODELS_DIR", ROOT / "models")) / "tone" / "audeering-msp-dim"


def _dll_fix() -> None:
    scripts = Path(sys.prefix) / "Scripts"
    if os.name == "nt" and scripts.exists():
        os.add_dll_directory(str(scripts))
        os.environ["PATH"] = str(scripts) + os.pathsep + os.environ.get("PATH", "")


def main() -> None:
    _dll_fix()
    import numpy as np
    import torch
    from torch import nn
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model, Wav2Vec2PreTrainedModel

    torch.set_num_threads(int(os.environ.get("SVA_TONE_THREADS", "2")))

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.post_init()

        def forward(self, input_values):
            hidden = self.wav2vec2(input_values)[0]
            return self.classifier(torch.mean(hidden, dim=1))

    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
    model = EmotionModel.from_pretrained(MODEL).eval()
    if os.environ.get("SVA_TONE_QUANT", "1") != "0":
        # int8 linear layers: about a quarter of the weight memory and faster on
        # CPU. Next to the LLM on an 8 GB machine the fp32 model left 112 MB free.
        model = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    print(json.dumps({"ready": True, "quantized": os.environ.get("SVA_TONE_QUANT", "1") != "0"}), flush=True)

    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        t = time.perf_counter()
        x = np.frombuffer(base64.b64decode(req["pcm"]), dtype=np.int16).astype(np.float32) / 32768.0
        y = fe(x, sampling_rate=req.get("sr", 16000), return_tensors="pt")["input_values"]
        with torch.inference_mode():
            a, d, v = model(y)[0].tolist()
        print(json.dumps({"id": req["id"], "arousal": round(a, 4), "dominance": round(d, 4), "valence": round(v, 4),
                          "secs": round(time.perf_counter() - t, 3)}), flush=True)


if __name__ == "__main__":
    main()
