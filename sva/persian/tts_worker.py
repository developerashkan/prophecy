"""Persian TTS worker: Cilla Lite (Pocket TTS), streaming, in a side process.

Runs in envs/cilla/.venv, started by sva.persian.tts. Requests and results are
JSON lines; audio comes back in chunks as it is generated:

    in   {"id": 4, "text": "سلام! امروز حالت چطوره؟"}
    out  {"id": 4, "pcm": "<base64 int16, 24 kHz>"}      (one line per chunk)
         {"id": 4, "done": true, "secs": 0.81, "stopped": false}
    in   {"cancel": 4}                                    (an interruption)

A reader thread takes commands while generation runs, so a cancel stops the
current reply within one chunk instead of after the whole sentence.

The text goes through the model card's own Persian front end (normalize_fa:
digits to words, Arabic letter forms, ZWNJ) and is spoken one sentence at a
time, as the card asks. Runaway guard: Cilla sometimes fails to stop (the
card's speak_fa.py retries or splits such chunks); here a sentence is cut at
``CAP_RATIO`` times the duration its token count predicts.

Cilla is CC BY-NC 4.0: personal use only.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("SVA_MODELS_DIR", ROOT / "models"))
MODEL_DIR = MODELS / "tts" / os.environ.get("SVA_CILLA_MODEL", "cilla-lite")
VOICE = os.environ.get("SVA_CILLA_VOICE", "prompts/voice1.wav")
CAP_RATIO = 1.6
SECS_PER_TOKEN = 0.35  # generous: Cilla speaks ~11 tokens in ~3.8 s


def _dll_fix() -> None:
    scripts = Path(sys.prefix) / "Scripts"
    if os.name == "nt" and scripts.exists():
        os.add_dll_directory(str(scripts))
        os.environ["PATH"] = str(scripts) + os.pathsep + os.environ.get("PATH", "")


def main() -> None:
    _dll_fix()
    sys.path.insert(0, str(MODEL_DIR.resolve()))
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    from pocket_tts import TTSModel

    from normalize_fa import normalize
    from speak_fa import split_sentences, with_end
    from sva.listening.cilla_worker import local_config

    torch.set_num_threads(int(os.environ.get("SVA_CILLA_THREADS", "2")))
    model = TTSModel.load_model(config=str(local_config(MODEL_DIR)), temp=0.3, eos_threshold=-2.0)
    voice = Path(VOICE) if Path(VOICE).is_absolute() else MODEL_DIR / VOICE
    state = model.get_state_for_audio_prompt(str(voice))
    sp = model.flow_lm.conditioner.tokenizer.sp
    sr = int(model.mimi.sample_rate)
    for _ in model.generate_audio_stream(state, normalize(with_end("سلام."))):
        pass  # warm-up
    print(json.dumps({"ready": True, "sample_rate": sr, "model": MODEL_DIR.name}), flush=True)

    commands: queue.Queue = queue.Queue()
    cancelled: set[int] = set()

    def reader():
        for line in sys.stdin:
            if line.strip():
                msg = json.loads(line)
                if "cancel" in msg:
                    cancelled.add(int(msg["cancel"]))
                else:
                    commands.put(msg)
        commands.put(None)

    threading.Thread(target=reader, daemon=True).start()

    def emit(obj):
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    while True:
        req = commands.get()
        if req is None:
            return
        rid, t0, stopped = int(req["id"]), time.perf_counter(), False
        text = normalize(with_end(req["text"]))
        if not text.strip():  # no Persian letters: nothing to say
            emit({"id": rid, "done": True, "secs": 0.0, "stopped": False, "empty": True})
            continue
        for sentence in split_sentences(text, lambda s: len(sp.encode(s))):
            cap = CAP_RATIO * max(1.5, SECS_PER_TOKEN * len(sp.encode(sentence)))
            said = 0.0
            for chunk in model.generate_audio_stream(state, sentence):
                if rid in cancelled:
                    stopped = True
                    break
                pcm = (np.clip(chunk.numpy(), -1, 1) * 32767).astype(np.int16)
                said += len(pcm) / sr
                emit({"id": rid, "pcm": base64.b64encode(pcm.tobytes()).decode()})
                if said > cap:  # runaway: the model did not stop
                    break
            if stopped:
                break
        cancelled.discard(rid)
        emit({"id": rid, "done": True, "secs": round(time.perf_counter() - t0, 3), "stopped": stopped})


if __name__ == "__main__":
    main()
