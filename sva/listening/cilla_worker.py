"""Synthesize Persian sentences with Cilla (Pocket TTS), inside its own venv.

Cilla needs PyTorch, which the main pipeline does not, so it lives in
envs/cilla/.venv and this script runs there as a subprocess:

    envs/cilla/.venv/Scripts/python.exe sva/listening/cilla_worker.py \
        --model models/tts/cilla-mini --voice prompts/parisa.wav --jobs jobs.json --out clips/

jobs.json is a list of {"id": ..., "text": ...}. For each job it writes
<out>/<id>.wav (16-bit, 24 kHz) and prints one JSON line of timing.

Cilla (mehdi-hf/cilla-mini, cilla-lite) is CC BY-NC 4.0: personal and research
use only. Its own speak_fa.py (sentence splitting, Persian normalization,
silence trim) is imported from the model folder; it was read before use and
does no I/O beyond its arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def _dll_fix() -> None:
    # Same as sva/__init__.py: this box has no VC++ redistributable; the
    # msvc-runtime wheel puts the DLLs in the venv's Scripts folder.
    scripts = Path(sys.prefix) / "Scripts"
    if os.name == "nt" and scripts.exists():
        os.add_dll_directory(str(scripts))
        os.environ["PATH"] = str(scripts) + os.pathsep + os.environ.get("PATH", "")


def local_config(model_dir: Path) -> Path:
    """The repo's config.yaml with hf:// paths pointed at the local download."""
    cfg = (model_dir / "config.yaml").read_text(encoding="utf-8")
    repo = "hf://mehdi-hf/" + model_dir.name + "/"
    cfg = cfg.replace(repo, model_dir.resolve().as_posix() + "/")
    out = Path(tempfile.gettempdir()) / f"{model_dir.name}-local.yaml"
    out.write_text(cfg, encoding="utf-8")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local model folder, e.g. models/tts/cilla-mini")
    ap.add_argument("--voice", required=True, help="voice prompt wav, relative to the model folder or absolute")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)

    _dll_fix()
    model_dir = Path(a.model)
    sys.path.insert(0, str(model_dir.resolve()))
    import numpy as np
    import soundfile as sf
    import torch
    from pocket_tts import TTSModel
    from normalize_fa import normalize
    from speak_fa import speak, split_sentences, with_end  # the model card's own front end

    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    voice = Path(a.voice)
    if not voice.is_absolute():
        voice = model_dir / voice

    t = time.perf_counter()
    model = TTSModel.load_model(config=str(local_config(model_dir)), temp=0.3, eos_threshold=-2.0)
    state = model.get_state_for_audio_prompt(str(voice))
    print(json.dumps({"event": "loaded", "secs": round(time.perf_counter() - t, 2)}), flush=True)

    speak(model, state, "سلام.")  # warm-up, as for the Piper voices
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for job in json.loads(Path(a.jobs).read_text(encoding="utf-8")):
        t = time.perf_counter()
        wav, sr = speak(model, state, job["text"])
        wall = time.perf_counter() - t
        sf.write(out / f"{job['id']}.wav", (np.clip(wav, -1, 1) * 32767).astype(np.int16), sr, subtype="PCM_16")
        dur = len(wav) / sr
        # The clip uses the card's sentence-at-a-time path (best quality). For
        # live use the streaming API matters: time to its first audio chunk.
        sp = model.flow_lm.conditioner.tokenizer.sp
        first_sentence = split_sentences(normalize(with_end(job["text"])), lambda s: len(sp.encode(s)))[0]
        t = time.perf_counter()
        for _chunk in model.generate_audio_stream(state, first_sentence):
            break
        stream_first = time.perf_counter() - t
        print(json.dumps({"id": job["id"], "wall_s": round(wall, 3), "dur_s": round(dur, 3),
                          "rtf": round(wall / dur, 3) if dur else None,
                          "stream_first_s": round(stream_first, 3)}), flush=True)


if __name__ == "__main__":
    main()
