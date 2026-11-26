"""Download every local model milestone 1 uses, so the first run is not a download.

Sources are the projects' own release locations:
- Qwen2.5-1.5B-Instruct GGUF (Qwen's official Hugging Face repo) for the on-device LLM rung
- Kokoro v1.0 ONNX + voices (kokoro-onnx GitHub release, the URLs Pipecat itself uses)
- faster-whisper models (Systran / Pipecat defaults, via Hugging Face)
- Piper voices: English agent voice and the Persian candidates for the listening test
- Persian defaults: Cilla TTS (gated) and Nemotron Farsi streaming STT

Run:  uv run python scripts/prefetch_models.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sva  # noqa: E402,F401  (C++ runtime DLL fix for onnxruntime on this box)
from sva.config import MODELS  # noqa: E402  (honours SVA_MODELS_DIR)

KOKORO = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}

LLM_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
LLM_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

WHISPER_MODELS = ["Systran/faster-distil-whisper-medium.en", "Systran/faster-whisper-base.en"]

PIPER_VOICES = [
    "en_US-lessac-medium",  # English agent voice for the on-device rung
    # Persian candidates (rhasspy/piper-voices). Mana is fetched separately below.
    "fa_IR-amir-medium",
    "fa_IR-gyro-medium",
    "fa_IR-ganji-medium",
    "fa_IR-reza_ibrahim-medium",
]

# ManaTTS-trained Piper voice (MIT model, CC0 data), the report's on-device Persian pick.
MANA_REPO = "MahtaFetrat/Mana-Persian-Piper"

# Persian TTS and STT. Cilla: CC BY-NC 4.0 (personal use), gated. Nemotron
# Farsi: OpenMDW-1.1. Both run in side venvs (envs/cilla, envs/fa_asr).
PERSIAN = [
    ("mehdi-hf/cilla-lite", MODELS / "tts" / "cilla-lite", None),
    ("mehdi-hf/cilla-mini", MODELS / "tts" / "cilla-mini", ["phonon/*"]),
    ("mehdi-hf/nemotron-asr-streaming-farsi", MODELS / "stt" / "nemotron-asr-streaming-farsi", ["*.nemo", "assets/*"]),
    # Tone lane (milestone 7): CC BY-NC-SA 4.0.
    ("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", MODELS / "tone" / "audeering-msp-dim",
     ["pytorch_model.bin"]),
]
GATED = {"mehdi-hf/cilla-lite", "mehdi-hf/cilla-mini"}


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        # Models may live outside the checkout (SVA_MODELS_DIR).
        print(f"ok   {dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"get  {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def main() -> int:
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

    failures: list[str] = []

    for name, url in KOKORO.items():
        try:
            _fetch(url, MODELS / "kokoro" / name)
        except Exception as e:  # keep going; report at the end
            failures.append(f"kokoro {name}: {e}")

    try:
        p = hf_hub_download(LLM_REPO, LLM_FILE, local_dir=MODELS / "llm")
        print(f"ok   {p}")
    except Exception as e:
        failures.append(f"llm: {e}")

    for repo in WHISPER_MODELS:
        try:
            snapshot_download(repo)
            print(f"ok   {repo}")
        except Exception as e:
            failures.append(f"whisper {repo}: {e}")

    from piper.download_voices import download_voice

    piper_dir = MODELS / "piper"
    piper_dir.mkdir(parents=True, exist_ok=True)
    for voice in PIPER_VOICES:
        if (piper_dir / f"{voice}.onnx").exists():
            print(f"ok   piper {voice}")
            continue
        try:
            download_voice(voice, piper_dir)
            print(f"ok   piper {voice}")
        except Exception as e:
            failures.append(f"piper {voice}: {e}")

    try:
        files = list_repo_files(MANA_REPO)
        wanted = [f for f in files if f.endswith((".onnx", ".onnx.json", ".json", ".md"))]
        for f in wanted:
            hf_hub_download(MANA_REPO, f, local_dir=piper_dir / "mana")
        print(f"ok   mana ({len(wanted)} files): {wanted}")
    except Exception as e:
        failures.append(f"mana: {e}")

    # Persian defaults (chosen 2026-11-18, see README "Persian models").
    # Cilla is gated: request access on its Hugging Face page and run
    # `hf auth login` first. Nemotron Farsi is public (2.5 GB).
    gated_missing = []
    for repo, dest, skip in PERSIAN:
        try:
            snapshot_download(repo, local_dir=dest, ignore_patterns=skip)
            print(f"ok   {repo}")
        except Exception as e:
            if repo in GATED:
                gated_missing.append(repo)
            else:
                failures.append(f"{repo}: {e}")

    # Moonshine downloads its model on first use; do it now.
    try:
        from pipecat.services.moonshine.stt import MoonshineSTTService
        from pipecat.transcriptions.language import Language

        MoonshineSTTService(settings=MoonshineSTTService.Settings(model="small-streaming", language=Language.EN))
        print("ok   moonshine small-streaming")
    except Exception as e:
        failures.append(f"moonshine: {e}")

    if failures:
        print("\nFAILED:")
        for f in failures:
            print(f"  {f}")
        return 1
    if gated_missing:
        print("\nPersian voice not downloaded (gated on Hugging Face, CC BY-NC 4.0, personal use):")
        for r in gated_missing:
            print(f"  https://huggingface.co/{r}  -> request access while logged in")
        print("  then run:  .venv\\Scripts\\hf.exe auth login   and run install.ps1 again.")
        print("English works without it.")
        return 2
    print("\nall models present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
