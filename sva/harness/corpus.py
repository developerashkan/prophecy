"""Build and load the English replay corpus.

Utterances are synthesized with Kokoro in voices the agent does not use, then
three variants are written per prompt:

    clean      the utterance as synthesized
    noisy      plus broadband noise at 15 dB SNR (cafe/car-level)
    mid_pause  a 700 ms silence inserted at a clause boundary, the case that
               tempts an endpointer into a false cutoff

Synthetic speech is a stand-in until real recordings exist: it is cleaner and
more fluent than people are, so it flatters STT and turn detection. Record the
same prompts from real speakers and drop them in the same folder layout to
replace it (see README).

    uv run python -m sva.harness.corpus            # writes corpus/en/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

import sva  # noqa: F401  (DLL fix)
from sva.config import MODELS, ROOT
from sva.replay import Utterance

RATE = 16000
CORPUS = ROOT / "corpus" / "en"

# (id, text, clause boundary for the mid_pause variant: the word index after
# which the pause goes, or None for no pause variant)
PROMPTS: list[tuple[str, str, int | None]] = [
    ("weather", "What's the weather usually like in Lisbon in March?", None),
    ("recipe", "I want to cook something quick tonight, maybe with chickpeas.", 5),
    ("timer", "Can you explain how a pressure cooker actually works?", None),
    ("travel", "I'm flying to Tokyo next week and I don't speak any Japanese.", 6),
    ("sleep", "Why do I always feel tired after lunch?", None),
    ("book", "Recommend me a short novel I can finish in a weekend.", None),
    ("math", "If I save fifty dollars a week, how much do I have after a year?", 6),
    ("plant", "My basil plant keeps wilting even though I water it every day.", 5),
    ("history", "Who built the first mechanical clock?", None),
    ("run", "I started running last month and my knees hurt a bit.", 5),
    ("gift", "What's a good birthday gift for someone who likes hiking?", None),
    ("coffee", "Is it bad to drink coffee late in the afternoon?", None),
    ("space", "How long would it take to fly to Mars?", None),
    ("email", "Help me say no to a meeting without sounding rude.", 4),
    ("dog", "My dog barks at every delivery person, what can I do?", 6),
    ("language", "What's the fastest way to learn the basics of a new language?", None),
]

VOICES = ["am_michael", "bf_emma", "am_adam", "af_sarah"]


def _trim(x: np.ndarray, sr: int, thresh: float = 0.01) -> np.ndarray:
    idx = np.flatnonzero(np.abs(x) > thresh)
    if idx.size == 0:
        return x
    pad = int(0.03 * sr)
    return x[max(0, idx[0] - pad) : idx[-1] + pad]


def _to16k(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly

    g = np.gcd(sr, RATE)
    return resample_poly(x, RATE // g, sr // g).astype(np.float32)


def build(out: Path = CORPUS, seed: int = 7) -> Path:
    from kokoro_onnx import Kokoro

    kokoro = Kokoro(str(MODELS / "kokoro" / "kokoro-v1.0.onnx"), str(MODELS / "kokoro" / "voices-v1.0.bin"))
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (pid, text, pause_after) in enumerate(PROMPTS):
        voice = VOICES[i % len(VOICES)]
        audio, sr = kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
        clean = _trim(_to16k(np.asarray(audio, dtype=np.float32), sr), RATE)

        variants = {"clean": clean}

        noise = rng.standard_normal(len(clean)).astype(np.float32)
        p_sig = float(np.mean(clean**2))
        noise *= np.sqrt(p_sig / (10 ** (15 / 10)) / float(np.mean(noise**2)))
        variants["noisy"] = clean + noise

        if pause_after is not None:
            words = text.split()
            a, _ = kokoro.create(" ".join(words[:pause_after]), voice=voice, speed=1.0, lang="en-us")
            b, _ = kokoro.create(" ".join(words[pause_after:]), voice=voice, speed=1.0, lang="en-us")
            a = _trim(_to16k(np.asarray(a, dtype=np.float32), sr), RATE)
            b = _trim(_to16k(np.asarray(b, dtype=np.float32), sr), RATE)
            variants["mid_pause"] = np.concatenate([a, np.zeros(int(0.7 * RATE), np.float32), b])

        for tag, x in variants.items():
            speech_end = len(x) / RATE
            # Trailing room-tone so the pipeline hears the pause after speech.
            tail = np.zeros(int(0.3 * RATE), np.float32)
            if tag == "noisy":
                tail = rng.standard_normal(len(tail)).astype(np.float32) * float(np.std(noise))
            x = np.concatenate([x, tail])
            x = np.clip(x / max(1.0, float(np.max(np.abs(x)))) * 0.9, -1, 1)
            name = f"{pid}__{tag}.wav"
            sf.write(out / name, x, RATE, subtype="PCM_16")
            manifest.append(
                {"id": f"{pid}__{tag}", "file": name, "text": text, "voice": voice, "tags": [tag],
                 "speech_end_s": round(speech_end, 3)}
            )
        print(f"{pid}: {', '.join(variants)}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def load(folder: Path = CORPUS, tags: list[str] | None = None, limit: int | None = None) -> list[Utterance]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    items = [m for m in manifest if not tags or set(m["tags"]) & set(tags)]
    if limit:
        items = items[:limit]
    utts = []
    for m in items:
        x, sr = sf.read(folder / m["file"], dtype="int16")
        if sr != RATE:
            raise ValueError(f"{m['file']}: expected {RATE} Hz, got {sr}")
        utts.append(Utterance(id=m["id"], text=m["text"], pcm=x, speech_end_s=m["speech_end_s"], tags=m["tags"]))
    return utts


if __name__ == "__main__":
    print(build())
