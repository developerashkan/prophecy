"""Pre-rendered continuers ("mm-hm", "uh-huh") in the agent's own voice.

The report's rules: continuers are the default backchannel because they need
only about a second of acoustic context, the token set is varied so it never
sounds periodic, and clips play slightly quieter than replies. They are
rendered once with the on-device Piper voice and cached under
models/continuers/<voice>/, so playing one costs the reply path nothing.

With a cloud TTS voice (Cartesia) the clips are still Piper's, so the voices
differ; rendering the bank with the cloud voice is a TODO for the cloud rung.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import soundfile as sf

from sva.config import MODELS

# English continuers only. Persian candidates from the report («اوهوم», «آها»,
# «بله», «خب») need a native-speaker review before use.
EN_CONTINUERS = ["Mm-hmm.", "Uh-huh.", "Yeah.", "Right.", "Okay."]

GAIN = 0.55  # about -5 dB relative to replies


def _trim(pcm: np.ndarray, thresh: int = 200, pad: int = 240) -> np.ndarray:
    loud = np.flatnonzero(np.abs(pcm.astype(np.int32)) > thresh)
    if loud.size == 0:
        return pcm
    return pcm[max(0, loud[0] - pad) : loud[-1] + pad]


class ContinuerBank:
    def __init__(self, clips: list[np.ndarray], sample_rate: int):
        if not clips:
            raise ValueError("no continuer clips")
        self.clips = clips
        self.sample_rate = sample_rate
        self._last: int | None = None

    def pick(self, rng: random.Random) -> tuple[np.ndarray, int]:
        """A clip, never the same one twice in a row."""
        choices = [i for i in range(len(self.clips)) if i != self._last] or [0]
        i = rng.choice(choices)
        self._last = i
        return self.clips[i], self.sample_rate

    @classmethod
    def load(cls, piper_voice: str, out_rate: int, texts: list[str] | None = None) -> "ContinuerBank":
        texts = texts or EN_CONTINUERS
        cache = MODELS / "continuers" / piper_voice
        cache.mkdir(parents=True, exist_ok=True)
        voice = None
        clips = []
        for i, text in enumerate(texts):
            path = cache / f"{i:02d}.wav"
            if not path.exists():
                if voice is None:
                    from piper import PiperVoice

                    voice = PiperVoice.load(str(MODELS / "piper" / f"{piper_voice}.onnx"))
                chunks = [c.audio_int16_array for c in voice.synthesize(text)]
                sf.write(path, _trim(np.concatenate(chunks)), voice.config.sample_rate, subtype="PCM_16")
            pcm, sr = sf.read(path, dtype="int16")
            if sr != out_rate:
                from scipy.signal import resample_poly

                g = np.gcd(sr, out_rate)
                pcm = resample_poly(pcm.astype(np.float32), out_rate // g, sr // g)
            clips.append(np.clip(np.asarray(pcm, dtype=np.float32) * GAIN, -32768, 32767).astype(np.int16))
        return cls(clips, out_rate)
