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
    uv run python -m sva.harness.corpus overlap    # writes corpus/en_overlap/

The overlap corpus (milestone 3) is a sequence of episodes. Each one asks for
a long answer, then talks over the reply 2.5 s after it starts with one of:

    barge        a real interruption, a new request ("sorry, just the short version")
    stop         "Wait." / "Hold on.": must stop the agent, opens no turn
    backchannel  "Mm-hmm." / "Yeah." / "Uh-huh.": must NOT stop the agent
    noise        a cough-like noise burst: must not stop the agent

plus hold_pause turns: the speaker pauses for 1 s mid-sentence after "and" /
"maybe" / "then", the place a listener says "mm-hm".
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


OVERLAP_CORPUS = ROOT / "corpus" / "en_overlap"

# Long-answer prompts the overlaps cut into.
PRIMES = [
    "Can you tell me a short story about a lighthouse keeper?",
    "Explain how the gears on a bicycle work.",
    "Describe a perfect weekend trip to the mountains.",
    "Tell me about the history of the printing press.",
    "What are some good tips for learning to cook at home?",
    "Explain why the sky looks blue during the day.",
    "Tell me what life was like on an old sailing ship.",
    "Describe how bread is made, from flour to loaf.",
    "Tell me about the planets in our solar system.",
    "Explain how a refrigerator keeps food cold.",
]
# (kind, text) talking over each prime's reply, in order.
OVERLAPS = [
    ("barge", "Sorry, can you just give me the short version instead?"),
    ("backchannel", "Mm-hmm."),
    ("noise", None),
    ("stop", "Wait."),
    ("backchannel", "Yeah."),
    ("barge", "Actually, I would rather hear about the ocean."),
    ("noise", None),
    ("backchannel", "Uh-huh."),
    ("barge", "Hmm, can you explain that more simply, please?"),
    ("stop", "Hold on."),
]
# (first half, second half): a 1 s floor-holding pause between them.
HOLD_PAUSES = [
    ("So yesterday I went to the market and", "I bought apples, bread and some cheese for the weekend."),
    ("I have been thinking about learning a new language, maybe", "Spanish or Italian, because I travel a lot."),
    ("My plan for tomorrow is to wake up early, and then", "go for a run before work."),
    ("The thing about my job is that", "I spend most of the day in meetings."),
]
OVERLAP_AFTER = 2.5


def _cough(rng: np.random.Generator) -> np.ndarray:
    """A cough-like burst: two short bands of filtered noise with sharp attacks."""
    from scipy.signal import butter, sosfilt

    sos = butter(4, [300, 3000], btype="band", fs=RATE, output="sos")
    parts = []
    for dur in (0.12, 0.09):
        n = int(dur * RATE)
        env = np.exp(-np.linspace(0, 6, n)) * np.minimum(1, np.linspace(0, 40, n))
        parts += [sosfilt(sos, rng.standard_normal(n)).astype(np.float32) * env, np.zeros(int(0.08 * RATE), np.float32)]
    x = np.concatenate(parts)
    return x / float(np.max(np.abs(x)))


def build_overlap(out: Path = OVERLAP_CORPUS, seed: int = 11) -> Path:
    from kokoro_onnx import Kokoro

    kokoro = Kokoro(str(MODELS / "kokoro" / "kokoro-v1.0.onnx"), str(MODELS / "kokoro" / "voices-v1.0.bin"))
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)

    def say(text: str, voice: str) -> np.ndarray:
        a, sr = kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
        return _trim(_to16k(np.asarray(a, dtype=np.float32), sr), RATE)

    def write(uid: str, x: np.ndarray, text: str, tags: list[str], **extra) -> dict:
        speech_end = len(x) / RATE
        x = np.concatenate([x, np.zeros(int(0.3 * RATE), np.float32)])
        x = np.clip(x / max(1.0, float(np.max(np.abs(x)))) * 0.9, -1, 1)
        sf.write(out / f"{uid}.wav", x, RATE, subtype="PCM_16")
        return {"id": uid, "file": f"{uid}.wav", "text": text, "tags": tags,
                "speech_end_s": round(speech_end, 3), "speech_start_s": 0.03, **extra}

    manifest = []
    for i, (a, b) in enumerate(HOLD_PAUSES):
        voice = VOICES[i % len(VOICES)]
        x = np.concatenate([say(a, voice), np.zeros(int(1.0 * RATE), np.float32), say(b, voice)])
        manifest.append(write(f"hold{i}__hold_pause", x, f"{a} {b}", ["hold_pause"]))
    for i, (prime, (kind, text)) in enumerate(zip(PRIMES, OVERLAPS)):
        voice = VOICES[i % len(VOICES)]
        manifest.append(write(f"ep{i}__prime", say(prime, voice), prime, ["prime"]))
        x = _cough(rng) * 0.8 if kind == "noise" else say(text, voice)
        manifest.append(write(f"ep{i}__{kind}", x, text or "(cough)", ["overlap", kind],
                              overlap_after=OVERLAP_AFTER, expects_reply=kind == "barge"))
        print(f"ep{i}: {kind}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


TUTOR_CORPUS = ROOT / "corpus" / "en_tutor"
# A short practice session: ask for practice, make mistakes, ask to slow down.
TUTOR_TURNS = [
    ("ask", "Can you help me improve my English?"),
    ("market", "Yesterday I go to the market and buyed some apples."),
    ("slower", "Please speak slower."),
    ("friend", "My friend don't like cooking, so we eats outside a lot."),
]


FA_CORPUS = ROOT / "corpus" / "fa"
# Persian user turns, spoken by Piper's Persian voices (never the agent's Cilla
# voice). The "hold" item pauses 1 s after «و», where a listener waits.
FA_TURNS = [
    ("greet", "سلام، امروز حالت چطوره؟", None),
    ("dinner", "یه پیشنهاد خوب برای شام امشب داری؟", None),
    ("weather", "فردا هوای تهران چطوره؟", None),
    ("hold", ("دیروز رفتم بازار و", "یه کم میوه خریدم."), "hold"),
    ("sleep", "چطوری می‌تونم شب‌ها بهتر بخوابم؟", None),
    ("book", "یه کتاب خوب برای آخر هفته معرفی کن.", None),
]
FA_VOICES = ["fa_IR-amir-medium", "fa_IR-gyro-medium", "fa_IR-ganji-medium"]


def build_fa(out: Path = FA_CORPUS) -> Path:
    from piper import PiperVoice

    voices = {v: PiperVoice.load(str(MODELS / "piper" / f"{v}.onnx")) for v in FA_VOICES}

    def say(text: str, voice) -> np.ndarray:
        pcm = np.concatenate([c.audio_int16_array for c in voice.synthesize(text)]).astype(np.float32) / 32768.0
        return _trim(_to16k(pcm, voice.config.sample_rate), RATE)

    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (tid, text, kind) in enumerate(FA_TURNS):
        voice = voices[FA_VOICES[i % len(FA_VOICES)]]
        if isinstance(text, tuple):
            x = np.concatenate([say(text[0], voice), np.zeros(int(1.0 * RATE), np.float32), say(text[1], voice)])
            text = " ".join(text)
        else:
            x = say(text, voice)
        speech_end = len(x) / RATE
        x = np.concatenate([x, np.zeros(int(0.3 * RATE), np.float32)])
        x = np.clip(x / max(1.0, float(np.max(np.abs(x)))) * 0.9, -1, 1)
        sf.write(out / f"{i}_{tid}.wav", x, RATE, subtype="PCM_16")
        manifest.append({"id": f"{i}_{tid}", "file": f"{i}_{tid}.wav", "text": text,
                         "tags": ["fa", kind or "clean"], "speech_end_s": round(speech_end, 3)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def build_tutor(out: Path = TUTOR_CORPUS) -> Path:
    from kokoro_onnx import Kokoro

    kokoro = Kokoro(str(MODELS / "kokoro" / "kokoro-v1.0.onnx"), str(MODELS / "kokoro" / "voices-v1.0.bin"))
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (tid, text) in enumerate(TUTOR_TURNS):
        a, sr = kokoro.create(text, voice=VOICES[1], speed=0.95, lang="en-us")
        x = _trim(_to16k(np.asarray(a, dtype=np.float32), sr), RATE)
        speech_end = len(x) / RATE
        x = np.concatenate([x, np.zeros(int(0.3 * RATE), np.float32)])
        x = np.clip(x / max(1.0, float(np.max(np.abs(x)))) * 0.9, -1, 1)
        sf.write(out / f"{i}_{tid}.wav", x, RATE, subtype="PCM_16")
        manifest.append({"id": f"{i}_{tid}", "file": f"{i}_{tid}.wav", "text": text, "tags": ["tutor"],
                         "speech_end_s": round(speech_end, 3)})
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
        utts.append(Utterance(id=m["id"], text=m["text"], pcm=x, speech_end_s=m["speech_end_s"], tags=m["tags"],
                              overlap_after=m.get("overlap_after"), speech_start_s=m.get("speech_start_s", 0.0),
                              expects_reply=m.get("expects_reply", True)))
    return utts


if __name__ == "__main__":
    import sys

    arg = sys.argv[1:]
    print(build_overlap() if arg == ["overlap"] else build_tutor() if arg == ["tutor"] else build_fa() if arg == ["fa"] else build())
