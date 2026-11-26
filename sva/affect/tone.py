"""Tone hint lane: a coarse, smoothed hint into the next reply. Opt-in.

What the evidence allows (report, "Tone"): on natural speech the best systems
reach about 0.40 macro-F1 over eight classes, and "stressed" or "tired" are
not classes in any benchmarked model. So the lane only ever says one of four
coarse things, and only when the signal holds:

    neutral   (the default, and the answer whenever it is unsure)
    low       low arousal, low valence: flat, tired-sounding
    tense     high arousal, low valence: frustrated, rushed
    upbeat    high arousal, high valence

Per committed user turn of at least ``min_secs`` (2 s), the tone worker gives
arousal and valence. They are smoothed over turns (EMA), a state needs two
consecutive smoothed turns to start and two to end (hysteresis), an abstain
band around the thresholds keeps borderline turns neutral, and when the
words and the voice disagree ("I'm great!" in a flat voice) the turn counts
as neutral: disagreement is low confidence, never a hidden emotion.

The hint is implicit: pace, warmth, wording, sentence length, and in tutoring
mode fewer corrections. All of these are harmless if the detection is wrong.
Naming the feeling is allowed once per session, only after the same state has
held for ``name_after`` turns, and only as a tentative question.

Consent: off until the user turns it on ("turn on tone hints"); the first
reply after that says it is on and how to turn it off. Only the smoothed
numbers and the state live in memory for the session; nothing is stored.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
WORKER_PY = ROOT / "envs" / "fa_asr" / ".venv" / "Scripts" / "python.exe"
WORKER = ROOT / "sva" / "affect" / "tone_worker.py"

ON = re.compile(r"\bturn on (the )?tone( hints?)?\b|\b(use|enable) tone( hints?)?\b|لحن.{0,10}(روشن|فعال)", re.I)
OFF = re.compile(r"\bturn off (the )?tone( hints?)?\b|\b(stop|disable) (the )?tone( hints?)?\b|لحن.{0,10}(خاموش|غیرفعال)", re.I)

POS = re.compile(r"\b(great|good|happy|glad|love|awesome|excited|fine|wonderful|fantastic)\b|خوب|عالی|خوشحال", re.I)
NEG = re.compile(r"\b(tired|sad|bad|awful|terrible|angry|upset|annoyed|stressed|exhausted|sick|worried)\b"
                 r"|خسته|ناراحت|بد|عصبانی|نگران|مریض", re.I)

HINTS = {
    "low": "The user sounds low on energy. Speak gently and a little more slowly, keep it short and simple, "
           "and be encouraging.",
    "tense": "The user sounds tense. Stay calm and brief, and avoid piling on information.",
    "upbeat": "The user sounds upbeat. You can match their positive energy.",
}
TUTOR_EXTRA = {
    "low": " If you are practising English, skip corrections this turn and praise what went well.",
    "tense": " If you are practising English, skip corrections this turn and reassure them.",
}
NAME_HINT = (" This has held for a while: you may gently ask, once, how they are doing, as an open question. "
             "Do not say how they feel or sound.")
ANNOUNCE = ("In one short sentence, tell the user that tone hints are on: you will adapt your pace to how "
            "they sound, nothing is stored, and they can say \"turn off tone\" at any time.")


@dataclass
class ToneTracker:
    alpha: float = 0.5  # EMA weight of the newest turn
    margin: float = 0.03  # abstain band around each threshold
    name_after: int = 4
    enabled: bool = False
    state: str = "neutral"
    ema: dict | None = None
    streak: int = 0  # consecutive smoothed turns in the candidate state
    candidate: str = "neutral"
    held: int = 0  # turns the current non-neutral state has lasted
    named: bool = False
    announce: bool = False
    announce_used: bool = False  # included in a reply; cleared at the next commit
    log: list[dict] = field(default_factory=list)

    def committed(self) -> None:
        """A user turn was committed: an announcement already given is done."""
        if self.announce_used:
            self.announce, self.announce_used = False, False

    def toggle(self, text: str) -> bool | None:
        """Voice switch. Returns the new value when the user asked for a change."""
        if OFF.search(text or ""):
            self.enabled, self.announce = False, False
            self._reset()
            return False
        if ON.search(text or ""):
            if not self.enabled:
                self.announce = True
            self.enabled = True
            return True
        return None

    def _reset(self):
        self.state, self.ema, self.streak, self.candidate, self.held = "neutral", None, 0, "neutral", 0

    def _classify(self, a: float, v: float) -> str:
        m = self.margin
        if v < 0.40 - m and a < 0.45 - m:
            return "low"
        if v < 0.40 - m and a > 0.55 + m:
            return "tense"
        if v > 0.62 + m and a > 0.50 + m:
            return "upbeat"
        return "neutral"

    def update(self, arousal: float, valence: float, text: str = "") -> str:
        """One committed turn's scores; returns the (possibly unchanged) state."""
        if self.ema is None:
            self.ema = {"a": arousal, "v": valence}
        else:
            self.ema = {"a": self.alpha * arousal + (1 - self.alpha) * self.ema["a"],
                        "v": self.alpha * valence + (1 - self.alpha) * self.ema["v"]}
        raw = self._classify(self.ema["a"], self.ema["v"])
        pos, neg = bool(POS.search(text or "")), bool(NEG.search(text or ""))
        if (raw in ("low", "tense") and pos and not neg) or (raw == "upbeat" and neg and not pos):
            raw = "neutral"  # words and voice disagree: low confidence
        if raw == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak = raw, 1
        if self.candidate != self.state and self.streak >= 2:
            self.state, self.held = self.candidate, 0
        if self.state != "neutral":
            self.held += 1
        self.log.append({"a": round(arousal, 3), "v": round(valence, 3), "ema_a": round(self.ema["a"], 3),
                         "ema_v": round(self.ema["v"], 3), "raw": raw, "state": self.state})
        return self.state

    def hint(self, tutoring: bool = False) -> str | None:
        if not self.enabled:
            return None
        parts = []
        if self.announce:
            # Kept until a commit follows: the reply carrying it may be a
            # speculation that gets withdrawn.
            parts.append(ANNOUNCE)
            self.announce_used = True
        if self.state in HINTS:
            parts.append(HINTS[self.state] + (TUTOR_EXTRA.get(self.state, "") if tutoring else ""))
            if self.held >= self.name_after and not self.named:
                parts.append(NAME_HINT)
                self.named = True
        return " ".join(parts) or None


class ToneWorker:
    """The side process. Scores arrive asynchronously; replies never wait for them."""

    def __init__(self, threads: int = 2):
        self._threads = threads
        self._proc: asyncio.subprocess.Process | None = None
        self._next = 0
        self._lock = asyncio.Lock()
        models = Path(os.environ.get("SVA_MODELS_DIR", ROOT / "models"))
        self.available = WORKER_PY.exists() and (models / "tone" / "audeering-msp-dim" / "model.safetensors").exists()

    async def start(self):
        if not self.available or self._proc is not None:
            return
        flags = 0x4000 if os.name == "nt" else 0  # BELOW_NORMAL_PRIORITY_CLASS
        proc = await asyncio.create_subprocess_exec(
            str(WORKER_PY), str(WORKER), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={**os.environ, "SVA_TONE_THREADS": str(self._threads)}, creationflags=flags)
        ready = await asyncio.wait_for(proc.stdout.readline(), timeout=120)
        self._proc = proc  # usable only once ready (see WellbeingWorker.start)
        logger.info(f"tone worker: {ready.decode().strip()}")

    async def score(self, pcm: np.ndarray, sr: int = 16000) -> dict | None:
        if self._proc is None:
            return None
        async with self._lock:  # one turn at a time; replies never wait on this
            self._next += 1
            req = {"id": self._next, "sr": sr, "pcm": base64.b64encode(pcm.astype(np.int16).tobytes()).decode()}
            self._proc.stdin.write((json.dumps(req) + "\n").encode())
            await self._proc.stdin.drain()
            line = await self._proc.stdout.readline()
        return json.loads(line) if line else None

    async def stop(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None
