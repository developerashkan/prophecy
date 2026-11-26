"""Pipecat services for the Persian rung: Nemotron Farsi STT and Cilla TTS.

Both models need PyTorch, which the main pipeline does not, so each runs in its
own side venv (envs/fa_asr, envs/cilla) as a worker process, started when the
pipeline starts (stt_worker.py, tts_worker.py). The services here only move
audio and text over the worker's pipes.

* ``FarsiSTTService`` is segmented: each VAD segment is decoded whole, at
  about 0.3x real time on this CPU (a 3 s turn in ~0.9 s). Nemotron is a
  cache-aware streaming model, so true partial transcripts are possible later
  through NeMo's streaming API; segment decoding is what Transformers offers.
* ``CillaTTSService`` streams: audio chunks are yielded as Pocket TTS produces
  them (first chunk ~0.2 s), and an interruption cancels the worker's current
  sentence within one chunk.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path

import numpy as np
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame, StartFrame, TranscriptionFrame
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from sva.config import ROOT

ENVS = ROOT / "envs"
_BELOW_NORMAL = 0x4000 if os.name == "nt" else 0


class _Worker:
    """A JSON-lines side process, started once and shared by one service."""

    def __init__(self, python: Path, script: Path, env: dict | None = None, priority: int = 0):
        self.python, self.script, self.env, self.priority = python, script, env or {}, priority
        self.proc: asyncio.subprocess.Process | None = None
        self.ready = asyncio.Event()
        self.info: dict = {}

    @property
    def available(self) -> bool:
        return self.python.exists()

    async def start(self):
        if self.proc is not None:
            return
        if not self.available:
            raise RuntimeError(f"{self.python} is missing: run install.ps1")
        self.proc = await asyncio.create_subprocess_exec(
            str(self.python), str(self.script), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env={**os.environ, **self.env}, creationflags=self.priority,
            limit=16 * 1024 * 1024)
        line = await asyncio.wait_for(self.proc.stdout.readline(), timeout=300)
        self.info = json.loads(line)
        self.ready.set()
        logger.info(f"{self.script.name}: {self.info}")

    async def send(self, obj: dict):
        self.proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        await self.proc.stdin.drain()

    async def recv(self) -> dict:
        line = await self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.script.name} exited")
        return json.loads(line)

    async def stop(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                await asyncio.wait_for(self.proc.wait(), timeout=10)
            except Exception:
                self.proc.kill()
            self.proc = None


def workers_ready(*services) -> bool:
    """True once every Persian worker in ``services`` has loaded its model."""
    return all(s._worker.ready.is_set() for s in services if hasattr(s, "_worker"))


class FarsiSTTService(SegmentedSTTService):
    def __init__(self, **kwargs):
        super().__init__(settings=STTSettings(model="nemotron-asr-streaming-farsi", language=Language.FA), **kwargs)
        self._worker = _Worker(ENVS / "fa_asr" / ".venv" / "Scripts" / "python.exe",
                               ROOT / "sva" / "persian" / "stt_worker.py")
        self._lock = asyncio.Lock()
        self._n = 0

    @property
    def wants_wav_segments(self) -> bool:
        return False

    @property
    def segment_sample_rate(self) -> int:
        return 16000

    def can_generate_metrics(self) -> bool:
        return True

    async def start(self, frame: StartFrame):
        await super().start(frame)
        # Loading the model takes 10-30 s; Pipecat's start timeout is shorter.
        # Load in the background; the first request waits for it.
        self._start_task = self.create_task(self._worker.start())

    async def stop(self, frame):
        await self._worker.stop()
        await super().stop(frame)

    async def cancel(self, frame):
        await self._worker.stop()
        await super().cancel(frame)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        await self._worker.ready.wait()
        await self.start_processing_metrics()
        async with self._lock:
            self._n += 1
            await self._worker.send({"id": self._n, "sr": 16000, "pcm": base64.b64encode(audio).decode()})
            res = await self._worker.recv()
        await self.stop_processing_metrics()
        text = (res.get("text") or "").strip()
        if text:
            logger.debug(f"Transcription (fa): [{text}]")
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), Language.FA)


class CillaTTSService(TTSService):
    SAMPLE_RATE = 24000

    def __init__(self, *, model: str = "cilla-lite", voice: str = "prompts/voice1.wav", **kwargs):
        super().__init__(push_start_frame=True, push_stop_frames=True,
                         settings=TTSSettings(model=model, voice=voice, language=Language.FA), **kwargs)
        self._worker = _Worker(ENVS / "cilla" / ".venv" / "Scripts" / "python.exe",
                               ROOT / "sva" / "persian" / "tts_worker.py",
                               env={"SVA_CILLA_MODEL": model, "SVA_CILLA_VOICE": voice})
        self._lock = asyncio.Lock()
        self._n = 0

    def can_generate_metrics(self) -> bool:
        return True

    async def start(self, frame: StartFrame):
        await super().start(frame)
        # Loading the model takes 10-30 s; Pipecat's start timeout is shorter.
        # Load in the background; the first request waits for it.
        self._start_task = self.create_task(self._worker.start())

    async def stop(self, frame):
        await self._worker.stop()
        await super().stop(frame)

    async def cancel(self, frame):
        await self._worker.stop()
        await super().cancel(frame)

    async def _chunks(self, rid: int) -> AsyncIterator[bytes]:
        while True:
            msg = await self._worker.recv()
            if msg.get("id") != rid:
                continue  # the tail of a cancelled request
            if "pcm" in msg:
                yield base64.b64decode(msg["pcm"])
            if msg.get("done"):
                return

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        await self._worker.ready.wait()
        async with self._lock:
            self._n += 1
            rid = self._n
            await self.start_tts_usage_metrics(text)
            try:
                await self._worker.send({"id": rid, "text": text})
                async for frame in self._stream_audio_frames_from_iterator(
                    self._chunks(rid), in_sample_rate=self.SAMPLE_RATE, context_id=context_id
                ):
                    await self.stop_ttfb_metrics()
                    yield frame
            except (asyncio.CancelledError, GeneratorExit):
                # Interrupted: stop the worker mid-sentence; its leftovers are skipped by id.
                try:
                    await self._worker.send({"cancel": rid})
                except Exception:
                    pass
                raise
            except Exception as e:
                logger.error(f"{self} exception: {e}")
                yield ErrorFrame(error=f"Cilla TTS error: {e}")
            finally:
                await self.stop_ttfb_metrics()

    async def speak_offline(self, text: str) -> np.ndarray:
        """Render text to int16 24 kHz audio (for pre-rendered continuers)."""
        await self._worker.ready.wait()
        async with self._lock:
            self._n += 1
            await self._worker.send({"id": self._n, "text": text})
            parts = [np.frombuffer(b, dtype=np.int16) async for b in self._chunks(self._n)]
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)
