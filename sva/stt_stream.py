"""Streaming Moonshine STT: partial transcripts while the user talks, a fast final.

Pipecat's ``MoonshineSTTService`` is segmented: it waits for the VAD stop and
then transcribes the whole segment in one batch call, even with a
streaming-capable model. On this CPU that put the transcript about 0.95 s
after the end of speech, which left a 1.2 s confirmation window only ~0.25 s
of speculation time (milestone 4 timeline).

The streaming models keep their encoder state as audio arrives, so here:

* audio is fed to a Moonshine ``Stream`` as it arrives (with a short pre-roll,
  because the VAD reports a start 0.2 s into the speech);
* every ``partial_secs`` a pass emits an ``InterimTranscriptionFrame``;
* at the VAD stop, ``stream.stop()`` decodes only the tail and the final
  ``TranscriptionFrame`` follows.

Measured on six corpus clips: final 170–280 ms after the last audio against
430–680 ms batch, partial passes ≤ 141 ms. All Moonshine calls run on one
worker thread, in order, so the event loop never blocks on them.
"""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from loguru import logger

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

RATE = 16000


class StreamingMoonshineSTT(FrameProcessor):
    def __init__(self, *, model: str = "small-streaming", preroll_secs: float = 0.35,
                 partial_secs: float = 0.3, **kwargs):
        super().__init__(**kwargs)
        from pipecat.services.moonshine.stt import MoonshineSTTService

        # Reuse Pipecat's model resolution and download; keep only the transcriber.
        loader = MoonshineSTTService(settings=MoonshineSTTService.Settings(model=model, language=Language.EN))
        self._transcriber = loader._transcriber
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moonshine")
        self._preroll: deque[np.ndarray] = deque()
        self._preroll_secs = preroll_secs
        self._partial_secs = partial_secs
        self._stream = None
        self._pending: list[np.ndarray] = []
        self._since_partial = 0.0
        self._last_partial = ""
        self._busy = False
        self.stats = {"segments": 0, "partials": 0, "finals": 0}

    # -- worker-thread calls (serialized by the single-thread pool) ----------
    def _w_start(self, preroll: np.ndarray):
        st = self._transcriber.create_stream(update_interval=10.0)  # passes are driven explicitly
        st.start()
        if preroll.size:
            st.add_audio(preroll.tolist(), RATE)
        return st

    @staticmethod
    def _w_partial(st, audio: np.ndarray) -> str:
        if audio.size:
            st.add_audio(audio.tolist(), RATE)
        t = st.update_transcription()
        return " ".join(line.text for line in t.lines).strip()

    @staticmethod
    def _w_final(st, audio: np.ndarray) -> str:
        if audio.size:
            st.add_audio(audio.tolist(), RATE)
        t = st.stop()
        text = " ".join(line.text for line in t.lines).strip() if t else ""
        st.close()
        return text

    async def _run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)

    # -- pipeline ------------------------------------------------------------
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            return
        if isinstance(frame, InputAudioRawFrame):
            x = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) / 32768.0
            if self._stream is None:
                self._preroll.append(x)
                while sum(len(c) for c in self._preroll) > self._preroll_secs * RATE:
                    self._preroll.popleft()
            else:
                self._pending.append(x)
                self._since_partial += len(x) / RATE
                if self._since_partial >= self._partial_secs and not self._busy:
                    await self._partial()
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self._open()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._close()

    async def _open(self):
        if self._stream is not None:
            return
        pre = np.concatenate(list(self._preroll)) if self._preroll else np.zeros(0, np.float32)
        self._preroll.clear()
        self._stream = await self._run(self._w_start, pre)
        self._pending, self._since_partial, self._last_partial = [], 0.0, ""
        self.stats["segments"] += 1

    def _take(self) -> np.ndarray:
        audio = np.concatenate(self._pending) if self._pending else np.zeros(0, np.float32)
        self._pending = []
        self._since_partial = 0.0
        return audio

    async def _partial(self):
        stream = self._stream
        self._busy = True
        try:
            text = await self._run(self._w_partial, stream, self._take())
        finally:
            self._busy = False
        if text and text != self._last_partial and self._stream is stream:
            self._last_partial = text
            self.stats["partials"] += 1
            await self.push_frame(InterimTranscriptionFrame(text, "", time_now_iso8601(), Language.EN))

    async def _close(self):
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            text = await self._run(self._w_final, stream, self._take())
        except Exception as e:  # never lose the turn to a decoder error
            logger.error(f"{self}: streaming final failed: {e}")
            text = self._last_partial
        if text:
            self.stats["finals"] += 1
            await self.push_frame(TranscriptionFrame(text, "", time_now_iso8601(), Language.EN, finalized=True))

    async def cleanup(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
        await super().cleanup()
