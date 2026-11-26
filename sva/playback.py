"""Playback gate: the agent's audio at real-time pace, so it can pause and resume.

Pipecat's output transport queues a whole reply's audio as soon as TTS makes
it, and "pause" there only stops a processor's input queue, not audio already
queued. Interruption handling needs the opposite: playback that can stop within
a chunk, wait while the turn service decides what the user's overlap was, and
then resume from the exact sample or be thrown away.

``PlaybackGate`` sits right before the output transport and owns that:

* Every downstream frame of a reply (audio, the TTS text frames that follow it,
  end-of-response frames) is held in one ordered queue. Audio is cut into
  ``chunk_ms`` pieces and released only ``lead_secs`` ahead of the play head,
  so at most that much is ever committed to the sound card.
* ``pause()`` stops releasing. What is already in the output plays out (at most
  ``lead_secs`` + one chunk), which is the stop latency this layer adds.
* ``resume()`` continues from the next unplayed chunk. ``flush()`` drops the
  rest of the reply (the pipeline's InterruptionFrame does the same).
* Because text frames wait in the same queue as the audio they follow, a TTS
  text frame reaches the context aggregator only after its audio was released,
  so the context never holds text the user did not hear.
* ``play_continuer()`` plays a short pre-rendered clip ("mm-hm") through a side
  queue that is cancelled the moment the user resumes. Continuer audio is a
  plain ``OutputAudioRawFrame``, never a TTS frame, so it is not part of any
  reply and never enters the context.

System frames pass straight through. The turn service holds a direct reference
to the gate (same event loop), so a pause costs no frame hop.

Milestone 4 adds ``hold()``: a speculative reply rendered during the
confirmation window waits here, complete with its audio, until the
``UserStoppedSpeakingFrame`` that confirms the turn releases it (see
sva.speculation). A held reply is not "active": the user resuming speech is
the speculation being withdrawn, not a barge-in. An ``InterruptionFrame``
drops every frame created before it, including ones still in flight to the
gate, so a cancelled reply cannot slip through behind its own cancel.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque

import numpy as np

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    SystemFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.utils.utils import obj_id
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def _split(frame: OutputAudioRawFrame, chunk_ms: int) -> list[OutputAudioRawFrame]:
    n = max(1, frame.sample_rate * chunk_ms // 1000) * frame.num_channels * 2
    audio = frame.audio
    if len(audio) <= n:
        return [frame]
    out = []
    for i in range(0, len(audio), n):
        if isinstance(frame, TTSAudioRawFrame):
            piece = TTSAudioRawFrame(audio[i : i + n], frame.sample_rate, frame.num_channels,
                                     context_id=frame.context_id)
        else:
            piece = OutputAudioRawFrame(audio[i : i + n], frame.sample_rate, frame.num_channels)
        piece.transport_destination = frame.transport_destination
        out.append(piece)
    return out


def _secs(frame: OutputAudioRawFrame) -> float:
    return len(frame.audio) / (frame.sample_rate * frame.num_channels * 2)


class PlaybackGate(FrameProcessor):
    def __init__(self, *, lead_secs: float = 0.06, chunk_ms: int = 20, **kwargs):
        super().__init__(**kwargs)
        self._lead = lead_secs
        self._chunk_ms = chunk_ms
        self._queue: deque[Frame] = deque()
        self._side: deque[OutputAudioRawFrame] = deque()  # continuer clip
        self._paused = False
        self._holding = False
        self._cutoff = 0  # frames created before this id belong to a voided reply
        self._play_head = 0.0  # perf_counter time the released audio ends
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        # Timelines, for the harness: (t_start, t_end) of each continuer, and
        # (t, "pause" | "resume" | "flush") of each control action.
        self.continuer_spans: list[tuple[float, float]] = []
        self.actions: list[tuple[float, str]] = []

    # -- state the turn service reads ----------------------------------------
    @property
    def reply_active(self) -> bool:
        """A reply is playing or about to play (held speculations and continuers do not count)."""
        if self._holding:
            return self._play_head > time.perf_counter() and not self._side_playing
        return any(isinstance(f, OutputAudioRawFrame) for f in self._queue) or (
            not self._side_playing and self._play_head > time.perf_counter()
        )

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def holding(self) -> bool:
        return self._holding

    def hold(self) -> None:
        """Keep the next reply until the turn is confirmed (a speculation)."""
        if not self._holding:
            self._holding = True
            self.actions.append((time.perf_counter(), "hold"))

    def release(self) -> None:
        if self._holding:
            self._holding = False
            self._play_head = max(self._play_head, time.perf_counter())
            self.actions.append((time.perf_counter(), "release"))
            self._wake.set()

    @property
    def _side_playing(self) -> bool:
        return bool(self.continuer_spans) and self.continuer_spans[-1][1] > time.perf_counter()

    @property
    def continuer_playing(self) -> bool:
        return bool(self._side) or self._side_playing

    # -- control -------------------------------------------------------------
    def pause(self) -> None:
        if not self._paused:
            self._paused = True
            self.actions.append((time.perf_counter(), "pause"))

    def resume(self) -> None:
        if self._paused:
            self._paused = False
            self._play_head = max(self._play_head, time.perf_counter())
            self.actions.append((time.perf_counter(), "resume"))
            self._wake.set()

    def flush(self) -> None:
        self._drop_reply()
        self._paused = False
        self.actions.append((time.perf_counter(), "flush"))
        self._wake.set()

    def play_continuer(self, pcm: np.ndarray, sample_rate: int) -> bool:
        """Queue a continuer clip; refused while a reply is active."""
        if self.reply_active or self.continuer_playing:
            return False
        frame = OutputAudioRawFrame(pcm.astype(np.int16).tobytes(), sample_rate, 1)
        self._side.extend(_split(frame, self._chunk_ms))
        t = max(time.perf_counter(), self._play_head)
        self.continuer_spans.append((t, t + len(pcm) / sample_rate))
        self._wake.set()
        return True

    def cancel_continuer(self) -> None:
        if self._side or self._side_playing:
            self._side.clear()
            if self.continuer_spans:
                a, _ = self.continuer_spans[-1]
                self.continuer_spans[-1] = (a, min(self.continuer_spans[-1][1], time.perf_counter() + self._lead))
            self.actions.append((time.perf_counter(), "cancel_continuer"))

    def _drop_reply(self) -> None:
        # Keep control frames that must still flow (EndFrame); drop the reply.
        keep = [f for f in self._queue if isinstance(f, (EndFrame, CancelFrame))]
        self._queue.clear()
        self._queue.extend(keep)

    # -- pipeline ------------------------------------------------------------
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.UPSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            if self._task is None:
                self._task = self.create_task(self._release_loop())
            return
        if isinstance(frame, (InterruptionFrame, UserTurnResponseCancelFrame)):
            self._cutoff = obj_id()
            self._drop_reply()
            self._side.clear()
            self._paused = False
            if self._holding:
                self._holding = False
                self.actions.append((time.perf_counter(), "drop_held"))
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, UserStoppedSpeakingFrame):
            # The turn is confirmed: a held speculation may play now.
            await self.push_frame(frame, direction)
            self.release()
            return
        if isinstance(frame, CancelFrame):
            self._queue.clear()
            self._side.clear()
            await self._stop_task()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, SystemFrame):
            await self.push_frame(frame, direction)
            return
        if frame.id < self._cutoff and not isinstance(frame, (EndFrame, CancelFrame)):
            return  # part of a reply voided by an interruption or withdrawal
        if isinstance(frame, OutputAudioRawFrame):
            self._queue.extend(_split(frame, self._chunk_ms))
        else:
            self._queue.append(frame)
        if isinstance(frame, EndFrame):
            self._paused = False  # the end of the session releases what is left
        self._wake.set()

    async def _release_loop(self):
        while True:
            frame, side = self._peek()
            if frame is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            if isinstance(frame, OutputAudioRawFrame):
                ahead = self._play_head - time.perf_counter() - self._lead
                if ahead > 0:
                    # Wait until the play head is within the lead, or for a
                    # control change (pause, flush, new frames).
                    self._wake.clear()
                    try:
                        await asyncio.wait_for(self._wake.wait(), timeout=ahead)
                    except asyncio.TimeoutError:
                        pass
                    continue
                (self._side if side else self._queue).popleft()
                now = time.perf_counter()
                self._play_head = max(self._play_head, now) + _secs(frame)
                await self.push_frame(frame)
            else:
                self._queue.popleft()
                await self.push_frame(frame)
                if isinstance(frame, EndFrame):
                    return

    def _peek(self) -> tuple[Frame | None, bool]:
        if self._holding:
            # Nothing of a held reply leaves, not even its text: the context
            # must not see a reply whose turn may still be withdrawn.
            if self._queue and isinstance(self._queue[0], (EndFrame, CancelFrame)):
                return self._queue[0], False
            if self._side and not self.reply_active:
                return self._side[0], True
            return None, False
        if self._queue and not self._paused:
            return self._queue[0], False
        if self._queue and self._paused and not isinstance(self._queue[0], OutputAudioRawFrame):
            # Pause blocks audio only. A text frame at the head belongs to audio
            # that has already played, so it may reach the context now; if it
            # waited, a flush would drop a sentence the user did hear.
            return self._queue[0], False
        if self._side and not self.reply_active:
            return self._side[0], True
        return None, False

    async def _stop_task(self):
        if self._task:
            task, self._task = self._task, None
            await self.cancel_task(task)

    async def cleanup(self):
        await self._stop_task()
        await super().cleanup()
