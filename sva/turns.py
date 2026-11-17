"""Local two-threshold end of turn: a provisional end, then a confirmed one.

Deepgram Flux tells the pipeline "the user has probably finished"
(EagerEndOfTurn), then either "they really have" (EndOfTurn) or "they started
again" (TurnResumed). Pipecat's ``EagerUserTurnStrategies`` acts on exactly
those signals: it starts the LLM on the provisional transcript, holds every
frame of the reply in the LLM service's ``SpeculationGate``, and releases or
discards it when the turn resolves.

``LocalTurnService`` produces the same signals from on-device parts, so the
speculative path runs, and can be measured, without any cloud service:

    provisional end   VAD pause + Smart Turn says COMPLETE + transcript in hand
    confirmed end     the silence has lasted ``confirm_secs`` since speech ended
                      (``incomplete_secs`` if Smart Turn said INCOMPLETE)
    resumed           the user speaks again before confirmation

With ``eager=False`` it only emits the confirmed end: the "safe sequential"
arm, which waits out the same confirmation window before the LLM starts.

The confirmation window is what makes cut-offs rare: the milestone-1 baseline
committed on Smart Turn alone and answered half a sentence on 6 of 8 utterances
with a 700 ms mid-sentence pause. Speculation is what lets the window be long
without the user waiting for it, because generation runs inside it.

Place it right after the STT service. It swallows that service's per-segment
``TranscriptionFrame``s and re-emits one transcript per turn when the turn is
confirmed, so the context always gets the committed text, never a guess.
"""

from __future__ import annotations

import asyncio
import time

from loguru import logger

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, EndOfTurnState
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.utils.time import time_now_iso8601


class LocalTurnService(FrameProcessor):
    def __init__(
        self,
        *,
        turn_analyzer: BaseTurnAnalyzer,
        eager: bool = True,
        confirm_secs: float = 1.2,
        incomplete_secs: float = 2.0,
        transcript_timeout_secs: float = 3.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._analyzer = turn_analyzer
        self._eager = eager
        self._confirm_secs = confirm_secs
        self._incomplete_secs = incomplete_secs
        self._transcript_timeout = transcript_timeout_secs

        self._turn_open = False
        self._speaking = False
        self._complete = False
        self._segments: list[str] = []
        self._awaiting_transcript = False
        self._eager_pending = False
        self._confirm_ready = False
        self._timer: asyncio.Task | None = None
        self.stats = {"eager": 0, "resumed": 0, "confirmed": 0, "empty": 0}

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self._analyzer.set_sample_rate(setup.audio_in_sample_rate)

    async def cleanup(self):
        await self._cancel_timer()
        await self._analyzer.cleanup()
        await super().cleanup()

    @property
    def text(self) -> str:
        return " ".join(s.strip() for s in self._segments if s.strip())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            self._analyzer.append_audio(frame.audio, self._speaking)
            await self.push_frame(frame, direction)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self.push_frame(frame, direction)
            await self._on_speech_start(frame)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self.push_frame(frame, direction)
            await self._on_speech_stop(frame)
        elif isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
            # Held here; the turn's committed transcript is emitted on confirmation.
            await self._on_segment(frame.text)
        elif isinstance(frame, InterimTranscriptionFrame):
            pass
        else:
            await self.push_frame(frame, direction)

    # -- events --------------------------------------------------------------
    async def _on_speech_start(self, frame: VADUserStartedSpeakingFrame):
        self._speaking = True
        self._complete = False
        self._confirm_ready = False
        await self._cancel_timer()
        self._analyzer.update_vad_start_secs(frame.start_secs)
        if self._eager_pending:
            # TurnResumed: the provisional end was wrong, drop what it started.
            self._eager_pending = False
            self.stats["resumed"] += 1
            logger.debug(f"{self}: user resumed, withdrawing the speculative reply")
            await self.push_frame(UserTurnResponseCancelFrame())
        if not self._turn_open:
            self._turn_open = True
            self._segments = []
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

    async def _on_speech_stop(self, frame: VADUserStoppedSpeakingFrame):
        self._speaking = False
        speech_end = time.monotonic() - frame.stop_secs
        self._awaiting_transcript = True
        state, _ = await self._analyzer.analyze_end_of_turn()
        self._complete = state == EndOfTurnState.COMPLETE
        wait = self._confirm_secs if self._complete else self._incomplete_secs
        self._timer = self.create_task(self._confirm_after(speech_end + wait, speech_end))
        await self._maybe_eager()

    async def _on_segment(self, text: str):
        if text and text.strip():
            self._segments.append(text)
        self._awaiting_transcript = False
        await self._maybe_eager()
        await self._maybe_commit()

    async def _confirm_after(self, deadline: float, speech_end: float):
        await asyncio.sleep(max(0.0, deadline - time.monotonic()))
        self._confirm_ready = True
        # A transcript that never comes (silence segment) must not hold the turn.
        late = speech_end + self._transcript_timeout - time.monotonic()
        if self._awaiting_transcript and late > 0:
            await asyncio.sleep(late)
        self._awaiting_transcript = False
        self._timer = None
        await self._maybe_commit()

    # -- decisions -----------------------------------------------------------
    async def _maybe_eager(self):
        if not self._eager or self._eager_pending or not self._turn_open:
            return
        if self._speaking or not self._complete or self._awaiting_transcript or not self.text:
            return
        self._eager_pending = True
        self.stats["eager"] += 1
        await self.push_frame(EagerTranscriptionFrame(self.text, "", time_now_iso8601(), None))

    async def _maybe_commit(self):
        if not self._turn_open or self._speaking or not self._confirm_ready or self._awaiting_transcript:
            return
        text = self.text
        self._turn_open = False
        self._eager_pending = False
        self._confirm_ready = False
        self._segments = []
        if text:
            self.stats["confirmed"] += 1
            await self.push_frame(TranscriptionFrame(text, "", time_now_iso8601(), None, finalized=True))
        else:
            self.stats["empty"] += 1
        await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def _cancel_timer(self):
        if self._timer:
            task, self._timer = self._timer, None
            await self.cancel_task(task)
