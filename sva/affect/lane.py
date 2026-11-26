"""AffectTap: safety scripts, turn audio for the tone and wellbeing lanes.

Placed right after the LocalTurnService (before the tutoring tap):

    LocalTurnService -> AffectTap -> TutorTap -> user aggregator -> PolicyInjector -> LLM

* Safety (always on): on a committed transcript that calls for a fixed script
  (sva.affect.safety), any speculative reply is withdrawn, the transcript is
  held back from the LLM, the user's words are written to the context without
  an inference, and the script is spoken as is. Spoken through TTS, it reaches
  the context like any played text.
* Turn audio: the audio of each real user turn (overlaps and backchannels
  excluded) is collected and, at commit, handed to the tone and wellbeing
  workers in background tasks. The reply never waits for them; a tone score
  shapes the *next* reply.
* Tone's voice switch ("turn on tone" / "turn off tone").

The two lanes cost the reply path one list append per audio frame and one
task creation per turn. Their models run in other processes at below-normal
priority, and only once the agent has finished speaking: on this 4-core CPU,
tone scoring alongside the reply's speech synthesis added 276 ms to TTS first
audio (P50) in the first on/off check. The hint was always for the *next*
reply, and scoring a turn takes under a second, so it is ready long before
the user's next turn ends.
"""

from __future__ import annotations

import asyncio

import numpy as np
from loguru import logger

from pipecat.frames.frames import (
    EndFrame,
    StartFrame,
    Frame,
    InputAudioRawFrame,
    LLMMessagesAppendFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from sva.affect import safety
from sva.affect.tone import ToneTracker, ToneWorker
from sva.affect.wellbeing import WellbeingWorker


class AffectTap(FrameProcessor):
    def __init__(self, *, turn_service=None, tone: ToneTracker | None = None, tone_worker: ToneWorker | None = None,
                 wellbeing: WellbeingWorker | None = None, safety_scripts: bool = True, min_secs: float = 2.0,
                 playback=None, idle_wait_secs: float = 30.0, **kwargs):
        super().__init__(**kwargs)
        self._turns = turn_service
        self._playback = playback
        self._idle_wait = idle_wait_secs
        self.tone = tone
        self._tone_worker = tone_worker
        self._wellbeing = wellbeing
        self._safety = safety_scripts
        self._min_secs = min_secs
        self._collect = False
        self._segment: list[np.ndarray] = []
        self._turn: list[np.ndarray] = []
        self._tasks: set[asyncio.Task] = set()
        self.stats = {"scripts": 0, "tone_scored": 0, "tone_skipped_short": 0, "wellbeing_turns": 0}
        self.scripts: list[dict] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, StartFrame):
            if self.tone is not None and self.tone.enabled and self._tone_worker is not None:
                self._spawn(self._tone_worker.start())
            if self._wellbeing is not None and self._wellbeing.available:
                self._spawn(self._wellbeing.start())
        elif isinstance(frame, InputAudioRawFrame):
            if self._collect:
                self._segment.append(np.frombuffer(frame.audio, dtype=np.int16))
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            # The turn service saw this frame first: an overlap is already flagged.
            self._collect = not getattr(self._turns, "_overlap", False)
            self._segment = []
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._collect and self._segment:
                self._turn.extend(self._segment)
            self._collect, self._segment = False, []
        elif isinstance(frame, TranscriptionFrame) and frame.text:
            if await self._on_commit(frame):
                return  # a safety script answered this turn; the LLM must not
        elif isinstance(frame, EndFrame):
            await self._finish()
        await self.push_frame(frame, direction)

    async def _on_commit(self, frame: TranscriptionFrame) -> bool:
        text = frame.text
        audio = np.concatenate(self._turn) if self._turn else np.zeros(0, np.int16)
        self._turn = []
        if self._safety:
            trig = safety.check(text)
            if trig is not None:
                self.stats["scripts"] += 1
                self.scripts.append({"kind": trig.kind, "language": trig.language})
                logger.warning(f"{self}: {trig.kind} content in the user's words; speaking the fixed script")
                await self.push_frame(UserTurnResponseCancelFrame())
                await self.push_frame(LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=False))
                await self.push_frame(TTSSpeakFrame(trig.script))
                return True
        if self.tone is not None:
            self.tone.committed()
            changed = self.tone.toggle(text)
            if changed and self._tone_worker is not None:
                self._spawn(self._tone_worker.start())
        secs = len(audio) / 16000
        if self.tone is not None and self.tone.enabled and self._tone_worker is not None:
            if secs >= self._min_secs:
                self._spawn(self._score_tone(audio, text))
            else:
                self.stats["tone_skipped_short"] += 1
        if self._wellbeing is not None and self._wellbeing.available and secs > 0:
            self._spawn(self._wellbeing_turn(audio))
        return False

    def _spawn(self, coro):
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _busy(self) -> bool:
        """The agent is replying or the user is talking: lane models must wait."""
        pb = self._playback
        if pb is not None and (pb.reply_active or pb.holding):
            return True
        return bool(getattr(self._turns, "_speaking", False)) or bool(getattr(self._turns, "_eager_pending", False))

    async def _wait_idle(self) -> bool:
        """Wait for a quiet moment (the reply has played). False if it never came."""
        await asyncio.sleep(0.3)  # let the reply to this turn begin first
        waited = 0.0
        while self._busy():
            if waited >= self._idle_wait:
                return False
            await asyncio.sleep(0.1)
            waited += 0.1
        return True

    async def _score_tone(self, audio: np.ndarray, text: str):
        if not await self._wait_idle():
            self.stats["tone_stale"] = self.stats.get("tone_stale", 0) + 1
            return
        try:
            res = await self._tone_worker.score(audio)
        except Exception as e:
            logger.debug(f"{self}: tone worker failed: {e}")
            return
        if res and self.tone.enabled:
            self.tone.update(res["arousal"], res["valence"], text)
            self.stats["tone_scored"] += 1

    async def _wellbeing_turn(self, audio: np.ndarray):
        if not await self._wait_idle():
            return
        try:
            res = await self._wellbeing.turn(audio)
            if res is not None:
                self.stats["wellbeing_turns"] += 1
        except Exception as e:
            logger.debug(f"{self}: wellbeing worker failed: {e}")

    async def _finish(self):
        if getattr(self, "_finished", False):
            return
        self._finished = True
        if self._tasks:
            await asyncio.wait(list(self._tasks), timeout=30)
        if self._wellbeing is not None and self._wellbeing.available:
            try:
                res = await self._wellbeing.flush()
                logger.info(f"{self}: wellbeing shadow status {res}")
            except Exception as e:
                logger.debug(f"{self}: wellbeing flush failed: {e}")
            await self._wellbeing.stop()
        if self._tone_worker is not None:
            await self._tone_worker.stop()

    async def cleanup(self):
        await self._finish()
        await super().cleanup()
