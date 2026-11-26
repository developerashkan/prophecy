"""Audio-level speculation: render the speculative reply, hold it at playback.

Milestone 2 held the speculative reply inside the LLM (Pipecat's
``SpeculationGate``), so TTS could only start once the turn was confirmed: on
this CPU that left about 1 s of synthesis after confirmation. The report's
design renders the first clause into a cache during the confirmation window
and plays it the moment the turn is confirmed. This module moves the hold from
the LLM to the ``PlaybackGate``:

* ``PassThroughSpeculationGate`` replaces the LLM's gate. It still runs the
  gate's state machine, so ``is_speculating`` stays correct and the tool gate
  (a speculative tool call is refused) keeps working, but it emits every frame
  at once instead of holding it.
* ``SpeculationRelay`` sits between the LLM and TTS. When a speculation is
  withdrawn it sends an ``InterruptionFrame`` downstream only, which clears the
  TTS and the playback gate, and drops any frame of the cancelled inference
  still in flight.
* ``PlaybackGate.hold()`` (called by the turn service when it launches a
  speculation) keeps the rendered audio and its text frames until the
  ``UserStoppedSpeakingFrame`` that confirms the turn.

Which frames belong to a cancelled inference is decided by frame id. Pipecat
ids come from one global counter, the LLM cancels its task before it forwards
the cancel, and system frames overtake queued ones. So everything the
cancelled inference produced was created before the cancel was seen, and has a
smaller id than a frame created at that moment. Ordering by arrival would not
work: the cancel overtakes queued frames, including the cancelled response's
own start frame.
"""

from __future__ import annotations

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    SystemFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.speculation_gate import SpeculationGate
from pipecat.utils.utils import obj_id


class PassThroughSpeculationGate(SpeculationGate):
    """Tracks speculation like Pipecat's gate but never holds a frame."""

    def process(self, frame: Frame, direction: FrameDirection):
        super().process(frame, direction)  # state machine only
        self._buffer.reset()
        return [(frame, direction)]


def install_audio_speculation(llm) -> None:
    llm._speculation_gate = PassThroughSpeculationGate(name=f"{llm}::PassThroughSpeculationGate")


class SpeculationRelay(FrameProcessor):
    """Between LLM and TTS: turn a withdrawn speculation into a downstream stop."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._cutoff = 0  # drop non-system frames created before this id
        self.cancels = 0
        self.dropped = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.UPSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, UserTurnResponseCancelFrame):
            self.cancels += 1
            self._cutoff = obj_id()
            await self.push_frame(frame, direction)
            # Downstream only: the user aggregator upstream must keep its open turn.
            await self.push_frame(InterruptionFrame(), direction)
            return
        if not isinstance(frame, SystemFrame) and frame.id < self._cutoff:
            self.dropped += 1
            return
        await self.push_frame(frame, direction)
