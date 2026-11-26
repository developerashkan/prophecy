"""Wall-clock stage timestamps from inside the pipeline.

The observer sees every frame push. It keeps the first push of the frames that
mark a stage boundary, stamped with ``time.perf_counter()`` so they line up
with the replay transport's audio timestamps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    EagerTranscriptionFrame,
    UserTurnResponseCancelFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.transports.base_output import BaseOutputTransport

KINDS = {
    EagerTranscriptionFrame: "eager_eot",
    UserTurnResponseCancelFrame: "spec_cancel",
    VADUserStoppedSpeakingFrame: "vad_stop",
    UserStartedSpeakingFrame: "user_turn_start",
    UserStoppedSpeakingFrame: "user_turn_end",
    TranscriptionFrame: "transcript",
    LLMFullResponseStartFrame: "llm_start",
    LLMFullResponseEndFrame: "llm_end",
    LLMTextFrame: "llm_text",
    TTSAudioRawFrame: "tts_audio",
    BotStartedSpeakingFrame: "bot_started",
    InterruptionFrame: "interruption",
}


@dataclass
class Event:
    t: float
    kind: str
    detail: str = ""


class StageObserver(BaseObserver):
    def __init__(self):
        super().__init__()
        self.events: list[Event] = []
        self.ttfb: list[tuple[float, str, float]] = []  # (t, processor, seconds)
        self._seen: set[int] = set()
        self._open_replies = 0

    def _spoken_text(self, data: FramePushed) -> bool:
        """A TTS text frame leaving the output transport: text the user heard,
        which is exactly what the assistant aggregator writes to the context."""
        return isinstance(data.frame, TTSTextFrame) and isinstance(data.source, BaseOutputTransport)

    def reply_complete(self) -> bool:
        """True when every reply the LLM started has finished generating.

        The simulated user waits for this (plus a quiet gap) before speaking, so
        a pause between two sentences of a slow reply is not mistaken for the
        end of the reply.
        """
        return self._open_replies <= 0

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        if self._spoken_text(data):
            # Seen earlier as the TTS pushed it; this is the hop past the output.
            self.events.append(Event(time.perf_counter(), "spoken_text", frame.text))
            return
        if frame.id in self._seen:
            return
        now = time.perf_counter()
        if isinstance(frame, MetricsFrame):
            self._seen.add(frame.id)
            for d in frame.data:
                if type(d).__name__ == "TTFBMetricsData" and d.value:
                    self.ttfb.append((now, str(d.processor), float(d.value)))
            return
        for cls, kind in KINDS.items():
            if isinstance(frame, cls):
                self._seen.add(frame.id)
                detail = getattr(frame, "text", "") if kind == "transcript" else ""
                if kind == "llm_start":
                    self._open_replies += 1
                elif kind == "llm_end":
                    self._open_replies = max(0, self._open_replies - 1)
                elif kind == "interruption":
                    self._open_replies = 0
                if kind == "transcript" and type(data.source).__name__ == "LocalTurnService":
                    # The turn's committed transcript, re-emitted after
                    # confirmation; the STT's own segments are "transcript".
                    kind = "committed_transcript"
                self.events.append(Event(now, kind, detail or ""))
                return
