"""The tutoring lane in the pipeline: goal detection, policy injection, commit gate.

Two processors share one ``TutorState``:

    LocalTurnService -> TutorTap -> user aggregator -> PolicyInjector -> LLM

``TutorTap`` sees the turn service's output before the context does:

* ``EagerTranscriptionFrame`` (a speculation is starting): detect goal changes
  in it and hold them as *pending*. The speculative reply is drafted under
  the profile those changes would give, but nothing is stored yet.
* ``UserTurnResponseCancelFrame`` (the speculation was withdrawn): pending is
  dropped. A withdrawn guess never changes the profile.
* the committed ``TranscriptionFrame``: detect on the final text and store the
  changes. The **commit gate**: if a speculation is in flight and was drafted
  under a different policy than the committed text now requires, it is
  withdrawn and relaunched under the new policy before the transcript passes
  on. A mode-changing utterance never gets an answer written under the old
  mode. The verbatim transcript is recorded here.

``PolicyInjector`` re-injects the compact policy before every reply, as a
system note placed right before the user's last message, on a copy of the
context: the stored history is never touched, and the note never piles up.
Prompt-level constraints erode over a long dialogue (arXiv 2505.08351), so
the note is renewed on every turn rather than written once into the system
prompt.

Deterministic effects of the profile are applied directly, not asked of the
LLM: "speak slower" sets Piper's ``length_scale``, and tutoring mode widens the
end-of-turn confirmation window, because learners pause longer to formulate.

Nothing here waits on a model: detection is regular expressions, injection is
a list copy. Grammar and pronunciation analysis run after the session (see
sva.tutor.report), so the conversation itself pays no latency for them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from loguru import logger

from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    Frame,
    LLMContextFrame,
    TranscriptionFrame,
    TTSUpdateSettingsFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.time import time_now_iso8601

from sva.tutor.detect import detect
from sva.tutor.profile import Op, TutorProfile, policy_text

SLOW_LENGTH_SCALE = 1.25  # Piper: above 1 is slower
TUTORING_CONFIRM_SECS = 1.6  # vs 1.2: learners pause longer mid-sentence


@dataclass
class TutorState:
    profile: TutorProfile
    pending: list[Op] = field(default_factory=list)  # from the speculation in flight
    spec_policy: str | None = None  # policy the in-flight speculation was drafted under
    spec_in_flight: bool = False
    verbatim: list[dict] = field(default_factory=list)  # committed user turns, as recognised
    replies: list[dict] = field(default_factory=list)  # policy per reply, for the drift check
    stats: dict = field(default_factory=lambda: {"detections": 0, "gate_relaunches": 0, "pending_dropped": 0,
                                                 "injections": 0, "inject_us_max": 0.0})

    def policy(self, speculative: bool) -> str | None:
        eff = self.profile.preview(self.pending) if speculative else self.profile.effective()
        return policy_text(eff)


class TutorTap(FrameProcessor):
    def __init__(self, state: TutorState, *, tts=None, turn_service=None, persist: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.state = state
        self._tts = tts
        self._turns = turn_service
        self._persist = persist
        self._base_confirm = getattr(turn_service, "_confirm_secs", None)
        self._rate = "normal"
        self._sync_effects(self.state.profile.effective())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        st = self.state
        if isinstance(frame, EagerTranscriptionFrame):
            st.pending = detect(frame.text)
            st.spec_in_flight = True
            st.spec_policy = st.policy(speculative=True)
        elif isinstance(frame, UserTurnResponseCancelFrame):
            if st.pending:
                st.stats["pending_dropped"] += 1
            st.pending, st.spec_in_flight, st.spec_policy = [], False, None
        elif isinstance(frame, TranscriptionFrame) and frame.text:
            await self._on_commit(frame)
        await self.push_frame(frame, direction)

    async def _on_commit(self, frame: TranscriptionFrame):
        st = self.state
        ops = detect(frame.text)
        required = policy_text(st.profile.preview(ops))
        if st.spec_in_flight and required != st.spec_policy:
            # Commit gate: the reply in flight was drafted under another mode.
            st.stats["gate_relaunches"] += 1
            logger.debug(f"{self}: mode changed at commit, relaunching the speculative reply")
            await self.push_frame(UserTurnResponseCancelFrame())
            st.pending = ops
            st.spec_policy = required
            await self.push_frame(EagerTranscriptionFrame(frame.text, frame.user_id, time_now_iso8601(), None))
        st.pending, st.spec_in_flight, st.spec_policy = [], False, None
        applied = st.profile.apply(ops) if ops else []
        if applied:
            st.stats["detections"] += 1
            logger.info(f"{self}: tutor profile {[(a['op'], a['field'], a['value'], a['scope']) for a in applied]}")
            if self._persist:
                st.profile.save()
            self._sync_effects(st.profile.effective())
            if self._rate_frame:
                await self.push_frame(self._rate_frame)
                self._rate_frame = None
        st.verbatim.append({"t": round(time.time(), 2), "text": frame.text, "goal": st.profile.get("goal")})

    _rate_frame = None

    def _sync_effects(self, eff: dict) -> None:
        """Apply what the profile decides deterministically: pace and patience."""
        if eff["speech_rate"] != self._rate and self._tts is not None:
            from pipecat.services.piper.tts import PiperTTSService

            if isinstance(self._tts, PiperTTSService):
                scale = SLOW_LENGTH_SCALE if eff["speech_rate"] == "slow" else 1.0
                self._rate_frame = TTSUpdateSettingsFrame(delta=PiperTTSService.Settings(length_scale=scale))
            self._rate = eff["speech_rate"]
        if self._turns is not None and self._base_confirm is not None:
            self._turns._confirm_secs = TUTORING_CONFIRM_SECS if eff["goal"] == "tutoring" else self._base_confirm


class PolicyInjector(FrameProcessor):
    """Before the LLM: give each inference the current policy, on a copy of the context."""

    def __init__(self, state: TutorState, tone=None, **kwargs):
        super().__init__(**kwargs)
        self.state = state
        self.tone = tone  # sva.affect.tone.ToneTracker, or None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            t = time.perf_counter()
            policy = self.state.policy(speculative=frame.speculation)
            if self.tone is not None:
                tutoring = self.state.profile.preview(self.state.pending if frame.speculation else [])["goal"] == "tutoring"
                hint = self.tone.hint(tutoring=tutoring)
                if hint:
                    policy = f"{policy} [Tone hint] {hint}" if policy else f"[Tone hint] {hint}"
            if policy:
                frame = LLMContextFrame(context=with_policy(frame.context, policy), speculation=frame.speculation)
                self.state.stats["injections"] += 1
            self.state.replies.append({"policy": policy, "speculative": frame.speculation})
            us = (time.perf_counter() - t) * 1e6
            self.state.stats["inject_us_max"] = round(max(self.state.stats["inject_us_max"], us), 1)
        await self.push_frame(frame, direction)


def with_policy(context: LLMContext, policy: str) -> LLMContext:
    """A copy of the context with the policy note before the last user message."""
    msgs = list(context.messages)
    label = "" if policy.startswith("[Tone hint]") else "[Tutor mode] "
    note = {"role": "system", "content": f"{label}{policy}"}
    idx = next((i for i in range(len(msgs) - 1, -1, -1)
                if isinstance(msgs[i], dict) and msgs[i].get("role") == "user"), len(msgs))
    msgs.insert(idx, note)
    return LLMContext(messages=msgs, tools=context.tools, tool_choice=context.tool_choice)
