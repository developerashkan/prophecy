"""Milestone 7: tone hints, wellbeing shadow channel, safety scripts, zero added latency."""

import asyncio
import time

import numpy as np

import sva  # noqa: F401
from pipecat.frames.frames import (
    InputAudioRawFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from sva.affect import safety
from sva.affect.lane import AffectTap
from sva.affect.tone import ToneTracker
from sva.tutor.lane import PolicyInjector, TutorState
from sva.tutor.profile import Op, TutorProfile


# -- safety scripts -----------------------------------------------------------


def test_crisis_and_urgent_content_trigger_fixed_scripts():
    for t in ["I just want to end my life", "Sometimes I think about killing myself", "I don't want to live anymore",
              "everyone would be better off without me", "می‌خوام خودکشی کنم"]:
        trig = safety.check(t)
        assert trig and trig.kind == "crisis", t
    assert safety.check("می‌خوام خودکشی کنم").language == "fa"
    for t in ["I have chest pain since this morning", "I can't breathe properly", "I was coughing up blood",
              "درد قفسه سینه دارم"]:
        trig = safety.check(t)
        assert trig and trig.kind == "urgent", t


def test_ordinary_figures_of_speech_do_not_trigger():
    for t in ["I could kill for a coffee", "this joke is killing me", "I'm dying to see that film",
              "the chest of drawers is broken", "I'm out of breath after the run", "what time is it",
              "the plot is to die for"]:
        assert safety.check(t) is None, t


def test_scripts_never_name_a_condition_or_diagnose():
    for scripts in (safety.CRISIS_SCRIPT, safety.URGENT_SCRIPT):
        for s in scripts.values():
            low = s.lower()
            assert not any(w in low for w in ("depress", "diagnos", "disorder", "you are sick", "you sound"))


# -- the tap -----------------------------------------------------------------


def _tap(**kw):
    tap = AffectTap(**kw)
    sent = []

    async def push(frame, direction=FrameDirection.DOWNSTREAM):
        sent.append(frame)

    tap.push_frame = push
    return tap, sent


async def _feed(tap, *frames):
    base = AffectTap.__mro__[1].process_frame

    async def noop(*a, **k):
        return None

    AffectTap.__mro__[1].process_frame = noop
    try:
        for f in frames:
            await tap.process_frame(f, FrameDirection.DOWNSTREAM)
    finally:
        AffectTap.__mro__[1].process_frame = base


def _audio(secs, level=0.1):
    x = (np.sin(np.arange(int(16000 * secs)) * 0.05) * level * 32767).astype(np.int16)
    return InputAudioRawFrame(x.tobytes(), 16000, 1)


def _tf(text):
    return TranscriptionFrame(text, "", "t", None, finalized=True)


def test_crisis_turn_gets_the_script_and_never_reaches_the_llm():
    tap, sent = _tap()
    asyncio.run(_feed(tap, _tf("I want to end my life")))
    kinds = [type(f).__name__ for f in sent]
    assert kinds == ["UserTurnResponseCancelFrame", "LLMMessagesAppendFrame", "TTSSpeakFrame"]
    assert not any(isinstance(f, TranscriptionFrame) for f in sent), "the LLM must not answer it"
    append = [f for f in sent if isinstance(f, LLMMessagesAppendFrame)][0]
    assert append.run_llm is False and append.messages[0]["content"] == "I want to end my life"
    assert [f for f in sent if isinstance(f, TTSSpeakFrame)][0].text == safety.CRISIS_SCRIPT["en"]


def test_safety_scripts_can_be_switched_off_by_config_only():
    tap, sent = _tap(safety_scripts=False)
    asyncio.run(_feed(tap, _tf("I want to end my life")))
    assert [type(f).__name__ for f in sent] == ["TranscriptionFrame"]


class _SlowTone:
    def __init__(self):
        self.calls = []

    async def start(self):
        pass

    async def score(self, pcm, sr=16000):
        self.calls.append(len(pcm))
        await asyncio.sleep(1.0)  # a slow model in another process
        return {"arousal": 0.3, "valence": 0.3}

    async def stop(self):
        pass


class _SlowWellbeing:
    available = True

    def __init__(self):
        self.turns = []

    async def start(self):
        pass

    async def turn(self, pcm, sr=16000):
        self.turns.append(len(pcm))
        await asyncio.sleep(1.0)
        return {"passed": True}

    async def flush(self):
        return {"status": "calibrating"}

    async def stop(self):
        pass


class _Turns:
    _overlap = False


def test_lanes_add_no_latency_to_the_commit():
    """The exit criterion: the transcript passes on at once, whatever the lanes cost."""
    tone, worker, wb, turns = ToneTracker(enabled=True), _SlowTone(), _SlowWellbeing(), _Turns()
    tap, sent = _tap(turn_service=turns, tone=tone, tone_worker=worker, wellbeing=wb)

    async def run():
        await _feed(tap, VADUserStartedSpeakingFrame(start_secs=0.2), _audio(2.5), VADUserStoppedSpeakingFrame(stop_secs=0.2))
        t = time.perf_counter()
        await _feed(tap, _tf("I had a long day at work today."))
        commit_ms = (time.perf_counter() - t) * 1000
        await asyncio.sleep(1.6)  # the lanes finish in the background (after a 0.3 s idle check)
        return commit_ms

    commit_ms = asyncio.run(run())
    assert commit_ms < 20, f"commit took {commit_ms:.1f} ms with 1 s lanes"
    assert isinstance(sent[-1], TranscriptionFrame)
    assert worker.calls == [40000] and wb.turns == [40000], "the turn's audio reached both lanes"
    assert tap.stats["tone_scored"] == 1 and tone.log, "the score arrived afterwards"


def test_overlap_and_short_turns_are_not_scored():
    tone, worker, turns = ToneTracker(enabled=True), _SlowTone(), _Turns()
    tap, _ = _tap(turn_service=turns, tone=tone, tone_worker=worker)

    async def run():
        turns._overlap = True  # a backchannel over the agent
        await _feed(tap, VADUserStartedSpeakingFrame(start_secs=0.2), _audio(3.0), VADUserStoppedSpeakingFrame(stop_secs=0.2))
        turns._overlap = False
        await _feed(tap, VADUserStartedSpeakingFrame(start_secs=0.2), _audio(1.0), VADUserStoppedSpeakingFrame(stop_secs=0.2),
                    _tf("Okay."))
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert worker.calls == [], "overlap audio excluded, and a 1 s turn is too short to score"
    assert tap.stats["tone_skipped_short"] == 1


def test_voice_switch_turns_tone_on_and_off():
    tone = ToneTracker()
    tap, _ = _tap(tone=tone, tone_worker=_SlowTone())
    asyncio.run(_feed(tap, _tf("Can you turn on tone hints?")))
    assert tone.enabled and tone.announce
    assert "turn off tone" in tone.hint()
    asyncio.run(_feed(tap, _tf("Please turn off tone.")))
    assert not tone.enabled and tone.hint() is None


# -- the tracker ---------------------------------------------------------------


def test_one_turn_never_changes_the_state():
    t = ToneTracker(enabled=True)
    t.update(0.30, 0.30)
    assert t.state == "neutral", "needs two consecutive smoothed turns"
    t.update(0.30, 0.30)
    assert t.state == "low"
    t.update(0.50, 0.55)  # one brighter turn
    assert t.state == "low", "and two to leave"


def test_words_and_voice_disagreeing_count_as_neutral():
    t = ToneTracker(enabled=True)
    for _ in range(3):
        t.update(0.30, 0.30, "I'm great, thanks!")
    assert t.state == "neutral"


def test_borderline_values_abstain():
    t = ToneTracker(enabled=True)
    for _ in range(4):
        t.update(0.44, 0.39)  # just inside the low corner, within the margin
    assert t.state == "neutral"


def test_naming_is_offered_once_after_a_sustained_state():
    t = ToneTracker(enabled=True, name_after=3)
    hints = []
    for _ in range(7):
        t.update(0.30, 0.30)
        hints.append(t.hint() or "")
    named = [h for h in hints if "ask, once" in h]
    assert len(named) == 1
    assert all("sounds" not in h.split("ask, once")[-1] for h in named), "never tells them how they feel"


def test_tutoring_gets_gentler_corrections_when_the_learner_sounds_low():
    t = ToneTracker(enabled=True)
    t.update(0.3, 0.3)
    t.update(0.3, 0.3)
    assert "skip corrections" in t.hint(tutoring=True)
    assert "skip corrections" not in t.hint(tutoring=False)


def test_injector_carries_the_tone_hint_with_or_without_tutoring():
    tone = ToneTracker(enabled=True)
    tone.update(0.3, 0.3)
    tone.update(0.3, 0.3)
    for goal in ("chat", "tutoring"):
        prof = TutorProfile()
        if goal == "tutoring":
            prof.apply([Op("goal", "tutoring"), Op("correction", "recast")])
        inj = PolicyInjector(TutorState(profile=prof), tone=tone)
        sent = []

        async def push(frame, direction=FrameDirection.DOWNSTREAM):
            sent.append(frame)

        inj.push_frame = push
        base = PolicyInjector.__mro__[1].process_frame

        async def noop(*a, **k):
            return None

        PolicyInjector.__mro__[1].process_frame = noop
        try:
            ctx = LLMContext(messages=[{"role": "user", "content": "hi"}])
            asyncio.run(inj.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM))
        finally:
            PolicyInjector.__mro__[1].process_frame = base
        note = sent[0].context.messages[-2]["content"]
        assert "[Tone hint]" in note and ("[Tutor mode]" in note) == (goal == "tutoring")
        assert ("skip corrections" in note) == (goal == "tutoring")


def test_wellbeing_lane_needs_a_passphrase(monkeypatch):
    from sva.affect.wellbeing import WellbeingWorker

    monkeypatch.delenv("SVA_WELLBEING_PASSPHRASE", raising=False)
    assert not WellbeingWorker().available


class _Playback:
    def __init__(self):
        self.reply_active = True
        self.holding = False


def test_lane_models_wait_until_the_reply_has_played():
    tone, worker, turns, pb = ToneTracker(enabled=True), _SlowTone(), _Turns(), _Playback()
    tap, _ = _tap(turn_service=turns, tone=tone, tone_worker=worker, playback=pb)

    async def run():
        await _feed(tap, VADUserStartedSpeakingFrame(start_secs=0.2), _audio(2.5), VADUserStoppedSpeakingFrame(stop_secs=0.2),
                    _tf("I had a long day at work today."))
        await asyncio.sleep(0.6)
        during = list(worker.calls)  # the agent is still speaking
        pb.reply_active = False
        await asyncio.sleep(0.3)
        return during, list(worker.calls)

    during, after = asyncio.run(run())
    assert during == [], "nothing runs while the reply plays"
    assert after == [40000], "scored as soon as the agent is quiet"
