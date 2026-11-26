"""Milestone 8: Persian turn-taking rules, language defaults, the lexical hold."""

import asyncio

import sva  # noqa: F401
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    TranscriptionFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from sva.config import load_profile
from sva.persian.turns import AcousticTurnAnalyzer, PERSIAN_CONFIRM_SECS, continues
from sva.turns import LocalTurnService


def test_open_endings_hold_the_floor():
    for t in ["دیروز رفتم بازار و", "می‌خواستم بگم که", "یه کتاب خوندم ولی", "خب", "فکر کنم یعنی"]:
        assert continues(t), t
    for t in ["دیروز رفتم بازار.", "ساعت چنده؟", "یه کتاب خوب خوندم", "سلام", ""]:
        assert not continues(t), t


def test_language_fa_switches_the_stack_but_explicit_choices_win(monkeypatch):
    for k in ("SVA_STT", "SVA_TTS", "SVA_CONFIRM_SECS", "SVA_LANGUAGE"):
        monkeypatch.delenv(k, raising=False)
    p = load_profile(language="fa")
    assert (p.stt, p.tts, p.confirm_secs, p.branches) == ("nemotron_fa", "cilla", PERSIAN_CONFIRM_SECS, "A")
    assert "فارسی" in p.system_prompt
    assert p.rung == "rung3-on-device"
    q = load_profile(language="fa", tts="piper", confirm_secs=1.3)
    assert q.tts == "piper" and q.confirm_secs == 1.3
    assert load_profile().stt != "nemotron_fa", "English stays the default"


def _service():
    svc = LocalTurnService(turn_analyzer=AcousticTurnAnalyzer(), eager=True, confirm_secs=0.15,
                           incomplete_secs=0.4, transcript_timeout_secs=1.0, continues=continues, hold_secs=0.5)
    pushed = []

    async def push_frame(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    async def broadcast_frame(cls, **kw):
        pushed.append(cls(**kw))

    async def cancel_task(t, timeout=None):
        t.cancel()

    svc.push_frame, svc.broadcast_frame, svc.cancel_task = push_frame, broadcast_frame, cancel_task
    svc.create_task = lambda coro, name=None: asyncio.ensure_future(coro)
    return svc, pushed


def test_open_ending_waits_and_does_not_speculate():
    async def run():
        svc, pushed = _service()
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("دیروز رفتم بازار و")
        await asyncio.sleep(0.3)  # past the normal confirm window, inside the hold
        early = [type(f).__name__ for f in pushed]
        await asyncio.sleep(0.4)  # the hold ends with no more speech
        return svc, early, pushed

    svc, early, pushed = asyncio.run(run())
    assert "EagerTranscriptionFrame" not in early and "TranscriptionFrame" not in early, "held, not answered"
    assert any(isinstance(f, TranscriptionFrame) for f in pushed), "committed once the hold ran out"
    assert svc.stats["lexical_holds"] == 1


def test_closed_sentence_speculates_at_once():
    async def run():
        svc, pushed = _service()
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("ساعت چنده؟")
        await asyncio.sleep(0.3)
        return svc, pushed

    svc, pushed = asyncio.run(run())
    kinds = [type(f).__name__ for f in pushed]
    assert kinds.index("EagerTranscriptionFrame") < kinds.index("TranscriptionFrame")
    assert svc.stats["lexical_holds"] == 0


def test_speaker_who_continues_after_the_hold_is_one_turn():
    async def run():
        svc, pushed = _service()
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("دیروز رفتم بازار و")
        await asyncio.sleep(0.2)
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))  # goes on
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("سیب خریدم.")
        await asyncio.sleep(0.4)
        return pushed

    pushed = asyncio.run(run())
    committed = [f.text for f in pushed if isinstance(f, TranscriptionFrame)]
    assert committed == ["دیروز رفتم بازار و سیب خریدم."]
