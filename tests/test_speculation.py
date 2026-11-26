import asyncio

import pytest

import sva  # noqa: F401
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    FunctionCallFromLLM,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from sva.metrics import per_turn, summarize
from sva.probe import Event
from sva.replay import TurnRecord
from sva.text import FirstClauseAggregator
from sva.turns import LocalTurnService


async def _collect(agg, chunks):
    out = []
    for c in chunks:
        async for a in agg.aggregate(c):
            out.append(a.text)
    tail = await agg.flush()
    if tail:
        out.append(tail.text)
    return out


def test_first_clause_flushes_at_comma_then_sentences():
    agg = FirstClauseAggregator(min_words=4)
    tokens = ["Sure", ", I", " can", " help", " with", " that", ", it", "'s", " easy", ". Then", " we", " go", "."]
    out = asyncio.run(_collect(agg, tokens))
    assert out[0] == "Sure, I can help with that,"
    assert out[1] == "it's easy."
    assert out[-1] == "Then we go."


def test_first_clause_ignores_short_clause_and_resets_per_reply():
    agg = FirstClauseAggregator(min_words=4)
    out = asyncio.run(_collect(agg, ["Yes, ", "absolutely. ", "Fine, ", "that works."]))
    # "Yes," has 1 word: not flushed alone.
    assert out[0] == "Yes, absolutely."
    out2 = asyncio.run(_collect(agg, ["Well, here is one more idea, ", "and another."]))
    assert out2[0] == "Well, here is one more idea,", "next reply gets its own first-clause flush"


def test_first_clause_does_not_split_numbers():
    agg = FirstClauseAggregator(min_words=2)
    out = asyncio.run(_collect(agg, ["That costs 1,000 dollars in total today."]))
    assert out == ["That costs 1,000 dollars in total today."]


class _FakeAnalyzer:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)

    def set_sample_rate(self, sr):
        pass

    def append_audio(self, buf, speaking):
        return EndOfTurnState.INCOMPLETE

    def update_vad_start_secs(self, s):
        pass

    def clear(self):
        self.cleared = getattr(self, "cleared", 0) + 1

    async def analyze_end_of_turn(self):
        return self.verdicts.pop(0), None

    async def cleanup(self):
        pass


def _service(verdicts, eager=True, confirm=0.15):
    svc = LocalTurnService(turn_analyzer=_FakeAnalyzer(verdicts), eager=eager, confirm_secs=confirm,
                           incomplete_secs=0.4, transcript_timeout_secs=1.0)
    pushed = []

    async def push_frame(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    async def broadcast_frame(cls, **kw):
        pushed.append(cls(**kw))

    svc.push_frame = push_frame
    svc.broadcast_frame = broadcast_frame
    svc.create_task = lambda coro, name=None: asyncio.ensure_future(coro)

    async def cancel_task(t, timeout=None):
        t.cancel()

    svc.cancel_task = cancel_task
    return svc, pushed


def _kinds(pushed):
    keep = (EagerTranscriptionFrame, UserTurnResponseCancelFrame, TranscriptionFrame,
            ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame)
    return [type(f).__name__ for f in pushed if isinstance(f, keep)]


def test_eager_then_confirm_commits_once_with_full_text():
    async def run():
        svc, pushed = _service([EndOfTurnState.COMPLETE])
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("what time is it")
        await asyncio.sleep(0.3)
        return svc, pushed

    svc, pushed = asyncio.run(run())
    assert _kinds(pushed) == [
        "ProposedUserStartedSpeakingFrame",
        "EagerTranscriptionFrame",
        "TranscriptionFrame",
        "ProposedUserStoppedSpeakingFrame",
    ]
    committed = [f for f in pushed if isinstance(f, TranscriptionFrame)][0]
    assert committed.text == "what time is it" and committed.finalized
    assert {k: svc.stats[k] for k in ("eager", "resumed", "confirmed", "empty")} == {"eager": 1, "resumed": 0, "confirmed": 1, "empty": 0}


def test_resume_withdraws_speculation_and_merges_segments():
    async def run():
        svc, pushed = _service([EndOfTurnState.COMPLETE, EndOfTurnState.COMPLETE])
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("I want to cook something")
        await asyncio.sleep(0.05)  # inside the confirmation window
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("quick tonight")
        await asyncio.sleep(0.3)
        return svc, pushed

    svc, pushed = asyncio.run(run())
    kinds = _kinds(pushed)
    assert kinds == [
        "ProposedUserStartedSpeakingFrame",
        "EagerTranscriptionFrame",
        "UserTurnResponseCancelFrame",
        "EagerTranscriptionFrame",
        "TranscriptionFrame",
        "ProposedUserStoppedSpeakingFrame",
    ]
    eagers = [f.text for f in pushed if isinstance(f, EagerTranscriptionFrame)]
    assert eagers[-1] == "I want to cook something quick tonight"
    committed = [f for f in pushed if isinstance(f, TranscriptionFrame)][0]
    assert committed.text == "I want to cook something quick tonight"
    assert svc.stats["resumed"] == 1


def test_sequential_mode_never_speculates_and_incomplete_waits_longer():
    async def run():
        svc, pushed = _service([EndOfTurnState.INCOMPLETE], eager=False)
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("so I was thinking")
        await asyncio.sleep(0.25)
        early = list(_kinds(pushed))
        await asyncio.sleep(0.3)
        return early, _kinds(pushed)

    early, final = asyncio.run(run())
    assert "TranscriptionFrame" not in early, "INCOMPLETE uses the longer window"
    assert "EagerTranscriptionFrame" not in final
    assert final[-2:] == ["TranscriptionFrame", "ProposedUserStoppedSpeakingFrame"]


def test_stale_audio_counts_agent_speech_before_turn_commit():
    turn = TurnRecord(id="t", text="x", tags=["mid_pause"], t_start=10.0, t_speech_end=13.0, t_bot_onset=13.6)
    events = [Event(11.5, "user_turn_end")]  # cut off mid-utterance
    rows = per_turn([turn], events, bot_voice=[(12.0, 12.5), (13.6, 15.0)])
    assert rows[0].stale_ms == 500.0
    s = summarize(rows)
    assert s["speculation"]["turns_with_stale_audio"] == 1


def test_speculative_tool_call_is_refused_not_executed():
    """Pipecat withdraws a speculation that reaches a tool call; the handler never runs."""
    from sva.config import load_profile
    from sva.services import build_llm

    async def run():
        llm = build_llm(load_profile(llm="local"))
        called = []

        async def handler(params):
            called.append(params)

        llm.register_function("set_reminder", handler)
        broadcasts = []

        async def broadcast_frame(cls, **kw):
            broadcasts.append(cls)

        llm.broadcast_frame = broadcast_frame
        llm._speculation_gate.begin_speculation(True)
        assert llm._speculation_gate.is_speculating
        await llm.run_function_calls(
            [FunctionCallFromLLM(function_name="set_reminder", tool_call_id="1", arguments={}, context=None)]
        )
        return called, broadcasts

    called, broadcasts = asyncio.run(run())
    assert called == []
    assert UserTurnResponseCancelFrame in broadcasts


if __name__ == "__main__":
    pytest.main([__file__, "-q"])


def test_first_chunk_cut_at_max_words_when_no_clause_mark():
    agg = FirstClauseAggregator(min_words=4, max_words=6)
    toks = ["In", " March", ", the", " weather", " in", " Lisbon", " is", " mild", " and", " pleasant", " overall", "."]
    out = asyncio.run(_collect(agg, toks))
    assert out[0] == "In March, the weather in Lisbon"
    assert out[1] == "is mild and pleasant overall."


def _early_service(verdicts):
    svc, pushed = _service(verdicts)
    svc._early = True
    return svc, pushed


def _interim(svc, text):
    from pipecat.frames.frames import InterimTranscriptionFrame

    svc._partial = text if svc._speaking else svc._partial


def test_branch_b_launches_on_the_partial_and_keeps_it_when_the_final_matches():
    async def run():
        svc, pushed = _early_service([EndOfTurnState.COMPLETE])
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        _interim(svc, "what time is it")
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        early = [f for f in pushed if isinstance(f, EagerTranscriptionFrame)]
        await svc._on_segment("What time is it?")
        await asyncio.sleep(0.3)
        return svc, pushed, early

    svc, pushed, early = asyncio.run(run())
    assert len(early) == 1 and early[0].text == "what time is it", "launched before the final"
    assert _kinds(pushed).count("EagerTranscriptionFrame") == 1, "no relaunch on a match"
    assert "UserTurnResponseCancelFrame" not in _kinds(pushed)
    assert svc.stats["early_hit"] == 1


def test_branch_b_withdraws_and_relaunches_when_the_final_differs():
    async def run():
        svc, pushed = _early_service([EndOfTurnState.COMPLETE])
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        _interim(svc, "what time is")
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("What time is it in Tokyo?")
        await asyncio.sleep(0.3)
        return svc, pushed

    svc, pushed = asyncio.run(run())
    k = _kinds(pushed)
    assert k.index("UserTurnResponseCancelFrame") > k.index("EagerTranscriptionFrame")
    eagers = [f.text for f in pushed if isinstance(f, EagerTranscriptionFrame)]
    assert eagers == ["what time is", "What time is it in Tokyo?"]
    committed = [f for f in pushed if isinstance(f, TranscriptionFrame)]
    assert committed[-1].text == "What time is it in Tokyo?"
    assert svc.stats["early_miss"] == 1
