"""Milestone 6: tutoring goals, persistence, commit gate, zero added latency, report."""

import asyncio
import time

import sva  # noqa: F401
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    LLMContextFrame,
    TranscriptionFrame,
    TTSUpdateSettingsFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from sva.tutor.detect import detect
from sva.tutor.lane import PolicyInjector, TutorState, TutorTap, with_policy
from sva.tutor.profile import Op, TutorProfile, policy_text
from sva.tutor.report import build_report, render_md, vote_corrections


def _ops(text):
    return [(o.field, o.value, o.scope) for o in detect(text)]


def test_detects_explicit_goals_in_english_and_persian():
    assert ("goal", "tutoring", "durable") in _ops("Can you help me improve my English?")
    assert ("correction", "recast", "durable") in _ops("Can you help me improve my English?")
    assert set(_ops("Just chat today, don't correct me.")) == {("goal", "chat", "session"), ("correction", "off", "session")}
    assert _ops("Please speak slower.") == [("speech_rate", "slow", "session")]
    assert ("correction", "recast", "durable") in _ops("From now on, correct my mistakes.")
    assert _ops("I'm a beginner.") == [("cefr", "A2", "durable")]
    assert ("goal", "tutoring", "durable") in _ops("می‌خوام انگلیسی‌ام رو تقویت کنم")
    assert ("correction", "off", "session") in _ops("امروز تصحیح نکن")
    assert ("speech_rate", "slow", "session") in _ops("لطفاً آروم‌تر حرف بزن")
    assert ("scaffold_language", "fa", "session") in _ops("Can you explain that in Farsi?")


def test_ordinary_sentences_change_nothing():
    for t in ["What's the weather like in Lisbon?", "I stopped practising piano last year.",
              "My English teacher was strict.", "Correct, that's what I meant.", "Talk about something slower-paced."]:
        assert _ops(t) == [], (t, _ops(t))


def test_profile_ops_append_pass_update_and_session_scope():
    p = TutorProfile()
    assert [r["op"] for r in p.apply([Op("goal", "tutoring")])] == ["append"]
    assert [r["op"] for r in p.apply([Op("goal", "tutoring")])] == ["pass"]
    p.apply([Op("correction", "recast")])
    p.apply([Op("correction", "off", scope="session")])  # "don't correct me today"
    assert p.get("correction") == "off"
    p.end_session()
    assert p.get("correction") == "recast", "the durable choice returns next session"
    assert [r["op"] for r in p.apply([Op("correction", "off")])] == ["update"]
    assert not p.apply([Op("goal", "pirate")]), "closed schema: unknown values are refused"


def test_profile_persists_across_sessions(tmp_path):
    path = tmp_path / "p.json"
    p = TutorProfile()
    p.apply([Op("goal", "tutoring"), Op("cefr", "B1"), Op("speech_rate", "slow", scope="session")])
    p.save(path)
    q = TutorProfile.load(path)
    assert q.get("goal") == "tutoring" and q.get("cefr") == "B1"
    assert q.get("speech_rate") == "normal", "session settings are not saved"


def test_policy_is_reinjected_every_turn_without_touching_history():
    state = TutorState(profile=TutorProfile())
    state.profile.apply([Op("goal", "tutoring"), Op("correction", "recast")])
    inj = PolicyInjector(state)
    sent = []

    async def push(frame, direction=FrameDirection.DOWNSTREAM):
        sent.append(frame)

    inj.push_frame = push
    base = PolicyInjector.__mro__[1].process_frame

    async def noop(*a, **k):
        return None

    ctx = LLMContext(messages=[])

    async def run():
        PolicyInjector.__mro__[1].process_frame = noop
        try:
            for i in range(30):  # a 30-turn session
                ctx.add_message({"role": "user", "content": f"turn {i}"})
                await inj.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)
                ctx.add_message({"role": "assistant", "content": f"reply {i}"})
        finally:
            PolicyInjector.__mro__[1].process_frame = base

    asyncio.run(run())
    assert len(sent) == 30
    for i, f in enumerate(sent):
        notes = [m for m in f.context.messages if m.get("role") == "system" and "[Tutor mode]" in m["content"]]
        assert len(notes) == 1, f"turn {i}: exactly one fresh note, never accumulated"
        assert f.context.messages[-1]["content"] == f"turn {i}" and f.context.messages[-2] is notes[0]
    assert not any("[Tutor mode]" in str(m.get("content")) for m in ctx.messages), "stored history untouched"
    # Zero added latency: the injection is a list copy, far below a millisecond.
    assert state.stats["inject_us_max"] < 2000


def test_plain_chat_gets_no_note():
    ctx = LLMContext(messages=[{"role": "user", "content": "hi"}])
    assert policy_text(TutorProfile().effective()) is None
    assert len(with_policy(ctx, "x").messages) == 2 and len(ctx.messages) == 1


def _tap(profile=None, **kw):
    state = TutorState(profile=profile or TutorProfile())
    tap = TutorTap(state, persist=False, **kw)
    sent = []

    async def push(frame, direction=FrameDirection.DOWNSTREAM):
        sent.append(frame)

    tap.push_frame = push
    return tap, state, sent


async def _feed(tap, *frames):
    base = TutorTap.__mro__[1].process_frame

    async def noop(*a, **k):
        return None

    TutorTap.__mro__[1].process_frame = noop
    try:
        for f in frames:
            await tap.process_frame(f, FrameDirection.DOWNSTREAM)
    finally:
        TutorTap.__mro__[1].process_frame = base


def _tf(text):
    return TranscriptionFrame(text, "", "t", None, finalized=True)


def _ef(text):
    return EagerTranscriptionFrame(text, "", "t", None)


def test_commit_gate_relaunches_a_reply_drafted_under_the_old_mode():
    tap, state, sent = _tap()
    # The speculation launched on a partial without the request; the final has it.
    asyncio.run(_feed(tap, _ef("so tell me about lisbon"), _tf("So tell me about Lisbon, and please correct my mistakes.")))
    kinds = [type(f).__name__ for f in sent]
    assert kinds == ["EagerTranscriptionFrame", "UserTurnResponseCancelFrame", "EagerTranscriptionFrame", "TranscriptionFrame"]
    assert state.profile.get("goal") == "tutoring" and state.stats["gate_relaunches"] == 1


def test_no_relaunch_when_the_mode_is_unchanged():
    tap, state, sent = _tap()
    asyncio.run(_feed(tap, _ef("Help me improve my English."), _tf("Help me improve my English.")))
    assert [type(f).__name__ for f in sent] == ["EagerTranscriptionFrame", "TranscriptionFrame"]
    assert state.profile.get("goal") == "tutoring", "applied at commit"


def test_withdrawn_speculation_never_changes_the_profile():
    tap, state, sent = _tap()
    asyncio.run(_feed(tap, _ef("help me improve my English"), UserTurnResponseCancelFrame()))
    assert state.profile.get("goal") == "chat" and state.pending == []
    assert state.stats["pending_dropped"] == 1


def test_speculative_reply_is_drafted_under_the_pending_mode():
    tap, state, _ = _tap()
    asyncio.run(_feed(tap, _ef("Can you help me improve my English?")))
    assert state.policy(speculative=True) is not None, "the draft already follows the request"
    assert state.policy(speculative=False) is None, "but nothing is stored before commit"


def test_slower_sets_the_tts_rate_and_tutoring_widens_the_window():
    from pipecat.services.piper.tts import PiperTTSService

    class _Turns:
        _confirm_secs = 1.2

    tts = PiperTTSService.__new__(PiperTTSService)
    turns = _Turns()
    tap, state, sent = _tap(tts=tts, turn_service=turns)
    asyncio.run(_feed(tap, _tf("Help me improve my English, and please speak slower.")))
    rate = [f for f in sent if isinstance(f, TTSUpdateSettingsFrame)]
    assert rate and rate[0].delta.length_scale > 1.0
    assert turns._confirm_secs > 1.2, "learners get a longer end-of-turn window"
    assert state.verbatim[-1]["text"].startswith("Help me improve")


def test_grammar_vote_keeps_majority_and_never_corrects_unsaid_words():
    answers = iter([
        '[{"wrong": "I go to the market", "right": "I went to the market"}, {"wrong": "buyed", "right": "bought"}]',
        '[{"wrong": "buyed", "right": "bought"}, {"wrong": "apples", "right": "some apples"}]',
        '[{"wrong": "buyed", "right": "bought"}, {"wrong": "I go to the market", "right": "I went to the market"},'
        ' {"wrong": "groceries", "right": "food"}]',
    ])
    got = vote_corrections("Yesterday I go to the market and buyed apples.", lambda p, t: next(answers), votes=3)
    pairs = {(c["wrong"], c["right"]) for c in got}
    assert pairs == {("buyed", "bought"), ("I go to the market", "I went to the market")}


def test_report_tracks_drift_and_recurring_errors():
    p = TutorProfile()
    p.apply([Op("goal", "tutoring"), Op("correction", "recast")])
    p.recurring_errors = [{"wrong": "buyed", "right": "bought", "count": 1}]
    verbatim = [{"text": "I buyed a book.", "goal": "tutoring"}]
    replies = ["Oh, you bought a book? What is it about?",
               "That sounds like a really long and complicated story with many different characters and places in it."]
    r = build_report(p, verbatim, replies, ask=lambda pr, t: '[{"wrong": "buyed", "right": "bought"}]')
    assert r["recurring_errors"][0]["count"] == 2
    assert r["drift"][0]["within_15"] and not r["drift"][1]["within_15"]
    assert "not run" in r["pronunciation"]
    md = render_md(r)
    assert "bought" in md and "Keeps coming back" in md


def test_vote_groups_differently_phrased_spans_and_ignores_flips():
    answers = iter([
        '[{"wrong": "don\'t like", "right": "doesn\'t like"}]',
        '```json\n[{"wrong": "don\'t", "right": "doesn\'t"}, {"wrong": "eats", "right": "eat"}]\n```',
        '["My friend doesn\'t like cooking."]',  # a whole-sentence rewrite: no vote
        '[{"wrong": "don\'t", "right": "does not"}]',
        '[{"wrong": "went", "right": "go"}]',  # a flip of a word the learner did not say
    ])
    got = vote_corrections("My friend don't like cooking, so we eats outside.", lambda p, t: next(answers), votes=5)
    assert len(got) == 1 and got[0]["wrong"] == "don't" and got[0]["votes"] == 3
    assert got[0]["right"] in ("doesn't", "doesn't like", "does not")
