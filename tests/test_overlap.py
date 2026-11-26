"""Milestone 3: playback gate, pause-decide-resume, stop phrases, continuers."""

import asyncio
import random
import time

import numpy as np

import sva  # noqa: F401
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.frames.frames import (
    EndFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    ProposedUserStartedSpeakingFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from sva.continuers import ContinuerBank
from sva.playback import PlaybackGate, _split
from sva.turns import STOP_PHRASES, LocalTurnService

SR = 24000


def _audio(secs: float) -> TTSAudioRawFrame:
    return TTSAudioRawFrame((np.ones(int(SR * secs), np.int16) * 1000).tobytes(), SR, 1, context_id="c1")


def _gate():
    gate = PlaybackGate(lead_secs=0.04, chunk_ms=20)
    out: list[tuple[float, object]] = []

    async def push_frame(frame, direction=FrameDirection.DOWNSTREAM):
        out.append((time.perf_counter(), frame))

    gate.push_frame = push_frame
    return gate, out


def _feed(gate, *frames):
    for f in frames:
        if isinstance(f, OutputAudioRawFrame):
            gate._queue.extend(_split(f, gate._chunk_ms))
        else:
            gate._queue.append(f)
    gate._wake.set()


def _audio_secs(out) -> float:
    return sum(len(f.audio) / (SR * 2) for _, f in out if isinstance(f, OutputAudioRawFrame))


def test_gate_releases_at_real_time_pace_with_text_after_its_audio():
    async def run():
        gate, out = _gate()
        task = asyncio.ensure_future(gate._release_loop())
        t0 = time.perf_counter()
        _feed(gate, _audio(0.3), TTSTextFrame("hello there.", "sentence"), EndFrame())
        await asyncio.wait_for(task, 2)
        return t0, out

    t0, out = asyncio.run(run())
    kinds = [type(f).__name__ for _, f in out]
    assert kinds[-2:] == ["TTSTextFrame", "EndFrame"], "text and end follow all of the audio"
    assert kinds.count("TTSAudioRawFrame") == 15  # 300 ms in 20 ms pieces
    # Real-time pace: the last chunk is released no earlier than duration - lead - one chunk.
    last_audio = max(t for t, f in out if isinstance(f, TTSAudioRawFrame))
    assert last_audio - t0 >= 0.3 - 0.04 - 0.02 - 0.01


def test_pause_holds_within_lead_then_resume_plays_the_rest():
    async def run():
        gate, out = _gate()
        task = asyncio.ensure_future(gate._release_loop())
        _feed(gate, _audio(0.5))
        await asyncio.sleep(0.15)
        gate.pause()
        t_pause = time.perf_counter()
        released_at_pause = _audio_secs(out)
        await asyncio.sleep(0.3)
        held = _audio_secs(out)
        assert gate.reply_active and gate.paused
        gate.resume()
        _feed(gate, EndFrame())
        await asyncio.wait_for(task, 2)
        return out, t_pause, released_at_pause, held

    out, t_pause, at_pause, held = asyncio.run(run())
    # Nothing new while paused: only what was already inside the lead.
    assert held - at_pause <= 0.02 + 1e-9
    assert _audio_secs(out) == 0.5, "resume plays every remaining sample, none lost or repeated"
    after = [t for t, f in out if isinstance(f, TTSAudioRawFrame) and t > t_pause + 0.25]
    assert after, "audio resumed after the pause"


def test_flush_and_interruption_drop_the_reply_but_not_the_end_frame():
    async def run():
        gate, out = _gate()
        task = asyncio.ensure_future(gate._release_loop())
        _feed(gate, _audio(0.5), TTSTextFrame("never heard.", "sentence"))
        await asyncio.sleep(0.1)
        gate.pause()
        gate.flush()
        _feed(gate, EndFrame())
        await asyncio.wait_for(task, 2)
        return out, gate

    out, gate = asyncio.run(run())
    assert not any(isinstance(f, TTSTextFrame) for _, f in out), "unplayed text never reaches the context"
    assert isinstance(out[-1][1], EndFrame)
    assert _audio_secs(out) < 0.2
    assert [a for _, a in gate.actions] == ["pause", "flush"]


def test_text_of_audio_already_played_passes_while_paused():
    async def run():
        gate, out = _gate()
        task = asyncio.ensure_future(gate._release_loop())
        _feed(gate, _audio(0.06), TTSTextFrame("heard it.", "sentence"), _audio(0.3), TTSTextFrame("not heard.", "sentence"))
        await asyncio.sleep(0.12)  # first sentence fully released
        gate.pause()
        await asyncio.sleep(0.1)
        gate.flush()
        _feed(gate, EndFrame())
        await asyncio.wait_for(task, 2)
        return out

    texts = [f.text for _, f in asyncio.run(run()) if isinstance(f, TTSTextFrame)]
    assert texts == ["heard it."]


def test_interruption_frame_clears_the_gate():
    async def run():
        gate, out = _gate()
        gate._queue.extend(_split(_audio(0.5), 20))
        gate._paused = True
        sent = []

        async def push_frame(frame, direction=FrameDirection.DOWNSTREAM):
            sent.append(frame)

        gate.push_frame = push_frame
        await gate.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        return gate, sent

    async def noop(*a, **k):
        return None

    PlaybackGate.__mro__[1].process_frame, orig = noop, PlaybackGate.__mro__[1].process_frame
    try:
        gate, sent = asyncio.run(run())
    finally:
        PlaybackGate.__mro__[1].process_frame = orig
    assert not gate._queue and not gate.paused
    assert isinstance(sent[0], InterruptionFrame)


def test_continuer_refused_during_a_reply_and_cancellable():
    async def run():
        gate, out = _gate()
        task = asyncio.ensure_future(gate._release_loop())
        clip = np.ones(int(SR * 0.4), np.int16) * 500
        _feed(gate, _audio(0.2))
        assert not gate.play_continuer(clip, SR), "never over a reply"
        await asyncio.sleep(0.3)
        assert gate.play_continuer(clip, SR)
        await asyncio.sleep(0.1)
        gate.cancel_continuer()
        await asyncio.sleep(0.3)
        _feed(gate, EndFrame())
        await asyncio.wait_for(task, 2)
        return out

    out = asyncio.run(run())
    side = [f for _, f in out if type(f) is OutputAudioRawFrame]
    assert 0 < sum(len(f.audio) for f in side) / (SR * 2) < 0.2, "cancelled within about one lead"


# -- turn service decisions --------------------------------------------------


class _Analyzer:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.cleared = 0

    def set_sample_rate(self, sr):
        pass

    def append_audio(self, buf, speaking):
        return EndOfTurnState.INCOMPLETE

    def update_vad_start_secs(self, s):
        pass

    def clear(self):
        self.cleared += 1

    async def analyze_end_of_turn(self):
        return self.verdicts.pop(0), None

    async def cleanup(self):
        pass


class _Playback:
    """Stands in for PlaybackGate: records calls, reply 'playing' until flushed."""

    def __init__(self, active=True):
        self.reply_active = active
        self.paused = False
        self.calls = []
        self.continuer_playing = False

    def pause(self):
        self.paused = True
        self.calls.append("pause")

    def resume(self):
        self.paused = False
        self.calls.append("resume")

    def flush(self):
        self.reply_active = False
        self.calls.append("flush")

    def play_continuer(self, pcm, sr):
        self.calls.append("continuer")
        return True

    def cancel_continuer(self):
        self.calls.append("cancel_continuer")


def _service(verdicts, playback, **kw):
    svc = LocalTurnService(turn_analyzer=_Analyzer(verdicts), confirm_secs=0.15, incomplete_secs=0.6,
                           transcript_timeout_secs=1.0, playback=playback, barge_secs=0.1, **kw)
    pushed = []

    async def push_frame(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    async def broadcast_frame(cls, **k):
        pushed.append(cls(**k))

    async def broadcast_interruption():
        pushed.append(InterruptionFrame())

    async def cancel_task(t, timeout=None):
        t.cancel()

    svc.push_frame = push_frame
    svc.broadcast_frame = broadcast_frame
    svc.broadcast_interruption = broadcast_interruption
    svc.create_task = lambda coro, name=None: asyncio.ensure_future(coro)
    svc.cancel_task = cancel_task
    return svc, pushed


def test_short_overlap_resumes_and_its_transcript_opens_no_turn():
    from pipecat.frames.frames import TranscriptionFrame

    async def run():
        pb = _Playback()
        svc, pushed = _service([], pb)
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await asyncio.sleep(0.03)  # "mm-hm" is shorter than barge_secs
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        # The STT's transcript of the backchannel arrives later, through process_frame.
        base = LocalTurnService.__mro__[1].process_frame

        async def noop(*a, **k):
            return None

        LocalTurnService.__mro__[1].process_frame = noop
        try:
            await svc.process_frame(TranscriptionFrame("Mm-hmm.", "", "t"), FrameDirection.DOWNSTREAM)
        finally:
            LocalTurnService.__mro__[1].process_frame = base
        await asyncio.sleep(0.2)
        return svc, pb, pushed

    svc, pb, pushed = asyncio.run(run())
    assert pb.calls == ["pause", "resume"]
    assert not any(isinstance(f, (ProposedUserStartedSpeakingFrame, InterruptionFrame, TranscriptionFrame))
                   for f in pushed)
    assert svc.stats["resumed_playback"] == 1 and svc.stats["dropped_overlap_transcripts"] == 1
    assert svc._analyzer.cleared == 1, "backchannel audio must not count toward the next turn"
    assert not svc._turn_open


def test_long_overlap_is_a_barge_in_that_opens_the_users_turn():
    async def run():
        pb = _Playback()
        svc, pushed = _service([EndOfTurnState.COMPLETE], pb)
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await asyncio.sleep(0.2)  # still talking past barge_secs
        return svc, pb, pushed

    svc, pb, pushed = asyncio.run(run())
    assert pb.calls == ["pause", "flush"]
    assert any(isinstance(f, ProposedUserStartedSpeakingFrame) for f in pushed)
    assert svc._turn_open and svc.stats["barge_ins"] == 1


def test_stop_phrase_interrupts_even_when_short():
    async def run():
        pb = _Playback()
        svc, pushed = _service([], pb)
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_overlap_transcript("Wait.")
        return svc, pb, pushed

    svc, pb, pushed = asyncio.run(run())
    assert pb.calls == ["pause", "resume", "flush"]
    assert any(isinstance(f, InterruptionFrame) for f in pushed)
    assert not any(isinstance(f, ProposedUserStartedSpeakingFrame) for f in pushed), "no user turn for 'wait'"


def test_stop_phrases():
    for t in ["Wait.", "stop", "Hold on, what?", "hang on", "صبر کن", "وایسا!"]:
        assert STOP_PHRASES.search(t), t
    for t in ["waiting for the bus", "I stopped by", "Okay", "mm-hmm", "یه چیزی"]:
        assert not STOP_PHRASES.search(t), t


def test_continuer_on_incomplete_pause_with_refractory():
    bank = ContinuerBank([np.ones(100, np.int16)] * 3, SR)

    async def run():
        pb = _Playback(active=False)
        svc, pushed = _service([EndOfTurnState.INCOMPLETE, EndOfTurnState.INCOMPLETE], pb,
                               continuers=bank, continuer_after_secs=0.05, continuer_min_speech_secs=0.1,
                               continuer_refractory_secs=60)
        svc._eager = False
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await asyncio.sleep(0.15)
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await asyncio.sleep(0.1)  # pause long enough: continuer
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await asyncio.sleep(0.15)
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await asyncio.sleep(0.1)  # second pause inside the refractory period: none
        return svc, pb

    svc, pb = asyncio.run(run())
    assert pb.calls.count("continuer") == 1
    assert svc.stats["continuers"] == 1


def test_no_continuer_when_the_turn_looks_complete():
    bank = ContinuerBank([np.ones(100, np.int16)], SR)

    async def run():
        pb = _Playback(active=False)
        svc, _ = _service([EndOfTurnState.COMPLETE], pb, continuers=bank, continuer_after_secs=0.05,
                          continuer_min_speech_secs=0.1)
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await asyncio.sleep(0.15)
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await asyncio.sleep(0.12)
        return pb

    assert "continuer" not in asyncio.run(run()).calls


def test_continuer_bank_never_repeats_back_to_back():
    bank = ContinuerBank([np.zeros(1, np.int16), np.ones(1, np.int16), np.full(1, 2, np.int16)], SR)
    rng = random.Random(1)
    picks = [int(bank.pick(rng)[0][0]) for _ in range(30)]
    assert all(a != b for a, b in zip(picks, picks[1:]))


def _in_frame(level: float, secs: float = 0.02):
    from pipecat.frames.frames import InputAudioRawFrame

    n = int(16000 * secs)
    x = (np.random.default_rng(0).standard_normal(n) * level * 32767).clip(-32767, 32767).astype(np.int16)
    return InputAudioRawFrame(x.tobytes(), 16000, 1)


def test_energy_onset_pauses_before_the_vad_and_resumes_if_it_never_confirms():
    async def run():
        pb = _Playback()
        svc, _ = _service([], pb)
        for _ in range(40):  # room tone: learn the noise floor
            await svc._watch_onset(_in_frame(0.001))
        assert pb.calls == []
        for _ in range(3):  # 60 ms of a loud click
            await svc._watch_onset(_in_frame(0.2))
        paused = list(pb.calls)
        await asyncio.sleep(0.5)  # the VAD never reports speech
        return paused, pb.calls

    paused, calls = asyncio.run(run())
    assert paused == ["pause"]
    assert calls == ["pause", "resume"]


def test_no_energy_pause_when_no_reply_is_playing():
    async def run():
        pb = _Playback(active=False)
        svc, _ = _service([], pb)
        for _ in range(40):
            await svc._watch_onset(_in_frame(0.001))
        for _ in range(5):
            await svc._watch_onset(_in_frame(0.2))
        return pb.calls

    assert asyncio.run(run()) == []


def test_barge_turn_that_is_only_a_backchannel_gets_no_reply():
    from pipecat.frames.frames import TranscriptionFrame

    async def run():
        pb = _Playback()
        svc, pushed = _service([EndOfTurnState.COMPLETE], pb)
        await svc._on_speech_start(VADUserStartedSpeakingFrame(start_secs=0.2))
        await asyncio.sleep(0.2)  # long enough to be judged a barge-in
        await svc._on_speech_stop(VADUserStoppedSpeakingFrame(stop_secs=0.0))
        await svc._on_segment("Mm-hmm.")
        await asyncio.sleep(0.3)
        return svc, pushed

    svc, pushed = asyncio.run(run())
    assert not [f for f in pushed if isinstance(f, TranscriptionFrame) and f.text], "nothing for the LLM"
    assert svc.stats["suppressed_barge_turns"] == 1


def test_is_bare():
    from sva.turns import is_bare

    for t in ["Mm-hmm.", "Uh-huh.", "Yeah.", "Hold on.", "M. M. Hems.", "Yaffin"]:
        assert is_bare(t), t
    for t in ["No.", "What?", "Sorry, can you give me the short version?", "Tell me more"]:
        assert not is_bare(t), t


# -- milestone 4: audio-level speculation -------------------------------------


def test_held_reply_waits_for_confirmation_then_plays_text_after_audio():
    from pipecat.frames.frames import UserStoppedSpeakingFrame

    async def run():
        gate, out = _gate()
        task = asyncio.ensure_future(gate._release_loop())
        gate.hold()
        _feed(gate, _audio(0.1), TTSTextFrame("held.", "sentence"))
        await asyncio.sleep(0.15)
        nothing = list(out)
        assert not gate.reply_active, "a held speculation is not a playing reply"
        base = PlaybackGate.__mro__[1].process_frame

        async def noop(*a, **k):
            return None

        PlaybackGate.__mro__[1].process_frame = noop
        try:
            sent = []
            orig = gate.push_frame

            async def push(frame, direction=FrameDirection.DOWNSTREAM):
                if isinstance(frame, UserStoppedSpeakingFrame):
                    sent.append(frame)
                else:
                    await orig(frame, direction)

            gate.push_frame = push
            await gate.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        finally:
            PlaybackGate.__mro__[1].process_frame = base
        _feed(gate, EndFrame())
        await asyncio.wait_for(task, 2)
        return nothing, out

    nothing, out = asyncio.run(run())
    assert nothing == [], "nothing of a held reply leaves before confirmation"
    kinds = [type(f).__name__ for _, f in out]
    assert kinds[:5] == ["TTSAudioRawFrame"] * 5 and "TTSTextFrame" in kinds


def test_withdrawn_speculation_drops_held_and_in_flight_frames():
    from pipecat.frames.frames import UserTurnResponseCancelFrame

    async def run():
        gate, out = _gate()
        task = asyncio.ensure_future(gate._release_loop())
        gate.hold()
        _feed(gate, _audio(0.1))
        late = _audio(0.1)  # created before the cancel, still on its way to the gate
        base = PlaybackGate.__mro__[1].process_frame

        async def noop(*a, **k):
            return None

        PlaybackGate.__mro__[1].process_frame = noop
        try:
            await gate.process_frame(UserTurnResponseCancelFrame(), FrameDirection.DOWNSTREAM)
            await gate.process_frame(late, FrameDirection.DOWNSTREAM)
            fresh = _audio(0.04)  # the next reply, created after the cancel
            await gate.process_frame(fresh, FrameDirection.DOWNSTREAM)
            await gate.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        finally:
            PlaybackGate.__mro__[1].process_frame = base
        await asyncio.wait_for(task, 2)
        return gate, out

    gate, out = asyncio.run(run())
    played = _audio_secs(out)
    assert abs(played - 0.04) < 1e-6, f"only the new reply plays, got {played}"
    assert not gate.holding


def test_relay_turns_a_withdrawal_into_a_downstream_stop_and_drops_stragglers():
    from pipecat.frames.frames import LLMFullResponseStartFrame, LLMTextFrame, UserTurnResponseCancelFrame

    from sva.speculation import SpeculationRelay

    async def run():
        relay = SpeculationRelay()
        sent = []

        async def push(frame, direction=FrameDirection.DOWNSTREAM):
            sent.append((frame, direction))

        relay.push_frame = push
        base = SpeculationRelay.__mro__[1].process_frame

        async def noop(*a, **k):
            return None

        SpeculationRelay.__mro__[1].process_frame = noop
        try:
            old_start, old_text = LLMFullResponseStartFrame(), LLMTextFrame("stale")
            await relay.process_frame(UserTurnResponseCancelFrame(), FrameDirection.DOWNSTREAM)
            await relay.process_frame(old_start, FrameDirection.DOWNSTREAM)  # overtaken by the cancel
            await relay.process_frame(old_text, FrameDirection.DOWNSTREAM)
            new_start, new_text = LLMFullResponseStartFrame(), LLMTextFrame("fresh")
            await relay.process_frame(new_start, FrameDirection.DOWNSTREAM)
            await relay.process_frame(new_text, FrameDirection.DOWNSTREAM)
        finally:
            SpeculationRelay.__mro__[1].process_frame = base
        return relay, sent

    relay, sent = asyncio.run(run())
    kinds = [type(f).__name__ for f, _ in sent]
    assert kinds == ["UserTurnResponseCancelFrame", "InterruptionFrame", "LLMFullResponseStartFrame", "LLMTextFrame"]
    assert sent[-1][0].text == "fresh" and relay.dropped == 2
    assert all(d == FrameDirection.DOWNSTREAM for _, d in sent)


def test_pass_through_gate_still_tracks_speculation_for_the_tool_gate():
    from pipecat.frames.frames import LLMFullResponseStartFrame, LLMTextFrame, UserStoppedSpeakingFrame

    from sva.speculation import PassThroughSpeculationGate

    g = PassThroughSpeculationGate()
    g.begin_speculation(True)
    assert g.is_speculating
    for f in (LLMFullResponseStartFrame(), LLMTextFrame("hi")):
        assert g.process(f, FrameDirection.DOWNSTREAM) == [(f, FrameDirection.DOWNSTREAM)]
    g.process(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert not g.is_speculating
