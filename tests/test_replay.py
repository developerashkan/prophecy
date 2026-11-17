import numpy as np

from sva.replay import AUDIBLE, SimulatedUser, Tape, Utterance

SR = 16000
N = SR // 50  # 20 ms


def _utt(i, secs=0.5):
    pcm = np.full(int(secs * SR), 2000, np.int16)
    return Utterance(id=f"u{i}", text=f"utt {i}", pcm=pcm, speech_end_s=secs)


def _drive(user, t0, t1, step=0.02):
    t = t0
    out = []
    while t < t1:
        out.append((t, user.next_chunk(t, N)))
        t += step
    return t, out


def test_lead_in_then_plays_first_utterance():
    user = SimulatedUser([_utt(0)], SR, lead_in=0.1)
    _, chunks = _drive(user, 0.0, 0.7)
    loud = [t for t, c in chunks if c.any()]
    assert loud and abs(loud[0] - 0.1) < 0.03
    assert len(user.turns) == 1
    assert abs(user.turns[0].t_speech_end - (user.turns[0].t_start + 0.5)) < 1e-9


def test_waits_for_bot_reply_then_gap_before_next():
    user = SimulatedUser([_utt(0), _utt(1)], SR, lead_in=0.0, response_gap=0.5, reply_timeout=30)
    _drive(user, 0.0, 1.0)
    assert len(user.turns) == 1
    # bot answers at 1.0 s for 0.4 s
    user.on_bot_audio(1.0, np.full(int(0.4 * SR), 5000, np.int16), SR)
    assert abs(user.turns[0].t_bot_onset - 1.0) < 1e-6
    _, chunks = _drive(user, 1.0, 1.85)
    assert len(user.turns) == 1, "must wait response_gap after the bot goes quiet"
    _drive(user, 1.9, 2.0)
    assert len(user.turns) == 2


def test_onset_is_first_audible_sample_and_ignores_silence():
    user = SimulatedUser([_utt(0)], SR, lead_in=0.0)
    _drive(user, 0.0, 0.6)
    user.on_bot_audio(0.7, np.zeros(480, np.int16), SR)  # auto-silence frame
    assert user.turns[0].t_bot_onset is None
    pcm = np.zeros(480, np.int16)
    pcm[160:] = AUDIBLE * 10  # audible from 10 ms into the chunk
    user.on_bot_audio(0.8, pcm, SR)
    assert abs(user.turns[0].t_bot_onset - 0.81) < 1e-6


def test_timeout_moves_on_and_finishes():
    user = SimulatedUser([_utt(0), _utt(1)], SR, lead_in=0.0, reply_timeout=1.0, tail=0.2)
    _drive(user, 0.0, 3.5)
    assert user.turns[0].timed_out
    assert len(user.turns) == 2
    assert user.turns[1].timed_out
    assert user.done.is_set()


def test_tape_render_places_audio_on_wall_clock():
    tape = Tape(SR)
    tape.add(1.0, np.full(160, 7, np.int16))
    out = tape.render(0.5, SR, 1.0)
    assert out[int(0.5 * SR)] == 7 and out[int(0.5 * SR) - 1] == 0
