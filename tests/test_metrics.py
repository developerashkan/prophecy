import numpy as np

from sva.metrics import gaps_from_stereo, per_turn, percentile, summarize
from sva.probe import Event
from sva.replay import TurnRecord


def test_percentile_nearest_rank():
    vals = list(range(1, 101))
    assert percentile(vals, 50) == 50
    assert percentile(vals, 95) == 95
    assert percentile(vals, 99) == 99
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None
    assert percentile([None, 3, None], 50) == 3


def _turn(i, start, speech_end, onset):
    return TurnRecord(id=f"t{i}", text="x", tags=["clean"], t_start=start, t_speech_end=speech_end, t_bot_onset=onset)


def test_per_turn_breakdown_adds_up():
    turns = [_turn(0, 10.0, 12.0, 13.2), _turn(1, 20.0, 21.0, 22.5)]
    events = [
        Event(12.3, "transcript", "hello there"),
        Event(12.4, "user_turn_end"),
        Event(12.9, "llm_text"),
        Event(13.1, "tts_audio"),
        Event(21.2, "transcript", "second"),
        Event(21.3, "user_turn_end"),
        Event(21.9, "llm_text"),
        Event(22.4, "tts_audio"),
    ]
    rows = per_turn(turns, events)
    r = rows[0]
    assert r.v2v_ms == 1200.0
    assert r.endpoint_ms == 400.0
    assert r.llm_ttft_ms == 500.0
    assert r.tts_ttfa_ms == 200.0
    assert r.playout_ms == 100.0
    assert round(r.endpoint_ms + r.llm_ttft_ms + r.tts_ttfa_ms + r.playout_ms) == round(r.v2v_ms)
    assert r.transcript == "hello there"
    assert rows[1].v2v_ms == 1500.0 and rows[1].transcript == "second"
    assert not any(x.cut_off or x.timed_out for x in rows)


def test_false_cutoff_and_timeout_flags():
    turns = [_turn(0, 10.0, 13.0, None)]
    events = [Event(11.5, "user_turn_end")]  # committed mid-utterance
    (r,) = per_turn(turns, events)
    assert r.cut_off
    assert r.timed_out
    s = summarize([r])
    assert s["false_cutoffs"] == 1 and s["timeouts"] == 1


def test_gaps_from_stereo_finds_response_gap():
    sr = 16000
    n = sr * 6
    stereo = np.zeros((n, 2), np.int16)
    rng = np.random.default_rng(0)
    # user speaks 0.5–2.0 s, agent answers 2.8–4.0 s → gap 800 ms
    stereo[int(0.5 * sr) : int(2.0 * sr), 0] = (rng.standard_normal(int(1.5 * sr)) * 3000).astype(np.int16)
    stereo[int(2.8 * sr) : int(4.0 * sr), 1] = (rng.standard_normal(int(1.2 * sr)) * 3000).astype(np.int16)
    gaps = gaps_from_stereo(stereo, sr)
    assert len(gaps) == 1
    assert abs(gaps[0] - 800) <= 20


def test_gaps_ignore_short_user_pause():
    sr = 16000
    stereo = np.zeros((sr * 6, 2), np.int16)
    rng = np.random.default_rng(1)
    loud = lambda secs: (rng.standard_normal(int(secs * sr)) * 3000).astype(np.int16)  # noqa: E731
    stereo[int(0.5 * sr) : int(1.5 * sr), 0] = loud(1.0)
    # 300 ms mid-utterance pause is shorter than min_silence_ms, so not an end
    stereo[int(1.8 * sr) : int(2.5 * sr), 0] = loud(0.7)
    stereo[int(3.0 * sr) : int(4.0 * sr), 1] = loud(1.0)
    gaps = gaps_from_stereo(stereo, sr)
    assert len(gaps) == 1 and abs(gaps[0] - 500) <= 20
