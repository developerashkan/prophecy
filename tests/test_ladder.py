"""Milestone 5: latency-triggered LLM fallback, breaker and offline notice."""

import asyncio
import time

import sva  # noqa: F401
from openai.types.chat import ChatCompletionChunk

from sva.ladder import OFFLINE_NOTICE, FailoverLLMService, _RaceStream


def _chunk(text):
    return ChatCompletionChunk(id="x", created=0, model="m", object="chat.completion.chunk",
                               choices=[{"index": 0, "delta": {"content": text}, "finish_reason": None}])


class _Stream:
    def __init__(self, words, delay):
        self.words, self.delay, self.closed = words, delay, False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        # A role-only chunk comes at once, as llama.cpp sends it; the race
        # must not count it as a token.
        yield ChatCompletionChunk(id="x", created=0, model="m", object="chat.completion.chunk",
                                  choices=[{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
        await asyncio.sleep(self.delay)  # time to first token
        for w in self.words:
            yield _chunk(w)

    async def close(self):
        self.closed = True


class _Client:
    """Fake AsyncOpenAI: create() returns a stream with a set first-token delay, or raises."""

    def __init__(self, name, delay=0.0, error=None):
        self.name, self.delay, self.error, self.calls, self.cancelled = name, delay, error, 0, 0
        outer = self

        class _Completions:
            async def create(self, **params):
                outer.calls += 1
                outer.last_model = params.get("model")
                if outer.error:
                    raise outer.error
                if not params.get("stream", True):
                    outer.warm_params = params
                    return None
                return _Stream([f"{outer.name}-a ", f"{outer.name}-b"], outer.delay)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def _service(primary, local, deadline=0.1, trip_after=2, cooldown=60.0):
    svc = FailoverLLMService.__new__(FailoverLLMService)  # skip Pipecat wiring; only the race is tested
    svc.primary_client, svc.local_client = primary, local
    svc.local_model = "local"
    svc._name = "FailoverLLMService#test"
    svc.deadline_secs, svc.trip_after, svc.cooldown_secs = deadline, trip_after, cooldown
    svc._losses, svc._opened_at, svc._notified = 0, None, False
    from sva.ladder import LadderStats

    svc.stats = LadderStats()
    svc.warm_local, svc._warm_task = True, None
    return svc


async def _drain(svc):
    out = []
    async for c in _RaceStream(svc, {"model": "cloud-model", "messages": []}):
        out.append(c.choices[0].delta.content or "")
    return "".join(out)


def test_fast_primary_streams_alone():
    p, l = _Client("cloud", delay=0.01), _Client("local", delay=0.0)
    svc = _service(p, l)
    text = asyncio.run(_drain(svc))
    assert text == "cloud-a cloud-b"
    assert "local_started_s" not in svc.stats.requests[0], "no local race when the primary meets the deadline"
    assert svc.stats.requests[0]["winner"] == "primary"


def test_slow_primary_loses_the_race_after_the_deadline():
    p, l = _Client("cloud", delay=1.0), _Client("local", delay=0.05)
    svc = _service(p, l, deadline=0.1)
    t = time.perf_counter()
    text = asyncio.run(_drain(svc))
    took = time.perf_counter() - t
    assert text == "local-a local-b"
    assert 0.1 <= took < 0.5, f"answered at deadline + local first token, not after the slow primary ({took:.2f}s)"
    row = svc.stats.requests[0]
    assert row["winner"] == "local" and "local_started_s" in row
    assert l.last_model == "local", "the on-device request uses the local model name"
    assert svc.stats.notices == 0, "a single slow turn is a silent hedge, not an outage"


def test_repeated_misses_open_the_breaker_and_announce_offline_once():
    p, l = _Client("cloud", delay=1.0), _Client("local", delay=0.01)
    svc = _service(p, l, deadline=0.05, trip_after=2)

    async def run():
        texts = [await _drain(svc) for _ in range(4)]
        return texts

    texts = asyncio.run(run())
    assert not texts[0].startswith(OFFLINE_NOTICE)
    assert texts[1].startswith(OFFLINE_NOTICE), "announced when the breaker opens"
    assert not any(t.startswith(OFFLINE_NOTICE) for t in texts[2:]), "once per outage"
    assert svc.stats.breaker_opened == 1
    # While open, the primary is not even tried: no waiting for the deadline.
    assert p.calls == 2 and svc.stats.requests[2]["breaker"] == "open" and "local_started_s" not in svc.stats.requests[2]


def test_connection_error_goes_offline_at_once():
    p, l = _Client("cloud", error=ConnectionError("refused")), _Client("local")
    svc = _service(p, l)
    text = asyncio.run(_drain(svc))
    assert text.startswith(OFFLINE_NOTICE) and text.endswith("local-a local-b")
    assert svc.breaker_state == "open"
    assert svc.stats.requests[0]["primary_error"] == "ConnectionError"


def test_half_open_primary_win_closes_the_breaker_silently():
    p, l = _Client("cloud", error=ConnectionError("down")), _Client("local")
    svc = _service(p, l, cooldown=0.05)

    async def run():
        await _drain(svc)  # outage: breaker opens
        await asyncio.sleep(0.08)  # cooldown over -> half-open
        p.error, p.delay = None, 0.0  # network is back
        return await _drain(svc)

    text = asyncio.run(run())
    assert text == "cloud-a cloud-b"
    assert svc.breaker_state == "closed"


def test_everything_down_raises():
    p, l = _Client("cloud", error=ConnectionError("a")), _Client("local", error=ConnectionError("b"))
    svc = _service(p, l)
    try:
        asyncio.run(_drain(svc))
    except RuntimeError as e:
        assert "every LLM rung failed" in str(e)
    else:
        raise AssertionError("expected a failure")


def test_primary_win_warms_the_local_prefix_in_the_background():
    p, l = _Client("cloud", delay=0.0), _Client("local")
    svc = _service(p, l)

    async def run():
        text = await _drain(svc)
        await asyncio.sleep(0.05)
        return text

    assert asyncio.run(run()) == "cloud-a cloud-b"
    assert l.calls == 1 and l.warm_params["max_tokens"] == 1 and l.warm_params["model"] == "local"
    assert svc.stats.warmups == 1
