"""Latency-triggered fallback for the LLM stage (milestone 5).

Framework failover reacts to errors and timeouts (LiveKit's default STT
attempt timeout is 10 s), which is useless at conversational timescales. Here
the trigger is the streaming health signal the report names: **no first token
from the primary by ``deadline_secs``** (default 0.8 s).

Per request:

    1. Send to the primary (a cloud LLM; in tests, scripts/shaped_proxy.py).
    2. First token within the deadline: stream it. Nothing else runs.
    3. Otherwise start the on-device model as well and keep whichever first
       token arrives first. The loser is cancelled (its HTTP request closed,
       so a cloud request still in flight is never paid for twice).

Per session, a circuit breaker with hysteresis stops paying the deadline on
every turn of an outage:

    closed     primary first, local after the deadline (the race above)
    open       after ``trip_after`` consecutive primary losses or errors:
               local only, no waiting, for ``cooldown_secs``
    half-open  after the cooldown the next request races again; a primary
               win closes the breaker, a loss reopens it

Going offline (the breaker opens) is announced once, spoken, at the start of
the reply that the local model gives: "I'm having trouble reaching the network,
so I'm answering on this device for now." It is real speech, so it is in the
context like any other played text. Coming back online is silent.

A cold fallback is a slow fallback: in the first smoke run the on-device model
started on time but needed 2.5 s to its first token, because every earlier
turn had gone to the primary and it had to prefill the whole conversation.
So whenever the primary wins, the same prompt goes to the on-device server
with ``max_tokens=1`` in the background (``warm_local``). Its prefix cache
then tracks the conversation, and a later fallback only prefills the newest
turn. The cost is one incremental prefill per turn, done while the cloud
generates.

Works with any OpenAI-compatible primary (OpenAI, Groq, a vLLM endpoint...).
An Anthropic primary needs the same race around its own stream; not built yet.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from loguru import logger
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.types import assert_given

OFFLINE_NOTICE = "I'm having trouble reaching the network, so I'm answering on this device for now. "


@dataclass
class LadderStats:
    requests: list[dict] = field(default_factory=list)  # one row per inference
    breaker_opened: int = 0
    notices: int = 0
    warmups: int = 0


class _RaceStream:
    """What Pipecat iterates: the winner's chunks, after an optional notice chunk."""

    def __init__(self, owner: "FailoverLLMService", params: dict):
        self._owner = owner
        self._params = params
        # The on-device server has its own model name.
        self._local_params = {**params, "model": owner.local_model}
        self._stream = None
        self._gen = None

    def __aiter__(self):
        self._gen = self._run()
        return self._gen

    async def close(self):
        if self._stream is not None and hasattr(self._stream, "close"):
            try:
                await self._stream.close()
            except Exception:
                pass

    async def _first(self, client: AsyncOpenAI, params: dict):
        """Open a stream and read up to its first real token.

        Servers send a role-only chunk before generating anything (llama.cpp
        does at once), so "first chunk" would let a server win the race before
        it has produced a word. Chunks before the first one with content, a
        tool call or a finish are kept and replayed.
        """
        stream = await client.chat.completions.create(**params)
        it = stream.__aiter__()
        head = []
        while True:
            chunk = await it.__anext__()
            head.append(chunk)
            ch = chunk.choices[0] if chunk.choices else None
            if ch is not None and (ch.delta.content or ch.delta.tool_calls or ch.finish_reason):
                return stream, it, head

    async def _run(self):
        o = self._owner
        row = {"t": time.perf_counter(), "breaker": o.breaker_state}
        t0 = time.perf_counter()
        winner = None
        tasks: dict[str, asyncio.Task] = {}
        try:
            if o.breaker_state == "open":
                tasks["local"] = asyncio.create_task(self._first(o.local_client, self._local_params))
            else:
                tasks["primary"] = asyncio.create_task(self._first(o.primary_client, self._params))
                done, _ = await asyncio.wait({tasks["primary"]}, timeout=o.deadline_secs)
                if not (done and not tasks["primary"].exception()):
                    tasks["local"] = asyncio.create_task(self._first(o.local_client, self._local_params))
                    row["local_started_s"] = round(time.perf_counter() - t0, 3)
            pending = set(tasks.values())
            while pending and winner is None:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if task.exception() is None:
                        winner = next(k for k, v in tasks.items() if v is task)
                        break
            if winner is None:
                errors = [repr(t.exception()) for t in tasks.values() if t.done() and t.exception()]
                raise RuntimeError(f"every LLM rung failed: {errors}")
        finally:
            for name, task in tasks.items():
                if name != winner:
                    task.cancel()
                    task.add_done_callback(lambda t: t.cancelled() or t.exception())
                    if task.done() and not task.cancelled() and task.exception() is None:
                        stream, _, _ = task.result()
                        await stream.close()

        stream, it, head = tasks[winner].result()
        self._stream = stream
        row.update(winner=winner, first_token_s=round(time.perf_counter() - t0, 3))
        primary = tasks.get("primary")
        if primary is not None and primary.done() and not primary.cancelled() and primary.exception():
            row["primary_error"] = type(primary.exception()).__name__
        notice = o._record(row)
        if winner == "primary" and o.warm_local:
            o._warm(self._local_params)
        if notice:
            yield ChatCompletionChunk(
                id="offline-notice", created=int(time.time()), model="local", object="chat.completion.chunk",
                choices=[{"index": 0, "delta": {"role": "assistant", "content": OFFLINE_NOTICE}, "finish_reason": None}],
            )
        for chunk in head:
            yield chunk
        async for chunk in it:
            yield chunk


class FailoverLLMService(OpenAILLMService):
    """OpenAI-compatible primary with a latency-triggered on-device fallback."""

    supports_developer_role = False  # the local llama.cpp server rejects it

    def __init__(self, *, primary_url: str, primary_key: str, local_url: str, local_model: str = "local",
                 deadline_secs: float = 0.8, trip_after: int = 2, cooldown_secs: float = 30.0,
                 warm_local: bool = True, **kwargs):
        super().__init__(api_key=primary_key, base_url=primary_url, **kwargs)
        self.primary_client = self._client
        self.local_client = self.create_client(api_key="local", base_url=local_url)
        self.local_model = local_model
        self.warm_local = warm_local
        self._warm_task: asyncio.Task | None = None
        self.deadline_secs = deadline_secs
        self.trip_after = trip_after
        self.cooldown_secs = cooldown_secs
        self._losses = 0
        self._opened_at: float | None = None
        self._notified = False
        self.stats = LadderStats()

    def _warm(self, params: dict) -> None:
        """Prefill the conversation on the on-device server; one token, discarded."""
        if self._warm_task is not None and not self._warm_task.done():
            return  # one at a time; the next turn's warm-up covers this one too

        async def run():
            try:
                warm = {**params, "stream": False, "max_tokens": 1}
                warm.pop("stream_options", None)
                warm.pop("max_completion_tokens", None)
                await self.local_client.chat.completions.create(**warm)
                self.stats.warmups += 1
            except Exception as e:  # warming is best effort
                logger.debug(f"{self}: local warm-up failed: {e}")

        self._warm_task = asyncio.create_task(run())

    @property
    def breaker_state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if time.monotonic() - self._opened_at < self.cooldown_secs:
            return "open"
        return "half-open"

    def _record(self, row: dict) -> bool:
        """Update the breaker from one race; return True to speak the offline notice."""
        self.stats.requests.append(row)
        notice = False
        if row["winner"] == "primary":
            if self._opened_at is not None:
                logger.info(f"{self}: primary healthy again, closing the breaker")
            self._losses = 0
            self._opened_at = None
            self._notified = False
        else:
            if row["breaker"] != "open":
                self._losses += 1
            # An error (connection refused, DNS, 5xx) means offline now; a
            # missed deadline has to repeat before the breaker trips.
            hard = "primary_error" in row
            if row["breaker"] == "half-open" or (self._opened_at is None and (hard or self._losses >= self.trip_after)):
                self._opened_at = time.monotonic()
                self.stats.breaker_opened += 1
                logger.warning(f"{self}: primary missed {self._losses} deadlines, using the on-device model")
            if self._opened_at is not None and not self._notified:
                self._notified = True
                self.stats.notices += 1
                notice = True
        return notice

    async def get_chat_completions(self, context):
        adapter = self.get_llm_adapter()
        params_from_context = await adapter.get_llm_invocation_params(
            context,
            system_instruction=assert_given(self._settings.system_instruction),
            convert_developer_to_user=not self.supports_developer_role,
        )
        params = self.build_chat_completion_params(params_from_context)
        return _RaceStream(self, params)
