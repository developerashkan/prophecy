"""A stand-in "cloud" LLM: the local server behind a shaped, unreliable network.

This machine has no cloud keys, so the fallback ladder is tested against this
proxy. It forwards OpenAI-compatible requests to the local llama.cpp server
and shapes them on the way:

    --rtt 0.12          added round trip (half before forwarding, half before the reply)
    --stall-p 0.2       share of requests that stall before forwarding
    --stall-secs 4      how long a stall lasts (a loss burst, a congested link)
    --dead              accept connections but never answer (a black hole)
    --dead-after N      answer N requests, then go dead (an outage mid-session)
    --fake              no upstream: stream a canned reply at cloud speed
                        (first token --fake-ttft after the RTT, then --fake-tps)

``--fake`` is the honest stand-in on a small machine. Forwarding to a second
local llama.cpp server makes the "cloud" compete with the on-device fallback
for the same CPU and RAM, which a real cloud never does (on this 4-core 8 GB
box the primary then missed every deadline). The canned reply costs nothing,
and the content does not matter for a latency test.

Delays happen *before* the request is forwarded, so a stalled request never
occupies the local model: exactly like a cloud request that has not arrived
yet. When the client gives up (the ladder cancels the loser of a race), the
handler is cancelled and nothing is forwarded.

    uv run python scripts/shaped_proxy.py --rtt 0.12 --stall-p 0.25 --stall-secs 4

Binds 127.0.0.1 only. Prints one JSON line per request.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import aiohttp
from aiohttp import web


def build_app(a) -> web.Application:
    rng = random.Random(a.seed)
    state = {"n": 0}
    session: dict = {}

    async def on_startup(app):
        session["s"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))

    async def on_cleanup(app):
        await session["s"].close()

    async def handle(request: web.Request) -> web.StreamResponse:
        state["n"] += 1
        n = state["n"]
        t0 = time.perf_counter()
        body = await request.read()
        dead = a.dead or (a.dead_after is not None and n > a.dead_after)
        stall = (not dead) and rng.random() < a.stall_p
        log = {"n": n, "path": request.path, "dead": dead, "stall": stall}
        try:
            if dead:
                await asyncio.sleep(3600)  # never answers; the client must give up
            await asyncio.sleep(a.rtt / 2 + (a.stall_secs if stall else 0.0))
            if a.fake:
                return await fake_reply(request, json.loads(body or b"{}"), log, t0)
            upstream = await session["s"].request(
                request.method, a.upstream + request.path_qs, data=body,
                headers={k: v for k, v in request.headers.items() if k.lower() in ("content-type", "authorization")},
            )
            await asyncio.sleep(a.rtt / 2)
            resp = web.StreamResponse(status=upstream.status, headers={"Content-Type": upstream.headers.get("Content-Type", "application/json")})
            await resp.prepare(request)
            first = None
            async for chunk in upstream.content.iter_any():
                if first is None:
                    first = time.perf_counter() - t0
                await resp.write(chunk)
            await resp.write_eof()
            log.update(status=upstream.status, first_byte_s=round(first or 0, 3))
            return resp
        except asyncio.CancelledError:
            log["cancelled_after_s"] = round(time.perf_counter() - t0, 3)
            raise
        finally:
            print(json.dumps(log), flush=True)

    async def fake_reply(request, req: dict, log: dict, t0: float) -> web.StreamResponse:
        words = ("Sure. Here is a short answer from the cloud model, kept brief so the "
                 "test measures the network and not the text. It ends here.").split()
        await asyncio.sleep(a.fake_ttft + a.rtt / 2)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)

        def sse(delta, finish=None):
            chunk = {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()),
                     "model": req.get("model", "fake"),
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(chunk)}\n\n".encode()

        await resp.write(sse({"role": "assistant"}))
        log["first_byte_s"] = round(time.perf_counter() - t0, 3)
        for i, w in enumerate(words):
            await resp.write(sse({"content": (" " if i else "") + w}))
            await asyncio.sleep(1.0 / a.fake_tps)
        await resp.write(sse({}, "stop"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        log["status"] = 200
        return resp

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--upstream", default="http://127.0.0.1:8081")
    ap.add_argument("--rtt", type=float, default=0.12)
    ap.add_argument("--stall-p", type=float, default=0.0)
    ap.add_argument("--stall-secs", type=float, default=4.0)
    ap.add_argument("--dead", action="store_true")
    ap.add_argument("--dead-after", type=int)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-ttft", type=float, default=0.25)
    ap.add_argument("--fake-tps", type=float, default=60.0)
    a = ap.parse_args(argv)
    # handler_cancellation: a client that disconnects cancels its handler, so a
    # race loser that is still "in the network" is never forwarded.
    web.run_app(build_app(a), host="127.0.0.1", port=a.port, handler_cancellation=True, print=None)


if __name__ == "__main__":
    main()
