# Milestone 5 (weeks 7–8), 26 Nov 2026: latency-triggered fallback ladder

**Status: built and unit-tested. The exit criterion is only partly shown.** The criterion is "P95
holds under shaped network loss; offline mode works with notice".

- **Offline mode works with its notice.** In every outage run the breaker opened, the agent kept
  answering from the on-device model, and it said once: "I'm having trouble reaching the
  network, so I'm answering on this device for now."
- **On a lossy link the ladder roughly halved P95** (9.5 s down to 5.2 s), but P95 does not yet
  "hold". The remaining tail was a cold fallback, which is now fixed (warm-up) but not
  re-measured.
- **The clean confirming run is still owed.** It needs a quiet machine; the command is at the
  end.

## What was built

- **`FailoverLLMService`** (`sva/ladder.py`, `--llm ladder`). The primary is any
  OpenAI-compatible endpoint (`SVA_PRIMARY_LLM_URL`), with the on-device llama.cpp model as the
  fallback.
  - **The trigger is latency, not errors.** If the primary has produced no first token after
    `SVA_LLM_DEADLINE_SECS` (0.8 s), the on-device model starts too. The first real token wins
    and the loser's request is closed.
  - **"First token" means content.** It is the first chunk with text, a tool call or a finish.
    llama.cpp sends a role-only chunk before it has generated anything, and racing on that
    let a server "win" with nothing to say (found in the first smoke run).
  - **Circuit breaker with hysteresis.**
    - It opens after 2 consecutive misses, or at once on a connection error.
    - While open, requests go on-device only, with no deadline wait, for 30 s.
    - It then goes half-open: the next request races again, a primary win closes the breaker
      and a loss reopens it.
  - **Offline notice.** It is spoken once per outage, at the start of the first on-device
    reply after the breaker opens. It is real played speech, so it is in the context like any
    other.
  - **Warm fallback.** Whenever the primary wins, the same prompt goes to the on-device server
    with `max_tokens=1` in the background, so its prefix cache follows the conversation. Without
    this, the first fallback in a session had to prefill the whole conversation: on-device
    started on time but took **2.5 s** to its first token.
  - The on-device request uses its own model name, so a real cloud model id never reaches
    llama.cpp.
- **`scripts/shaped_proxy.py`** stands in for the cloud, since there are no keys here.
  - Shaping: RTT, a share of requests that stall (`--stall-p`, `--stall-secs`), a black hole
    (`--dead`), or an outage after N requests (`--dead-after`). Delays happen before forwarding,
    so a stalled request uses no compute, and a client that gives up cancels its request.
  - `--fake` streams a canned reply at cloud speed, using no local CPU. It is the honest
    stand-in on this machine. Forwarding to a second local llama.cpp server failed twice:
    - One server serving both roles broke a stream ("ASGI callable returned without
      completing response") and lost a turn.
    - Two servers on 4 cores and 8 GB starved each other, so the primary missed every
      deadline.
- **`scripts/m5_smoke.ps1`** runs the check on 5 utterances: a lossy link without the ladder,
  the same link with it, then a dead link. `-Arms ladder` runs a single arm.
- **Harness:** the summary reports per-request winners, races, breaker openings, notices and
  first-token latency.
- **55 unit tests**, all passing (7 new). They cover: a fast primary streams alone, a slow
  primary loses after the deadline, repeated misses open the breaker with one notice, a
  connection error goes offline at once, half-open closes on a primary win, total failure
  raises, and the warm-up runs.

## Smoke runs (5 utterances each)

Lossy link: 120 ms RTT, and 30% of requests stall for 4 s before they reach the model.

| Run | Ladder | V2V P50 | V2V P95 | Notes |
|---|---|---|---|---|
| `20261126-122017_…_m5_nofallback` | off | 2,428 | **9,530** | one stalled request held its turn for about 7 s |
| `20261126-122226_ladder_m5_ladder` | on | 2,473 | **5,210** | the stalled turn went on-device at 0.79 s, but the fallback was cold (first token at 3.3 s) |
| `20261126-122454_ladder_m5_offline` | on, link dead | 3,182 | 7,644 | breaker opened, notice spoken once, every turn answered; free memory fell to 7 MB |

The cloud was a second local server in these runs, so the numbers come from the flawed setup
described above. They show the mechanism and the size of the effect, not final latency. Two
later runs are not reported because they were invalid:

- One used the two-server setup under memory starvation.
- One hit a proxy bug, which is fixed: the fake cloud had broken line endings.

## To finish

On a quiet machine (the summary must say "clean machine"):

```bash
powershell -File scripts/m5_smoke.ps1 -Arms nofallback,ladder,offline
```

Expected, but not measured: with the warm fallback, a stalled turn costs the 0.8 s deadline plus
an incremental on-device prefill (about 0.3 s), so P95 should land near the no-loss baseline of
about 3 s.

## Limits and what is not built

- **Only the LLM stage switches.** STT (Deepgram to Moonshine) and TTS (Cartesia to Piper)
  switching on streaming health needs cloud keys to test. The same pattern applies: no partials
  within an interval, or no audio by a deadline, means switch.
- **There is no network-quality signal yet** (RTCP loss or jitter from WebRTC). Only the
  first-token deadline is used.
- **Anthropic primaries** need the same race around their own stream.
- **The deadline is fixed at 0.8 s.** A per-provider adaptive deadline (for example its
  rolling P90 first token) would avoid racing a provider that is merely slow.
