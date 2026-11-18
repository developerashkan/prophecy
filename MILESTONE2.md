# Milestone 2 results (weeks 3–4), 18 Nov 2026

**Status: met on the on-device stack (rung 3).** The exit criterion is that a paired replay shows
the saving, with zero stale audio and zero side effects. Eager end-of-turn starts replies a
median **508 ms sooner** than the safe sequential arm at identical safety. It is faster on 87% of
turns. Stale audio is 0 ms, and no speculative tool call ran. Cloud (rung 1) numbers still need
API keys, as in milestone 1.

## What was built

- **Eager end-of-turn with held output** (`sva/turns.py`, Pipecat's speculation gate).
  - The turn has a provisional end when the VAD stops and Smart Turn v3.2 judges the turn
    complete. At that point the LLM starts on the transcript.
  - Its output is held until the user has been silent for `confirm_secs` (1.2 s).
  - If the user starts speaking again inside that window, the speculation is withdrawn. Its
    tokens are dropped and nothing is heard.
- **First-clause TTS flush** (`sva/text.py`). The first clause of each reply (at least 4 words,
  ending at `,` `;` `:` `—` or the Persian `،` `؛`) goes to TTS without waiting for the full stop.
- **Tool gate.** A tool call made while speculating is refused, and its handler never runs. The
  speculation is cancelled, and the call is made again only after the turn is confirmed. This is
  covered by `tests/test_speculation.py`.
- **Committed-transcript context.** The LLM context only ever receives the transcript of the
  confirmed turn. A withdrawn speculation leaves no trace in the history.
- **Paired replay** (`sva/harness/paired.py`). It runs the same 39 utterances through four arms
  and reports per-utterance paired deltas.
  - Arms run one at a time: `--arms <arm>`, then `--compare-only`.
  - The script restarts the LLM server before each arm and waits for the machine to be quiet.
- **Harness additions.** Each run now reports speculations launched and withdrawn, stale audio,
  and minimum free memory.
- **21 unit tests**, all passing.

## Paired replay, `runs/paired_20261118-133311`

Moonshine small-streaming · Qwen2.5-1.5B Q4 (llama.cpp, CPU) · Piper lessac · 4 vCPU EPYC,
8 GB RAM. Foreign CPU was low (median 0.4–1.6%). However, **free memory fell to 33–62 MB in
every arm** (see finding 1), so absolute times are inflated by paging. All four arms ran under
the same conditions, so the comparison between them holds.

| Arm | V2V P50 | V2V P95 | Endpoint P50 | LLM first token P50 | TTS first audio P50 | False cutoffs | Stale audio | Speculations (withdrawn) |
|---|---|---|---|---|---|---|---|---|
| m1_baseline (Smart Turn commits, sentence TTS) | 4,244 | 6,046 | 878 | 850 | 2,371 | **6** | 0 | – |
| m1_first_clause | 3,184 | 8,045 | 833 | 773 | 1,402 | **6** | 0 | – |
| sequential (1.2 s confirm, then LLM) | 3,611 | 4,768 | 1,213 | 768 | 1,499 | 0 | 0 | – |
| **eager** (LLM at provisional end, held) | **2,944** | **4,606** | 1,214 | **304** | 1,414 | **0** | **0 ms** | 43 (6) |

All times are in ms. 39 of 39 turns were answered in every arm, with no timeouts.

| Paired comparison (same utterance) | Median Δ | Faster in | IQR of Δ |
|---|---|---|---|
| **eager vs sequential** (what speculation buys at equal safety) | **−508 ms** | **87%** | −759 … −190 |
| eager vs m1_baseline | −1,144 ms | 82% | −1,342 … −235 |
| m1_first_clause vs m1_baseline (first-clause flush alone) | −566 ms | 74% | −1,304 … −26 |

By utterance type (V2V P50, false cutoffs):

| Type | m1_baseline | sequential | eager |
|---|---|---|---|
| clean (16) | 4,178 · 0 | 3,526 · 0 | 2,967 · 0 |
| noisy, 15 dB SNR (16) | 4,496 · 0 | 3,841 · 0 | 3,227 · 0 |
| 700 ms mid-sentence pause (7) | 3,922 · **6** | 3,187 · 0 | 2,559 · 0 |

## What the numbers say

1. **Speculation works as designed.**
   - The LLM's first token arrives 304 ms after the turn is confirmed, against 768 ms
     sequentially, because generation already ran during the confirmation window.
   - All 6 withdrawals were on mid-pause utterances, which is exactly where the user resumes.
     None of them produced audio.
   - The hit rate is 37 of 43 (86%).
2. **Holding output fixes milestone 1's false cutoffs.**
   - Smart Turn alone answered 6 of 7 mid-pause sentences before the user had finished.
   - Both confirmed arms cut off none, and eager still answers faster than milestone 1.
3. **The first-clause flush is the other big win.**
   - It cuts TTS first audio from 2.4 s to 1.4 s, about 570 ms per turn on its own.
   - It lifts P95 in the Smart Turn arm, though, because one slow reply dominates seven samples.
     That arm is not the one we ship.
4. **The confirmation window is now the largest fixed cost.** Endpointing is 1.2 s P50 in both
   confirmed arms. Speculation hides the LLM behind it, but the TTS still starts only after it,
   because Pipecat holds at the LLM, not at the audio. The next saving is to pre-render the first
   clause during the window and release audio at confirmation (about 1 s more on this CPU).
   Smart Turn confidence could also shorten the window on clearly complete turns.

## Findings that change the plan

1. **llama-cpp-python's server defaults to `logits_all=True`.** That reserves a float32 logits
   row for every context position: 8,192 × 151,936 × 4 B ≈ 5 GB at start-up, used only for
   logprobs. It was the cause of the "memory growth" blamed on request history earlier.
   `scripts/local_llm.py` now passes `--logits_all false`, and the server's committed memory
   drops from 6.1 GB to 1.7 GB. The paired numbers above predate this fix, so clean-memory runs
   should all be faster.
2. **The shared server makes long runs fragile.** Four-arm runs were killed twice, and foreign
   jobs reached 94% CPU in another attempt. Arms are now separate processes and can be compared
   afterwards.
3. Piper sometimes logs "TTS context completed with no audio" when a reply's leftover text has
   nothing speakable. This is harmless, but should be filtered before TTS.

## Limits

- Rung 3 only: no cloud keys here. Replay is in-process, so there is no network or WebRTC
  jitter buffer.
- The corpus is synthetic speech, which flatters STT and turn detection.
- No tools are registered in the corpus pipeline. The tool gate is proven by unit test, not by
  replay.
- Single-path speculation only. Multi-branch speculation is planned for later.

## Next (milestone 3)

Interruption handling (pause, decide, resume, with playback-cursor truncation), rule-based
continuers ("aha", "hmm"), and first-clause audio pre-rendered during the confirmation window.
