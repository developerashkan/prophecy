# Milestone 1 results (weeks 1–2) — 16 Nov 2026

**Status: built and working; the exit criterion is not met yet.** The criterion is
"baseline P50/P95 measured from the deployment region". This machine has no cloud API
keys, no GPU, no microphone, and other jobs were running on it throughout. What exists
is an on-device (rung 3) baseline measured under load, plus everything needed to take the
real measurement in one command.

## What was built

- **Cascade on Pipecat 1.16**: Silero VAD → STT → Smart Turn v3.2 → LLM → TTS. Every
  stage switches to its cloud provider (Deepgram, Claude Haiku 4.5, Cartesia) when that
  provider's key is set.
- **Replay latency harness**: real-time replay of a 39-utterance corpus. Agent audio is
  timestamped the way a sound card would play it. Each run produces a per-stage breakdown,
  P50/P95/P99, false-cutoff and timeout counts, a stereo recording, and a check that
  measures the gaps from the stereo file alone. The two methods agree within 30–150 ms.
- **Background-load stamp on every run**: this server is shared, and other projects' jobs
  changed results by several times. Each run records how much CPU other processes used
  and flags itself as contaminated when they used more than 15%.
- **Live WebRTC bot**: `python -m sva.bot -t webrtc`. The server and browser client load,
  but a conversation was not tested because this machine has no microphone.
- **Persian blind listening test**: the same 10 sentences in 5 free voices, a rating page,
  and a scoring script. All 50 clips decode in the browser.
- **13 unit tests**, all passing.

## On-device baseline (rung 3), canonical run `runs/20261116-092317_rung3-on-device`

Moonshine small-streaming STT · Qwen2.5-1.5B Q4 via llama.cpp (CPU) · Piper lessac ·
4 vCPU AMD EPYC, 8 GB RAM. **Contaminated**: another project's training job used a median
53% of the machine for the whole run. Read these as an upper bound.

| Stage (ms) | P50 | P95 |
|---|---|---|
| **Voice-to-voice** (39/39 turns answered) | **6,126** | **10,855** |
| Endpointing (speech end → turn committed) | 1,050 | 3,222 |
| STT final | 1,064 | 1,397 |
| LLM first token | 1,521 | 3,788 |
| TTS first audio (after first token) | 3,224 | 8,199 |
| Playout | 70 | 206 |

The gate is P50 ≤ 800 ms and P95 ≤ 1.5 s. Rung 3 on this CPU is about 8× over it. That
matches the report's expectation that the fully offline rung is a degraded mode, not a
peer of the cloud stack.

## Findings that change the plan

1. **TTS first audio is the biggest term (3.2 s P50).** Piper waits for the LLM to finish
   a whole sentence, and the CPU LLM produces about 13 tokens/s. Sending the first clause
   to TTS early, the report's milestone-2 item, is the largest available win for every
   rung.
2. **Smart Turn v3.2 cut off 6 of 8 mid-sentence pauses.** On the 700 ms pause variants it
   committed the turn 1.0–1.8 s before the user finished, so the agent answered half a
   sentence. This is the false-cutoff risk the report flags, now measured on this stack.
   It argues for holding output until the turn is confirmed (milestone 2) rather than
   tightening the endpointer.
3. **Endpointing equals STT time.** A turn can't commit until a segmented recognizer has
   transcribed it. Moonshine took this from about 2.9 s (Whisper base.en, which pads every
   input to 30 s) to about 1.0 s. A streaming recognizer with partial transcripts
   (Deepgram Flux in the cloud) removes this wait entirely.
4. **Two integration bugs would also have hit production.**
   - Pipecat inserts `developer`-role messages, which llama.cpp's server rejects. One
     rejection silenced every later turn. Fixed, with a regression test.
   - llama-cpp-python's `--cache` RAM snapshots grew to 3.7 GB, the machine started
     paging, and generation fell to 7 s per token. Fixed by turning the cache off.
5. **Persian free voices are all fast enough.** First audio is 290–490 ms and speed is
   about 7× real time on the loaded CPU, so the choice comes down to naturalness, which
   native listeners must judge.

   | Voice | First audio | Real-time factor |
   |---|---|---|
   | mana (report's pick) | 382 ms | 0.141 |
   | amir | 362 ms | 0.134 |
   | gyro | 289 ms | 0.144 |
   | ganji | 438 ms | 0.138 |
   | reza_ibrahim | 486 ms | 0.140 |

## To meet the exit criterion

1. **Cloud baseline.** Set `DEEPGRAM_API_KEY`, `ANTHROPIC_API_KEY` and `CARTESIA_API_KEY`,
   then run `uv run python -m sva.harness.run` on a machine in the deployment region with
   nothing else running. The summary must say "clean machine".
2. **Real speech.** Record the 16 prompts from real speakers (same layout as `corpus/en/`)
   to replace the synthetic voices.
3. **Persian listening test.** Have 5 or more native Persian speakers rate
   `listening/persian/index.html`, then run the score step.
4. **Live check.** Hold one live WebRTC conversation from a machine with a microphone.
