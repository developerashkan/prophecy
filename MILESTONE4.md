# Milestone 4 (weeks 6–7), 26 Nov 2026

**Decision:** keep audio-level single-path speculation with streaming STT as the default. Do not
ship multi-branch as the default yet.

The rule from the report: multi-branch must beat single-path on P50 and P95 voice-to-voice on the
same replayed audio, with no more mis-commits and zero stale audio. Branch B is built and
unit-tested, but its replay arm was not run, so it has not earned a place. It stays behind
`--branches AB`. Branch C cannot exist on this machine (see below).

## What was built

- **Audio-level speculation** (`sva/speculation.py`, `PlaybackGate.hold()`). Milestone 2 held
  the speculative reply inside the LLM, so TTS started only after the turn was confirmed. Now
  the reply renders during the confirmation window and waits, as audio, at the playback gate.
  - `PassThroughSpeculationGate` keeps Pipecat's speculation state machine, so the tool gate
    still refuses speculative tool calls, but it never holds a frame.
  - `SpeculationRelay` (between the LLM and TTS) turns a withdrawn speculation into a
    downstream-only interruption. TTS and the gate clear, and the user's open turn is left
    alone.
  - Frames of a cancelled inference are dropped by **frame-id cutoff**, not arrival order. The
    cancel overtakes queued frames, including the cancelled reply's own start frame, so
    "drop until the next response starts" would have let stale audio through.
  - A held reply does not count as "playing". When the user resumes, the speculation is
    withdrawn, not treated as a barge-in.
- **Streaming Moonshine STT** (`sva/stt_stream.py`). Pipecat's Moonshine service transcribes
  each segment in one batch call after the VAD stop. Feeding audio to a streaming Moonshine
  `Stream` as it arrives gives partial transcripts every 0.3 s and a final that only decodes
  the tail.
  - Benchmark: final 170–280 ms after the last audio, against 430–680 ms in batch.
  - In the pipeline: STT P50 is 586 ms after speech end, against 784 ms. The speculation window
    inside the 1.2 s confirmation grew from about 0.25 s to about 0.65 s.
- **First-clause cap.** If a reply's first chunk reaches 10 words with no comma, it is cut at the
  next word. One timeline showed 2 s of silence on a long first sentence ("In March, the
  weather in Lisbon is typically mild…").
- **Branch B** (`--branches AB`, `LocalTurnService(early=True)`):
  - At the VAD stop, if Smart Turn says the turn is complete, speculate at once on the last
    partial transcript instead of waiting for the final.
  - When the final arrives it is compared with the partial (case, punctuation and apostrophes
    ignored, like Pipecat's `NormalizedMatch`). If they match, the early reply stands. If not,
    it is withdrawn and branch A relaunches on the final.
  - Pipecat's eager strategy checks the same match again at commit.
  - It is sequential re-speculation, not parallel replies: Pipecat allows one speculation in
    flight.
- **Branch C (local-versus-cloud hedge): not built.** It races a fast local draft against a
  cloud LLM. This machine has no cloud LLM, and two local models would share the same 4 cores
  and slow each other down. It belongs to the cloud rung.
- **VAP shadow mode** (`scripts/vap_shadow.py`, MaAI from Kyoto, MIT code and `*_kyoto`
  weights). It runs VAP offline over a replay's `stereo.wav` and compares it with what the agent
  did:
  - **Hold or shift at every user pause**, the call Smart Turn got wrong on one hold-pause in
    milestone 3.
  - **Backchannel opportunities** against the rule-based continuers.

  The live pipeline is untouched. **Not run yet:** see "To finish" below.
- **Harness:** each run now writes `events.jsonl`, the raw stage timeline including gate and
  turn decisions. It is what found the problems above.
- **Bug fixed:** a continuer after the end of an utterance counted as the agent's answer, so the
  simulated user talked over the real reply. Continuer audio is now separated by frame type.
- **48 unit tests**, all passing (7 new).

## Replay, full 39-utterance corpus

| Arm | V2V P50 | V2V P95 | STT final P50 | False cutoffs | Stale audio | Fidelity |
|---|---|---|---|---|---|---|
| `m3_baseline`: LLM hold, batch STT | 2,363 | 3,541 | 784 | 0 | 0 | – |
| `single_audio`: audio hold, streaming STT | 2,313 | **3,316** | **586** | 0 | **0** | 1.0 |
| `multi_AB`: + branch B | not run | | | | | |

Run folders: `runs/20261126-112915_…_m3_baseline` and `runs/20261126-114128_…_single_audio`.
Both arms had the cap and milestone 3 features on.

Paired, same utterances: the median difference is **+28 ms** (no change at P50; the IQR is
−222 to +188 ms). P95 is **225 ms lower**. Background CPU was light in both arms, though the
second arm had a P95 of 17%.

## Why the P50 did not move

Voice-to-voice here is about 1.2 s of confirmation window plus about 1.0 s after commit, and the
second part is CPU-bound. During the window the LLM (3 threads), Piper, Smart Turn and the
streaming STT all share 4 cores. So the rendered first clause is often not ready when the turn
is confirmed, even though rendering now starts earlier.

When it is ready, the effect is immediate: one timeline turn played **130 ms after commit**, for
1.34 s voice-to-voice. The tail benefits most, which is why P95 moved.

On a cloud rung the window is free of local compute and the same mechanism should land at
commit. That is an expectation, not a measurement.

## To finish (commands; each is a few minutes)

The branch B keep-or-kill arm:

```bash
uv run python -m sva.harness.paired --arms multi_AB
```

```bash
uv run python -m sva.harness.paired --compare-only --arms m3_baseline single_audio multi_AB
```

The VAP shadow run. Install MaAI in its own environment, make an overlap run (it writes
`events.jsonl`), then run the script on that run's folder:

```bash
uv venv envs/vap/.venv --python 3.12
```

```bash
uv pip install --python envs/vap/.venv/Scripts/python.exe maai soundfile msvc-runtime --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

```bash
uv run python -m sva.harness.run --corpus corpus/en_overlap --label m4_overlap
```

```bash
envs/vap/.venv/Scripts/python.exe scripts/vap_shadow.py runs/<the m4_overlap folder>
```

## Limits

- Rung 3 only. Branch C needs cloud keys.
- Synthetic speech.
- The branch B hit rate (how often the last partial equals the final) is unmeasured.
