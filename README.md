# Prophecy: speculative voice agent, milestones 1–8

[راهنمای فارسی (Persian README)](README.fa.md)

The twelve-week plan in
[`docs/design.md`](docs/design.md).

- **Milestone 1** ([MILESTONE1.md](MILESTONE1.md)): a plain cascaded voice agent, a replay latency
  harness that measures it turn by turn, and a blind listening test for free Persian voices.
- **Milestone 2** ([MILESTONE2.md](MILESTONE2.md)): single-path eager end-of-turn. The LLM starts at
  the provisional end of the user's turn and its output is held until the turn is confirmed. It
  adds a first-clause TTS flush, a tool gate (no side effects while speculating), and replies built
  only from the committed transcript. A paired replay compares it with the safe sequential arm.
- **Milestone 3** ([MILESTONE3.md](MILESTONE3.md)): interruptions and continuers. When the user talks
  over a reply, the agent goes silent within about 75 ms. A real interruption then stops the reply,
  and a backchannel, cough or noise lets it resume. Only played text enters the context. A quiet
  "mm-hmm" plays at pauses where the user is keeping the floor.
- **Milestone 4** ([MILESTONE4.md](MILESTONE4.md)): the speculative reply is now synthesized during the
  confirmation window and held as audio until the turn is confirmed. Streaming Moonshine gives
  partial transcripts and a final about 200 ms sooner, and P95 dropped by 225 ms. Multi-branch
  speculation (`--branches AB`) is built but not proven, so it stays off. VAP shadow mode is in
  `scripts/vap_shadow.py`.
- **Milestone 5** ([MILESTONE5.md](MILESTONE5.md)): latency-triggered fallback ladder. If the cloud LLM
  hasn't produced a first token within 0.8 s, the on-device model races it. After repeated misses, or
  a connection error, a circuit breaker switches to on-device only and says so once.
- **Milestone 6** ([MILESTONE6.md](MILESTONE6.md)): English-tutoring mode. Say "help me improve my English"
  (or the Persian equivalent) and replies become short practice turns that recast your mistakes in
  the flow of conversation. "Speak slower" and similar requests are honoured, the settings persist
  across sessions, and a practice report follows each session. It adds no latency: at most 103 µs
  per turn.
- **Milestone 7** ([MILESTONE7.md](MILESTONE7.md)): side lanes. Opt-in tone hints make the agent gentler and
  briefer when you sound low or tense, and never name a feeling. An opt-in wellbeing channel feeds
  conversation turns to the voice-biomarker engine in shadow mode, storing derived numbers only. Fixed
  safety scripts answer self-harm or red-flag symptoms in your words. The lane models run in background
  processes, so replies never wait for them.

| Piece | Where | What it does |
|---|---|---|
| Pipeline | `sva/pipeline.py` | Silero VAD → STT → Smart Turn v3.2 (prosody end-of-turn) → LLM → TTS → output, on Pipecat 1.16 |
| Providers | `sva/config.py`, `sva/services.py` | Each stage picks cloud (Deepgram / Claude Haiku / Cartesia) when its key is set, else on-device (Moonshine or faster-whisper / Qwen2.5-1.5B via llama.cpp / Piper or Kokoro) |
| Live bot | `sva/bot.py` | WebRTC with the browser doing echo cancellation; localhost only |
| Replay transport | `sva/replay.py` | Feeds recorded speech at real-time pace and timestamps agent audio like a sound card would |
| Harness | `sva/harness/run.py` | Replays the corpus, writes a stereo recording, per-turn stage breakdown, P50/P95/P99 |
| Corpus | `sva/harness/corpus.py` | 16 prompts × clean / noisy (15 dB SNR) / 700 ms mid-sentence pause = 39 utterances |
| Persian test | `sva/listening/persian_tts.py` | Same Persian sentences in 5 free voices, CPU timing, blind MOS page, scorer |
| Turn service | `sva/turns.py` | Provisional end (VAD stop + Smart Turn) → eager transcript; confirmed after `confirm_secs` of silence; user resumes → speculation withdrawn |
| First clause | `sva/text.py` | Sends the first clause (≥ 4 words, up to `,` `;` `:` `—` `،`) to TTS without waiting for the full stop |
| Paired replay | `sva/harness/paired.py` | Same corpus through four arms; paired per-utterance deltas |

## Install (one command, Windows, CPU only)

```bash
powershell -ExecutionPolicy Bypass -File install.ps1
```

It does everything:

1. Installs uv if it's missing; uv then fetches Python 3.12 by itself.
2. Creates the main venv.
3. Creates the two PyTorch side venvs (`envs/fa_asr`, `envs/cilla`) from the pinned files in
   `requirements/`.
4. Downloads every model (about 10 GB of disk, with the venvs).
5. Builds the replay corpora.
6. Runs the tests.

It is safe to run again: each step skips what is already there.

- `-NoPersian` installs English only.
- `-SkipCorpus` and `-SkipTests` skip those steps.
- `SVA_MODELS_DIR` points at a shared models folder.

The Persian voice (Cilla) is gated on Hugging Face. Request access to `mehdi-hf/cilla-lite` and
`mehdi-hf/cilla-mini`, run `.venv\Scripts\hf.exe auth login` once, and run `install.ps1` again.
Everything else installs without an account.

Then:

```bash
powershell -File run.ps1
```

```bash
powershell -File run.ps1 -Persian
```

```bash
powershell -File run.ps1 -Replay
```

`run.ps1` starts the local LLM server, then the live WebRTC bot at http://localhost:7860/client.
With `-Replay` it runs the latency benchmark instead, which needs no microphone.

`sva/__init__.py` adds the venv's Microsoft C++ runtime DLLs to the search path; this
machine has no VC++ redistributable, so onnxruntime would not load otherwise. Import
`sva` before anything that pulls in onnxruntime or ctranslate2.

## Measure the baseline

On-device (rung 3). Start the local LLM first, then replay:

```bash
uv run python scripts/local_llm.py
```

```bash
uv run python -m sva.harness.run
```

Cloud (rung 1) uses the same command once keys are set; the profile is chosen per stage
from the environment and recorded with every run:

```bash
set DEEPGRAM_API_KEY=... & set ANTHROPIC_API_KEY=... & set CARTESIA_API_KEY=... & uv run python -m sva.harness.run
```

Useful flags: `--tags clean noisy mid_pause`, `--limit 5`, `--stt moonshine|whisper --llm local --tts piper|kokoro`,
`--whisper-model Systran/faster-distil-whisper-medium.en`.

Each run writes `runs/<timestamp>_<rung>/`:

- `summary.md` / `summary.json`: P50/P95/P99/max per stage, timeouts, false cutoffs, share of turns over 1.5 s
- `turns.jsonl`: one row per turn
- `stereo.wav`: user left, agent right, on one clock, for listening and for the stereo-only cross-check

### What the numbers mean

All stages are measured from the user's **last speech sample** to the agent's **first audible
sample**, on one `perf_counter` clock:

| Field | From → to |
|---|---|
| `v2v_ms` | end of user speech → first audible agent audio |
| `endpoint_ms` | end of user speech → turn committed (VAD + Smart Turn + waiting for the transcript) |
| `stt_ms` | end of user speech → final transcript |
| `llm_ttft_ms` | turn committed → first LLM token |
| `tts_ttfa_ms` | first LLM token → first TTS audio frame |
| `playout_ms` | first TTS audio frame → audible |

`endpoint + llm + tts + playout ≈ v2v`. The summary also re-measures the gaps from
`stereo.wav` alone with an energy VAD (the Coval method) as an independent check.

Every summary also states how much CPU **other processes** used during the run and marks
the run contaminated when they used more than 15%. This server is shared, and background
jobs changed results by several times. Results so far are in [MILESTONE1.md](MILESTONE1.md).

Limits of these numbers: replay is in-process, so there is **no network, WebRTC jitter
buffer or echo canceller** in them; add those when measuring from the deployment region.
The corpus is **synthetic speech**, which is cleaner and more fluent than real users and
flatters STT and turn detection. Replace it with real recordings of the same prompts
(same file layout and `manifest.json`) before treating any number as final.

## Speculation (milestone 2)

`--turn-mode` picks how a turn ends (default `eager`, or `SVA_TURN_MODE`):

| Mode | Behaviour |
|---|---|
| `smart_turn` | Milestone 1: Smart Turn commits the turn and the LLM starts then |
| `sequential` | Waits `--confirm-secs` (default 1.2) of silence, then starts the LLM. Safe, no speculation |
| `eager` | Starts the LLM at the provisional end and holds its output until the same confirmation. If the user keeps talking, the reply is withdrawn and never heard |

`--first-clause on|off` toggles the first-clause TTS flush. The paired comparison runs
`m1_baseline`, `m1_first_clause`, `sequential` and `eager` on the same utterances:

```bash
uv run python -m sva.harness.paired
```

It writes `runs/paired_<timestamp>/comparison.md`. The decisive row is **eager vs sequential**:
both arms have the same confirmation window, so the same safety, and any difference between
them is what speculation buys. Each summary also reports speculations launched and withdrawn,
and **stale audio**: agent audio heard before the turn was both finished and committed, which
must be 0.

## Interruptions and continuers (milestone 3)

These are on by default in `sequential` and `eager` modes. Switch them with
`--overlap on|off`, `--continuers on|off` and `--barge-secs 1.0`, or with `SVA_OVERLAP`,
`SVA_CONTINUERS` and `SVA_BARGE_SECS`.

When the user talks over a reply:

| What the user did | What the agent does |
|---|---|
| Any sound for 60 ms, 12 dB over the noise floor | Pauses at once (stop latency ≈ 75 ms) |
| Kept talking for 1.0 s | Barge-in: drops the rest of the reply and answers the user |
| "Wait", "stop", "hold on" (or «صبر کن», «وایسا») | Stops, without answering |
| Short sound: "mm-hmm", a cough | Resumes from the paused sample; the sound opens no turn |

Overlap replay (10 episodes, plus floor-holding pauses for continuers):

```bash
uv run python -m sva.harness.corpus overlap
```

```bash
uv run python -m sva.harness.run --corpus corpus/en_overlap --label m3_overlap
```

The summary adds stop and pause latency, barge-in false positives and false negatives, takeovers,
continuer counts, and **context fidelity**: each assistant message in the context must equal the
text that was actually played.

## Speculation options (milestone 4)

| Flag / env | Values | Default |
|---|---|---|
| `--speculation` / `SVA_SPECULATION` | `audio`: render the reply during the confirmation window and hold it at playback · `llm`: hold it in the LLM (milestone 2) | `audio` |
| `--stt-streaming` / `SVA_STT_STREAMING` | streaming Moonshine (partials, faster final) or Pipecat's batch service | `on` |
| `--branches` / `SVA_BRANCHES` | `A`: speculate on the final transcript · `AB`: also launch early on the last partial | `A` |

Every run also writes `events.jsonl`, the raw stage timeline including playback-gate and turn
decisions.

## Fallback ladder (milestone 5)

`--llm ladder` (or `SVA_LLM=ladder`) sends each request to an OpenAI-compatible primary,
`SVA_PRIMARY_LLM_URL` (default `http://127.0.0.1:8090/v1`), with `SVA_PRIMARY_LLM_MODEL` and
`SVA_PRIMARY_LLM_KEY`. If no first token arrives within `SVA_LLM_DEADLINE_SECS` (0.8), the
on-device model starts too, and the first token wins.

The circuit breaker opens after two consecutive misses, or at once on a connection error. While
open it uses the on-device model only, with no waiting, for 30 s. It then tries the primary again
(half-open). Going offline is announced once, spoken.

With no cloud keys here, `scripts/shaped_proxy.py` stands in for the cloud. It adds RTT, random
stalls or an outage. With `--fake` it streams a canned reply at cloud speed, so the stand-in
cloud doesn't compete with the on-device model for this machine's CPU:

```bash
uv run python scripts/shaped_proxy.py --fake --rtt 0.12 --stall-p 0.3 --stall-secs 4
```

`scripts/m5_smoke.ps1` runs the milestone 5 check: the same 5 utterances with and without the
ladder on a lossy link, then offline.

## English-tutoring mode (milestone 6)

On by default (`SVA_TUTOR=0` turns the lane off). It stays inactive until you ask for practice.
Durable settings are saved in `data/tutor_profile.json`, and after each live call the practice
report goes to `data/tutor/report-*.md`. Replay check:

```bash
uv run python -m sva.harness.corpus tutor
```

```bash
uv run python -m sva.harness.run --corpus corpus/en_tutor --label m6_tutor --tutor-report
```

## Tone, wellbeing and safety (milestone 7)

| Lane | Default | Switch | What it does |
|---|---|---|---|
| Tone hints | off | say "turn on tone hints", or `SVA_TONE=1` | Arousal/valence per turn (audeering wav2vec2, side process), smoothed with hysteresis. Gentler, briefer replies when you sound low or tense |
| Wellbeing (shadow) | off | `SVA_WELLBEING=1` plus `SVA_WELLBEING_PASSPHRASE` | Speaking rate, pauses and pitch range per turn go into the voice-biomarker engine as their own channel. Status is logged only |
| Safety scripts | on | `SVA_SAFETY_SCRIPTS=0` | Self-harm or red-flag symptoms in your words get a fixed script, not an LLM reply |

The consent wording and the safety scripts, both drafts for review, are in
[docs/consent_and_safety.md](docs/consent_and_safety.md). The tone model goes in
`models/tone/audeering-msp-dim` (CC BY-NC-SA 4.0) and runs in `envs/fa_asr`. The wellbeing worker
runs with the voice-biomarker project's own venv.

## Persian (milestone 8)

`SVA_LANGUAGE=fa` (or `run.ps1 -Persian`) switches the stack:

| Stage | Persian |
|---|---|
| STT | Nemotron 3.5 streaming, Persian fine-tune, in `envs/fa_asr` (segments decoded whole, about 0.3× real time) |
| TTS | Cilla Lite, woman's voice, streaming in `envs/cilla` (first audio about 0.2 s). `SVA_CILLA_MODEL=cilla-mini` is faster on weak CPUs |
| Turn-taking | Acoustic-first, since there is no Persian end-of-turn model. 1.6 s confirmation, plus a lexical hold: an open ending such as «و» or «که» waits 2.4 s |
| Prompt and continuers | Colloquial Persian prompt; «اوهوم», «آها», «بله», «خب» in the Cilla voice (pending native review) |
| Safety, tutoring | Persian patterns for both |

Replay check:

```bash
uv run python -m sva.harness.run --corpus corpus/fa --language fa --label fa
```

It reports CER per turn.

## Talk to it live

```bash
uv run python -m sva.bot -t webrtc
```

Then open http://localhost:7860/client. Needs a machine with a microphone; this server has none.

## Persian models

Chosen on 18 Nov 2026 and set as the defaults in `sva/config.py`. The Persian conversation
pipeline itself is planned for weeks 10–12.

| Role | Model | Licence | On this CPU |
|---|---|---|---|
| **TTS** | Cilla Lite, woman's voice (`mehdi-hf/cilla-lite`, Pocket TTS) | CC BY-NC 4.0: personal use only; gated | first streamed audio ≈ 200 ms |
| TTS, faster | Cilla Mini, parisa voice (`mehdi-hf/cilla-mini`) | same | first streamed audio ≈ 110 ms |
| **STT** | Nemotron 3.5 streaming, Persian fine-tune (`mehdi-hf/nemotron-asr-streaming-farsi`, 0.6B) | OpenMDW-1.1 | real-time factor 0.31 |

Round-trip test: each voice says the 10 test sentences, and Nemotron transcribes them. A lower
character error rate (CER) means clearer speech.

| Voice | CER |
|---|---|
| cilla_lite_woman | **1.4%** |
| cilla_lite_man | 2.2% |
| cilla_mini_parisa | 2.3% |
| ganji | 4.3% |
| gyro | 4.7% |
| mana (previous pick) | 5.0% |
| amir | 6.8% |
| reza_ibrahim | 9.9% |

This measures clarity, not naturalness. Native-listener ratings from the blind test below still
decide naturalness.

Both models need PyTorch, so each runs in its own venv. Cilla is gated: request access on its
Hugging Face page, then run `hf auth login`.

```bash
uv venv envs/cilla/.venv --python 3.12
```

```bash
uv pip install --python envs/cilla/.venv/Scripts/python.exe "pocket-tts>=4.0.1" typer soundfile msvc-runtime --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

```bash
uv venv envs/fa_asr/.venv --python 3.12
```

```bash
uv pip install --python envs/fa_asr/.venv/Scripts/python.exe "transformers>=5.18" torch soundfile librosa sentencepiece msvc-runtime --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

```bash
uv run python scripts/prefetch_models.py
```

Round-trip benchmark (writes `listening/persian/asr_roundtrip.json`):

```bash
envs/fa_asr/.venv/Scripts/python.exe scripts/bench_fa_asr.py
```

The released `pocket-tts` 4.0.1 loads Cilla Lite fine, even though its card asks for a fork: the
config flags it needs are in the release, and loading is strict. Cilla sometimes fails to stop
generating. Its card's `generate_chunk` retries or splits the sentence when that happens, which
makes some whole-sentence renders slow (up to 5 s). Streaming first audio is unaffected, but a
live Cilla service needs the same runaway guard.

## Persian listening test

```bash
uv run python -m sva.listening.persian_tts build
```

This builds 8 voices per sentence: the 5 Piper voices plus 3 Cilla voices. The Cilla voices are
skipped if `envs/cilla` or the models are missing.

Open `listening/persian/index.html`, have native speakers rate each clip, collect their
downloaded `results-*.json` files into `listening/persian/`, then:

```bash
uv run python -m sva.listening.persian_tts score listening/persian/results-*.json
```

## Tests

```bash
uv run pytest -q
```

## Not yet built (by design)

Ladder switching for STT and TTS (cloud Deepgram/Cartesia to local) needs cloud keys to test.
All eight milestones are built. What is still open needs things this machine lacks: cloud keys,
a microphone, native Persian listeners, an Azure key, and a clinician review. Persian STT and the Persian conversation pipeline are weeks 10–12.
