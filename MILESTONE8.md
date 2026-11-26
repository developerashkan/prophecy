# Milestone 8 (weeks 10–12), 26 Nov 2026: the Persian pipeline, and a one-command install

**Status: built and running end to end on this machine. The exit criterion is partly met.** The
criterion is a Persian baseline measured on PSRB and on in-house sets.

- **The in-house baseline is measured.** On 6 Persian turns, recognition CER is 0–7% on 5 of them,
  and voice-to-voice P50 is 3.65 s.
- **PSRB is not.** The held-out Persian benchmark named in the report was not available here, so
  that half of the criterion is still owed. The in-house set is synthetic speech from Piper's
  Persian voices, which flatters recognition.

## One command

```bash
powershell -ExecutionPolicy Bypass -File install.ps1
```

1. **uv:** installs it if missing; uv then fetches Python 3.12.
2. **Main venv:** `uv sync`.
3. **Side venvs:** two PyTorch venvs, from pinned `requirements/fa_asr.txt` and
   `requirements/cilla.txt` (CPU torch).
4. **Models:** every one of them (LLM, Moonshine, Whisper, Piper, Kokoro, Nemotron Farsi, Cilla,
   tone).
5. **Corpora:** the four replay corpora.
6. **Tests:** runs the 90 tests.

It is idempotent. The gated Cilla voice is reported with exact steps instead of failing the
install, so English always works. `run.ps1` then starts the local LLM and the bot (`-Persian`,
`-Replay`).

**Verified on a fresh clone:** `git clone` into an empty folder, then `install.ps1`, with models
shared through `SVA_MODELS_DIR` so the 8 GB was not downloaded twice. Everything else ran from
nothing: uv sync (135 packages), both side venvs, the model checks, the corpus builds and the
tests. The first fresh run found a real bug, a model path printed relative to the checkout, and it
was fixed. See "Fresh-clone install" below for the result.

## The Persian stack (`SVA_LANGUAGE=fa`, `sva/persian/`)

| Stage | What | Measured here |
|---|---|---|
| STT | Nemotron 3.5 streaming, Persian fine-tune (0.6B, OpenMDW), worker in `envs/fa_asr`, each segment decoded with 1.12 s look-ahead | CER 0–7% on 5 of 6 turns; about 1.1–1.3 s per 3 s segment |
| TTS | Cilla Lite, woman's voice (Pocket TTS, CC BY-NC), streaming worker in `envs/cilla`, cancellable within a chunk, runaway guard | first audio chunk 0.22 s; a cancel stopped it 0.43 s in |
| LLM | the local Qwen2.5-1.5B with a colloquial Persian prompt | replies were Persian; quality is the weak link (below) |
| Turn-taking | `AcousticTurnAnalyzer` (every pause is a candidate end) with a 1.6 s confirmation, plus a lexical hold: a turn ending in «و», «که», «ولی», «یعنی» or a filler waits 2.4 s, and any speculation is withdrawn | 0 false cutoffs in the run, including the turn with a 1 s pause after «و» |
| Continuers | «اوهوم», «آها», «بله», «خب», rendered once in the Cilla voice and cached | pending native-speaker review |
| Also Persian | safety scripts and tutoring requests (milestones 6–7) | unit-tested |

The round trip shows the two models agree: Cilla's "سلام! هوای تهران امروز آفتابی است. فردا هم
همین‌طور خواهد بود." came back from Nemotron word for word, with «آفتابیست» as the only spelling
difference.

## Replay, `runs/…_m8_fa` (6 turns, Persian user voices amir, gyro, ganji)

| Turn | Said | Heard | CER | V2V ms |
|---|---|---|---|---|
| greet | سلام، امروز حالت چطوره؟ | سلام | 0.78 | 6,596 |
| dinner | یه پیشنهاد خوب برای شام امشب داری؟ | یه پیشنهاد خوب برای شام انشبداری | 0.04 | 3,079 |
| weather | فردا هوای تهران چطوره؟ | فردا هوای تهران چطوره | 0.00 | 3,660 |
| hold | دیروز رفتم بازار و … یه کم میوه خریدم. | دیروز رفتم بازار یه کم میوه خریدن | 0.07 | 3,719 |
| sleep | چطوری می‌تونم شب‌ها بهتر بخوابم؟ | چطوری می‌تونن شب‌ها بهتر بخوابم | 0.04 | 3,650 |
| book | یه کتاب خوب برای آخر هفته معرفی کن. | یه کتاب خوب برای آخر هفته معرفی کن | 0.00 | 3,484 |

All 6 turns were answered, with 0 timeouts and 0 false cutoffs. V2V was P50 3.65 s and P95 6.6 s;
the design sets Persian a slower target than English.

**The first turn lost its second half.** The recogniser's first decode after loading took about
6 s, so «امروز حالت چطوره» missed the turn's 3 s transcript timeout. The worker now runs a warm-up
decode before it reports ready. That fix is not yet re-measured.

## What the first runs found

1. **Pipeline start timed out.** The workers load for 10–30 s, which is longer than Pipecat's
   start timeout. They now load in the background, the first request waits for them, and replays
   hold the simulated user until every worker is ready (`task.sva_ready`).
2. **Memory is the constraint.** The LLM (1.7 GB), Nemotron in fp32 (about 2.8 GB) and Cilla
   together left 12–93 MB free on this 8 GB machine. Int8-quantizing Nemotron made it worse:
   3.6 GB peak, slower loading, and CER on the hold clip went from 0.07 to 0.18. It is an opt-in
   switch (`SVA_FA_QUANT=1`), not the default. The Persian stack wants 16 GB, or a cloud LLM.
3. **Cilla Lite can fall below real time** while the LLM is generating on the same 4 cores. That
   leaves gaps mid-reply: the replay's simulated user once took a gap for the end of the reply
   and spoke into the tail (114 ms counted as stale audio). `SVA_CILLA_MODEL=cilla-mini` is about
   twice as fast.

## Limits

- **The local LLM is weak in Persian.** The report found general frontier models beat
  Persian-specific fine-tunes, with Gemma the strongest open family. A cloud LLM (`SVA_LLM`) or a
  larger local model would help most.
- **The Persian STT is segmented,** so there are no partial transcripts and branch B speculation
  is off. Nemotron is a cache-aware streaming model; NeMo's streaming API would give partials.
- **Not done:** the PSRB benchmark, per-accent reporting, and native listener ratings of the
  voices. Dual-channel Persian conversation recording (25–50 h, consented) has not started; it is
  the path to a Persian turn model.
- **Windows only.** The installer, the launcher and the side-venv paths are Windows-specific.

## Fresh-clone install

`git clone` into an empty folder, then `powershell -ExecutionPolicy Bypass -File install.ps1`.
**Exit 0:**

1. `uv sync` installed 135 packages.
2. `envs\fa_asr` and `envs\cilla` were built from the pinned requirements.
3. All models were verified (shared through `SVA_MODELS_DIR`).
4. The four corpora (`en`, `en_overlap`, `en_tutor`, `fa`) were synthesized from nothing.
5. **90 tests passed.**

Then, from the clone's own side venvs, Cilla said «یه کتاب خوب برای آخر هفته معرفی کن» and
Nemotron heard exactly that.

The first fresh run failed at the model step: `prefetch_models.py` printed paths relative to the
checkout, which crashes when models live elsewhere. That is fixed (commit 319370d); the second
run is the one above.

**Not tested here:** a download of every model from an empty models folder on a new machine, and
installing uv itself. uv was already present, so the astral.sh install branch has not run here.
Each model download was exercised when it was first fetched in earlier milestones.
