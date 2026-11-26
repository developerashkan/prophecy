# Milestone 3 results (weeks 4–5), 26 Nov 2026

**Status: met on the on-device stack (rung 3), on synthetic overlaps.** The exit criterion is the
stop-latency and context-fidelity gates.

| Gate | Result | Target |
|---|---|---|
| Stop latency (user onset → agent silent) | **74 ms** P50, **90 ms** P95 | ≤ 200 ms |
| Barge-in false positives (agent stopped for a backchannel or noise) | **0 of 5** | ≤ 5% |
| Barge-in false negatives (agent kept talking over a real interruption) | **0 of 5** | ≤ 5% |
| Context fidelity (context = played text) | **14 of 14** replies | 100% |
| Takeovers (a backchannel or noise got its own reply) | **0** | 0 |

There are only 10 overlap events: the rates show the mechanism works, not that it is
statistically tight. The corpus is synthetic speech.

## What was built

- **`PlaybackGate`** (`sva/playback.py`) sits just before the output transport.
  - It holds a reply's frames in order and releases audio in 20 ms pieces, at most 60 ms ahead
    of the play head.
  - So it can **pause within one chunk**, **resume** from the exact sample, or **flush**.
  - A TTS text frame waits behind the audio it belongs to. Text therefore reaches the context
    only once its audio has played. Pausing blocks audio only, so the text of a sentence that
    already played is not lost if the reply is then flushed.
- **Pause, decide, resume** (`sva/turns.py`):
  - **Pause:** after 60 ms of input energy 12 dB above an adaptive noise floor, while a reply
    is playing, without waiting for the VAD's 200 ms confirmation. If the VAD never confirms
    (a click or a cough), playback resumes.
  - **Barge-in:** speech has provably lasted `barge_secs` (1.0 s). The timer allows for the
    VAD reporting a stop 200 ms late; ignoring that lag made every backchannel a barge-in in
    the first run. On a barge-in the reply is flushed, the user's turn opens, and Pipecat
    cancels the LLM and TTS.
  - **Stop phrase:** "wait", "stop", "hold on", "hang on", plus Persian «صبر کن», «وایسا»,
    «یه لحظه». These are honoured even when short, with no reply.
  - **Otherwise** it was a backchannel or noise: resume. Its transcript is dropped, it opens
    no turn, and its audio is cleared from Smart Turn's buffer.
  - **Bare barge-in turns:** a barge-in turn whose whole transcript is a backchannel or stop
    phrase is committed empty, so the LLM does not answer it. This also covers recogniser
    garble such as "M. M. Hems." for "mm-hmm".
- **Rule-based continuers** (`sva/continuers.py`):
  - A quiet "mm-hmm" / "uh-huh" / "yeah" / "right" / "okay" in the agent's own Piper voice,
    about 5 dB quieter than replies, never the same clip twice in a row.
  - Rules: it plays 0.45 s into a pause that Smart Turn judges INCOMPLETE, only after the user
    has spoken for at least 1.5 s in this turn, at most once per 8 s, and never while a reply
    is active.
  - It is cancelled when the user speaks. It never enters the context and never cancels a
    speculation.
- **Pipeline:** empty-turn recovery is off ("please repeat that" would answer a dropped
  backchannel). The profile flags are `overlap`, `barge_secs` and `continuers`.
- **Overlap corpus** (`python -m sva.harness.corpus overlap`). Ten episodes, each asking for a
  long answer and then cutting in 2.5 s into the reply:
  - 3 real barge-ins
  - 3 backchannels
  - 2 stop phrases
  - 2 cough-like noise bursts
  - plus 4 turns with a 1 s floor-holding pause ("…and [pause] I bought apples")
- **New metrics:** stop and pause latency, barge-in false positives and false negatives,
  takeovers, resume gap, continuer rate and placement, and context fidelity. Fidelity
  compares each assistant message in the context with the text that left the output
  transport.
- **41 unit tests**, all passing (17 new).

## Replay, `runs/20261126-103842_rung3-on-device_m3_overlap`

Eager mode, Moonshine · Qwen2.5-1.5B (CPU) · Piper. Background CPU was light (P50 1.5%), but
free memory dipped to 109 MB, so the latency columns are indicative only.

| Overlap | Kind | Decision | Agent silent after | Then |
|---|---|---|---|---|
| ep0 | barge | barge | 48 ms | answered the new request |
| ep1 | backchannel ("Mm-hmm.") | resume | 90 ms | resumed after 883 ms |
| ep2 | noise | resume (VAD never fired) | 85 ms | resumed after 373 ms |
| ep3 | stop ("Wait.") | stop phrase | 79 ms | resumed, then stopped for good at 1,022 ms |
| ep4 | backchannel ("Yeah.") | resume | 65 ms | resumed after 684 ms |
| ep5 | barge | barge | 55 ms | answered |
| ep6 | noise | resume | 69 ms | resumed after 371 ms |
| ep7 | backchannel ("Uh-huh.") | resume | 86 ms | resumed after 658 ms |
| ep8 | barge | barge | 74 ms | answered |
| ep9 | stop ("Hold on.") | stop phrase | 84 ms | stopped for good at 1,330 ms |

- **Continuers:** 3 of the 4 floor-holding pauses got one. None started over user speech.
- **The missed pause** ("The thing about my job is that…"): Smart Turn judged it COMPLETE, so
  no continuer played. With a 1.0 s pause, the 1.2 s window then confirmed the turn before the
  VAD reported the user resuming, which is the only false cutoff in the run.
- **Regression check:** the 7 mid-pause utterances of the milestone 2 corpus, with everything
  on (`runs/20261126-104109_…_m3_regress_midpause`). 0 false cutoffs, 0 stale audio, fidelity
  7 of 7, V2V P50 1,849 ms. No continuers fired there: Smart Turn called those pauses complete.

## What the numbers say

1. **Pausing on energy is what meets the 200 ms gate.** The VAD alone needs 200 ms to confirm
   speech, and its start events came 340–440 ms after onset in the first run. Energy onset
   plus the 60 ms lead gives 74 ms.
2. **The decision can be slow because the agent is already quiet.** With a 1.0 s barge-in
   threshold, a real interruption is flushed about 1 s in, but the user stopped hearing the
   agent at 74 ms. A backchannel costs a 0.4–0.9 s pause, then the reply continues, the
   "false-interruption resume" behaviour from the report.
3. **Stop phrases are only as fast as the STT.** "Wait." is too short to be a barge-in, so the
   agent resumes and then stops when Moonshine's transcript arrives, 1.0–1.3 s after onset.
   A streaming recogniser with partial transcripts (Deepgram Flux, or the Nemotron Farsi
   model for Persian) would bring this to about 300 ms. Until then the user hears up to a
   second of resumed speech before the stop.
4. **Context fidelity is sentence-granular.** Piper has no word timestamps, so a sentence cut
   in the middle is not written to the context at all. The context never holds unheard text,
   but it can miss the half sentence that was heard. A TTS with word timestamps (Cartesia has
   them) would make it exact.
5. **Continuers overlap the user's resumption.** In all 3 cases the user started again while
   the clip was playing. The continuer starts 0.45 s into a 1 s pause, and the clip itself
   lasts about 0.5 s. They were cut within about 200 ms (the VAD start). This is human-like,
   but a shorter clip set or a later anchor would reduce it.

## Limits

- Synthetic speech, 10 overlap events, and a clean user channel: there is no echo in replay.
  Live use needs the WebRTC echo canceller (the bot uses it) before energy onset is safe.
  Echo leaking into the microphone would make the agent pause itself.
- The noise floor adapts but has not been tested against real background noise.
- Continuer clips use the Piper voice even when a cloud TTS voice is configured.
- Persian continuers («اوهوم», «آها», «بله», «خب») wait for a native-speaker review.

## Next (milestone 4, weeks 6–7)

Multi-branch speculation behind a flag, and a VAP backchannel model in shadow mode, each against
the week-4 baseline. Streaming partial transcripts (cloud STT, or Nemotron for Persian) would
also fix the stop-phrase latency above.
