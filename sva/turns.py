"""Local two-threshold end of turn: a provisional end, then a confirmed one.

Deepgram Flux tells the pipeline "the user has probably finished"
(EagerEndOfTurn), then either "they really have" (EndOfTurn) or "they started
again" (TurnResumed). Pipecat's ``EagerUserTurnStrategies`` acts on exactly
those signals: it starts the LLM on the provisional transcript, holds every
frame of the reply in the LLM service's ``SpeculationGate``, and releases or
discards it when the turn resolves.

``LocalTurnService`` produces the same signals from on-device parts, so the
speculative path runs, and can be measured, without any cloud service:

    provisional end   VAD pause + Smart Turn says COMPLETE + transcript in hand
    confirmed end     the silence has lasted ``confirm_secs`` since speech ended
                      (``incomplete_secs`` if Smart Turn said INCOMPLETE)
    resumed           the user speaks again before confirmation

With ``eager=False`` it only emits the confirmed end: the "safe sequential"
arm, which waits out the same confirmation window before the LLM starts.

The confirmation window is what makes cut-offs rare: the milestone-1 baseline
committed on Smart Turn alone and answered half a sentence on 6 of 8 utterances
with a 700 ms mid-sentence pause. Speculation is what lets the window be long
without the user waiting for it, because generation runs inside it.

Place it right after the STT service. It swallows that service's per-segment
``TranscriptionFrame``s and re-emits one transcript per turn when the turn is
confirmed, so the context always gets the committed text, never a guess.

Milestone 3: overlap and continuers (needs a ``PlaybackGate``)
--------------------------------------------------------------
When the user starts speaking while a reply is playing, the service does not
interrupt at once ("any voice stops the bot" fires on 44.5% of backchannels
and noise in TurnBench). It pauses playback immediately, then decides:

    pause         on 60 ms of input energy above the adaptive noise floor,
                  before the VAD has confirmed speech (the VAD needs 200 ms);
                  if the VAD never confirms, playback resumes (a click, a bump)
    barge-in      speech has provably lasted ``barge_secs`` (the VAD reports a
                  stop 200 ms late, so the timer allows for it): flush playback
                  and open the user's turn, which interrupts the reply (Pipecat
                  cancels the LLM and TTS and keeps only the played text)
    stop phrase   the overlap's transcript is "wait", "stop", "hold on", ...:
                  flush and interrupt even though it was short; no user turn
    otherwise     a backchannel, cough or noise: resume from the paused sample.
                  Its transcript is dropped and it opens no turn.

A turn opened by a barge-in whose whole transcript is a bare backchannel or
stop phrase ("Mm-hmm.", "Hold on.") is committed empty, so the LLM does not
answer it.

Milestone 4: branch B (``early=True``)
--------------------------------------
With a streaming STT, the latest partial transcript is in hand when the VAD
stops, 0.2-0.5 s before the final. If Smart Turn says COMPLETE, the
speculation launches on that partial at once. When the final arrives it is
compared with the partial (case, punctuation and spacing ignored): equal, the
early reply stands; different, it is withdrawn and branch A relaunches on the
final. Only one speculation is ever in flight (Pipecat's rule), so this is
sequential re-speculation, never two parallel replies.

Continuers: when the user pauses mid-turn and Smart Turn says INCOMPLETE (they
are keeping the floor), after ``continuer_after_secs`` of silence the service
plays a quiet pre-rendered "mm-hm". Rules from the report: only after the user
has spoken ``continuer_min_speech_secs`` in this turn, at most one per
``continuer_refractory_secs``, never while a reply is active, cancelled the
moment the user speaks again, and never written to the context.
"""

from __future__ import annotations

import asyncio
import random
import re
import time

import numpy as np

from loguru import logger

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, EndOfTurnState
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.utils.time import time_now_iso8601


# Always-honoured stop intents (English and Persian), matched on the overlap's
# transcript. Short on purpose: a false match stops the agent mid-sentence.
STOP_PHRASES = re.compile(
    r"^\W*(wait|stop|hold on|hang on|one sec(ond)?|shh+|no no|صبر کن|وایسا|یه لحظه|بسه|نه نه)(\W|$)",
    re.IGNORECASE,
)
# A whole transcript that is only a backchannel or a stop phrase: no reply.
_BARE = re.compile(
    r"^\W*((m+ ?)?(m+[- ]?h+m+|uh[- ]?huh|yeah|yep|yes|right|okay|ok|sure|i see|aha|oh|hmm+|mm+|"
    r"wait|stop|hold on|hang on|one sec(ond)?)\W*)+$",
    re.IGNORECASE,
)


# Short answers that carry meaning even alone: never treated as bare.
_MEANINGFUL = {"no", "nope", "not", "why", "what", "how", "who", "when", "where"}


def _norm(text: str) -> str:
    """Like Pipecat's NormalizedMatch: case, punctuation, apostrophes, spacing ignored."""
    t = re.sub(r"['’]", "", text.casefold())
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


def is_bare(text: str) -> bool:
    """A backchannel or stop phrase alone, or a tiny non-word fragment.

    The fragment rule catches recognizer garble of backchannels (Moonshine
    hears a synthetic "mm-hmm" as "M. M. Hems." and "yeah" as "Yaffin"): at
    most 3 tokens and 6 letters, none of them a meaningful short word.
    """
    t = text.strip()
    if not t:
        return False
    if _BARE.match(t) and len(t.split()) <= 4:
        return True
    words = re.findall(r"[^\W\d_]+", t.lower())
    return 0 < len(words) <= 3 and sum(map(len, words)) <= 6 and not (set(words) & _MEANINGFUL)


class LocalTurnService(FrameProcessor):
    def __init__(
        self,
        *,
        turn_analyzer: BaseTurnAnalyzer,
        eager: bool = True,
        confirm_secs: float = 1.2,
        incomplete_secs: float = 2.0,
        transcript_timeout_secs: float = 3.0,
        playback=None,
        hold_audio: bool = False,
        early: bool = False,
        continues=None,
        hold_secs: float = 2.4,
        overlap: bool = True,
        barge_secs: float = 1.0,
        vad_start_secs: float = 0.2,
        vad_stop_secs: float = 0.2,
        onset_db: float = 12.0,
        onset_secs: float = 0.06,
        continuers=None,
        continuer_after_secs: float = 0.45,
        continuer_min_speech_secs: float = 1.5,
        continuer_refractory_secs: float = 8.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._analyzer = turn_analyzer
        self._eager = eager
        self._confirm_secs = confirm_secs
        self._incomplete_secs = incomplete_secs
        self._transcript_timeout = transcript_timeout_secs

        self._turn_open = False
        self._speaking = False
        self._complete = False
        self._segments: list[str] = []
        self._awaiting_transcript = False
        self._eager_pending = False
        self._confirm_ready = False
        self._timer: asyncio.Task | None = None
        self.stats = {"eager": 0, "resumed": 0, "confirmed": 0, "empty": 0}

        # Overlap handling (milestone 3). ``playback`` is a sva.playback.PlaybackGate.
        self._playback = playback
        self._overlap_enabled = overlap and playback is not None
        # Audio-level speculation (milestone 4): the reply renders during the
        # confirmation window and the playback gate holds it until confirmed.
        self._hold_audio = hold_audio and playback is not None
        self._early = early and eager
        # Language-specific semantic hold (Persian): a callable that says the
        # transcript ends mid-sentence, so the turn waits ``hold_secs``.
        self._continues = continues
        self._hold_secs = hold_secs
        self._speech_end = 0.0
        self._partial = ""  # latest interim transcript of the current segment
        self._eager_text = ""  # what the speculation in flight answers
        self._barge_secs = barge_secs
        self._overlap = False  # deciding: paused while the user speaks over a reply
        self._overlap_task: asyncio.Task | None = None
        self._discard_until = 0.0  # drop the transcript of a resumed overlap
        self._vad_start = vad_start_secs
        self._vad_stop = vad_stop_secs
        # Fast onset: energy above the noise floor while a reply plays.
        self._onset_db = onset_db
        self._onset_secs = onset_secs
        self._floor_db = -60.0
        self._loud_secs = 0.0
        self._fast_paused = False
        self._blip_task: asyncio.Task | None = None
        self._barge_turn = False  # the open turn was opened by a barge-in
        # Continuers. ``continuers`` is a sva.continuers.ContinuerBank (or None).
        self._continuers = continuers
        self._cont_after = continuer_after_secs
        self._cont_min_speech = continuer_min_speech_secs
        self._cont_refractory = continuer_refractory_secs
        self._cont_task: asyncio.Task | None = None
        self._last_continuer = -1e9
        self._turn_speech_secs = 0.0
        self._speech_started_at = 0.0
        self._rng = random.Random(7)
        # (perf_counter time, decision) for the harness: "pause", "barge",
        # "stop_phrase", "resume", "continuer".
        self.decisions: list[tuple[float, str]] = []
        self.stats.update({"early": 0, "early_hit": 0, "early_miss": 0, "lexical_holds": 0})
        self.stats.update({"overlaps": 0, "barge_ins": 0, "stop_phrases": 0, "resumed_playback": 0,
                           "continuers": 0, "dropped_overlap_transcripts": 0})

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self._analyzer.set_sample_rate(setup.audio_in_sample_rate)

    async def cleanup(self):
        await self._cancel_timer()
        for t in (self._overlap_task, self._cont_task, self._blip_task):
            if t:
                await self.cancel_task(t)
        await self._analyzer.cleanup()
        await super().cleanup()

    @property
    def text(self) -> str:
        return " ".join(s.strip() for s in self._segments if s.strip())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            self._analyzer.append_audio(frame.audio, self._speaking)
            await self.push_frame(frame, direction)
            if self._overlap_enabled:
                await self._watch_onset(frame)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self.push_frame(frame, direction)
            await self._on_speech_start(frame)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self.push_frame(frame, direction)
            await self._on_speech_stop(frame)
        elif isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
            if time.monotonic() < self._discard_until:
                # The transcript of an overlap that was judged a backchannel or
                # noise: it opens no turn, unless it was a stop intent.
                self._discard_until = 0.0
                await self._on_overlap_transcript(frame.text)
            else:
                # Held here; the turn's committed transcript is emitted on confirmation.
                await self._on_segment(frame.text)
        elif isinstance(frame, InterimTranscriptionFrame):
            if self._speaking and not self._overlap and frame.text:
                self._partial = frame.text
        else:
            await self.push_frame(frame, direction)

    # -- overlap (user speaks while a reply plays) -----------------------------
    def _now(self) -> float:
        return time.perf_counter()

    async def _watch_onset(self, frame: InputAudioRawFrame):
        """Pause on the first 60 ms of loud input, ahead of the VAD."""
        x = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) / 32768.0
        if x.size == 0:
            return
        db = 10 * np.log10(float(np.mean(x * x)) + 1e-10)
        dur = x.size / max(1, frame.sample_rate * frame.num_channels)
        if self._speaking or self._fast_paused or self._overlap:
            return
        if db < self._floor_db + 6:
            # Track the room's noise floor while nobody is talking.
            self._floor_db = 0.95 * self._floor_db + 0.05 * max(db, -90.0)
        if not self._playback.reply_active:
            self._loud_secs = 0.0
            return
        if db > max(self._floor_db + self._onset_db, -50.0):
            self._loud_secs += dur
            if self._loud_secs >= self._onset_secs:
                self._loud_secs = 0.0
                self._fast_paused = True
                self._playback.pause()
                self.decisions.append((self._now(), "pause"))
                self._blip_task = self.create_task(self._blip_check())
        else:
            self._loud_secs = 0.0

    async def _blip_check(self):
        # The VAD confirms speech after start_secs; allow it that plus slack.
        await asyncio.sleep(self._vad_start + 0.25)
        self._blip_task = None
        if self._fast_paused and not self._overlap:
            self._fast_paused = False
            self.decisions.append((self._now(), "resume_blip"))
            self._playback.resume()

    async def _on_overlap_start(self):
        self._overlap = True
        self._fast_paused = False
        if self._blip_task:
            task, self._blip_task = self._blip_task, None
            await self.cancel_task(task)
        self.stats["overlaps"] += 1
        if not self._playback.paused:
            self._playback.pause()
            self.decisions.append((self._now(), "pause"))
        # The VAD started start_secs into the speech and reports a stop
        # stop_secs after it ends, so "still speaking" at this point means the
        # speech has really lasted barge_secs.
        wait = max(0.05, self._barge_secs - self._vad_start + self._vad_stop)
        self._overlap_task = self.create_task(self._decide_after(wait))

    async def _decide_after(self, secs: float):
        await asyncio.sleep(secs)
        self._overlap_task = None
        if self._overlap and self._speaking:
            await self._barge_in("barge")

    async def _barge_in(self, why: str):
        """The user is taking the floor: drop the rest of the reply and open their turn."""
        self._overlap = False
        self.stats["barge_ins" if why == "barge" else "stop_phrases"] += 1
        self.decisions.append((self._now(), why))
        self._playback.flush()
        if why == "barge":
            # Opening the user's turn interrupts the reply (the turn strategy
            # broadcasts the InterruptionFrame); the speech so far is already
            # in the STT, so nothing of the turn is lost.
            self._turn_open = True
            self._barge_turn = True
            self._segments = []
            self._turn_speech_secs = 0.0
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        else:
            await self.broadcast_interruption()

    async def _on_overlap_stop(self):
        """Short overlap: a backchannel, cough or noise. Keep talking."""
        self._overlap = False
        if self._overlap_task:
            task, self._overlap_task = self._overlap_task, None
            await self.cancel_task(task)
        self._analyzer.clear()  # it must not count toward the next turn
        self._discard_until = time.monotonic() + self._transcript_timeout
        self.stats["resumed_playback"] += 1
        self.decisions.append((self._now(), "resume"))
        self._playback.resume()

    async def _on_overlap_transcript(self, text: str):
        if text and STOP_PHRASES.search(text.strip()) and self._playback.reply_active:
            await self._barge_in("stop_phrase")
        else:
            self.stats["dropped_overlap_transcripts"] += 1
            logger.debug(f"{self}: dropped overlap transcript {text!r}")

    # -- continuers --------------------------------------------------------------
    async def _maybe_continuer(self, speech_end: float):
        if not (self._continuers and self._playback) or self._complete or not self._turn_open:
            return
        if self._turn_speech_secs < self._cont_min_speech:
            return
        if speech_end - self._last_continuer < self._cont_refractory:
            return
        self._cont_task = self.create_task(self._continuer_at(speech_end + self._cont_after))

    async def _continuer_at(self, when: float):
        await asyncio.sleep(max(0.0, when - time.monotonic()))
        self._cont_task = None
        if self._speaking or not self._turn_open or self._playback.reply_active:
            return
        pcm, sr = self._continuers.pick(self._rng)
        if self._playback.play_continuer(pcm, sr):
            self._last_continuer = time.monotonic()
            self.stats["continuers"] += 1
            self.decisions.append((self._now(), "continuer"))

    async def _cancel_continuer(self):
        if self._cont_task:
            task, self._cont_task = self._cont_task, None
            await self.cancel_task(task)
        if self._playback is not None and self._playback.continuer_playing:
            self._playback.cancel_continuer()

    # -- events --------------------------------------------------------------
    async def _on_speech_start(self, frame: VADUserStartedSpeakingFrame):
        await self._cancel_continuer()
        self._speech_started_at = time.monotonic()
        self._partial = ""
        if self._overlap_enabled and (self._playback.reply_active or self._fast_paused) and not self._overlap:
            # The user is talking over a reply that is actually playing (a
            # speculation held in the LLM is not "playing"; it is handled below).
            self._speaking = True
            await self._on_overlap_start()
            return
        self._speaking = True
        self._complete = False
        self._confirm_ready = False
        await self._cancel_timer()
        self._analyzer.update_vad_start_secs(frame.start_secs)
        if self._eager_pending:
            # TurnResumed: the provisional end was wrong, drop what it started.
            self._eager_pending = False
            self._eager_text = ""
            self.stats["resumed"] += 1
            logger.debug(f"{self}: user resumed, withdrawing the speculative reply")
            await self.push_frame(UserTurnResponseCancelFrame())
        if not self._turn_open:
            self._turn_open = True
            self._segments = []
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

    async def _on_speech_stop(self, frame: VADUserStoppedSpeakingFrame):
        self._speaking = False
        speech_end = time.monotonic() - frame.stop_secs
        if self._overlap:
            await self._on_overlap_stop()
            return
        self._turn_speech_secs += max(0.0, speech_end - self._speech_started_at)
        self._speech_end = speech_end
        self._awaiting_transcript = True
        state, _ = await self._analyzer.analyze_end_of_turn()
        self._complete = state == EndOfTurnState.COMPLETE
        wait = self._confirm_secs if self._complete else self._incomplete_secs
        self._timer = self.create_task(self._confirm_after(speech_end + wait, speech_end))
        await self._maybe_early()
        await self._maybe_eager()
        await self._maybe_continuer(speech_end)

    async def _on_segment(self, text: str):
        if text and text.strip():
            self._segments.append(text)
        self._awaiting_transcript = False
        self._partial = ""
        if self._continues is not None and self._complete and not self._speaking and self._continues(self.text):
            # The words leave the sentence open: the speaker is holding the floor.
            self.stats["lexical_holds"] += 1
            self._complete = False
            await self._cancel_timer()
            self._timer = self.create_task(self._confirm_after(self._speech_end + self._hold_secs, self._speech_end))
            if self._eager_pending:
                self._eager_pending = False
                self._eager_text = ""
                await self.push_frame(UserTurnResponseCancelFrame())
        if self._eager_pending and self._eager_text and _norm(self._eager_text) != _norm(self.text):
            # Branch B guessed from a partial that the final contradicts.
            self.stats["early_miss"] += 1
            self._eager_pending = False
            self._eager_text = ""
            logger.debug(f"{self}: early speculation missed, relaunching on the final transcript")
            await self.push_frame(UserTurnResponseCancelFrame())
        elif self._eager_pending and self._eager_text:
            self.stats["early_hit"] += 1
        await self._maybe_eager()
        await self._maybe_commit()

    async def _confirm_after(self, deadline: float, speech_end: float):
        await asyncio.sleep(max(0.0, deadline - time.monotonic()))
        self._confirm_ready = True
        # A transcript that never comes (silence segment) must not hold the turn.
        late = speech_end + self._transcript_timeout - time.monotonic()
        if self._awaiting_transcript and late > 0:
            await asyncio.sleep(late)
        self._awaiting_transcript = False
        self._timer = None
        await self._maybe_commit()

    # -- decisions -----------------------------------------------------------
    async def _maybe_early(self):
        """Branch B: speculate on the last partial while the final is decoding."""
        if not self._early or self._eager_pending or not self._turn_open or self._barge_turn:
            return
        if self._speaking or not self._complete or not self._awaiting_transcript or not self._partial:
            return
        text = " ".join([*(x.strip() for x in self._segments if x.strip()), self._partial.strip()])
        self._eager_pending = True
        self._eager_text = text
        self.stats["eager"] += 1
        self.stats["early"] += 1
        if self._hold_audio:
            self._playback.hold()
        await self.push_frame(EagerTranscriptionFrame(text, "", time_now_iso8601(), None))

    async def _maybe_eager(self):
        if not self._eager or self._eager_pending or not self._turn_open:
            return
        if self._speaking or not self._complete or self._awaiting_transcript or not self.text:
            return
        self._eager_pending = True
        self._eager_text = ""  # branch A answers the final transcript itself
        self.stats["eager"] += 1
        if self._hold_audio:
            self._playback.hold()
        await self.push_frame(EagerTranscriptionFrame(self.text, "", time_now_iso8601(), None))

    async def _maybe_commit(self):
        if not self._turn_open or self._speaking or not self._confirm_ready or self._awaiting_transcript:
            return
        text = self.text
        await self._cancel_continuer()
        self._turn_speech_secs = 0.0
        if self._barge_turn and text and is_bare(text):
            # "Mm-hmm." or "Hold on." that ran long enough to count as a
            # barge-in: the reply is already stopped; do not answer it.
            self.stats["suppressed_barge_turns"] = self.stats.get("suppressed_barge_turns", 0) + 1
            self.decisions.append((self._now(), "suppressed"))
            text = ""
        self._barge_turn = False
        self._turn_open = False
        self._eager_pending = False
        self._eager_text = ""
        self._partial = ""
        self._confirm_ready = False
        self._segments = []
        if text:
            self.stats["confirmed"] += 1
            await self.push_frame(TranscriptionFrame(text, "", time_now_iso8601(), None, finalized=True))
        else:
            self.stats["empty"] += 1
        await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def _cancel_timer(self):
        if self._timer:
            task, self._timer = self._timer, None
            await self.cancel_task(task)
