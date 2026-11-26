"""A transport that replays recorded user speech and timestamps the agent's audio.

This machine has no microphone, and the report's test method is offline
replay anyway: identical audio through the pipeline, so two configurations can
be compared turn by turn.

How time is kept
----------------
Everything uses ``time.perf_counter()``.

* Input: 20 ms chunks are pushed on an absolute schedule (t0 + k * 20 ms), the
  way a microphone delivers them. The wall time of each chunk is recorded, so
  the exact moment the user's last speech sample entered the pipeline is known.
* Output: ``write_audio_frame`` behaves like a sound card with a short
  buffer. A chunk starts playing at ``max(now, end of previous chunk)`` and the
  call blocks until then. That play-start time is what gets recorded, so "first
  agent audio" means the first audible sample a listener would hear, not the
  moment TTS produced bytes.

A ``SimulatedUser`` decides when to say the next scripted utterance: after the
agent has answered and then been quiet for ``response_gap`` seconds, or after
``reply_timeout`` with no answer at all.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np

from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame, StartFrame, TTSAudioRawFrame
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams

CHUNK_MS = 20
# int16 amplitude above which an output sample counts as audible agent speech.
# Pipecat's auto-silence is exact zeros; TTS output never sits this low for
# long. About -50 dBFS.
AUDIBLE = 100


@dataclass
class Utterance:
    """One scripted user utterance, mono int16 at the input rate."""

    id: str
    text: str
    pcm: np.ndarray
    speech_end_s: float  # where speech ends inside pcm (trailing silence excluded)
    tags: list[str] = field(default_factory=list)
    # Overlap scenarios (milestone 3): start this many seconds after the agent
    # began answering the previous utterance, i.e. while it is still talking.
    overlap_after: float | None = None
    speech_start_s: float = 0.0  # where speech starts inside pcm
    # False for backchannels, noise and "wait": no reply is expected, so the
    # next utterance does not wait for one.
    expects_reply: bool = True


@dataclass
class TurnRecord:
    id: str
    text: str
    tags: list[str]
    t_start: float
    t_speech_end: float
    t_bot_onset: float | None = None
    t_bot_end: float | None = None
    timed_out: bool = False
    t_speech_start: float | None = None
    overlap: bool = False
    expects_reply: bool = True


class SimulatedUser:
    def __init__(
        self,
        utterances: list[Utterance],
        sample_rate: int,
        *,
        lead_in: float = 1.5,
        response_gap: float = 0.8,
        reply_timeout: float = 12.0,
        tail: float = 1.5,
        reply_complete=None,
        ready=None,
    ):
        self.utterances = utterances
        # Optional callable: has the agent finished generating its reply? Without
        # it, a long pause between two sentences of a slow reply looks like the
        # end of the reply and the simulated user talks over the rest.
        self.reply_complete = reply_complete
        # Optional callable: are the agent's models loaded? The first utterance
        # waits for it (Persian workers take 10-30 s to load).
        self.ready = ready
        self.sr = sample_rate
        self.lead_in = lead_in
        self.response_gap = response_gap
        self.reply_timeout = reply_timeout
        self.tail = tail

        self.turns: list[TurnRecord] = []
        self.done = asyncio.Event()
        self.t0: float | None = None

        self._idx = 0  # next utterance to say
        self._playing: np.ndarray | None = None
        self._pos = 0
        self._wait_until: float | None = None
        self._finished_at: float | None = None

        # Written by the output side.
        self.bot_last_voice: float | None = None
        # Every audible agent stretch (first, last sample time, TTS context id),
        # for the stale-audio check: agent audio heard before its turn was
        # confirmed. The context id ties audio to the reply that produced it.
        self.bot_voice: list[tuple[float, float, str | None]] = []
        self.side_voice: list[tuple[float, float]] = []  # continuer clips

    # -- called by the output transport ------------------------------------
    def on_bot_audio(self, t_play: float, pcm: np.ndarray, sample_rate: int, context_id: str | None = None,
                     reply: bool = True) -> None:
        loud = np.flatnonzero(np.abs(pcm.astype(np.int32)) > AUDIBLE)
        if loud.size == 0:
            return
        t_first = t_play + loud[0] / sample_rate
        t_last = t_play + (loud[-1] + 1) / sample_rate
        if not reply:
            # A continuer ("mm-hmm") is not an answer: the user keeps waiting.
            self.side_voice.append((t_first, t_last))
            return
        self.bot_last_voice = t_last
        self.bot_voice.append((t_first, t_last, context_id))
        if self.turns:
            turn = self.turns[-1]
            if t_first >= turn.t_speech_end and (turn.expects_reply or turn.t_bot_onset is None):
                if turn.t_bot_onset is None:
                    turn.t_bot_onset = t_first
                turn.t_bot_end = t_last

    # -- called by the input transport every chunk --------------------------
    def next_chunk(self, now: float, n: int) -> np.ndarray:
        if self.t0 is None:
            self.t0 = now
            self._wait_until = now + self.lead_in

        if self._playing is not None:
            chunk = self._playing[self._pos : self._pos + n]
            self._pos += n
            if self._pos >= len(self._playing):
                self._playing = None
            if len(chunk) < n:
                chunk = np.pad(chunk, (0, n - len(chunk)))
            return chunk

        self._maybe_start_next(now)
        if self._playing is not None:
            return self.next_chunk(now, n)
        return np.zeros(n, dtype=np.int16)

    def _maybe_start_next(self, now: float) -> None:
        if self.done.is_set():
            return
        nxt = self.utterances[self._idx] if self._idx < len(self.utterances) else None
        if self.turns and nxt is not None and nxt.overlap_after is not None:
            # Talk over the reply: start once the agent has been audible for
            # overlap_after seconds in answer to the previous utterance.
            prev = self.turns[-1]
            if prev.t_bot_onset is None:
                if now - prev.t_speech_end >= self.reply_timeout:
                    prev.timed_out = True
                else:
                    return
            elif now < prev.t_bot_onset + nxt.overlap_after:
                return
            self._start(nxt, now)
            return
        if self.turns:
            turn = self.turns[-1]
            answered = turn.t_bot_onset is not None or (
                not turn.expects_reply and now - turn.t_speech_end >= 1.0
            )
            quiet = (
                answered
                and self.bot_last_voice is not None
                and now - self.bot_last_voice >= self.response_gap
                and (self.reply_complete is None or self.reply_complete())
            )
            timed_out = not answered and now - turn.t_speech_end >= self.reply_timeout
            if timed_out:
                turn.timed_out = True
            if not (quiet or timed_out):
                return
            if self._idx >= len(self.utterances):
                if self._finished_at is None:
                    self._finished_at = now
                if now - self._finished_at >= self.tail:
                    self.done.set()
                return
        elif now < (self._wait_until or now):
            return
        elif self.ready is not None and not self.ready():
            self._wait_until = now + self.lead_in  # keep the lead-in after the models are up
            return

        self._start(self.utterances[self._idx], now)

    def _start(self, u: Utterance, now: float) -> None:
        self._idx += 1
        self._playing = u.pcm
        self._pos = 0
        self.turns.append(
            TurnRecord(
                id=u.id,
                text=u.text,
                tags=list(u.tags),
                t_start=now,
                t_speech_end=now + u.speech_end_s,
                t_speech_start=now + u.speech_start_s,
                overlap=u.overlap_after is not None,
                expects_reply=u.expects_reply,
            )
        )


class Tape:
    """Wall-clock-stamped audio, for writing the stereo recording afterwards."""

    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self.chunks: list[tuple[float, np.ndarray]] = []

    def add(self, t: float, pcm: np.ndarray) -> None:
        self.chunks.append((t, pcm.copy()))

    def render(self, t0: float, sample_rate: int, duration: float) -> np.ndarray:
        out = np.zeros(int(duration * sample_rate) + 1, dtype=np.int16)
        for t, pcm in self.chunks:
            if self.sr != sample_rate:
                from scipy.signal import resample_poly

                g = np.gcd(self.sr, sample_rate)
                pcm = resample_poly(pcm.astype(np.float32), sample_rate // g, self.sr // g)
                pcm = np.clip(pcm, -32768, 32767).astype(np.int16)
            i = int(round((t - t0) * sample_rate))
            if i < 0 or i >= len(out):
                continue
            j = min(len(out), i + len(pcm))
            out[i:j] = pcm[: j - i]
        return out


class ReplayInput(BaseInputTransport):
    def __init__(self, user: SimulatedUser, tape: Tape, params: TransportParams):
        super().__init__(params)
        self._user = user
        self._tape = tape
        self._task: asyncio.Task | None = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        if self._task is None:
            self._task = self.create_task(self._run())

    async def _run(self):
        sr = self.sample_rate
        n = sr * CHUNK_MS // 1000
        period = CHUNK_MS / 1000
        t_next = time.perf_counter()
        while not self._user.done.is_set():
            now = time.perf_counter()
            if now < t_next:
                await asyncio.sleep(t_next - now)
            t = t_next
            pcm = self._user.next_chunk(t, n)
            self._tape.add(t, pcm)
            await self.push_audio_frame(
                InputAudioRawFrame(audio=pcm.astype(np.int16).tobytes(), sample_rate=sr, num_channels=1)
            )
            t_next += period
            # If the loop fell behind (CPU contention), catch up rather than
            # bunching chunks: real microphones do not deliver audio early.
            if time.perf_counter() - t_next > 0.2:
                t_next = time.perf_counter()

    async def cleanup(self):
        if self._task:
            await self.cancel_task(self._task)
            self._task = None
        await super().cleanup()


class ReplayOutput(BaseOutputTransport):
    def __init__(self, user: SimulatedUser, tape: Tape, params: TransportParams):
        super().__init__(params)
        self._user = user
        self._tape = tape
        self._play_end: float | None = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        pcm = np.frombuffer(frame.audio, dtype=np.int16)
        dur = len(pcm) / frame.sample_rate
        now = time.perf_counter()
        t_play = now if self._play_end is None else max(now, self._play_end)
        self._play_end = t_play + dur
        if t_play > now:
            await asyncio.sleep(t_play - now)
        self._tape.add(t_play, pcm)
        self._user.on_bot_audio(t_play, pcm, frame.sample_rate, getattr(frame, "context_id", None),
                                reply=isinstance(frame, TTSAudioRawFrame))
        return True


class ReplayTransport(BaseTransport):
    def __init__(self, user: SimulatedUser, in_rate: int, out_rate: int):
        super().__init__()
        params = TransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=in_rate,
            audio_out_enabled=True,
            audio_out_sample_rate=out_rate,
        )
        self.user = user
        self.user_tape = Tape(in_rate)
        self.bot_tape = Tape(out_rate)
        self._input = ReplayInput(user, self.user_tape, params)
        self._output = ReplayOutput(user, self.bot_tape, params)

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output
