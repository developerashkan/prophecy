"""The cascade: VAD -> STT -> turn detection -> LLM -> TTS -> output.

``profile.turn_mode`` picks the arm (see sva.config.Profile):

    smart_turn  milestone-1 baseline: Pipecat's Smart Turn stop strategy commits
                the turn, then the LLM starts. Fast, but cuts users off.
    sequential  LocalTurnService without speculation: commit after the
                confirmation window, then the LLM starts. Safe, slower.
    eager       LocalTurnService with speculation: the LLM and TTS start at the
                provisional end, Pipecat's SpeculationGate holds the reply,
                and confirmation releases it. Safe, and the window is hidden.

``profile.first_clause`` sends the first clause of each reply to TTS early.

Milestone 3, in sequential and eager modes: ``profile.overlap`` puts a
``PlaybackGate`` before the output so the turn service can pause, resume or
flush the reply when the user talks over it; ``profile.continuers`` lets it play
quiet "mm-hm" clips at mid-turn pauses.
"""

from __future__ import annotations

import sva  # noqa: F401  (DLL fix)

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.turns.empty_user_turn import EmptyUserTurnConfig
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import (
    EagerUserTurnStrategies,
    ExternalUserTurnStrategies,
    UserTurnStrategies,
)

from sva.config import Profile
from sva.continuers import ContinuerBank
from sva.playback import PlaybackGate
from sva.speculation import SpeculationRelay, install_audio_speculation
from sva.services import build_llm, build_stt, build_tts
from sva.text import install_first_clause
from sva.affect.lane import AffectTap
from sva.persian.turns import PERSIAN_HOLD_SECS, AcousticTurnAnalyzer
from sva.persian.turns import continues as persian_continues
from sva.affect.tone import ToneTracker, ToneWorker
from sva.affect.wellbeing import WellbeingWorker
from sva.tutor.lane import PolicyInjector, TutorState, TutorTap
from sva.tutor.profile import TutorProfile
from sva.turns import LocalTurnService

# Audio rates. 16 kHz in (what VAD, Smart Turn and the STT read); 24 kHz out.
IN_RATE = 16000
OUT_RATE = 24000

TURN_MODES = ("smart_turn", "sequential", "eager")


def build_task(
    transport: BaseTransport,
    profile: Profile,
    *,
    observers: list | None = None,
    extra_processors_before_output: list | None = None,
    idle_timeout_secs: float | None = 300,
    tutor_profile: TutorProfile | None = None,
    persist_tutor: bool = False,
    wellbeing_data_dir=None,
) -> tuple[PipelineTask, LLMContext]:
    if profile.language == "fa" and profile.turn_mode == "smart_turn":
        raise ValueError("smart_turn mode has no Persian model; use eager or sequential with language=fa")
    if profile.turn_mode not in TURN_MODES:
        raise ValueError(f"turn_mode must be one of {TURN_MODES}, got {profile.turn_mode!r}")

    stt = build_stt(profile)
    llm = build_llm(profile)
    tts = build_tts(profile)
    if profile.first_clause:
        install_first_clause(tts)

    turn_service = None
    playback = None
    if profile.turn_mode == "smart_turn":
        strategies = UserTurnStrategies(
            stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
        )
    else:
        audio_spec = profile.turn_mode == "eager" and profile.speculation == "audio"
        playback = PlaybackGate() if (profile.overlap or profile.continuers or audio_spec) else None
        persian = profile.language == "fa"
        if not profile.continuers:
            continuers = None
        elif persian:
            from sva.persian.turns import FA_CONTINUERS

            continuers = ContinuerBank.load_cilla(FA_CONTINUERS, OUT_RATE)
        else:
            continuers = ContinuerBank.load(profile.piper_voice, OUT_RATE)
        turn_service = LocalTurnService(
            # No Persian end-of-turn model exists: acoustic-first, plus a lexical hold.
            turn_analyzer=AcousticTurnAnalyzer() if persian else LocalSmartTurnAnalyzerV3(),
            continues=persian_continues if persian else None,
            hold_secs=PERSIAN_HOLD_SECS,
            eager=profile.turn_mode == "eager",
            confirm_secs=profile.confirm_secs,
            playback=playback,
            hold_audio=audio_spec,
            early="B" in profile.branches,
            # Off: a user starting over a reply interrupts it at once (Pipecat's
            # default); the gate then only plays continuers.
            overlap=profile.overlap,
            barge_secs=profile.barge_secs,
            continuers=continuers,
        )
        strategies = EagerUserTurnStrategies() if profile.turn_mode == "eager" else ExternalUserTurnStrategies()

    relay = None
    if profile.turn_mode == "eager" and profile.speculation == "audio":
        install_audio_speculation(llm)
        relay = SpeculationRelay()
    elif profile.speculation not in ("llm", "audio"):
        raise ValueError(f"speculation must be llm or audio, got {profile.speculation!r}")

    tutor_state = tap = injector = affect = None
    if turn_service is not None:
        tone = ToneTracker(enabled=profile.tone, announce=profile.tone)
        tone_worker = ToneWorker()
        wellbeing = WellbeingWorker(data_dir=wellbeing_data_dir) if profile.wellbeing else None
        affect = AffectTap(turn_service=turn_service, tone=tone, tone_worker=tone_worker, wellbeing=wellbeing,
                           safety_scripts=profile.safety_scripts, playback=playback)
        # The tutor state also carries the profile the tone hint reads (tutoring or not).
        tutor_state = TutorState(profile=tutor_profile or TutorProfile())
        if profile.tutor:
            tap = TutorTap(tutor_state, tts=tts, turn_service=turn_service, persist=persist_tutor)
        injector = PolicyInjector(tutor_state, tone=tone)

    context = LLMContext()
    # Empty turns here come from overlaps the turn service dropped on purpose
    # (a long "mm-hmm", a bare "hold on"): staying quiet is right, so Pipecat's
    # "please repeat that" recovery is off.
    empty = EmptyUserTurnConfig(interrupted_prompt=None) if turn_service else EmptyUserTurnConfig()
    aggregators = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(user_turn_strategies=strategies, empty_user_turn=empty)
    )

    processors = [
        transport.input(),
        VADProcessor(vad_analyzer=SileroVADAnalyzer()),
        stt,
        *([turn_service] if turn_service else []),
        *([affect] if affect else []),
        *([tap] if tap else []),
        aggregators.user(),
        *([injector] if injector else []),
        llm,
        *([relay] if relay else []),
        tts,
        *(extra_processors_before_output or []),
        *([playback] if playback else []),
        transport.output(),
        aggregators.assistant(),
    ]

    task = PipelineTask(
        Pipeline(processors),
        params=PipelineParams(
            audio_in_sample_rate=IN_RATE,
            audio_out_sample_rate=OUT_RATE,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=observers or [],
        idle_timeout_secs=idle_timeout_secs,
    )
    task.sva_turn_service = turn_service  # exposed for the harness's speculation stats
    task.sva_llm = llm
    task.sva_playback = playback
    task.sva_relay = relay
    task.sva_tutor = tutor_state
    task.sva_affect = affect
    from sva.persian.services import workers_ready

    task.sva_ready = lambda: workers_ready(stt, tts)
    return task, context
