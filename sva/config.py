"""Which provider runs each stage, chosen from the environment.

Every stage has a cloud provider (the report's rung-1 stack) and a local one
(rung 3, fully on-device). A stage uses its cloud provider only when that
provider's key is present, so the agent always runs, and a run's profile is
recorded next to its measurements so local and cloud numbers are never mixed.

Environment variables:
    SVA_LANGUAGE   en | fa   fa switches STT to Nemotron Farsi, TTS to Cilla Lite, the Persian prompt,
                             acoustic-first turn-taking and Persian continuers (milestone 8)
    SVA_MODELS_DIR           where models live (default: ./models)
    SVA_STT        deepgram | moonshine | whisper | nemotron_fa (default: deepgram if DEEPGRAM_API_KEY else moonshine)
    SVA_MOONSHINE_MODEL  tiny|base|small|medium-streaming (default: small-streaming)
    SVA_LLM        anthropic | openai | local | ladder   (default: anthropic if ANTHROPIC_API_KEY, else local)
                   ladder: SVA_PRIMARY_LLM_URL / _MODEL / _KEY primary, on-device fallback after
                   SVA_LLM_DEADLINE_SECS (0.8) without a first token
    SVA_TTS        cartesia | kokoro | piper     (default: cartesia if CARTESIA_API_KEY else piper)
    SVA_WHISPER_MODEL   faster-whisper model id  (default: Systran/faster-whisper-base.en)
    SVA_LOCAL_LLM_URL   OpenAI-compatible URL of the local llama.cpp server
                        (default: http://127.0.0.1:8081/v1)
    OPENAI_BASE_URL / OPENAI_API_KEY / SVA_OPENAI_MODEL   for any OpenAI-compatible host
    SVA_ANTHROPIC_MODEL (default: claude-haiku-4-5)
    SVA_CARTESIA_VOICE  Cartesia voice id
    SVA_TURN_MODE       smart_turn | sequential | eager   (default: eager)
    SVA_CONFIRM_SECS    silence after speech that confirms a turn (default: 1.2)
    SVA_FIRST_CLAUSE    1 | 0   flush the first clause of each reply to TTS early (default: 1)
    SVA_SPECULATION     llm | audio   where an eager reply waits: in the LLM (milestone 2) or rendered,
                        at playback (milestone 4, default)
    SVA_BRANCHES        A | AB   speculation branches: AB adds an early launch on the last partial
    SVA_STT_STREAMING   1 | 0   streaming Moonshine: partials and a faster final (default: 1)
    SVA_TONE            1 | 0   tone hints on from the start (default 0; the user can also say "turn on tone")
    SVA_WELLBEING       1 | 0   voice-biomarker conversation channel, shadow mode (default 0; needs
                        SVA_WELLBEING_PASSPHRASE for the encrypted store)
    SVA_SAFETY_SCRIPTS  1 | 0   fixed replies to self-harm or red-flag symptoms in the user's words (default 1)
    SVA_OVERLAP         1 | 0   pause-decide-resume when the user talks over a reply (default: 1)
    SVA_BARGE_SECS      overlap speech that counts as a barge-in (default: 1.0)
    SVA_CONTINUERS      1 | 0   quiet "mm-hm" at mid-turn pauses (default: 1)
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import os as _os

# Models can live outside the checkout (a shared cache, or a second clone).
MODELS = Path(_os.environ.get("SVA_MODELS_DIR", ROOT / "models"))

SYSTEM_PROMPT = (
    "You are a friendly voice assistant in a spoken conversation. "
    "Your words are converted to speech, so answer in one or two short sentences, "
    "in plain conversational English, with no lists, markdown, emoji or symbols. "
    "Write numbers as words. If the user asks a question, answer it directly first."
)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass
class Profile:
    stt: str
    llm: str
    tts: str
    whisper_model: str = "Systran/faster-whisper-base.en"
    moonshine_model: str = "small-streaming"
    local_llm_url: str = "http://127.0.0.1:8081/v1"
    anthropic_model: str = "claude-haiku-4-5"
    openai_model: str = "gpt-4.1-mini"
    kokoro_voice: str = "af_heart"
    piper_voice: str = "en_US-lessac-medium"
    cartesia_voice: str | None = None
    # Persian defaults, chosen 2026-11-18 by round-trip intelligibility (README
    # "Persian models"); the Persian pipeline itself is weeks 10-12.
    # Cilla Lite woman voice: CC BY-NC 4.0, personal use only.
    persian_tts_voice: str = "cilla_lite_woman"
    persian_stt_model: str = "mehdi-hf/nemotron-asr-streaming-farsi"
    # smart_turn: milestone-1 baseline, commit on Smart Turn alone (fast, cuts off)
    # sequential: wait out the confirmation window, then start the LLM (safe, slow)
    # eager:      start the LLM at the provisional end, hold output until confirmed
    turn_mode: str = "eager"
    # Silence after the last speech sample that confirms a turn. It must exceed
    # the longest mid-sentence pause to tolerate plus VAD's start_secs (0.2 s):
    # VAD only reports resumed speech after 0.2 s of voice, so a 700 ms pause
    # looks like 900 ms of silence. 0.9 s cut those off in the first smoke run.
    confirm_secs: float = 1.2
    first_clause: bool = True
    # Milestone 4: "audio" renders the speculative reply during the
    # confirmation window and holds it at playback; "llm" holds it in the LLM.
    speculation: str = "audio"
    # Stream audio into Moonshine (partials + fast final) instead of one batch
    # call per VAD segment. Needs a *-streaming Moonshine model.
    stt_streaming: bool = True
    # Speculation branches (milestone 4, eager mode): "A" speculates on the
    # final transcript; "AB" also launches early on the last partial at the
    # VAD stop (needs streaming STT). Branch C (local-vs-cloud hedge) needs a
    # cloud LLM and is not built on the on-device rung.
    branches: str = "A"
    # Milestone 5, llm="ladder": primary OpenAI-compatible endpoint (a cloud
    # LLM, or scripts/shaped_proxy.py standing in for one) and the first-token
    # deadline after which the on-device model races it.
    primary_llm_url: str = "http://127.0.0.1:8090/v1"
    primary_llm_model: str = "local"
    llm_deadline_secs: float = 0.8
    # Milestone 6: the English-tutoring lane (inactive until the user asks for
    # practice; sequential and eager modes).
    tutor: bool = True
    # Milestone 7 side lanes. Tone and wellbeing are opt-in; safety scripts
    # (fixed replies to self-harm or red-flag symptoms in the user's words) are on.
    # Milestone 8: "fa" is the Persian conversation pipeline.
    language: str = "en"
    tone: bool = False
    wellbeing: bool = False
    safety_scripts: bool = True
    # Milestone 3 (sequential and eager modes only).
    overlap: bool = True
    barge_secs: float = 1.0
    continuers: bool = True
    system_prompt: str = SYSTEM_PROMPT
    notes: dict = field(default_factory=dict)

    @property
    def rung(self) -> str:
        """Which rung of the fallback ladder this profile is (report, 'The stack')."""
        if self.llm == "ladder":
            return "ladder"  # primary LLM with on-device fallback, chosen per turn
        local = {"stt": self.stt in ("whisper", "moonshine", "nemotron_fa"), "llm": self.llm == "local",
                 "tts": self.tts in ("kokoro", "piper", "cilla")}
        if all(local.values()):
            return "rung3-on-device"
        if local["stt"] and local["tts"]:
            return "rung2-local-speech-cloud-llm"
        if not any(local.values()):
            return "rung1-cloud"
        return "mixed"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("system_prompt")
        d["rung"] = self.rung
        return d


def load_profile(**overrides) -> Profile:
    stt = _env("SVA_STT", "deepgram" if _env("DEEPGRAM_API_KEY") else "moonshine")
    llm = _env("SVA_LLM", "anthropic" if _env("ANTHROPIC_API_KEY") else "local")
    tts = _env("SVA_TTS", "cartesia" if _env("CARTESIA_API_KEY") else "piper")
    p = Profile(
        stt=stt,
        llm=llm,
        tts=tts,
        whisper_model=_env("SVA_WHISPER_MODEL", Profile.whisper_model),
        moonshine_model=_env("SVA_MOONSHINE_MODEL", Profile.moonshine_model),
        local_llm_url=_env("SVA_LOCAL_LLM_URL", Profile.local_llm_url),
        anthropic_model=_env("SVA_ANTHROPIC_MODEL", Profile.anthropic_model),
        openai_model=_env("SVA_OPENAI_MODEL", Profile.openai_model),
        cartesia_voice=_env("SVA_CARTESIA_VOICE"),
        turn_mode=_env("SVA_TURN_MODE", Profile.turn_mode),
        confirm_secs=float(_env("SVA_CONFIRM_SECS", str(Profile.confirm_secs))),
        first_clause=_env("SVA_FIRST_CLAUSE", "1") not in ("0", "false", "no"),
        speculation=_env("SVA_SPECULATION", Profile.speculation),
        stt_streaming=_env("SVA_STT_STREAMING", "1") not in ("0", "false", "no"),
        branches=_env("SVA_BRANCHES", Profile.branches),
        primary_llm_url=_env("SVA_PRIMARY_LLM_URL", Profile.primary_llm_url),
        primary_llm_model=_env("SVA_PRIMARY_LLM_MODEL", Profile.primary_llm_model),
        llm_deadline_secs=float(_env("SVA_LLM_DEADLINE_SECS", str(Profile.llm_deadline_secs))),
        tutor=_env("SVA_TUTOR", "1") not in ("0", "false", "no"),
        tone=_env("SVA_TONE", "0") not in ("0", "false", "no"),
        wellbeing=_env("SVA_WELLBEING", "0") not in ("0", "false", "no"),
        safety_scripts=_env("SVA_SAFETY_SCRIPTS", "1") not in ("0", "false", "no"),
        overlap=_env("SVA_OVERLAP", "1") not in ("0", "false", "no"),
        barge_secs=float(_env("SVA_BARGE_SECS", str(Profile.barge_secs))),
        continuers=_env("SVA_CONTINUERS", "1") not in ("0", "false", "no"),
    )
    p.language = _env("SVA_LANGUAGE", Profile.language)
    for k, v in overrides.items():
        if v is not None:
            setattr(p, k, v)
    if p.language == "fa":
        _persian_defaults(p, set(k for k, v in overrides.items() if v is not None))
    return p


def _persian_defaults(p: Profile, explicit: set[str]) -> None:
    """The Persian rung: settings the user did not choose explicitly follow the language."""
    from sva.persian.turns import PERSIAN_CONFIRM_SECS, PERSIAN_SYSTEM_PROMPT

    if "stt" not in explicit and not _env("SVA_STT"):
        p.stt = "nemotron_fa"
    if "tts" not in explicit and not _env("SVA_TTS"):
        p.tts = "cilla"
    if "confirm_secs" not in explicit and not _env("SVA_CONFIRM_SECS"):
        p.confirm_secs = PERSIAN_CONFIRM_SECS  # slower target: no Persian end-of-turn model
    if "system_prompt" not in explicit:
        p.system_prompt = PERSIAN_SYSTEM_PROMPT
    if "branches" not in explicit:
        p.branches = "A"  # branch B needs partial transcripts; the Persian STT is segmented
