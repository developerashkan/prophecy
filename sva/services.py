"""Build the STT, LLM and TTS services a profile names."""

from __future__ import annotations

import os

import sva  # noqa: F401  (DLL fix before any onnxruntime/ctranslate2 import)

from sva.config import MODELS, Profile


def build_stt(p: Profile):
    if p.stt == "deepgram":
        from pipecat.services.deepgram.stt import DeepgramSTTService

        return DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])
    if p.stt == "moonshine" and p.stt_streaming and "streaming" in p.moonshine_model:
        # Milestone 4: partial transcripts and a final ~0.35 s sooner than batch.
        from sva.stt_stream import StreamingMoonshineSTT

        return StreamingMoonshineSTT(model=p.moonshine_model)
    if p.stt == "moonshine":
        from pipecat.services.moonshine.stt import MoonshineSTTService
        from pipecat.transcriptions.language import Language

        return MoonshineSTTService(
            settings=MoonshineSTTService.Settings(model=p.moonshine_model, language=Language.EN),
        )
    if p.stt == "nemotron_fa":
        from sva.persian.services import FarsiSTTService

        return FarsiSTTService()
    if p.stt == "whisper":
        from pipecat.services.whisper.stt import WhisperSTTService
        from pipecat.transcriptions.language import Language

        return WhisperSTTService(
            device="cpu",
            compute_type="int8",
            settings=WhisperSTTService.Settings(model=p.whisper_model, language=Language.EN),
        )
    raise ValueError(f"unknown STT provider {p.stt!r}")


def build_llm(p: Profile):
    if p.llm == "ladder":
        # Milestone 5: an OpenAI-compatible primary (cloud, or the shaped proxy
        # standing in for one) with a latency-triggered on-device fallback.
        from sva.ladder import FailoverLLMService

        return FailoverLLMService(
            primary_url=p.primary_llm_url,
            primary_key=os.environ.get("SVA_PRIMARY_LLM_KEY", "local"),
            local_url=p.local_llm_url,
            deadline_secs=p.llm_deadline_secs,
            settings=FailoverLLMService.Settings(
                model=p.primary_llm_model,
                system_instruction=p.system_prompt,
                max_completion_tokens=120,
                temperature=0.0,
                seed=7,
            ),
        )
    if p.llm == "anthropic":
        from pipecat.services.anthropic.llm import AnthropicLLMService

        return AnthropicLLMService(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            settings=AnthropicLLMService.Settings(
                model=p.anthropic_model,
                system_instruction=p.system_prompt,
                enable_prompt_caching=True,
            ),
        )
    if p.llm in ("openai", "local"):
        from pipecat.services.openai.llm import OpenAILLMService

        if p.llm == "local":
            # llama.cpp's server only accepts system/user/assistant/tool roles.
            # Pipecat adds "developer" messages (e.g. its empty-user-turn
            # recovery prompt); one of those made every later request fail
            # with HTTP 500 in the first baseline run. This flag makes the
            # adapter send them as "user" messages instead.
            class LocalLLMService(OpenAILLMService):
                supports_developer_role = False

            OpenAILLMService = LocalLLMService  # noqa: N806
            base_url, api_key, model = p.local_llm_url, "local", "local"
        else:
            base_url = os.environ.get("OPENAI_BASE_URL")
            api_key = os.environ["OPENAI_API_KEY"]
            model = p.openai_model
        return OpenAILLMService(
            api_key=api_key,
            base_url=base_url,
            settings=OpenAILLMService.Settings(
                model=model,
                system_instruction=p.system_prompt,
                max_completion_tokens=120,
                # Greedy decoding locally, so paired replay arms get the same
                # replies and only the pipeline differs between them.
                **({"temperature": 0.0, "seed": 7} if p.llm == "local" else {}),
            ),
        )
    raise ValueError(f"unknown LLM provider {p.llm!r}")


def build_tts(p: Profile):
    if p.tts == "cartesia":
        from pipecat.services.cartesia.tts import CartesiaTTSService

        kwargs = {}
        if p.cartesia_voice:
            kwargs["settings"] = CartesiaTTSService.Settings(voice=p.cartesia_voice)
        return CartesiaTTSService(api_key=os.environ["CARTESIA_API_KEY"], **kwargs)
    if p.tts == "kokoro":
        from pipecat.services.kokoro.tts import KokoroTTSService

        return KokoroTTSService(
            model_path=str(MODELS / "kokoro" / "kokoro-v1.0.onnx"),
            voices_path=str(MODELS / "kokoro" / "voices-v1.0.bin"),
            settings=KokoroTTSService.Settings(voice=p.kokoro_voice),
        )
    if p.tts == "cilla":
        from sva.persian.services import CillaTTSService

        return CillaTTSService()
    if p.tts == "piper":
        from pipecat.services.piper.tts import PiperTTSService

        return PiperTTSService(
            download_dir=MODELS / "piper",
            settings=PiperTTSService.Settings(voice=p.piper_voice),
        )
    raise ValueError(f"unknown TTS provider {p.tts!r}")
