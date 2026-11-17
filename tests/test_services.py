import sva  # noqa: F401

from sva.config import load_profile
from sva.services import build_llm


def test_local_llm_never_sends_developer_role(monkeypatch):
    # Regression: Pipecat's empty-user-turn recovery adds a "developer" message,
    # which llama.cpp's server rejects with HTTP 500, silencing every later turn.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    p = load_profile(llm="local")
    llm = build_llm(p)
    assert llm.supports_developer_role is False


def test_default_profile_without_keys_is_fully_on_device(monkeypatch):
    for k in ("DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY", "CARTESIA_API_KEY", "SVA_STT", "SVA_LLM", "SVA_TTS"):
        monkeypatch.delenv(k, raising=False)
    p = load_profile()
    assert (p.stt, p.llm, p.tts) == ("moonshine", "local", "piper")
    assert p.rung == "rung3-on-device"
