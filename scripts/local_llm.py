"""Start the on-device LLM (rung 3) as an OpenAI-compatible server on 127.0.0.1.

    uv run python scripts/local_llm.py            # Qwen2.5-1.5B-Instruct Q4_K_M, port 8081

Bound to localhost only: this server has a public IP.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sva  # noqa: E402,F401  (DLL fix)

MODEL = Path(os.environ.get("SVA_MODELS_DIR", ROOT / "models")) / "llm" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"


def main() -> None:
    port = os.environ.get("SVA_LOCAL_LLM_PORT", "8081")
    threads = os.environ.get("SVA_LOCAL_LLM_THREADS", str(max(1, (os.cpu_count() or 4) - 1)))
    sys.argv = [
        "llama_cpp.server",
        "--model", str(MODEL),
        "--model_alias", "local",
        "--host", "127.0.0.1",
        "--port", port,
        # A 39-turn replay conversation needs ~5k tokens of history.
        "--n_ctx", "8192",
        "--n_threads", threads,
        # The server defaults to logits_all=True: a float32 logits row for
        # every context position, 8192 x 151,936 vocab x 4 B = ~5 GB committed
        # at start-up, for logprobs we never request. On this 8 GB box that
        # left ~50 MB free during replays. Off, the server needs ~1 GB.
        "--logits_all", "false",
        # No "--cache": llama-cpp-python's RAM cache stores a full state
        # snapshot per prompt (up to 2 GB). On this 8 GB box it pushed the
        # server to 3.7 GB, the machine started paging, and generation fell
        # from 78 ms to 7 s per token. The in-context prefix match ("prefix-
        # match hit" in the log) already reuses the shared history without it.
    ]
    from llama_cpp.server.__main__ import main as serve

    serve()


if __name__ == "__main__":
    main()
