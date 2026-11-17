"""Speculative Voice Agent (sva).

Importing this package first makes the Microsoft C++ runtime that the
``msvc-runtime`` wheel installs into the venv visible to native extensions.
This Windows Server image has no VC++ redistributable, so onnxruntime (Silero
VAD, Smart Turn, Piper, Kokoro) and ctranslate2 (faster-whisper) fail to load
without it.
"""

from __future__ import annotations

import os
import sys

__version__ = "0.1.0"


def _add_runtime_dll_dir() -> None:
    if os.name != "nt":
        return
    for candidate in (os.path.join(sys.prefix, "Scripts"), sys.prefix):
        if os.path.exists(os.path.join(candidate, "msvcp140.dll")):
            os.add_dll_directory(candidate)
            # Some loaders (ctranslate2) resolve through PATH rather than the
            # process DLL directory list.
            os.environ["PATH"] = candidate + os.pathsep + os.environ.get("PATH", "")
            return


_add_runtime_dll_dir()
