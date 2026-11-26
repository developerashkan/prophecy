"""Client for the wellbeing worker (shadow mode). Opt-in, consent separate from the call.

The lane runs only when both hold:

* ``profile.wellbeing`` is on (``SVA_WELLBEING=1``), and
* ``SVA_WELLBEING_PASSPHRASE`` is set: the voice-biomarker store is encrypted
  with it, and the agent never asks for it in conversation.

Each completed user turn goes to the worker in the background; the reply
never waits for it. At the end of the call the day is flushed and the
engine's status is appended to data/wellbeing/shadow.jsonl (date, status,
turn count; no features, no audio). Shadow mode: nothing the agent says
depends on it. The report's rule for later is unchanged: calibrating and
stable change nothing, minor change at most the project's reassuring wording,
and a sustained change only leads to a gentle, opt-in check-in after the user
confirms it; the agent never names a condition.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
from loguru import logger

from sva.config import ROOT

VB_PY = Path(os.environ.get("SVA_VB_ROOT", r"C:\Users\Administrator\Desktop\rk\voice-biomarker")) / ".venv" / "Scripts" / "python.exe"
WORKER = ROOT / "sva" / "affect" / "wellbeing_worker.py"
SHADOW_LOG = ROOT / "data" / "wellbeing" / "shadow.jsonl"


class WellbeingWorker:
    def __init__(self, user: str = "me", data_dir: Path | None = None, shadow_log: Path | None = None):
        self.user = user
        # Replays keep their store and log out of the real ones.
        self.shadow_log = shadow_log or ((data_dir / "shadow.jsonl") if data_dir is not None else SHADOW_LOG)
        self.data_dir = data_dir  # VB_DATA_DIR override (replays use a temporary one)
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self.turns: list[dict] = []
        self.available = VB_PY.exists() and bool(os.environ.get("SVA_WELLBEING_PASSPHRASE"))

    async def start(self):
        if not self.available or self._proc is not None:
            return
        env = {**os.environ, "SVA_WELLBEING_USER": self.user}
        if self.data_dir is not None:
            env["VB_DATA_DIR"] = str(self.data_dir)
        flags = 0x4000 if os.name == "nt" else 0  # below-normal priority
        proc = await asyncio.create_subprocess_exec(
            str(VB_PY), str(WORKER), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=env, creationflags=flags)
        ready = await asyncio.wait_for(proc.stdout.readline(), timeout=120)
        # Only now is it usable: a turn arriving during start-up is skipped,
        # rather than racing start() for the "ready" line.
        self._proc = proc
        logger.info(f"wellbeing worker (shadow): {ready.decode().strip()}")

    async def _ask(self, req: dict) -> dict | None:
        if self._proc is None:
            return None
        async with self._lock:
            self._proc.stdin.write((json.dumps(req) + "\n").encode())
            await self._proc.stdin.drain()
            line = await self._proc.stdout.readline()
        return json.loads(line) if line else None

    async def turn(self, pcm: np.ndarray, sr: int = 16000) -> dict | None:
        res = await self._ask({"cmd": "turn", "sr": sr, "pcm": base64.b64encode(pcm.astype(np.int16).tobytes()).decode()})
        if res is not None:
            self.turns.append({k: v for k, v in res.items() if k != "features"})
        return res

    async def flush(self, log_path: Path | None = None) -> dict | None:
        log_path = log_path or self.shadow_log
        res = await self._ask({"cmd": "flush", "date": date.today().isoformat()})
        if res is not None and log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            row = {"t": round(time.time()), "date": date.today().isoformat(), "turns": res.get("turns"),
                   "saved": res.get("saved"), "status": res.get("status", "calibrating"), "mode": "shadow"}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return res

    async def stop(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                await asyncio.wait_for(self._proc.wait(), timeout=10)
            except Exception:
                self._proc.kill()
            self._proc = None
