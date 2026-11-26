"""Record how busy the machine was with *other* work during a run.

This server is shared: other projects' jobs started mid-run twice while the
baseline was being measured, and latency moved by multiples. Every run now
stores the CPU taken by processes outside the agent (the harness itself and
the local LLM server count as the agent), so a number is never read without
the conditions it was measured under.
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter

import numpy as np
import psutil


def _is_agent(p: psutil.Process, own: int) -> bool:
    try:
        if p.pid == own:
            return True
        cmd = " ".join(p.cmdline())
        # The agent: the harness, the local LLM, and the side-lane workers.
        return any(k in cmd for k in ("local_llm.py", "sva.harness", "tone_worker.py", "wellbeing_worker.py",
                                         "stt_worker.py", "tts_worker.py"))
    except (psutil.Error, OSError):
        return False


class LoadSampler:
    def __init__(self, period: float = 1.0):
        self.period = period
        self.samples: list[float] = []  # foreign CPU, % of the whole machine
        self.total: list[float] = []
        self.avail_mb: list[float] = []  # free physical memory; paging ruins latency
        self.top: Counter = Counter()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._ncpu = psutil.cpu_count() or 1

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self):
        own = os.getpid()
        procs: dict[int, psutil.Process] = {}
        psutil.cpu_percent(None)
        while not self._stop.wait(self.period):
            foreign = 0.0
            seen = set()
            for p in psutil.process_iter(["name"]):
                seen.add(p.pid)
                if p.pid not in procs:
                    procs[p.pid] = p
                    try:
                        p.cpu_percent(None)  # prime; first reading is 0
                    except psutil.Error:
                        pass
                    continue
                try:
                    pct = procs[p.pid].cpu_percent(None)
                except psutil.Error:
                    continue
                if pct <= 0 or p.pid == 0 or (p.info.get("name") or "").lower() == "system idle process":
                    continue
                if _is_agent(procs[p.pid], own):
                    continue
                foreign += pct
                if pct >= 20:
                    self.top[p.info.get("name") or str(p.pid)] += 1
            for pid in list(procs):
                if pid not in seen:
                    procs.pop(pid, None)
            self.samples.append(round(foreign / self._ncpu, 1))
            self.total.append(psutil.cpu_percent(None))
            self.avail_mb.append(psutil.virtual_memory().available / 2**20)

    def summary(self) -> dict:
        s = np.array(self.samples) if self.samples else np.array([0.0])
        return {
            "foreign_cpu_pct_p50": round(float(np.median(s)), 1),
            "foreign_cpu_pct_p95": round(float(np.percentile(s, 95)), 1),
            "foreign_cpu_pct_max": round(float(s.max()), 1),
            "machine_cpu_pct_p50": round(float(np.median(self.total)), 1) if self.total else None,
            "busy_foreign_processes": dict(self.top.most_common(5)),
            "available_mem_mb_min": round(min(self.avail_mb)) if self.avail_mb else None,
            # The Claude desktop app alone sits around 5–12% here, so "clean"
            # means nothing heavier than that was running, and the machine
            # was not short of memory (under ~500 MB free, Windows pages).
            "clean": bool(np.percentile(s, 95) < 15.0) and (not self.avail_mb or min(self.avail_mb) > 500),
        }


def foreign_load_now(seconds: float = 10.0) -> float:
    """P95 foreign CPU (% of machine) over a short window."""
    with LoadSampler() as s:
        time.sleep(seconds)
    return s.summary()["foreign_cpu_pct_p95"]
