"""The tutoring profile: a small closed schema with session and durable scope.

Following CarMem (in-car assistant memory, arXiv 2501.09645): preferences are
extracted against a fixed set of fields and maintained with three operations,
so a change of mind updates a field instead of piling up contradictions.

    append   a field gets its first value
    pass     the same value again: nothing changes
    update   a different value replaces the old one

Each value carries a scope. "Help me improve my English" is durable: it holds
next session too. "Just chat today, don't correct me" is session-scoped: it
holds until the session ends, then the durable value applies again.

Durable values live in data/tutor_profile.json (gitignored, on the device).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from sva.config import ROOT

PROFILE_PATH = ROOT / "data" / "tutor_profile.json"

# field -> allowed values (None: free value). Closed: nothing else is stored.
FIELDS: dict[str, tuple | None] = {
    "goal": ("chat", "tutoring"),
    "correction": ("off", "recast", "recast_and_elicit"),
    "speech_rate": ("normal", "slow"),
    "scaffold_language": ("none", "fa"),
    "cefr": ("A1", "A2", "B1", "B2", "C1", "C2"),
    "first_language": None,
}
DEFAULTS = {"goal": "chat", "correction": "off", "speech_rate": "normal", "scaffold_language": "none",
            "cefr": None, "first_language": "fa"}


@dataclass
class Op:
    field: str
    value: object
    scope: str = "durable"  # or "session"
    source: str = ""  # the user's words that caused it


@dataclass
class TutorProfile:
    durable: dict = field(default_factory=dict)
    session: dict = field(default_factory=dict)
    recurring_errors: list[dict] = field(default_factory=list)  # durable, from session reports
    log: list[dict] = field(default_factory=list)  # applied operations, this session

    def get(self, name: str):
        if name in self.session:
            return self.session[name]
        if name in self.durable:
            return self.durable[name]
        return DEFAULTS.get(name)

    def effective(self) -> dict:
        return {k: self.get(k) for k in FIELDS}

    def preview(self, ops: list[Op]) -> dict:
        """The effective profile if ``ops`` were applied (for speculative replies)."""
        eff = self.effective()
        for op in ops:
            eff[op.field] = op.value
        return eff

    def apply(self, ops: list[Op]) -> list[dict]:
        done = []
        for op in ops:
            allowed = FIELDS.get(op.field, ())
            if op.field not in FIELDS or (allowed and op.value not in allowed):
                continue
            store = self.session if op.scope == "session" else self.durable
            old = store.get(op.field)
            kind = "append" if old is None else ("pass" if old == op.value else "update")
            store[op.field] = op.value
            if op.scope == "durable":
                # A durable decision overrides a session one on the same field.
                self.session.pop(op.field, None)
            row = {"t": round(time.time(), 1), "op": kind, "field": op.field, "value": op.value,
                   "scope": op.scope, "source": op.source}
            self.log.append(row)
            done.append(row)
        return done

    # -- persistence -----------------------------------------------------------
    @classmethod
    def load(cls, path: Path = PROFILE_PATH) -> "TutorProfile":
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            return cls(durable=d.get("durable", {}), recurring_errors=d.get("recurring_errors", []))
        return cls()

    def save(self, path: Path = PROFILE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"durable": self.durable, "recurring_errors": self.recurring_errors},
                                   indent=2, ensure_ascii=False), encoding="utf-8")

    def end_session(self) -> None:
        self.session.clear()
        self.log.clear()


def policy_text(eff: dict) -> str | None:
    """The compact instruction re-injected before every reply. None in plain chat."""
    parts = []
    if eff["goal"] == "tutoring":
        level = f" (about {eff['cefr']})" if eff.get("cefr") else ""
        parts.append(f"The user is practising English{level}. Keep replies natural, warm and short; "
                     "use sentences of at most 15 words and everyday words.")
        if eff["correction"] in ("recast", "recast_and_elicit"):
            parts.append("If their last message had a clear grammar or word mistake, start with a brief, "
                         "natural recast of the corrected phrase (for example: \"Oh, you went to the market?\"), "
                         "then carry on. Do not explain grammar unless asked.")
        if eff["correction"] == "recast_and_elicit":
            parts.append("For a mistake they keep repeating, you may instead ask them to try the phrase again.")
        if eff["correction"] == "off":
            parts.append("Do not correct their English.")
        if eff["scaffold_language"] == "fa":
            parts.append("If they seem stuck, you may add one short hint in Persian.")
        parts.append("End with a short question that invites them to speak.")
    elif eff["correction"] == "off" and eff.get("scaffold_language") == "fa":
        parts.append("If the user seems stuck, you may add one short hint in Persian.")
    return " ".join(parts) if parts else None
