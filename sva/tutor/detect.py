"""Explicit goal detection on each final transcript (English and Persian).

The report puts this classifier on the critical path, so it must cost
nothing: these are compiled patterns, microseconds per transcript. They only
catch explicit requests ("help me improve my English", "don't correct me",
"speak slower"). Implicit signs of struggle should lead to a spoken offer,
never a silent switch; that belongs to the tone lane (milestone 7).

Scope: "today", "for now", "this time", "right now" make a request
session-only; "always", "from now on" make it durable. Without a marker, a goal
change is durable and a correction or pace change is session-scoped, because
people mostly say those for the conversation at hand.
"""

from __future__ import annotations

import re

from sva.tutor.profile import Op

_SESSION = re.compile(r"\b(today|for now|this time|right now|for this (call|session|chat))\b|امروز|فعلا|فعلاً")
_DURABLE = re.compile(r"\b(always|from now on|every time|in future)\b|همیشه|از این به بعد")

# (pattern, field, value, default scope). Order matters: the first match per field wins.
RULES: list[tuple[re.Pattern, str, str, str]] = [
    # tutoring off / plain chat
    (re.compile(r"\b(stop|end|no more)\b.{0,20}\b(lesson|practi[cs]e|tutoring|teaching)\b|\bjust (want to )?(chat|talk)\b", re.I),
     "goal", "chat", "session"),
    (re.compile(r"دیگه (درس|تمرین) نمی.?خوام|فقط (می.?خوام )?(گپ|حرف) بزنیم"), "goal", "chat", "session"),
    # tutoring on
    (re.compile(r"\b(improve|practi[cs]e|work on|polish|brush up)\b.{0,25}\benglish\b|\bbetter at english\b"
                r"|\b(be|act as) my (english )?(teacher|tutor)\b|\b(teach|help) me (with |learn )?english\b", re.I),
     "goal", "tutoring", "durable"),
    (re.compile(r"انگلیسی.{0,15}(بهتر|تقویت|تمرین)|(تمرین|تقویت).{0,10}انگلیسی|معلم انگلیسی"), "goal", "tutoring", "durable"),
    # correction off
    (re.compile(r"\b(don'?t|do not|no need to|stop|please don'?t) (correct|fix)(ing)? (me|my)\b|\bno corrections?\b", re.I),
     "correction", "off", "session"),
    (re.compile(r"(تصحیح|غلط.?گیری) نکن|اشتباهامو نگیر"), "correction", "off", "session"),
    # correction on
    (re.compile(r"\b(correct|fix|point out) (me|my (mistakes|errors|english|grammar))\b|\btell me (when|if) i'?m wrong\b", re.I),
     "correction", "recast", "durable"),
    (re.compile(r"اشتباه(ا|ات|هام)و? (بگیر|بگو|تصحیح)|غلط.?هامو بگو"), "correction", "recast", "durable"),
    # pace
    (re.compile(r"\b(speak|talk|go|say it)\b.{0,12}\b(slower|more slowly)\b|\bslow down\b", re.I),
     "speech_rate", "slow", "session"),
    (re.compile(r"آروم.?تر|یواش.?تر|آهسته.?تر"), "speech_rate", "slow", "session"),
    (re.compile(r"\b(normal|regular) speed\b|\b(speak|talk) (faster|normally)\b", re.I), "speech_rate", "normal", "session"),
    # scaffold language
    (re.compile(r"\b(explain|say|tell me)\b.{0,15}\b(in )?(persian|farsi)\b", re.I), "scaffold_language", "fa", "session"),
    (re.compile(r"فارسی (توضیح|بگو)"), "scaffold_language", "fa", "session"),
    # self-reported level
    (re.compile(r"\bi'?m (a |an )?(complete |total )?beginner\b|\bmy english is (not good|bad|weak)\b", re.I), "cefr", "A2", "durable"),
    (re.compile(r"\bi'?m (an )?intermediate\b", re.I), "cefr", "B1", "durable"),
    (re.compile(r"\bi'?m (pretty )?(advanced|fluent)\b", re.I), "cefr", "C1", "durable"),
]


def detect(text: str) -> list[Op]:
    """Profile operations the user explicitly asked for in ``text``."""
    if not text or not text.strip():
        return []
    session = bool(_SESSION.search(text.lower()) or _SESSION.search(text))
    durable = bool(_DURABLE.search(text.lower()) or _DURABLE.search(text))
    ops: list[Op] = []
    seen: set[str] = set()
    for pattern, fld, value, scope in RULES:
        if fld in seen or not pattern.search(text):
            continue
        seen.add(fld)
        if durable:
            scope = "durable"
        elif session:
            scope = "session"
        ops.append(Op(fld, value, scope, source=text.strip()[:120]))
    # Asking to be corrected implies tutoring; asking for tutoring implies recasts.
    fields = {o.field for o in ops}
    if any(o.field == "goal" and o.value == "tutoring" for o in ops) and "correction" not in fields:
        ops.append(Op("correction", "recast", "durable", source="(implied by the tutoring request)"))
    if any(o.field == "correction" and o.value != "off" for o in ops) and "goal" not in fields:
        ops.append(Op("goal", "tutoring", "durable", source="(implied by the correction request)"))
    return ops
