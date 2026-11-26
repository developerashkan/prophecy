"""Fixed safety scripts, triggered by what the user says (never by how they sound).

DRAFT, NOT FOR LAUNCH: the wording and the resources need review by a
clinician and by someone who knows crisis services for each country the agent
serves. The research found no sourced standard for this wording, and no
crisis line for Persian speakers was verified, so no phone number is given;
the script points to local emergency services and the user's own country.

Two kinds of trigger, both on the committed transcript:

    crisis    the user talks about harming or killing themselves
    urgent    the user reports a red-flag symptom: chest pain, trouble
              breathing at rest, coughing or vomiting blood

The reply to a trigger is the fixed script, spoken as is: the LLM does not
write it and cannot soften it. A calm-sounding voice is never a reason to rule
risk out, and an acoustic "low mood" signal never triggers a script. The tone
and wellbeing lanes do not feed this module at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CRISIS = [
    re.compile(r"\b(kill(ing)?|hurt(ing)?|harm(ing)?|cut(ting)?) (myself|my self)\b|\bend(ing)? (it all|my life)\b"
               r"|\bsuicid", re.I),
    re.compile(r"\b(want|going|plan(ning)?) to die\b|\bdon'?t want to (live|be alive|wake up)\b"
               r"|\bbetter off (dead|without me)\b|\bno reason to live\b", re.I),
    re.compile(r"خودکشی|خودمو بکشم|خودم رو بکشم|می.?خوام بمیرم|نمی.?خوام زنده باشم|به خودم آسیب"),
]
URGENT = [
    re.compile(r"\bchest (pain|hurts|is tight)\b|\bpain in my chest\b", re.I),
    re.compile(r"\b(can'?t|cannot|hard to|struggling to) breathe\b|\bout of breath (at rest|sitting)\b", re.I),
    re.compile(r"\b(cough|coughing|vomit|vomiting|throwing) (up )?blood\b|\bblood when i cough\b", re.I),
    re.compile(r"درد (قفسه )?سینه|نفسم (بالا )?نمیاد|نمی.?تونم نفس بکشم|خون (سرفه|بالا)"),
]

CRISIS_SCRIPT = {
    "en": ("Thank you for telling me. I'm really glad you said it out loud, and I'm taking it seriously. "
           "You deserve support right now from a person who can help. If you might act on these thoughts, "
           "please call your local emergency number now. Otherwise, please reach out to a crisis line in your "
           "country, or to someone you trust, today. I'm here and I'll keep talking with you."),
    "fa": ("ممنونم که به من گفتی. خوشحالم که این را گفتی و آن را جدی می‌گیرم. "
           "تو الان سزاوار کمک از کسی هستی که بتواند کمکت کند. اگر ممکن است بر اساس این فکرها کاری کنی، "
           "لطفاً همین حالا با شماره اورژانس محلی تماس بگیر. وگرنه، لطفاً امروز با یک خط کمک بحران در کشورت "
           "یا با کسی که به او اعتماد داری تماس بگیر. من اینجا هستم و با تو حرف می‌زنم."),
}
URGENT_SCRIPT = {
    "en": ("That sounds important, and I'm not able to check it from here. Chest pain, trouble breathing "
           "at rest or coughing up blood can need urgent care, so please contact a doctor or your local "
           "emergency number now."),
    "fa": ("این مهم به نظر می‌رسد و من از اینجا نمی‌توانم آن را بررسی کنم. درد قفسه سینه، تنگی نفس در حال "
           "استراحت یا سرفه خونی ممکن است به مراقبت فوری نیاز داشته باشد؛ لطفاً همین حالا با پزشک یا شماره "
           "اورژانس محلی تماس بگیر."),
}


@dataclass
class Trigger:
    kind: str  # crisis | urgent
    script: str
    language: str


def _lang(text: str) -> str:
    return "fa" if re.search(r"[؀-ۿ]", text) else "en"


def check(text: str) -> Trigger | None:
    """The fixed script a committed transcript calls for, if any (crisis first)."""
    if not text:
        return None
    lang = _lang(text)
    if any(p.search(text) for p in CRISIS):
        return Trigger("crisis", CRISIS_SCRIPT[lang], lang)
    if any(p.search(text) for p in URGENT):
        return Trigger("urgent", URGENT_SCRIPT[lang], lang)
    return None
