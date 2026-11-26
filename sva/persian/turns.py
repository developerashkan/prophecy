"""Persian turn-taking: acoustic-first, conservative, with a lexical hold.

No Persian end-of-turn model exists (Smart Turn v3.2's 23 languages exclude
Persian) and no dual-channel Persian dialogue corpus was found, so the report
prescribes acoustic-first, conservative thresholds and a semantic check on the
transcript, with a slower latency target than English.

* ``AcousticTurnAnalyzer`` stands in for Smart Turn: every VAD pause is a
  candidate end of turn (so speculation still starts), and the confirmation
  window is longer (``PERSIAN_CONFIRM_SECS``).
* ``continues(text)`` is the semantic check: a transcript that ends in a word
  that leaves the sentence open (a conjunction, a relative "که", a filler
  like «اِم» or «خب») means the speaker is holding the floor. The turn service
  then withdraws any speculation and waits ``PERSIAN_HOLD_SECS``.

The word list is a starting point from general knowledge, not a corpus
finding; a native-speaker review and a fine-tuned Smart Turn on Persian
complete/incomplete pairs are the path to parity (report, "Persian").
"""

from __future__ import annotations

import re

from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState

PERSIAN_CONFIRM_SECS = 1.6
PERSIAN_HOLD_SECS = 2.4

# Words that leave a Persian sentence open when they come last.
_OPEN_ENDINGS = {
    "و", "که", "ولی", "اما", "یا", "یعنی", "چون", "اگه", "اگر", "تا", "بعد", "بعدش", "مثلاً", "مثلا",
    "خب", "اِم", "ام", "اوم", "اه", "اِ", "به", "از", "با", "برای", "در", "توی", "رو", "را", "هم",
}
_ZWNJ = "‌"


def continues(text: str) -> bool:
    """True when the transcript ends mid-sentence (the speaker will go on)."""
    t = (text or "").strip()
    if not t or t[-1] in ".؟?!":
        return False
    words = re.findall(r"[؀-ۿ‌]+", t)
    return bool(words) and words[-1].replace(_ZWNJ, "") in _OPEN_ENDINGS


class AcousticTurnAnalyzer:
    """Smart Turn's interface, answering COMPLETE at every pause (acoustic-first)."""

    def set_sample_rate(self, sr: int):
        pass

    def append_audio(self, buffer: bytes, is_speech: bool):
        return EndOfTurnState.INCOMPLETE

    def update_vad_start_secs(self, secs: float):
        pass

    def clear(self):
        pass

    async def analyze_end_of_turn(self):
        return EndOfTurnState.COMPLETE, None

    async def cleanup(self):
        pass


PERSIAN_SYSTEM_PROMPT = (
    "تو یک دستیار صوتی مهربان و صمیمی هستی و فقط به فارسی محاوره‌ای جواب می‌دهی. "
    "جواب‌ها کوتاه و طبیعی باشند، یکی دو جمله، مثل حرف زدن نه نوشتن. "
    "از فهرست، علامت‌های خاص و کلمات انگلیسی استفاده نکن و عددها را با حروف بنویس. "
    "اگر کاربر خواست انگلیسی تمرین کند، به انگلیسی ساده جواب بده."
)

# Persian continuers, pending native-speaker review (report, "Persian turn-taking").
FA_CONTINUERS = ["اوهوم.", "آها.", "بله.", "خب."]
