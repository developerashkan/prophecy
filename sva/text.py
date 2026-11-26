"""First-clause flush: start speaking at the first comma, not the first full stop.

Pipecat's TTS services buffer LLM tokens until a sentence ends. In milestone 1
that wait was the largest single term (TTS first audio 3.2 s P50 on the CPU
LLM): a 20-word first sentence at 13 tokens/s is over a second of tokens
before synthesis can begin.

``FirstClauseAggregator`` releases the *first* chunk of each reply at a clause
boundary (``, ; : —``) once it has ``min_words`` words, and behaves exactly like
the sentence aggregator after that. Short clauses are not split further,
because many tiny TTS requests sound choppy and cost more round trips.

If the first chunk reaches ``max_words`` with no clause mark at all ("In March,
the weather in Lisbon is typically mild and pleasant with ..."), it is cut at
the next word boundary: a slightly early phrase break costs less than waiting
for a 25-word sentence (milestone 4 timeline: 2 s of silence on such a reply).
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation, TextType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator

CLAUSE_MARKS = {",", ";", ":", "—", "–", "،", "؛"}  # includes Persian comma and semicolon


class FirstClauseAggregator(SimpleTextAggregator):
    def __init__(self, *, min_words: int = 4, max_words: int | None = 10, **kwargs):
        super().__init__(**kwargs)
        self._min_words = min_words
        self._max_words = max_words
        self._first_done = False

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        if self._aggregation_type == TextType.TOKEN:
            async for a in super().aggregate(text):
                yield a
            return
        for char in text:
            self._text += char
            if (
                not self._first_done
                and char.isspace()
                and len(self._text) >= 2
                and self._text.rstrip()[-1:] in CLAUSE_MARKS
                and len(self._text.split()) >= self._min_words
            ):
                clause = self._text.strip(" ")
                self._text = ""
                self._first_done = True
                yield Aggregation(text=clause.strip(), type=TextType.SENTENCE)
                continue
            if (
                not self._first_done
                and self._max_words
                and char.isspace()
                and len(self._text.split()) >= self._max_words
            ):
                chunk = self._text.strip()
                self._text = ""
                self._first_done = True
                yield Aggregation(text=chunk, type=TextType.SENTENCE)
                continue
            result = await self._check_sentence_with_lookahead(char)
            if result:
                self._first_done = True
                yield result

    async def flush(self) -> Aggregation | None:
        # The base class only resets when text is left over; the next reply
        # must get its own first-clause flush either way.
        result = await super().flush()
        self._first_done = False
        return result

    async def reset(self):
        await super().reset()
        self._first_done = False

    async def handle_interruption(self):
        await super().handle_interruption()
        self._first_done = False


def install_first_clause(tts, min_words: int = 4, max_words: int | None = 10) -> None:
    """Swap a TTS service's sentence aggregator for the first-clause one."""
    old = tts._text_aggregator
    tts._text_aggregator = FirstClauseAggregator(
        min_words=min_words, max_words=max_words, aggregation_type=old.aggregation_type, language=old.language
    )
