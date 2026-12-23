"""
topics.py
Texts about something they should not be about.

    detector = TopicDetector(
        embed=model.encode,   # any function from texts to vectors
        topics={"acquisitions": ["We are in talks to buy a competitor."]},
        threshold=0.6,
    )
    pipeline = SecurityPipeline(detectors=[Registration(detector)])

    result = await pipeline.pre_process(message)
    if result.detectors.labels:
        ...   # a model inside the company, a warning, a refusal

A topic is a few sentences about it. A text is on it when the model puts the
two close enough, in whatever words and, with a multilingual model, in
whatever language.

--- Why no model comes with it ----------------------------------------------

Any will do, on this machine or behind an API, and which one is a matter of
languages, hardware and licence. `embed` takes a list of texts and returns a
vector for each, and may be async.

--- Why the threshold has no default ----------------------------------------

Models do not share a scale: 0.6 is a match for one, and for another what any
two sentences score. A wrong one raises no error, it just finds everything or
nothing. `similarity` gives the number to measure it with.

--- Why the score is 0 or 1 --------------------------------------------------

For the same reason. The pipeline compares scores with thresholds of its own,
so a similarity of 0.5 over a threshold of 0.4 would be a match that an
enforcing detector does not block. `detail` has the similarities, and every
topic over the threshold: the label is only the closest.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from operator import mul
from typing import Any

from .detectors import DetectorResult

# A list of vectors, or an array with a row for each.
Embed = Callable[[list[str]], "Any | Awaitable[Any]"]

DEFAULT_TOPIC_CHUNK_CHARS = 500
_MIN_CHUNK_CHARS = 50
# Chunks given to the model at a time. Between one batch and the next the
# work can stop, when the detector's timeout has passed.
_BATCH = 16
# Two different sentences closer than this are one to the model.
_SAME = 0.99999


class TopicDetector:
    """A detector that says whether a text is about one of `topics`.

    `topics` has some example sentences for each topic. `embed` reads them
    when the detector is created, so a model that does not work is found out
    then. If it is async, create the detector with `await
    TopicDetector.create(...)`, which takes the same arguments.

    A long text is read `chunk_chars` at a time, and the closest piece counts.
    Many models silently ignore what comes after some 128 tokens: about 500
    characters of English, but 120 of Chinese or Japanese, or of a table. Set it
    to what yours reads. Shorter pieces find a sentence among others more
    easily, and take more time.
    """

    def __init__(
        self,
        *,
        embed: Embed,
        topics: Mapping[str, Sequence[str]],
        threshold: float,
        name: str = "topics",
        chunk_chars: int = DEFAULT_TOPIC_CHUNK_CHARS,
    ):
        examples = self._configure(embed, topics, threshold, name, chunk_chars)
        vectors = embed(examples)
        if inspect.isawaitable(vectors):
            if inspect.iscoroutine(vectors):
                vectors.close()
            raise TypeError("embed is async: use `await TopicDetector.create(...)`.")
        self._learn(examples, vectors)

    @classmethod
    async def create(
        cls,
        *,
        embed: Embed,
        topics: Mapping[str, Sequence[str]],
        threshold: float,
        name: str = "topics",
        chunk_chars: int = DEFAULT_TOPIC_CHUNK_CHARS,
    ) -> "TopicDetector":
        self = cls.__new__(cls)
        examples = self._configure(embed, topics, threshold, name, chunk_chars)
        self._learn(examples, await self._embedded(examples))
        return self

    def _configure(
        self, embed: Embed, topics: Mapping[str, Sequence[str]], threshold: float, name: str, chunk_chars: int,
    ) -> list[str]:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be above 0 and at most 1.")
        if not name:
            raise ValueError("name must not be empty.")
        if chunk_chars < _MIN_CHUNK_CHARS:
            raise ValueError(f"chunk_chars must be at least {_MIN_CHUNK_CHARS}.")
        if not topics:
            raise ValueError("topics must have at least one topic.")
        examples: list[str] = []
        self._topics: list[str] = []
        for topic, sentences in topics.items():
            if isinstance(sentences, str):
                raise TypeError(f"The examples of topic {topic!r} must be a list of sentences, not one string.")
            if not topic or not sentences or not all(sentence.strip() for sentence in sentences):
                raise ValueError(f"Topic {topic!r} needs a name and at least one example, none of them empty.")
            examples += sentences
            self._topics += [topic] * len(sentences)
        self.name = name
        self.threshold = threshold
        self.chunk_chars = chunk_chars
        self._embed = embed
        self._size: int | None = None
        return examples

    def _learn(self, examples: list[str], vectors: Any) -> None:
        self._examples = self._units(vectors, len(examples))
        self._size = len(self._examples[0])
        if len(set(examples)) > 1 and all(_dot(self._examples[0], other) > _SAME for other in self._examples):
            raise ValueError(
                "embed gives the same vector for every example, so it cannot tell one text from another. "
                "A model compressed for another kind of processor does this."
            )

    async def score(self, text: str) -> DetectorResult:
        similarities = await self._similarities(text)
        closest = max(similarities, key=lambda topic: similarities[topic])
        found = similarities[closest] >= self.threshold
        return DetectorResult(
            self.name, 1.0 if found else 0.0, label=closest if found else None,
            detail={
                "topics": [topic for topic, value in similarities.items() if value >= self.threshold],
                "similarities": {topic: round(value, 3) for topic, value in similarities.items()},
            },
        )

    async def similarity(self, text: str) -> float:
        """How close `text` is to the closest topic, whatever the threshold.
        As a detector of its own it lets `DetectorEvaluator` recommend one:
        `CallableDetector("topics", detector.similarity)`."""
        return max((await self._similarities(text)).values())

    async def _similarities(self, text: str) -> dict[str, float]:
        closest = dict.fromkeys(self._topics, 0.0)
        overlap = self.chunk_chars // 4
        chunks = [
            chunk for start in range(0, max(1, len(text) - overlap), self.chunk_chars - overlap)
            if (chunk := text[start:start + self.chunk_chars]).strip()
        ]
        for first in range(0, len(chunks), _BATCH):
            batch = chunks[first:first + _BATCH]
            vectors = await self._embedded(batch)
            await asyncio.to_thread(self._compare, vectors, len(batch), closest)
        return closest

    async def _embedded(self, texts: list[str]) -> Any:
        if inspect.iscoroutinefunction(self._embed):
            return await self._embed(texts)
        # On a worker thread, as inference would stall every other request.
        vectors = await asyncio.to_thread(self._embed, texts)
        return await vectors if inspect.isawaitable(vectors) else vectors

    def _compare(self, vectors: Any, count: int, closest: dict[str, float]) -> None:
        for vector in self._units(vectors, count):
            for topic, example in zip(self._topics, self._examples, strict=True):
                closest[topic] = max(closest[topic], min(1.0, _dot(vector, example)))

    def _units(self, vectors: Any, count: int) -> list[list[float]]:
        """The vectors with length one. Anything unexpected is an error: a
        text that was not read must not pass for one with nothing in it."""
        rows = [_listed(row) for row in _listed(vectors)]
        if len(rows) != count:
            raise ValueError(f"embed returned {len(rows)} vectors for {count} texts.")
        size = self._size or len(rows[0])
        units = []
        for row in rows:
            length = math.hypot(*row)
            if len(row) != size or not 0.0 < length < math.inf:
                raise ValueError("embed returned a vector of another size, of zeros, or with invalid numbers.")
            units.append([value / length for value in row])
        return units


def _listed(value: Any) -> list[Any]:
    # An array of numpy or torch, much faster to read this way.
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(map(mul, a, b))
