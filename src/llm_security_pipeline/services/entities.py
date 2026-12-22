"""
entities.py
Where the personal data is, for whatever has to act on it.

A `SemanticDetector` answers "how suspicious is this text" with one number.
Hiding a name needs a different answer: which characters. So recognizers
have their own protocol, and nothing here decides what happens to what they
find.
"""

from __future__ import annotations

from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Entity:
    """`text[start:end]` is a `category`, with this much confidence."""

    start: int
    end: int
    category: str
    score: float = 1.0


@runtime_checkable
class EntityRecognizer(Protocol):
    """Anything that can say where something is in a text.

    May be sync or async. As with detectors, a sync one runs on a worker
    thread, because inference on the event loop stalls every other request.
    """

    name: str

    def find(self, text: str) -> Sequence[Entity] | Awaitable[Sequence[Entity]]:
        ...
