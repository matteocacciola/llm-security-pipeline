"""
masking.py
Personal data replaced by placeholders before the model sees it, and put back
in the answer.

    pipeline = SecurityPipeline(masking=Masking(GlinerRecognizer()))

    masked = await pipeline.mask([*history, message])
    reply = await call_the_model(masked.texts)
    result = await pipeline.post_process(reply, masked=masked)

"Mario Rossi" goes out as `<PERSON_1>`, the model writes about `<PERSON_1>`,
and the user reads "Mario Rossi".

--- Why a failure stops the request ----------------------------------------

Elsewhere in this library a detector that fails may let the request through,
because the other defences still stand. Here there is no other defence: text
that could not be read for names would go out with the names in it. So there
is no setting for it, and `MaskingUnavailable` is raised.

--- Why the whole conversation at once -------------------------------------

Placeholders are numbered as they are found, and the table lives as long as
the request. Given the history again, the same people get the same numbers,
so nothing has to be kept between turns.

--- Why the answer is checked first ----------------------------------------

The output guard redacts personal data. After the data is put back it could
not tell the user's own address from one the model made up. And nothing is
put back inside a link: that would hand it to whoever owns the address.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from ..sessions.placeholder_stores import PlaceholderStore
from .entities import Entity, EntityRecognizer
from .output_guard import CANARY_CATEGORY, OutputGuard, _is_date, _resolve_overlaps, _Span

DATE = "date"
_OPTIONAL = (DATE,)

# Who found a span, as its priority: 0 and 1 are the output guard's rules.
_FROM_MODEL = 2
_REPEATED = 3

_PLACEHOLDER_RE = re.compile(r"<([A-Z][A-Z0-9_]*)_(\d{1,9})>", re.IGNORECASE)
# Placeholders already in the text, and the tags that mark it as data: a
# recognizer may take what is in them for a name.
_KEEP_RE = re.compile(r"</?[A-Z][A-Z0-9_]*>")
_NUMERIC_DATE_RE = re.compile(
    r"(?<![\d/.-])(?:\d{4}([/.-])\d{1,2}\1\d{1,2}|\d{1,2}([/.-])\d{1,2}\2\d{4})(?![/.-]?\d)"
)
# Wider than what the exfiltration guard calls a URL: a placeholder ends one
# there, since "<" cannot be in it, and a renderer may think otherwise.
# Searched for one by one, so that no link hides behind the start of another.
_LINK_RES = (
    re.compile(r"(?:https?:|[/\\]{2}|www\.|mailto:|\]\(\s*|\w\.\w{2,63}/)\S*", re.IGNORECASE),
    # Between angle brackets Markdown allows spaces in an address.
    re.compile(r"\](?:\(|:)\s*<[^\n]*"),
    # An HTML tag with attributes, quoted ones whole, closed or not.
    re.compile(r"<[a-z][\w:-]*\s(?:\"[^\"]*\"?|'[^']*'?|<\w+_\d+>|[^\"'<>])*", re.IGNORECASE),
)

# How much of a stream is kept to recognize a link, and how much of it is
# enough to see one begin.
_CONTEXT_CHARS = 4096
_LINK_START_CHARS = 256

# Scripts that put no space between words, or attach endings to a name.
_UNSPACED_RE = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

_ESCAPE_RE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|.)")

# Texts whose findings are remembered: a conversation is masked again whole at
# every turn, and reading it costs far more than keeping a few positions.
_REMEMBERED_TEXTS = 4096
_RECOGNIZER_THREADS = 4


class MaskingUnavailable(RuntimeError):
    """The text could not be masked, so it must not be sent. A 503, not a
    403: nothing was wrong with the request."""


class Masking:
    """What to hide, and how to find it.

    Always the credentials and personal data the output guard knows by their
    shape; with a `recognizer`, also what only a model can find, such as
    names. Dates stay readable, so that the model can reason about them,
    unless `also=["date"]`: then those written in digits are masked, and any
    others the recognizer reports.

    The table lives in memory, in the `Masked` you get back. With a `store`
    it is kept for the conversation, for when another process puts the data
    back or the provider keeps the history.
    """

    def __init__(
        self,
        recognizer: EntityRecognizer | None = None,
        *,
        also: Iterable[str] = (),
        store: PlaceholderStore | None = None,
        timeout_seconds: float = 30.0,
    ):
        self.recognizer = recognizer
        self.store = store
        self.also = frozenset(also)
        if not self.also <= set(_OPTIONAL):
            raise ValueError(f"also must be some of {_OPTIONAL}, got {sorted(self.also)}.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.timeout_seconds = timeout_seconds


@dataclass(frozen=True)
class Masked:
    """`texts` is what to send. The rest is needed to undo it."""

    texts: tuple[str, ...]
    # Values by category. In shadow mode, what would have been masked.
    counts: dict[str, int] = field(default_factory=dict)
    # Left out of repr(), which ends up in logs.
    _values: dict[str, str] = field(default_factory=dict, repr=False)

    def restore(self, text: str) -> str:
        return _restored(text, self._values, 0)

    def restorer(self) -> StreamRestorer:
        """The same, for text that arrives in pieces."""
        return StreamRestorer(self._values)


def _links(text: str) -> tuple[list[int], list[int]]:
    """Where links start and end, as disjoint stretches in order."""
    starts: list[int] = []
    ends: list[int] = []
    for start, end in sorted(match.span() for pattern in _LINK_RES for match in pattern.finditer(text)):
        if ends and start <= ends[-1]:
            ends[-1] = max(ends[-1], end)
        else:
            starts.append(start)
            ends.append(end)
    return starts, ends


def _restored(text: str, values: dict[str, str], begin: int) -> str:
    """`text[begin:]` with the data back in it. What comes before `begin`
    tells whether that is inside a link."""
    if not values or not _PLACEHOLDER_RE.search(text, begin):
        return text[begin:]
    starts, ends = _links(text)
    parts, position = [], begin
    for match in _PLACEHOLDER_RE.finditer(text, begin):
        link = bisect_right(ends, match.start())
        if link < len(starts) and starts[link] < match.end():
            continue
        parts += [text[position:match.start()], values.get(match[0].upper(), match[0])]
        position = match.end()
    return "".join([*parts, text[position:]])


def _shortened(text: str) -> str:
    """The end of `text`, preceded by as little as leaves open the links that
    are. A link can stay open for a whole answer, and reading it again from
    its start for every piece would take longer each time."""
    cut = max(0, len(text) - _LINK_START_CHARS)
    found = [list(pattern.finditer(text)) for pattern in _LINK_RES]
    # Not through the middle of anything that would then read differently,
    # except a link that began long before.
    while True:
        moved = min((
            match.start() for matches in found for match in matches
            if match.start() < cut < match.end()
            and (match.end() < len(text) or match.start() > cut - _LINK_START_CHARS)
        ), default=cut)
        partial = re.search(r"<\w*$", text[max(0, moved - _LINK_START_CHARS):moved])
        if partial:
            moved -= len(partial[0])
        if moved == cut:
            break
        cut = moved

    address, bracketed, tag = (
        text[matches[-1].start():cut] if matches and matches[-1].end() == len(text) else "" for matches in found
    )
    opening = "](< " if bracketed else ""
    if tag:
        quotes = re.findall(r"\"[^\"]*\"?|'[^']*'?", tag)
        still_quoted = quotes and (len(quotes[-1]) == 1 or quotes[-1][-1] != quotes[-1][0])
        opening += "<a " + (quotes[-1][0] if still_quoted else "")
    if address:
        # Spaces may still come between the parenthesis and the address.
        opening += "](" if re.fullmatch(r"\]\(\s*", address) else "//"
    return opening + text[cut:]


class StreamRestorer:
    """Puts the data back in a text that arrives in pieces, with the result
    `Masked.restore` would give for the whole.

    That works because only what comes before a placeholder decides whether it
    is in a link. All that is held back is a placeholder still incomplete.
    """

    def __init__(self, values: dict[str, str]):
        self._values = values
        self._held = ""
        # What was already handed out, as far back as it matters.
        self._context = ""

    def feed(self, text: str) -> str:
        text = self._held + text
        cut = text.rfind("<")
        if cut == -1 or not any(name.startswith(text[cut:].upper()) and len(name) > len(text) - cut for name in self._values):
            cut = len(text)
        self._held = text[cut:]
        return self._pass(text[:cut])

    def finish(self) -> str:
        """What was held back for a placeholder that never came."""
        held, self._held = self._held, ""
        return self._pass(held)

    def _pass(self, text: str) -> str:
        if not self._values:
            return text
        begin = len(self._context)
        self._context += text
        out = _restored(self._context, self._values, begin)
        if len(self._context) > _CONTEXT_CHARS:
            self._context = _shortened(self._context)
        return out


def _label(category: str) -> str:
    if category == "phone_candidate":
        return "PHONE"
    label = re.sub(r"[^A-Z0-9]+", "_", category.upper()).strip("_")
    return label if label[:1].isalpha() else f"DATA_{label}".rstrip("_")


def _label_of(placeholder: str) -> str:
    return placeholder[1:placeholder.rindex("_")]


def _key(text: str, span: _Span) -> tuple[str, str]:
    return _label(span.category), text[span.start:span.end]


def _literal(value: str) -> str:
    """A pattern for another mention of a value found once."""
    pattern = re.escape(value)
    if len(value.split()) > 1:
        # Not for a single word: "Rosa" is a name, and "rosa" a color.
        pattern = f"(?i:{pattern})"
    before = "" if _UNSPACED_RE.match(value[0]) else r"(?<!\w)"
    after = "" if _UNSPACED_RE.match(value[-1]) else r"(?!\w)"
    return before + pattern + after


def _outside(span: _Span, kept: list[tuple[int, int]]) -> Iterator[_Span]:
    """The parts of a span that are not in a tag."""
    start = span.start
    for begin, end in kept:
        if end <= start or begin >= span.end:
            continue
        if begin > start:
            yield _Span(start, begin, span.category, span.priority)
        start = end
    if start < span.end:
        yield _Span(start, span.end, span.category, span.priority)


def _plain_escapes(text: str) -> str:
    """The same JSON, where no escape hides a value: "José" may be written
    `Jos\\u00e9`, and a name on a new line `\\nAnna`, which reads as one word.

    Only when the whole text is JSON, alone or between the tags that mark it as
    data: elsewhere a backslash can be anything, such as a path.
    """
    if "\\" not in text:
        return text
    inner = text.strip()
    if inner.startswith("<"):
        inner = inner.partition("\n")[2].rpartition("\n")[0]
    try:
        json.loads(inner)
    except (ValueError, RecursionError):
        return text

    def plain(escape: re.Match[str]) -> str:
        if escape[1] is None:
            return f"{escape[0]} " if escape[0][1] in "nrtbf" else escape[0]
        char = chr(int(escape[1], 16))
        # Not half of a pair, a control character, what JSON needs escaped, or
        # what could write the tag that closes the data.
        return char if char.isprintable() and char not in '"\\<>' or char == "\u00a0" else escape[0]

    return _ESCAPE_RE.sub(plain, text)


class Masker:
    """Applies a `Masking` with the rules of an output guard."""

    def __init__(self, masking: Masking, output_guard: OutputGuard, store_timeout_seconds: float | None = 2.0):
        self.masking = masking
        self.output_guard = output_guard
        self.store_timeout_seconds = store_timeout_seconds
        self._seen: OrderedDict[bytes, list[_Span]] = OrderedDict()
        # Its own threads: one that hangs cannot be stopped, and on the shared
        # ones it would take the rest of the application with it.
        self._threads = ThreadPoolExecutor(_RECOGNIZER_THREADS, thread_name_prefix="masking")

    def close(self) -> None:
        self._threads.shutdown(wait=False, cancel_futures=True)

    async def mask(self, texts: Sequence[str], conversation: str | None = None) -> Masked:
        """Without a `conversation` the numbering starts from one."""
        if isinstance(texts, str):
            raise TypeError("mask() takes a list of texts, not one text.")
        limit = self.output_guard.max_scan_chars
        if limit is not None and any(len(text) > limit for text in texts):
            raise MaskingUnavailable(f"A text is longer than the {limit} characters that are scanned.")
        texts = [_plain_escapes(text) for text in texts]
        try:
            found = await asyncio.wait_for(self._find(texts), self.masking.timeout_seconds)
        except Exception as exc:
            raise MaskingUnavailable(
                f"Personal data could not be looked for ({type(exc).__name__}), so nothing may be sent."
            ) from exc
        store = self.masking.store if conversation is not None else None
        earlier = await self._stored(store.load(conversation)) if store and conversation else {}
        merged, taken = await asyncio.to_thread(self._spans, texts, found, earlier)
        # Each value once, in the order they appear.
        counts: dict[str, int] = {}
        values: dict[tuple[str, str], None] = {}
        for text, spans in zip(texts, merged, strict=True):
            for span in spans:
                key = _key(text, span)
                if key not in values:
                    values[key] = None
                    counts[span.category] = counts.get(span.category, 0) + 1
        if store is None or conversation is None:
            table = self._assign(values, taken)
        else:
            table = await self._stored(store.assign(conversation, list(values), taken))
        return Masked(self._write(texts, merged, table), counts, table)

    async def recall(self, conversation: str) -> Masked:
        if self.masking.store is None:
            raise RuntimeError("Nothing is kept between requests: pass store= to Masking.")
        return Masked((), {}, await self._stored(self.masking.store.load(conversation)))

    async def _stored(self, call: Awaitable[dict[str, str]]) -> dict[str, str]:
        try:
            return await asyncio.wait_for(call, self.store_timeout_seconds)
        except Exception as exc:
            raise MaskingUnavailable(
                f"The placeholders of this conversation are out of reach ({type(exc).__name__})."
            ) from exc

    async def _find(self, texts: Sequence[str]) -> list[list[_Span]]:
        return [
            await asyncio.to_thread(self._by_rule, text) + await self._by_model(text) for text in texts
        ]

    def _by_rule(self, text: str) -> list[_Span]:
        spans = self.output_guard._pii_spans(text)
        # The canary has to reach the model, or it can never come back.
        spans += [s for s in self.output_guard._secret_spans(text) if s.category != CANARY_CATEGORY]
        if DATE in self.masking.also:
            spans += [
                _Span(match.start(), match.end(), DATE, 1) for match in _NUMERIC_DATE_RE.finditer(text)
                if _is_date(match[0].replace("/", "-"))
            ]
        return spans

    async def _by_model(self, text: str) -> list[_Span]:
        recognizer = self.masking.recognizer
        if recognizer is None or not text.strip():
            return []
        # By digest: the texts themselves are not kept.
        digest = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
        if digest in self._seen:
            self._seen.move_to_end(digest)
            return self._seen[digest]
        find: Callable[[str], Any] = recognizer.find
        if inspect.iscoroutinefunction(find):
            answer = find(text)
        else:
            answer = await asyncio.get_running_loop().run_in_executor(self._threads, find, text)
        entities: Sequence[Entity] = await answer if inspect.isawaitable(answer) else answer
        spans = []
        for entity in entities:
            if not 0 <= entity.start < entity.end <= len(text):
                raise ValueError("The recognizer reported a position outside the text.")
            if entity.category not in _OPTIONAL or entity.category in self.masking.also:
                spans.append(_Span(entity.start, entity.end, entity.category, _FROM_MODEL))
        self._seen[digest] = spans
        if len(self._seen) > _REMEMBERED_TEXTS:
            self._seen.popitem(last=False)
        return spans

    def _spans(
        self, texts: Sequence[str], found: list[list[_Span]], earlier: dict[str, str],
    ) -> tuple[list[list[_Span]], set[str]]:
        """What to replace, and the placeholders that must not be used."""
        # Written by someone else, so never handed out.
        taken = {match[0].upper() for text in texts for match in _PLACEHOLDER_RE.finditer(text)}
        merged = [self._merged(text, spans) for text, spans in zip(texts, found, strict=True)]

        # A name recognized in one sentence and missed in the next is still a
        # name, and is hidden there too.
        known = {value: _label_of(name).lower() for name, value in earlier.items()}
        # Rules find every mention by themselves.
        names = set(known)
        for text, spans in zip(texts, merged, strict=True):
            for span in spans:
                value = text[span.start:span.end]
                known.setdefault(value, span.category)
                if span.priority >= _FROM_MODEL:
                    names.add(value)
        literals = sorted((value for value in names if len(value) > 1), key=len, reverse=True)
        if literals:
            folded = {value.casefold(): known[value] for value in reversed(literals)}
            again = re.compile("|".join(map(_literal, literals)))

            def category(value: str) -> str:
                return known.get(value) or folded.get(value.casefold(), "person")

            merged = [
                self._merged(text, [
                    # One value, one category, whatever each sentence suggested.
                    *(replace(span, category=known[text[span.start:span.end]]) for span in spans),
                    *(_Span(m.start(), m.end(), category(m[0]), _REPEATED) for m in again.finditer(text)),
                ])
                for text, spans in zip(texts, merged, strict=True)
            ]
        return merged, taken

    @staticmethod
    def _assign(values: Iterable[tuple[str, str]], taken: Collection[str]) -> dict[str, str]:
        table: dict[str, str] = {}
        last: dict[str, int] = {}
        for label, value in values:
            number = last.get(label, 0) + 1
            while f"<{label}_{number}>" in taken:
                number += 1
            last[label] = number
            table[f"<{label}_{number}>"] = value
        return table

    @staticmethod
    def _write(texts: Sequence[str], merged: list[list[_Span]], table: dict[str, str]) -> tuple[str, ...]:
        placeholders = {(_label_of(name), value): name for name, value in table.items()}
        out = []
        for text, spans in zip(texts, merged, strict=True):
            parts, position = [], 0
            for span in spans:
                parts += [text[position:span.start], placeholders[_key(text, span)]]
                position = span.end
            out.append("".join([*parts, text[position:]]))
        return tuple(out)

    @staticmethod
    def _merged(text: str, spans: list[_Span]) -> list[_Span]:
        placeholders = [match.span() for match in _PLACEHOLDER_RE.finditer(text)]
        # What a rule finds is data even between angle brackets.
        tags = [match.span() for match in _KEEP_RE.finditer(text)]
        parts = [
            part for span in spans
            for part in _outside(span, placeholders if span.priority < _FROM_MODEL else tags)
            if text[part.start:part.end].strip()
        ]
        return _resolve_overlaps(parts)
