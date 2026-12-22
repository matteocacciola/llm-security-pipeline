"""
Property-based tests over the parsers that read untrusted input.

Every hand-written test in this suite feeds the code an input the author
thought of. These feed it inputs nobody thought of, which for a security
library is the point: `from_str` parses whatever a client sent, the
sanitizer normalizes whatever a user typed, and the streaming guard sees
the model's output in whatever chunking the transport happened to produce.
"Never raises anything but the documented error" and "gives the same
answer regardless of chunking" are properties, and properties are what
Hypothesis is for.

These run with a modest example budget so CI stays fast; raise
`max_examples` locally when changing a parser.
"""

from __future__ import annotations

import re
import secrets

from hypothesis import given, settings
from hypothesis import strategies as st

from llm_security_pipeline import (
    CapabilityToken,
    ExfilGuard,
    OutputGuard,
    Sanitizer,
    ScopeError,
    ScopeGuard,
    StreamingOutputGuard,
)
from llm_security_pipeline.config_loader import PatternRegistry
from llm_security_pipeline.pipeline import _scan_output
from llm_security_pipeline.services.output_guard import _apply_spans, _Span
from llm_security_pipeline.services.sanitizer import find_encoded_payloads, find_hidden_text

BUDGET = settings(max_examples=150, deadline=None)

any_text = st.text(min_size=0, max_size=400)
# Includes the invisible/tag codepoints the sanitizer decodes on purpose.
sneaky_text = st.text(
    alphabet=st.one_of(
        st.characters(),
        st.sampled_from("\u200b\u200c\u200d\u2060\ufeff\u202e\u202d"),
        st.characters(min_codepoint=0xE0000, max_codepoint=0xE007F),
    ),
    max_size=300,
)


# ---------------------------------------------------------------------------
# Parsers never raise anything but their documented error
# ---------------------------------------------------------------------------


@BUDGET
@given(st.text(max_size=2000))
def test_from_str_only_ever_raises_scope_error(garbage):
    try:
        CapabilityToken.from_str(garbage)
    except ScopeError:
        pass


@BUDGET
@given(st.binary(max_size=600))
def test_from_str_on_arbitrary_bytes_only_raises_scope_error(raw):
    token = raw.hex() + "." + "ab" * 32
    try:
        CapabilityToken.from_str(token)
    except ScopeError:
        pass


@BUDGET
@given(st.text(max_size=300))
def test_a_real_token_survives_any_suffix_or_is_cleanly_rejected(suffix):
    guard = ScopeGuard(secret_key=secrets.token_bytes(32))
    wire = guard.issue_token("bot", ["read"]).to_str()
    try:
        CapabilityToken.from_str(wire + suffix)
    except ScopeError:
        pass


@BUDGET
@given(sneaky_text)
def test_the_sanitizer_never_raises(text):
    result = Sanitizer(max_scan_chars=None).scan_text(text)
    assert 0.0 <= result.risk_score <= 1.0


@BUDGET
@given(sneaky_text)
def test_hidden_text_and_encoded_payload_finders_never_raise(text):
    find_hidden_text(text)
    find_encoded_payloads(text)


@BUDGET
@given(sneaky_text)
def test_confusable_folding_is_total_and_idempotent(text):
    """Any text; folding twice folds nothing more; single-script words are
    left byte-identical."""
    from llm_security_pipeline.services.sanitizer import fold_confusables

    once, hits = fold_confusables(text)
    twice, more = fold_confusables(once)
    assert hits >= 0 and more == 0 and twice == once
    assert len(once) == len(text)   # one letter maps to one letter


@BUDGET
@given(any_text)
def test_the_output_guard_never_raises_and_never_leaves_a_finding(text):
    guard = OutputGuard(max_scan_chars=None)
    result = guard.scan(text)
    for findings in (result.secret_findings, result.pii_findings):
        for literals in findings.values():
            for literal in literals:
                assert literal not in result.redacted_text or literal == ""


@BUDGET
@given(st.lists(st.tuples(st.integers(0, 39), st.integers(1, 20), st.integers(0, 1)), max_size=8))
def test_redaction_removes_every_covered_character_and_nothing_else(raw):
    """Whatever the spans do to each other: nest, chain, tie or touch."""
    text = "".join(chr(0x4E00 + i) for i in range(40))   # every character unique
    spans = [_Span(a, min(40, a + n), f"c{i}", p) for i, (a, n, p) in enumerate(raw)]
    covered = {text[i] for s in spans for i in range(s.start, s.end)}

    redacted = _apply_spans(text, spans)

    survivors = [c for c in redacted if c in text]
    assert survivors == [c for c in text if c not in covered]


# ---------------------------------------------------------------------------
# Streaming gives the same answer as buffering, whatever the chunking
# ---------------------------------------------------------------------------


@st.composite
def text_and_chunking(draw):
    text = draw(st.text(max_size=300))
    if not text:
        return text, []
    cuts = draw(st.lists(st.integers(1, max(1, len(text) - 1)), max_size=20))
    cuts = sorted({c for c in cuts if 0 < c < len(text)})
    bounds = [0, *cuts, len(text)]
    return text, [text[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


@BUDGET
@given(text_and_chunking())
def test_streaming_matches_buffered_for_any_chunking(case):
    """If these ever disagree, the transport has become a security
    decision."""
    text, chunks = case
    buffered = OutputGuard(max_scan_chars=None).scan(text)

    guard = StreamingOutputGuard(max_output_chars=None)
    emitted = []
    blocked = False
    for chunk in chunks:
        delta = guard.feed(chunk)
        if delta.blocked:
            blocked = True
            break
        emitted.append(delta.text)
    if not blocked:
        final = guard.finish()
        blocked = final.blocked
        if not blocked:
            emitted.append(final.text)

    assert blocked == buffered.blocked
    if not blocked:
        assert "".join(emitted) == buffered.redacted_text


FRAGMENTS = st.sampled_from([
    " ", ", ", "ciao ", "mario", ".", "@", "acme.com", "CUST-1234-", "+39 340 1234567",
    "4111 1111 1111 1111", "https://acme.com/", "![x](https://e.example/p.png?d=1)", "[a](", ")",
    "![x][1]", "\n[1]: https://e.example/p.png?d=1\n", "![b", "](", "12345678901", "RSSMRA85T10A562S",
    "IT60 X054 2811 1010 0000 0123 456", "2026-12-22", ".co.uk",
])


@BUDGET
@given(st.lists(FRAGMENTS, max_size=25), st.integers(1, 9))
def test_streaming_matches_buffered_when_findings_overlap(parts, size):
    """Random text almost never contains a finding, let alone two that
    overlap; this is made of their pieces."""
    text = "".join(parts)
    registry = PatternRegistry.load()
    registry.pii_patterns["customer"] = re.compile(r"CUST-\d{4}-[a-z.]+")
    output, exfil = OutputGuard(registry=registry), ExfilGuard()
    # The two reference-image halves are only linked in the order use, then
    # definition: see "reference-style images" in docs/guards.md.
    if "[1]:" in text.partition("![x][1]")[0]:
        return
    guard = StreamingOutputGuard(output_guard=output, exfil_guard=exfil, holdback_chars=100)

    emitted = "".join(guard.feed(text[i:i + size]).text for i in range(0, len(text), size))
    final = guard.finish()

    if final.leaked_before_holdback:
        return
    scan, urls = _scan_output(output, exfil, text, None, 0.35)
    assert guard.blocked == (scan.blocked or urls.blocked)
    if not guard.blocked:
        assert emitted + final.text == urls.neutralized_text


@BUDGET
@given(text_and_chunking())
def test_streaming_never_emits_more_than_it_was_given(case):
    text, chunks = case
    guard = StreamingOutputGuard(max_output_chars=None, redact_pii=False)
    out = []
    for chunk in chunks:
        delta = guard.feed(chunk)
        if delta.blocked:
            return
        out.append(delta.text)
    final = guard.finish()
    if not final.blocked:
        out.append(final.text)
        assert "".join(out) == text


@BUDGET
@given(
    scopes=st.lists(st.sampled_from(["read", "write", "delete", "admin", "list"]), min_size=1, max_size=5),
    keep=st.lists(st.sampled_from(["read", "write", "delete", "admin", "list"]), min_size=0, max_size=5),
    ttl=st.integers(1, 600), uses=st.integers(1, 5),
)
def test_attenuation_can_only_shrink(scopes, keep, ttl, uses):
    """Whatever is asked for, a child that is issued at all is within its
    parent on every axis; anything outside is refused, never widened."""
    guard = ScopeGuard(secret_key=secrets.token_bytes(32))
    parent = guard.issue_token("bot", scopes, max_uses=3, ttl_seconds=300, constraints={"a": "1"})
    try:
        child = guard.attenuate(parent, keep, ttl_seconds=ttl, max_uses=uses, constraints={"b": "2"})
    except ScopeError:
        assert not keep or not set(keep) <= set(scopes) or uses > 3
        return
    assert set(child.payload["scopes"]) <= set(parent.payload["scopes"])
    assert child.payload["expires_at"] <= parent.payload["expires_at"]
    assert child.payload["max_uses"] <= parent.payload["max_uses"]
    assert child.payload["constraints"] == {"a": "1", "b": "2"}
    assert child.payload["depth"] == 1
