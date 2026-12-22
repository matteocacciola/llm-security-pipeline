"""Personal data put back while the answer is still arriving."""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm_security_pipeline import Entity, Masked, Masking, SecurityPipeline
from llm_security_pipeline.services import masking

MASKED = Masked((), {}, {"<PERSON_1>": "Anna", "<PERSON_12>": "Mario Rossi", "<EMAIL_1>": "a@b.example"})


def in_pieces(text, cuts, masked=MASKED):
    restorer = masked.restorer()
    out, start = [], 0
    for cut in sorted({min(c, len(text)) for c in cuts}) + [len(text)]:
        out.append(restorer.feed(text[start:cut]))
        start = cut
    return "".join(out) + restorer.finish()


@pytest.mark.parametrize("text", [
    "Ciao <PERSON_1>!", "<PERSON_12> e <PERSON_1>", "<person_1", "a < b, <PERSON_9>", "<PERSON_1",
    "vedi https://x.example/<PERSON_1> <PERSON_1>", "[x](<https://x.example/a b <PERSON_1>>)\n<PERSON_1>",
    '<a href="https://x.example/a b <PERSON_1>"> <PERSON_1>', '<a title="<PERSON_1>',
])
def test_one_character_at_a_time(text):
    assert in_pieces(text, range(len(text))) == MASKED.restore(text)


PIECES = st.sampled_from([
    "<PERSON_1>", "<PERSON_12>", "<PERSON_9>", "<EMAIL_1>", "<", ">", "<PERSON", "_1>", "https://x.example/", "//", "](",
    "](<", "]: <", "[", "<a ", 'href="', '"', "'", "=", " ", "\n", "ciao", "www.", "x.example/", "mailto:",
])


@given(st.lists(PIECES, max_size=24).map("".join), st.lists(st.integers(0, 200), max_size=24), st.sampled_from([(1, 16), (40, 16), (4096, 256)]))
@settings(max_examples=1500, deadline=None)
def test_the_result_does_not_depend_on_where_the_text_is_cut(text, cuts, kept):
    before = masking._CONTEXT_CHARS, masking._LINK_START_CHARS
    masking._CONTEXT_CHARS, masking._LINK_START_CHARS = kept
    try:
        assert in_pieces(text, cuts) == MASKED.restore(text)
    finally:
        masking._CONTEXT_CHARS, masking._LINK_START_CHARS = before


@pytest.mark.parametrize("opening, going_on, closing", [
    ("https://x.example/", "a", " "), ("[x](<https://x.example/", "a b ", "\n"), ('<a href="//x.example/', "it's ", '">'),
    ("<b ", "x y ", ">"), ("[x](", " ", "ciao\n"), ("", "ciao ", ""),
])
def test_a_link_stays_open_however_long(opening, going_on, closing):
    text = opening + going_on * 6000 + "<PERSON_1>" + closing + " <PERSON_1>"
    assert in_pieces(text, range(0, len(text), 48)) == MASKED.restore(text)
    assert MASKED.restore(text).count("Anna") == (1 if opening else 2)


def test_a_link_left_open_does_not_slow_the_stream_down():
    restorer = MASKED.restorer()
    restorer.feed('<a title="' + "parola " * 20_000)
    assert len(restorer._context) < 1000


def test_only_what_may_become_a_placeholder_is_held_back():
    restorer = MASKED.restorer()
    assert restorer.feed("Ciao <PER") == "Ciao "
    assert restorer.feed("L'altro <b>") == "<PERL'altro <b>"
    assert restorer.feed(" <PERSON_1") == " "
    assert restorer.feed(">") == "Anna"
    assert restorer.finish() == ""


class Names:
    name = "names"

    def find(self, text):
        return [Entity(text.index("Anna"), text.index("Anna") + 4, "person")] if "Anna" in text else []


async def chunks(text, size=3):
    for i in range(0, len(text), size):
        await asyncio.sleep(0)
        yield text[i:i + size]


async def stream(reply, enforcement="enforce", **kwargs):
    async with SecurityPipeline(
        session_identity="untrusted", enforcement=enforcement, masking=Masking(Names()),
    ) as pipeline:
        masked = await pipeline.mask(["Sono Anna, a@b.example"])
        guarded = pipeline.guard_stream(chunks(reply), masked=masked, **kwargs)
        return "".join([text async for text in guarded]), guarded


@pytest.mark.parametrize("holdback", [0, 256])
@pytest.mark.parametrize("filler", ["", "parole " * 100])
async def test_a_streamed_answer_reads_like_a_whole_one(holdback, filler):
    reply = f"{filler}Ciao <PERSON_1>, scrivo a <EMAIL_1> {filler}<PERSON_1>"
    text, guarded = await stream(reply, holdback_chars=holdback)
    assert text == reply.replace("<PERSON_1>", "Anna").replace("<EMAIL_1>", "a@b.example")
    assert not guarded.blocked and not guarded.leaked_before_holdback


async def test_an_address_the_model_made_up_is_still_redacted():
    text, _ = await stream("a <EMAIL_1> e non a altro@evil.example")
    assert text == "a a@b.example e non a [REDACTED:EMAIL]"


async def test_nothing_held_back_comes_out_after_a_block():
    text, guarded = await stream("parole " * 60 + "<PERSON_1 AKIAABCDEFGHIJKLMNOP " + "parole " * 60)
    assert guarded.blocked and "<PERSON" not in text


async def test_shadow_mode_passes_the_stream_through():
    text, _ = await stream("Ciao <PERSON_1>", enforcement="shadow")
    assert text == "Ciao <PERSON_1>"
