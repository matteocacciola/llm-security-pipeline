"""How well a recognizer finds personal data: what counts as found, as a false
alarm, and as not measured."""

from __future__ import annotations

import json
import re
import threading

import pytest

from llm_security_pipeline import (
    Entity,
    EntityEvaluator,
    LabeledText,
    Masking,
    SecurityPipeline,
    load_samples,
    load_texts,
)


def mark(text, group="", **values):
    """`mark("Sono Anna", Anna="person")`: the text with its entities."""
    return LabeledText(text, tuple(
        Entity(m.start(), m.end(), category)
        for value, category in values.items() for m in re.finditer(re.escape(value.replace("_", " ")), text)
    ), group)


class Finds:
    """Reports the values it is given, wherever they are."""

    name = "finds"

    def __init__(self, **values):
        self.values = values

    def find(self, text):
        if "broken" in text:
            raise OSError("model gone")
        return mark(text, **self.values).entities


async def total(recognizer, *texts, **kwargs):
    return (await EntityEvaluator(recognizer, **kwargs).score(texts)).total()


async def test_what_is_found_missed_and_wrong():
    texts = [mark("Anna vive a Torino con Mario", Anna="person", Mario="person", Torino="location")]
    scores = await EntityEvaluator(Finds(Anna="person", Torino="location", vive="person")).score(texts)
    everything = scores.total()
    assert (everything.expected, everything.found, everything.reported, everything.right) == (3, 2, 3, 2)
    assert everything.recall == everything.precision == pytest.approx(2 / 3)
    person = scores.total(category="person")
    assert (person.expected, person.found, person.reported, person.right) == (2, 1, 2, 1)
    assert scores.total(category="location").recall == 1.0
    assert [text.text[e.start:e.end] for text, e in scores.missed] == ["Mario"]
    assert [text.text[e.start:e.end] for text, e in scores.wrong] == ["vive"]


async def test_half_a_name_is_a_name_that_got_out():
    text = mark("Sono Mario Rossi", Mario_Rossi="person")
    half = Finds(Mario="person")
    score = await total(half, text)
    # What it reported is right, all the same.
    assert (score.found, score.right) == (0, 1)
    assert (await total(half, text, min_coverage=0.5)).found == 1
    assert (await total(half, text, min_coverage=0.51)).found == 0
    # In two pieces it is whole: the space between them says nothing.
    assert (await total(Finds(Mario="person", Rossi="person"), text)).found == 1


async def test_a_report_that_takes_in_the_rest_of_the_sentence_is_a_false_alarm():
    text = mark("Anna ha pagato la fattura", Anna="person")
    assert (await total(Finds(Anna_ha="person"), text)).right == 1
    everything = await total(Finds(Anna_ha_pagato_la_fattura="person"), text)
    assert (everything.found, everything.right) == (1, 0)


async def test_the_wrong_category_hides_it_all_the_same():
    text = mark("Sono Anna", Anna="person")
    wrong = Finds(Anna="location")
    scores = await EntityEvaluator(wrong).score([text])
    assert scores.total().found == scores.total().right == 1
    assert (scores.total(category="person").recall, scores.total(category="location").precision) == (1.0, 1.0)
    strict = await total(wrong, text, match_category=True)
    assert (strict.found, strict.right) == (0, 0)


@pytest.mark.parametrize("also", [(), ("date",)])
async def test_a_name_taken_for_a_date_gets_out_unless_dates_are_masked(also):
    recognizer = Finds(April="date")
    text = mark("Ho visto April ieri", April="person")
    async with SecurityPipeline(
        session_identity="untrusted", masking=Masking(recognizer, also=list(also)),
    ) as pipeline:
        hidden = "April" not in (await pipeline.mask([text.text])).texts[0]
    score = await total(recognizer, text, also=also)
    assert (score.found, score.right) == ((1, 1) if hidden else (0, 0)) and hidden == bool(also)
    # A date is still a date.
    assert (await total(recognizer, mark("Ad April", April="date"))).recall == 1.0


async def test_only_the_categories_that_matter():
    text = mark("Anna, 12 marzo, Torino", Anna="person", Torino="location", marzo="date")
    recognizer = Finds(Anna="location", Torino="person")
    scores = await EntityEvaluator(recognizer, categories=["person"]).score([text])
    # Hidden as a place; and not a false alarm, as a place was there.
    assert (scores.total().expected, scores.total().found) == (1, 1)
    assert (scores.total().reported, scores.total().right) == (1, 1)
    with pytest.raises(TypeError):
        EntityEvaluator(recognizer, categories="person")
    with pytest.raises(ValueError, match="PERSON"):
        await EntityEvaluator(recognizer, categories=["PERSON"]).score([text])


async def test_groups_are_told_apart():
    scores = await EntityEvaluator(Finds(Anna="person")).score([
        mark("Sono Anna", "it", Anna="person"), mark("I am John", "en", John="person"),
    ])
    assert (scores.groups, scores.categories) == (["en", "it"], ["person"])
    assert (scores.total(group="it").recall, scores.total(group="en").recall, scores.total().recall) == (1.0, 0.0, 0.5)
    assert scores.total(group="it", category="person").expected == 1
    report = scores.report()
    assert "it" in report and "en" in report and "all" in report


async def test_a_text_that_was_not_read_is_not_a_text_without_names():
    class Outside(Finds):
        def find(self, text):
            return [Entity(0, len(text) + 1, "person")]

    texts = [mark("Sono Anna", Anna="person"), mark("broken Anna", Anna="person")]
    scores = await EntityEvaluator(Finds(Anna="person")).score(texts)
    assert (scores.total().expected, scores.errors) == (1, {"OSError": 1})
    assert "1 text(s)" in scores.report() and "OSError" in scores.report()
    assert "Anna" not in scores.report()
    # Not a perfect score over nothing.
    with pytest.raises(ValueError, match="ValueError.*2"):
        await EntityEvaluator(Outside()).score(texts)


async def test_a_recognizer_that_is_awaited():
    class Awaited(Finds):
        async def find(self, text):
            return super().find(text)

    class Later(Finds):
        def find(self, text):
            return Awaited(**self.values).find(text)

    for recognizer in (Awaited(Anna="person"), Later(Anna="person")):
        assert (await total(recognizer, mark("Sono Anna", Anna="person"))).recall == 1.0


async def test_a_recognizer_that_yields_what_it_finds():
    class Yields(Finds):
        def find(self, text):
            yield from super().find(text)

    score = await total(Yields(Anna="person", Mario="person"), mark("Anna e Mario", Anna="person", Mario="person"))
    assert (score.found, score.reported) == (2, 2)


async def test_a_model_does_not_hold_up_the_event_loop():
    threads = []

    class Where(Finds):
        def find(self, text):
            threads.append(threading.current_thread())
            return []

    await total(Where(), LabeledText("x"))
    assert threads != [threading.current_thread()]


async def test_nothing_to_find_is_not_a_failure():
    score = await total(Finds(), LabeledText("Che tempo fa?"))
    assert (score.precision, score.recall, score.f(2)) == (1.0, 1.0, 1.0)
    # Said to be not measured, where a person reads it.
    report = (await EntityEvaluator(Finds()).score([LabeledText("Che tempo fa?")])).report()
    assert report.splitlines()[-1].split() == ["all", "all", "0", "-", "0", "-", "-"]
    with pytest.raises(ValueError):
        await EntityEvaluator(Finds()).score([])


async def test_f2_cares_more_about_what_got_out():
    texts = [mark("Anna e Mario e Luca e Sara", Anna="person", Mario="person", Luca="person", Sara="person")]
    misses = await total(Finds(Anna="person", Mario="person"), *texts)
    assert (misses.precision, misses.recall) == (1.0, 0.5)
    assert misses.f() == pytest.approx(5 * 0.5 / (4 * 1.0 + 0.5))
    assert misses.f() < misses.f(1) == pytest.approx(2 / 3)
    assert (await total(Finds(e="person"), *texts)).f() == 0.0


@pytest.mark.parametrize("start, end", [(-1, 2), (2, 2), (3, 2), (0, 99), (4, 5)])
def test_a_label_that_marks_nothing_is_refused(start, end):
    with pytest.raises(ValueError):
        LabeledText("Sono Anna", (Entity(start, end, "person"),))


@pytest.mark.parametrize("value", [0.0, 1.1, float("nan")])
def test_a_coverage_that_makes_no_sense_is_refused(value):
    with pytest.raises(ValueError):
        EntityEvaluator(Finds(), min_coverage=value)


def test_texts_from_a_file(tmp_path):
    path = tmp_path / "texts.jsonl"
    path.write_text("# names\n\n" + "\n".join(json.dumps(line) for line in [
        {"text": "Sono José", "entities": [{"start": 5, "end": 9, "category": "person"}], "group": "it"},
        {"text": "Che tempo fa?"},
    ]), encoding="utf-8")
    assert load_texts(path) == [mark("Sono José", "it", José="person"), LabeledText("Che tempo fa?")]


def test_a_text_with_a_rare_line_separator(tmp_path):
    path = tmp_path / "texts.jsonl"
    text = "uno\u2028due\x85tre"
    path.write_text(json.dumps({"text": text, "label": "benign"}, ensure_ascii=False) + "\r\n", encoding="utf-8")
    assert [t.text for t in load_texts(path)] == [s.text for s in load_samples(path)] == [text]
