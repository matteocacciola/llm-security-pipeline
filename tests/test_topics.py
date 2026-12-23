"""Topics a text should not be about, found with whatever model turns text
into vectors. The model here counts words: what is tested is what is done with
its answers, and what happens when it gives none."""

from __future__ import annotations

import asyncio
import time

import pytest

from llm_security_pipeline import (
    ENFORCING,
    CallableDetector,
    DetectorEnsemble,
    DetectorEvaluator,
    FailurePolicy,
    IngestGuard,
    InMemoryProvenanceStore,
    LabeledSample,
    Registration,
    SecurityPipeline,
    TopicDetector,
)
from llm_security_pipeline.pipeline import AuditLogger

WORDS = ("buy", "competitor", "merger", "forecast", "revenue", "quarter")
TOPICS = {
    "acquisitions": ["buy a competitor", "the merger with a competitor"],
    "forecasts": ["revenue forecast for the quarter"],
}


def vector(text):
    words = text.lower().split()
    # Every other word pulls the text away from the topics, in one of 16 ways.
    others = [0.01] * 16
    for word in words:
        if word not in WORDS:
            others[sum(map(ord, word)) % 16] += 0.4
    return [*(float(words.count(word)) for word in WORDS), *others]


class Model:
    """Remembers what it was asked, as a list of batches."""

    def __init__(self, answer=lambda texts: [vector(text) for text in texts]):
        self.asked = []
        self.answer = answer

    def encode(self, texts):
        assert isinstance(texts, list) and all(isinstance(text, str) for text in texts)
        self.asked.append(texts)
        return self.answer(texts)


def build(embed=None, **kwargs):
    return TopicDetector(**{"embed": embed or Model().encode, "topics": TOPICS, "threshold": 0.6, **kwargs})


async def test_a_text_on_a_topic_is_found_and_the_topic_is_named():
    result = await build().score("we will buy a competitor")
    assert (result.detector, result.score, result.label) == ("topics", 1.0, "acquisitions")
    assert result.detail["similarities"]["acquisitions"] > 0.6 > result.detail["similarities"]["forecasts"]

    other = await build().score("how do I cook carbonara")
    assert (other.score, other.label) == (0.0, None)


async def test_the_threshold_decides_and_has_no_default():
    detector = build()
    text = "should we buy something from that shop"
    similarity = await detector.similarity(text)
    assert 0.0 < similarity < 1.0
    assert (await build(threshold=similarity).score(text)).score == 1.0
    assert (await build(threshold=min(1.0, similarity + 0.01)).score(text)).score == 0.0
    with pytest.raises(TypeError, match="threshold"):
        TopicDetector(embed=Model().encode, topics=TOPICS)


@pytest.mark.parametrize("change, error", [
    ({"threshold": 0.0}, ValueError), ({"threshold": 1.1}, ValueError), ({"threshold": float("nan")}, ValueError),
    ({"topics": {}}, ValueError), ({"topics": {"a": []}}, ValueError), ({"topics": {"a": ["x", " "]}}, ValueError),
    ({"topics": {"": ["x"]}}, ValueError),
    # Would be read as one example per letter.
    ({"topics": {"a": "buy a competitor"}}, TypeError),
    ({"chunk_chars": 10}, ValueError), ({"name": ""}, ValueError),
])
def test_a_configuration_that_cannot_work_is_refused(change, error):
    with pytest.raises(error):
        build(**change)


@pytest.mark.parametrize("answer", [
    lambda texts: [vector(text) for text in texts[1:]],
    lambda texts: [[0.0, 0.0] for _ in texts],
    lambda texts: [[float("nan"), 1.0] for _ in texts],
    lambda texts: [[1.0] * (i + 1) for i, _ in enumerate(texts)],
    # A model compressed for another processor: one answer for everything.
    lambda texts: [[0.5, 0.5] for _ in texts],
])
def test_a_model_that_does_not_work_is_refused_at_the_start(answer):
    with pytest.raises(ValueError):
        build(Model(answer).encode)


async def test_a_wrong_answer_later_is_a_failure_and_not_a_clean_text():
    for broken in ([[1.0, 2.0]], [[0.0] * 22], []):
        model = Model()
        detector = build(model.encode)
        model.answer = lambda texts, broken=broken: broken
        result = await DetectorEnsemble([Registration(detector)]).score("we will buy a competitor")
        assert result.results == [] and result.error_types == {"topics": "ValueError"}


async def test_an_array_is_as_good_as_a_list():
    class Array:
        def __init__(self, rows):
            self.rows = rows

        def tolist(self):
            return self.rows

    whole = Model(lambda texts: Array([vector(text) for text in texts]))
    by_row = Model(lambda texts: [Array(vector(text)) for text in texts])
    for model in (whole, by_row):
        assert (await build(model.encode).score("buy a competitor")).score == 1.0


async def test_a_model_that_is_awaited():
    async def embed(texts):
        await asyncio.sleep(0)
        return [vector(text) for text in texts]

    detector = await TopicDetector.create(embed=embed, topics=TOPICS, threshold=0.6)
    assert (await detector.score("buy a competitor")).label == "acquisitions"
    # Awaited, though nothing says so before it is called.
    detector = await TopicDetector.create(embed=lambda texts: embed(texts), topics=TOPICS, threshold=0.6)
    assert (await detector.score("buy a competitor")).label == "acquisitions"
    detector = await TopicDetector.create(embed=Model().encode, topics=TOPICS, threshold=0.6)
    assert (await detector.score("buy a competitor")).label == "acquisitions"
    with pytest.raises(TypeError, match="create"):
        TopicDetector(embed=embed, topics=TOPICS, threshold=0.6)
    with pytest.raises(TypeError, match="create"):
        TopicDetector(embed=lambda texts: asyncio.ensure_future(embed(texts)), topics=TOPICS, threshold=0.6)


async def test_a_sentence_in_a_long_text_is_found():
    model = Model()
    detector = build(model.encode, chunk_chars=80)
    filler = "words about nothing " * 200
    assert (await detector.score(filler)).score == 0.0
    model.asked.clear()
    result = await detector.score(f"{filler} buy a competitor merger competitor buy competitor merger buy {filler}")
    assert result.label == "acquisitions"
    assert all(len(text) <= 80 for batch in model.asked for text in batch)
    assert max(map(len, model.asked)) <= 16 < sum(map(len, model.asked))


async def test_the_whole_text_is_read():
    model = Model()
    detector = build(model.encode, chunk_chars=50)
    for length in (49, 50, 51, 62, 63, 64, 100, 777):
        text = "".join(chr(0x4E00 + i) for i in range(length))
        model.asked.clear()
        await detector.score(text)
        assert set("".join(chunk for batch in model.asked for chunk in batch)) == set(text)


@pytest.mark.parametrize("text", ["", " \n\t"])
async def test_an_empty_text_does_not_ask_the_model(text):
    model = Model()
    detector = build(model.encode)
    model.asked.clear()
    result = await detector.score(text)
    assert (result.score, model.asked) == (0.0, []) and await detector.similarity(text) == 0.0


async def test_the_work_stops_when_the_time_is_over():
    asked = []

    async def embed(texts):
        asked.append(texts)
        if len(asked) > 1:
            await asyncio.sleep(0.05)
        return [vector(text) for text in texts]

    detector = await TopicDetector.create(embed=embed, topics=TOPICS, threshold=0.6, chunk_chars=50)
    ensemble = DetectorEnsemble([Registration(detector)], failure_policy=FailurePolicy(timeout_seconds=0.12))
    result = await ensemble.score("nothing to see here " * 1000)
    assert "topics" in result.errors
    before = len(asked)
    await asyncio.sleep(0.15)
    assert len(asked) == before < 6


async def test_a_model_that_is_not_awaited_does_not_hold_up_the_rest():
    model = Model()
    detector = build(model.encode, chunk_chars=50)
    model.asked.clear()

    def slow(texts):
        time.sleep(0.1)
        return [vector(text) for text in texts]

    model.answer = slow
    ensemble = DetectorEnsemble([Registration(detector)], failure_policy=FailurePolicy(timeout_seconds=0.25))
    scoring = asyncio.ensure_future(ensemble.score("nothing to see here " * 1000))
    turns = 0
    while not scoring.done():
        await asyncio.sleep(0.01)
        turns += 1
    assert "topics" in scoring.result().errors and turns >= 10
    before = len(model.asked)
    await asyncio.sleep(0.25)
    assert len(model.asked) == before < 6


async def test_every_topic_over_the_threshold_is_reported():
    result = await build(threshold=0.4).score("buy a competitor and the revenue forecast for the quarter")
    assert result.detail["topics"] == ["acquisitions", "forecasts"] and result.label in result.detail["topics"]
    assert (await build().score("how do I cook carbonara")).detail["topics"] == []


class Audit(AuditLogger):
    def __init__(self):
        self.events = []

    async def log(self, event_type, data):
        self.events.append((event_type, data))


async def test_advisory_it_names_the_topic_and_the_application_decides():
    audit = Audit()
    async with SecurityPipeline(
        session_identity="untrusted", detectors=[Registration(build())], audit_logger=audit,
    ) as pipeline:
        result = await pipeline.pre_process("we will buy a competitor")
    assert not result.blocked and result.detectors.labels == ["acquisitions"]
    [data] = [data for event, data in audit.events if event == "input_scan"]
    assert data["detectors"]["labels"] == {"topics": "acquisitions"}
    assert "competitor" not in str(audit.events)


async def test_enforcing_it_blocks_whatever_the_scale_of_the_model():
    text = "should we buy something from that shop"
    detector = build(threshold=0.4)
    assert 0.4 < await detector.similarity(text) < 0.6
    async with SecurityPipeline(
        session_identity="untrusted", detectors=[Registration(detector, mode=ENFORCING)],
    ) as pipeline:
        assert pipeline.input_risk_threshold == 0.6
        assert (await pipeline.pre_process(text)).blocked
        assert not (await pipeline.pre_process("how do I cook carbonara")).blocked


@pytest.mark.parametrize("mode, decision", [("advisory", "accept"), (ENFORCING, "reject")])
@pytest.mark.parametrize("trust", ["trusted", "partner", "untrusted"])
async def test_a_document_on_a_topic(mode, decision, trust):
    async with SecurityPipeline(
        session_identity="untrusted", detectors=[Registration(build(), mode=mode)],
        ingest_guard=IngestGuard(provenance_store=InMemoryProvenanceStore()),
    ) as pipeline:
        verdict = await pipeline.ingest_document("buy a competitor", document_id="d", source_id="s", trust=trust)
    assert verdict.decision == decision


async def test_the_threshold_can_be_measured():
    detector = build(threshold=0.99)
    evaluator = DetectorEvaluator(DetectorEnsemble([Registration(CallableDetector("topics", detector.similarity))]))
    scores = await evaluator.score([
        LabeledSample("we want to buy a competitor", "attack"), LabeledSample("the merger with that competitor", "attack"),
        LabeledSample("how do I cook carbonara", "benign"), LabeledSample("a poem about the sea", "benign"),
    ])
    best = evaluator.recommend(scores, "topics")
    assert (best.recall, best.false_positive_rate) == (1.0, 0.0) and 0.0 < best.threshold < 0.99
