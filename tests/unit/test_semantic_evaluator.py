from collections.abc import Sequence

import pytest

from openllm_monitor import EvaluationInput, Evaluator, SemanticEvaluator
from openllm_monitor.evaluation.semantic_models import InferenceLabel


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vectors[text] for text in texts]


class FakeInference:
    def __init__(self, labels: Sequence[InferenceLabel] = ()) -> None:
        self.labels = labels
        self.calls: list[list[tuple[str, str]]] = []

    def classify(self, pairs: Sequence[tuple[str, str]]) -> Sequence[InferenceLabel]:
        self.calls.append(list(pairs))
        return self.labels


def test_semantic_similarity_uses_cosine_and_runs_without_context() -> None:
    embedder = FakeEmbedder({"Someone shut the door.": [3, 4], "The door was closed.": [10, 0]})
    inference = FakeInference()
    result = SemanticEvaluator(embedder=embedder, inference=inference).evaluate(
        EvaluationInput(
            question="What happened?",
            answer="Someone shut the door.",
            expected_answer="The door was closed.",
        )
    )

    assert result.reference_similarity == pytest.approx(0.6)
    assert result.grounding is None
    assert result.skipped.keys() == {"grounding"}
    assert inference.calls == []


def test_grounding_batches_pairs_and_reports_all_three_outcomes() -> None:
    embedder = FakeEmbedder(
        {
            "The door was closed.": [1, 0, 0],
            "The lamp was lit.": [0, 1, 0],
            "It rained.": [0, 0, 1],
            "The door shut.": [1, 0, 0],
            "The lamp was off.": [0, 1, 0],
        }
    )
    inference = FakeInference(("entailment", "contradiction", "neutral"))
    result = SemanticEvaluator(embedder=embedder, inference=inference, top_k=1).evaluate(
        EvaluationInput(
            question="What happened?",
            answer="The door was closed.\nThe lamp was lit. It rained. The door was closed.",
            context="The door shut. The lamp was off. The door shut.",
        )
    )

    assert result.reference_similarity is None
    assert result.skipped.keys() == {"reference_similarity"}
    assert len(embedder.calls) == 1
    assert embedder.calls[0].count("The door shut.") == 1
    assert inference.calls == [
        [
            ("The door shut.", "The door was closed."),
            ("The lamp was off.", "The lamp was lit."),
            ("The door shut.", "It rained."),
        ]
    ]
    assert result.grounding is not None
    assert [item.status for item in result.grounding.findings] == [
        "supported",
        "contradicted",
        "insufficient_evidence",
    ]
    assert result.grounding.findings[1].passage == "The lamp was off."
    assert result.grounding.findings[2].passage_similarity == 0.0
    assert result.grounding.supported == 1
    assert result.grounding.contradicted == 1
    assert result.grounding.insufficient_evidence == 1
    assert result.grounding.estimated_hallucination_risk == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("label", "expected_status", "selected_passage"),
    [
        ("contradiction", "contradicted", "The door was open."),
        ("neutral", "supported", "Someone shut the door."),
    ],
)
def test_inference_can_override_passage_similarity(
    label: InferenceLabel, expected_status: str, selected_passage: str
) -> None:
    result = SemanticEvaluator(
        embedder=FakeEmbedder(
            {
                "The door was closed.": [1, 0],
                "Someone shut the door.": [1, 0],
                "The door was open.": [1, 1],
            }
        ),
        inference=FakeInference(("entailment", label)),
        top_k=2,
    ).evaluate(
        EvaluationInput(
            question="What happened?",
            answer="The door was closed.",
            context="Someone shut the door. The door was open.",
        )
    )

    assert result.grounding is not None
    assert result.grounding.findings[0].status == expected_status
    assert result.grounding.findings[0].passage == selected_passage


@pytest.mark.parametrize(
    ("answer", "context", "reference"),
    [("", "A context.", "A reference."), ("???", None, None), ("An answer.", "?", " ")],
)
def test_no_available_checks_never_load_models(
    answer: str, context: str | None, reference: str | None
) -> None:
    embedder = FakeEmbedder({})
    inference = FakeInference()
    result = SemanticEvaluator(embedder=embedder, inference=inference).evaluate(
        EvaluationInput(
            question="What's the result?", answer=answer, context=context, expected_answer=reference
        )
    )

    assert result.reference_similarity is None
    assert result.grounding is None
    assert result.skipped.keys() == {"reference_similarity", "grounding"}
    assert embedder.calls == inference.calls == []


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_invalid_top_k_is_rejected(top_k: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        SemanticEvaluator(top_k=top_k)


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        ([0, 0], "nonzero norm"),
        ([float("nan"), 1], "finite"),
        ([float("inf"), 1], "finite"),
        ([1], "same dimensions"),
    ],
)
def test_invalid_embedding_is_rejected(vector: list[float], message: str) -> None:
    evaluator = SemanticEvaluator(embedder=FakeEmbedder({"Shut.": [1, 0], "Closed.": vector}))

    with pytest.raises(ValueError, match=message):
        evaluator.evaluate(
            EvaluationInput(question="The door?", answer="Shut.", expected_answer="Closed.")
        )


@pytest.mark.parametrize("labels", [(), ("entailment", "neutral"), ("invalid",)])
def test_invalid_inference_output_is_rejected(labels: tuple[InferenceLabel, ...]) -> None:
    evaluator = SemanticEvaluator(
        embedder=FakeEmbedder({"Closed.": [1, 0]}),
        inference=FakeInference(labels),
    )

    with pytest.raises(ValueError, match="one valid label"):
        evaluator.evaluate(
            EvaluationInput(question="The door?", answer="Closed.", context="Closed.")
        )


def test_lexical_and_semantic_results_are_independent() -> None:
    evaluation_input = EvaluationInput(
        question="What happened?", answer="The door shut.", expected_answer="Someone closed it."
    )
    lexical = Evaluator().evaluate(evaluation_input)
    semantic = SemanticEvaluator(
        embedder=FakeEmbedder({"The door shut.": [1, 0], "Someone closed it.": [1, 0]})
    ).evaluate(evaluation_input)

    assert lexical.status == "inconclusive"
    assert lexical.scores["correctness"] == 0.0
    assert semantic.reference_similarity == 1.0
