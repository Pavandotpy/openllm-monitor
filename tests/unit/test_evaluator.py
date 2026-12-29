from math import nextafter

import pytest
from pydantic import ValidationError

from openllm_monitor import EvaluationInput, EvaluationResult, Evaluator


@pytest.fixture
def complete_input() -> EvaluationInput:
    return EvaluationInput(
        question="What is retrieval augmentation?",
        answer="Retrieval augmentation is useful.",
        context="Retrieval augmentation is useful when external context is available.",
        expected_answer="Retrieval augmentation is useful.",
    )


def test_complete_evidence_passes_at_inclusive_threshold(
    complete_input: EvaluationInput,
) -> None:
    evaluator = Evaluator(threshold=0.75)
    result = evaluator.evaluate(complete_input)

    assert isinstance(result, EvaluationResult)
    assert result.scores == {
        "correctness": 1.0,
        "relevance": 0.75,
        "faithfulness": 1.0,
        "hallucination_risk": 0.0,
    }
    assert result.status == "passed"
    assert result.passed is True
    assert result.skipped == {}
    assert result.threshold == 0.75
    assert evaluator.threshold == result.threshold
    assert evaluator.evaluate(complete_input) == result


def test_one_low_score_fails_even_when_the_average_would_pass(
    complete_input: EvaluationInput,
) -> None:
    result = Evaluator(threshold=nextafter(0.75, 1.0)).evaluate(complete_input)

    assert result.scores["relevance"] == 0.75
    assert result.status == "failed"
    assert result.passed is False


def test_faithfulness_and_risk_measure_opposite_shares() -> None:
    result = Evaluator().evaluate(
        EvaluationInput(
            question="RAG",
            answer="RAG retrieves documents.",
            context="RAG retrieves relevant data.",
            expected_answer="RAG retrieves documents.",
        )
    )

    assert result.scores["correctness"] == 1.0
    assert result.scores["relevance"] == 1.0
    assert result.scores["faithfulness"] == pytest.approx(2 / 3)
    assert result.scores["hallucination_risk"] == pytest.approx(1 / 3)
    assert result.status == "failed"


@pytest.mark.parametrize(
    ("context", "reference", "unavailable"),
    [
        (None, "RAG", {"faithfulness", "hallucination_risk"}),
        ("RAG", None, {"correctness"}),
        (None, None, {"correctness", "faithfulness", "hallucination_risk"}),
        (" \t", "?!", {"correctness", "faithfulness", "hallucination_risk"}),
    ],
)
def test_missing_evidence_is_inconclusive(
    context: str | None, reference: str | None, unavailable: set[str]
) -> None:
    result = Evaluator().evaluate(
        EvaluationInput(
            question="RAG",
            answer="RAG",
            context=context,
            expected_answer=reference,
        )
    )

    assert result.status == "inconclusive"
    assert result.passed is False
    assert result.scores["relevance"] == 1.0
    assert {name for name, score in result.scores.items() if score is None} == unavailable
    assert result.skipped.keys() == unavailable
    assert all(result.skipped.values())
    if "correctness" not in unavailable:
        assert result.scores["correctness"] == 1.0
    if "faithfulness" not in unavailable:
        assert result.scores["faithfulness"] == 1.0
        assert result.scores["hallucination_risk"] == 0.0


def test_missing_context_stays_inconclusive_with_a_low_available_score() -> None:
    result = Evaluator().evaluate(
        EvaluationInput(question="RAG", answer="Unrelated", expected_answer="RAG")
    )

    assert result.scores["correctness"] == 0.0
    assert result.status == "inconclusive"
    assert result.passed is False


@pytest.mark.parametrize("answer", ["", "  \t", "..."])
def test_no_answer_tokens_fails_even_at_zero_threshold(answer: str) -> None:
    result = Evaluator(threshold=0).evaluate(
        EvaluationInput(question="RAG", answer=answer, context="RAG", expected_answer="RAG")
    )

    assert result.status == "failed"
    assert result.passed is False
    assert result.scores == {
        "correctness": 0.0,
        "relevance": 0.0,
        "faithfulness": 0.0,
        "hallucination_risk": None,
    }
    assert result.skipped.keys() == {"hallucination_risk"}


def test_perfect_answer_passes_at_maximum_threshold() -> None:
    result = Evaluator(threshold=1).evaluate(
        EvaluationInput(question="RAG", answer="RAG", context="RAG", expected_answer="RAG")
    )

    assert result.passed is True


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf"), "0.7", True])
def test_invalid_threshold_raises_validation_error(threshold: object) -> None:
    with pytest.raises(ValidationError):
        Evaluator(threshold=threshold)  # type: ignore[arg-type]
