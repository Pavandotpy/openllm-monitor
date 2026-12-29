import pytest
from pydantic import ValidationError

from openllm_monitor import EvaluationInput, EvaluationResult


@pytest.mark.parametrize(
    "fields",
    [
        {"question": " ", "answer": "RAG"},
        {"question": "?!", "answer": "RAG"},
        {"question": 42, "answer": "RAG"},
        {"question": "RAG", "answer": None},
        {"question": "RAG", "answer": b"RAG"},
        {"question": "RAG", "answer": "RAG", "context": ["RAG"]},
        {"question": "RAG", "answer": "RAG", "reference": "RAG"},
        {"question": "RAG"},
    ],
)
def test_invalid_input_raises_validation_error(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EvaluationInput.model_validate(fields)


def test_missing_evidence_defaults_to_none() -> None:
    evaluation_input = EvaluationInput(question="RAG", answer="")

    assert evaluation_input.context is None
    assert evaluation_input.expected_answer is None


def test_lexical_skips_must_match_unavailable_scores() -> None:
    with pytest.raises(ValidationError, match="Skipped metrics"):
        EvaluationResult(
            scores={"correctness": None, "relevance": 0.0},
            skipped={"relevance": "Missing reference."},
            threshold=0.7,
            status="inconclusive",
        )
