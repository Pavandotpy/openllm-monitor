import pytest
from pydantic import ValidationError

from openllm_monitor import ClaimFinding, GroundingResult, SemanticEvaluationResult


@pytest.fixture
def grounding_data() -> dict[str, object]:
    finding = ClaimFinding(
        claim="The door closed.",
        status="supported",
        passage="The door shut.",
        passage_similarity=0.8,
    )
    return {
        "findings": (finding,),
        "supported": 1,
        "contradicted": 0,
        "insufficient_evidence": 0,
        "estimated_hallucination_risk": 0.0,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"supported": True},
        {"supported": "1"},
        {"contradicted": -1},
        {"findings": ()},
        {"findings": []},
        {"supported": 2},
        {"supported": 0, "contradicted": 1},
    ],
)
def test_grounding_rejects_coercion_and_inconsistent_counts(
    grounding_data: dict[str, object], overrides: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        GroundingResult.model_validate(grounding_data | overrides)


def test_claim_finding_does_not_coerce_passage_or_claim() -> None:
    with pytest.raises(ValidationError) as exc:
        ClaimFinding.model_validate(
            {
                "claim": b"claim",
                "status": "supported",
                "passage": b"evidence",
                "passage_similarity": 0.8,
            }
        )

    assert {error["loc"] for error in exc.value.errors()} == {("claim",), ("passage",)}


@pytest.mark.parametrize(
    "skipped",
    [{}, {"grounding": b"missing"}, {"grounding": "missing", "reference_similarity": "missing"}],
)
def test_semantic_skips_must_match_unavailable_checks(skipped: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SemanticEvaluationResult.model_validate(
            {"reference_similarity": 0.8, "grounding": None, "skipped": skipped}
        )


def test_semantic_result_round_trips_through_json(grounding_data: dict[str, object]) -> None:
    result = SemanticEvaluationResult(
        reference_similarity=None,
        grounding=GroundingResult.model_validate(grounding_data),
        skipped={"reference_similarity": "Missing reference."},
    )

    assert SemanticEvaluationResult.model_validate_json(result.model_dump_json()) == result
