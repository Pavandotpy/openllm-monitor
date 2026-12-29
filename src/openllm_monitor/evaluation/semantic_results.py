"""Result contracts for reference similarity and context grounding."""

from collections import Counter
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openllm_monitor.core.schemas import Score

CosineScore = Annotated[float, Field(strict=True, ge=-1.0, le=1.0, allow_inf_nan=False)]
ClaimStatus = Literal["supported", "contradicted", "insufficient_evidence"]


class ClaimFinding(BaseModel):
    """One candidate claim, its grounding status, and the passage checked."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    claim: str
    status: ClaimStatus
    passage: str
    passage_similarity: CosineScore


class GroundingResult(BaseModel):
    """Grounding findings and the share of claims that lacked support."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    findings: Annotated[tuple[ClaimFinding, ...], Field(min_length=1)]
    supported: Annotated[int, Field(ge=0)]
    contradicted: Annotated[int, Field(ge=0)]
    insufficient_evidence: Annotated[int, Field(ge=0)]
    estimated_hallucination_risk: Score

    @model_validator(mode="after")
    def _check_counts(self) -> Self:
        expected = Counter(finding.status for finding in self.findings)
        actual = (self.supported, self.contradicted, self.insufficient_evidence)
        if actual != (
            expected["supported"],
            expected["contradicted"],
            expected["insufficient_evidence"],
        ):
            msg = "Grounding counts must match the findings for each status."
            raise ValueError(msg)
        return self


class SemanticEvaluationResult(BaseModel):
    """Available semantic scores and reasons for unavailable checks."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    reference_similarity: CosineScore | None
    grounding: GroundingResult | None
    skipped: dict[Literal["reference_similarity", "grounding"], str]

    @model_validator(mode="after")
    def _check_skipped_checks(self) -> Self:
        unavailable = {
            check
            for check, result in (
                ("reference_similarity", self.reference_similarity),
                ("grounding", self.grounding),
            )
            if result is None
        }
        if self.skipped.keys() != unavailable:
            msg = "Skipped checks must match the semantic results that are unavailable."
            raise ValueError(msg)
        return self
