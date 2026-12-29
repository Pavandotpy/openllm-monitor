"""Result contracts for reference similarity and context grounding."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from openllm_monitor.core.schemas import Score

CosineScore = Annotated[float, Field(strict=True, ge=-1.0, le=1.0, allow_inf_nan=False)]
ClaimStatus = Literal["supported", "contradicted", "insufficient_evidence"]


class ClaimFinding(BaseModel):
    """One candidate claim, its grounding status, and the passage checked."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim: str
    status: ClaimStatus
    passage: str
    passage_similarity: CosineScore


class GroundingResult(BaseModel):
    """Grounding findings and the share of claims that lacked support."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    findings: tuple[ClaimFinding, ...]
    supported: int
    contradicted: int
    insufficient_evidence: int
    estimated_hallucination_risk: Score


class SemanticEvaluationResult(BaseModel):
    """Available semantic scores and reasons for unavailable checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reference_similarity: CosineScore | None
    grounding: GroundingResult | None
    skipped: dict[Literal["reference_similarity", "grounding"], str]
