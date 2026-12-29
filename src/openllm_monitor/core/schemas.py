"""Validated inputs and results shared by evaluation clients."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Score = Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)]
MetricName = Literal["correctness", "relevance", "faithfulness", "hallucination_risk"]
EvaluationStatus = Literal["passed", "failed", "inconclusive"]


class EvaluationInput(BaseModel):
    """A question and generated answer with optional context and reference answer."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    question: str
    answer: str
    context: str | None = None
    expected_answer: str | None = None

    @field_validator("question")
    @classmethod
    def question_has_content(cls, question: str) -> str:
        """Require at least one letter or number in the question."""
        if not any(character.isalnum() for character in question):
            msg = "question must contain at least one letter or number"
            raise ValueError(msg)
        return question


class EvaluationResult(BaseModel):
    """Scores, unavailable checks, and the outcome of the threshold policy.

    Unavailable scores are represented by None. Hallucination risk increases
    as lexical support decreases. It is reported separately from the pass policy.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    scores: dict[MetricName, Score | None]
    skipped: dict[MetricName, str]
    threshold: Score
    status: EvaluationStatus

    @model_validator(mode="after")
    def _check_skipped_scores(self) -> Self:
        unavailable = {name for name, score in self.scores.items() if score is None}
        if self.skipped.keys() != unavailable:
            msg = "Skipped metrics must match the scores that are unavailable."
            raise ValueError(msg)
        return self

    @property
    def passed(self) -> bool:
        """Return whether all required checks passed with complete evidence."""
        return self.status == "passed"
