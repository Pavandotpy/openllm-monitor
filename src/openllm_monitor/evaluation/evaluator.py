"""Apply the lexical metrics and decide the overall evaluation outcome."""

from pydantic import TypeAdapter

from openllm_monitor.core.schemas import (
    EvaluationInput,
    EvaluationResult,
    EvaluationStatus,
    MetricName,
    Score,
)
from openllm_monitor.evaluation.metrics import token_coverage, token_f1, tokenize

_THRESHOLD = TypeAdapter(Score)
_CONTEXT_REQUIRED = "Context must contain at least one letter or number."
_REFERENCE_REQUIRED = "The reference answer must contain at least one letter or number."
_ANSWER_REQUIRED = "A risk estimate requires at least one answer token."


class Evaluator:
    """Evaluate answers locally using deterministic lexical metrics."""

    def __init__(self, threshold: float = 0.7) -> None:
        """Set a minimum in [0, 1] for each required score."""
        self._threshold = _THRESHOLD.validate_python(threshold)

    @property
    def threshold(self) -> float:
        """Return the minimum score required for each check to pass."""
        return self._threshold

    def evaluate(self, evaluation_input: EvaluationInput) -> EvaluationResult:
        """Evaluate all available checks and report their scores and overall status."""
        question = tokenize(evaluation_input.question)
        answer = tokenize(evaluation_input.answer)
        context = tokenize(evaluation_input.context or "")
        reference = tokenize(evaluation_input.expected_answer or "")

        relevance = token_coverage(question, answer)
        correctness = token_f1(answer, reference) if reference else None
        faithfulness = token_coverage(answer, context) if context else None
        hallucination_risk = 1.0 - faithfulness if answer and faithfulness is not None else None

        skipped: dict[MetricName, str] = {}
        if correctness is None:
            skipped["correctness"] = _REFERENCE_REQUIRED
        if faithfulness is None:
            skipped["faithfulness"] = _CONTEXT_REQUIRED
            skipped["hallucination_risk"] = _CONTEXT_REQUIRED
        elif hallucination_risk is None:
            skipped["hallucination_risk"] = _ANSWER_REQUIRED

        status: EvaluationStatus
        if correctness is None or faithfulness is None:
            status = "inconclusive"
        elif answer and min(correctness, relevance, faithfulness) >= self._threshold:
            status = "passed"
        else:
            status = "failed"

        return EvaluationResult(
            scores={
                "correctness": correctness,
                "relevance": relevance,
                "faithfulness": faithfulness,
                "hallucination_risk": hallucination_risk,
            },
            skipped=skipped,
            threshold=self._threshold,
            status=status,
        )
