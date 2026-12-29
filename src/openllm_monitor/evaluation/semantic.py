"""Compare answer meaning and check candidate claims against supplied context."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import TYPE_CHECKING, Literal

from openllm_monitor.evaluation.semantic_models import (
    CrossEncoderInference,
    SentenceTransformerEmbedder,
)
from openllm_monitor.evaluation.semantic_results import (
    ClaimFinding,
    ClaimStatus,
    GroundingResult,
    SemanticEvaluationResult,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openllm_monitor.core.schemas import EvaluationInput
    from openllm_monitor.evaluation.semantic_models import (
        EmbeddingModel,
        InferenceLabel,
        InferenceModel,
    )

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_PRIORITY: dict[InferenceLabel, int] = {"neutral": 0, "entailment": 1, "contradiction": 2}
_CLAIM_STATUS: dict[InferenceLabel, ClaimStatus] = {
    "entailment": "supported",
    "contradiction": "contradicted",
    "neutral": "insufficient_evidence",
}


def _sentences(text: str) -> list[str]:
    return [
        part.strip()
        for part in _SENTENCE_BREAK.split(text)
        if any(character.isalnum() for character in part)
    ]


def _unit_vector(vector: Sequence[float]) -> tuple[float, ...]:
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        msg = "Embeddings must have a finite, nonzero norm."
        raise ValueError(msg)
    return tuple(value / norm for value in vector)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    cosine = math.fsum(a * b for a, b in zip(left, right, strict=True))
    return max(-1.0, min(1.0, cosine))


class SemanticEvaluator:
    """Run optional, local reference similarity and context grounding checks."""

    def __init__(
        self,
        *,
        embedder: EmbeddingModel | None = None,
        inference: InferenceModel | None = None,
        top_k: int = 3,
        device: str = "cpu",
        local_files_only: bool = False,
    ) -> None:
        """Select adapters and the number of context passages checked per claim."""
        if type(top_k) is not int or top_k < 1:
            msg = "top_k must be a positive integer."
            raise ValueError(msg)
        self._embedder = (
            embedder
            if embedder is not None
            else SentenceTransformerEmbedder(device=device, local_files_only=local_files_only)
        )
        self._inference = (
            inference
            if inference is not None
            else CrossEncoderInference(device=device, local_files_only=local_files_only)
        )
        self._top_k = top_k

    def evaluate(self, evaluation_input: EvaluationInput) -> SemanticEvaluationResult:
        """Run checks with usable inputs and report why other checks were skipped."""
        answer = evaluation_input.answer.strip()
        reference = (evaluation_input.expected_answer or "").strip()
        claims = list(dict.fromkeys(_sentences(answer)))
        passages = _sentences(evaluation_input.context or "")

        skipped: dict[Literal["reference_similarity", "grounding"], str] = {}
        if not claims:
            skipped["reference_similarity"] = "The answer contains no candidate text."
            skipped["grounding"] = "The answer contains no candidate claims."
        else:
            if not any(character.isalnum() for character in reference):
                skipped["reference_similarity"] = "A usable reference answer is required."
            if not passages:
                skipped["grounding"] = "Usable context is required."

        texts: list[str] = []
        if "reference_similarity" not in skipped:
            texts.extend((answer, reference))
        if "grounding" not in skipped:
            texts.extend(claims)
            texts.extend(passages)
        unique = list(dict.fromkeys(texts))
        vectors: dict[str, tuple[float, ...]] = {}
        if unique:
            vectors = {
                text: _unit_vector(vector)
                for text, vector in zip(unique, self._embedder.encode(unique), strict=True)
            }
            if len({len(vector) for vector in vectors.values()}) != 1:
                msg = "Embeddings must all have the same dimensions."
                raise ValueError(msg)

        similarity = None
        if "reference_similarity" not in skipped:
            similarity = _cosine(vectors[answer], vectors[reference])

        grounding = None
        if "grounding" not in skipped:
            grounding = self._ground_claims(claims, passages, vectors)

        return SemanticEvaluationResult(
            reference_similarity=similarity,
            grounding=grounding,
            skipped=skipped,
        )

    def _ground_claims(
        self, claims: list[str], passages: list[str], vectors: dict[str, tuple[float, ...]]
    ) -> GroundingResult:
        unique_passages = list(dict.fromkeys(passages))
        width = min(self._top_k, len(unique_passages))
        pairs: list[tuple[str, str]] = []
        similarities: list[float] = []
        for claim in claims:
            ranked = sorted(
                (
                    (_cosine(vectors[claim], vectors[passage]), passage)
                    for passage in unique_passages
                ),
                key=lambda candidate: candidate[0],
                reverse=True,
            )
            for similarity, passage in ranked[:width]:
                pairs.append((passage, claim))
                similarities.append(similarity)

        verdicts = self._inference.classify(pairs)
        if len(verdicts) != len(pairs) or any(label not in _PRIORITY for label in verdicts):
            msg = "Inference must return one valid label per passage and claim pair."
            raise ValueError(msg)

        findings: list[ClaimFinding] = []
        for offset in range(0, len(pairs), width):
            # Any contradiction among the selected passages takes precedence.
            # Within a verdict, max keeps the first passage in similarity order.
            best = max(
                range(offset, offset + width),
                key=lambda index: _PRIORITY[verdicts[index]],
            )
            passage, claim = pairs[best]
            findings.append(
                ClaimFinding(
                    claim=claim,
                    status=_CLAIM_STATUS[verdicts[best]],
                    passage=passage,
                    passage_similarity=similarities[best],
                )
            )

        counts = Counter(finding.status for finding in findings)
        return GroundingResult(
            findings=tuple(findings),
            supported=counts["supported"],
            contradicted=counts["contradicted"],
            insufficient_evidence=counts["insufficient_evidence"],
            estimated_hallucination_risk=(counts["contradicted"] + counts["insufficient_evidence"])
            / len(findings),
        )
