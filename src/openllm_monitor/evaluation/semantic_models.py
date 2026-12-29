"""Optional local model adapters and the contracts used by semantic evaluation."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sentence_transformers import CrossEncoder, SentenceTransformer

InferenceLabel = Literal["entailment", "contradiction", "neutral"]

_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_INFERENCE_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
_INFERENCE_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
_EXTRA_MESSAGE = 'Semantic evaluation requires pip install ".[semantic]" from the source checkout.'


class EmbeddingModel(Protocol):
    """Produce one numeric embedding per input text, in input order."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return embeddings for the requested batch."""
        ...


class InferenceModel(Protocol):
    """Classify passage and claim pairs in input order."""

    def classify(self, pairs: Sequence[tuple[str, str]]) -> Sequence[InferenceLabel]:
        """Return one verdict per (passage, claim) pair."""
        ...


class SentenceTransformerEmbedder:
    """Load the pinned MiniLM model on first use."""

    def __init__(self, *, device: str = "cpu", local_files_only: bool = False) -> None:
        self._device = device
        self._local_files_only = local_files_only

    @cached_property
    def _model(self) -> SentenceTransformer:
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as error:
            if error.name != "sentence_transformers":
                raise
            raise ImportError(_EXTRA_MESSAGE) from error

        return SentenceTransformer(
            _EMBEDDING_MODEL,
            revision=_EMBEDDING_REVISION,
            device=self._device,
            local_files_only=self._local_files_only,
            model_kwargs={"use_safetensors": True},
        )

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return MiniLM embeddings as plain Python lists."""
        return self._model.encode(list(texts), show_progress_bar=False).tolist()


class CrossEncoderInference:
    """Load the pinned DeBERTa natural language inference model on first use."""

    def __init__(self, *, device: str = "cpu", local_files_only: bool = False) -> None:
        self._device = device
        self._local_files_only = local_files_only

    @cached_property
    def _model(self) -> CrossEncoder:
        try:
            from sentence_transformers import CrossEncoder
        except ModuleNotFoundError as error:
            if error.name != "sentence_transformers":
                raise
            raise ImportError(_EXTRA_MESSAGE) from error

        return CrossEncoder(
            _INFERENCE_MODEL,
            revision=_INFERENCE_REVISION,
            device=self._device,
            local_files_only=self._local_files_only,
            model_kwargs={"use_safetensors": True},
        )

    def classify(self, pairs: Sequence[tuple[str, str]]) -> list[InferenceLabel]:
        """Select the model's highest-scoring verdict for each pair."""
        scores = self._model.predict(list(pairs), show_progress_bar=False)
        labels = self._model.config.id2label
        verdicts: list[InferenceLabel] = []
        for row in scores:
            index = max(range(len(row)), key=row.__getitem__)
            label = labels[index].lower()
            if label not in ("entailment", "contradiction", "neutral"):
                msg = f"Unexpected inference label: {label}"
                raise ValueError(msg)
            verdicts.append(label)
        return verdicts
