"""Optional local model adapters and the contracts used by semantic evaluation."""

from __future__ import annotations

import math
from functools import cached_property
from threading import Lock
from typing import TYPE_CHECKING, Literal, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sentence_transformers import CrossEncoder, SentenceTransformer

InferenceLabel = Literal["entailment", "contradiction", "neutral"]

_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_INFERENCE_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
_INFERENCE_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
_EXTRA_MESSAGE = 'Semantic evaluation requires pip install ".[semantic]" from the source checkout.'
_INFERENCE_LABELS: dict[str, InferenceLabel] = {
    "entailment": "entailment",
    "contradiction": "contradiction",
    "neutral": "neutral",
}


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
        self._load_lock = Lock()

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
        with self._load_lock:
            model = self._model
        embeddings = model.encode(list(texts), show_progress_bar=False)
        return cast("list[list[float]]", embeddings.tolist())


class CrossEncoderInference:
    """Load the pinned DeBERTa natural language inference model on first use."""

    def __init__(self, *, device: str = "cpu", local_files_only: bool = False) -> None:
        self._device = device
        self._local_files_only = local_files_only
        self._load_lock = Lock()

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
        if not pairs:
            return []

        with self._load_lock:
            model = self._model
        scores = model.predict(list(pairs), show_progress_bar=False, convert_to_numpy=True)
        labels = model.config.id2label
        if len(scores) != len(pairs):
            msg = "The inference model must return one score row per input pair."
            raise ValueError(msg)

        verdicts: list[InferenceLabel] = []
        for row in scores:
            if not len(row) or not all(math.isfinite(score) for score in row):
                msg = "Inference score rows must be nonempty and contain only finite values."
                raise ValueError(msg)
            if len(row) != len(labels):
                msg = "Inference scores must match the model's label count."
                raise ValueError(msg)
            index = max(range(len(row)), key=row.__getitem__)
            raw_label = labels.get(index, "").lower()
            label = _INFERENCE_LABELS.get(raw_label)
            if label is None:
                msg = f"Unexpected inference label: {raw_label!r} at index {index}."
                raise ValueError(msg)
            verdicts.append(label)
        return verdicts
