import sys
from types import ModuleType, SimpleNamespace

import pytest

from openllm_monitor.evaluation.semantic_models import (
    CrossEncoderInference,
    SentenceTransformerEmbedder,
)


@pytest.fixture
def model_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = ModuleType("sentence_transformers")
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return module


def test_empty_inference_batch_never_imports_the_optional_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    assert CrossEncoderInference().classify([]) == []


def test_missing_optional_package_has_an_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(ImportError, match=r'pip install "\.\[semantic\]"'):
        SentenceTransformerEmbedder().encode(["An answer."])
    with pytest.raises(ImportError, match=r'pip install "\.\[semantic\]"'):
        CrossEncoderInference().classify([("Context.", "Claim.")])


def test_inference_adapter_maps_model_labels_and_reuses_the_model(model_module: ModuleType) -> None:
    calls = []

    def load(model_name: str, **kwargs: object) -> SimpleNamespace:
        calls.append((model_name, kwargs))
        return SimpleNamespace(
            config=SimpleNamespace(id2label={0: "NEUTRAL", 1: "CONTRADICTION", 2: "ENTAILMENT"}),
            predict=lambda pairs, **kwargs: [[0, 1, -1] for _pair in pairs],
        )

    model_module.CrossEncoder = load
    adapter = CrossEncoderInference(local_files_only=True)

    assert adapter.classify([("One.", "Two."), ("Three.", "Four.")]) == [
        "contradiction",
        "contradiction",
    ]
    assert adapter.classify([("Five.", "Six.")]) == ["contradiction"]
    assert len(calls) == 1
    assert calls[0][1]["local_files_only"] is True


@pytest.mark.parametrize(
    ("scores", "labels", "error"),
    [
        ([[float("nan"), 1, 2]], {0: "neutral", 1: "entailment", 2: "contradiction"}, "finite"),
        ([[1, float("inf"), 2]], {0: "neutral", 1: "entailment", 2: "contradiction"}, "finite"),
        ([[]], {0: "neutral", 1: "entailment", 2: "contradiction"}, "nonempty"),
        ([], {0: "neutral", 1: "entailment", 2: "contradiction"}, "one score row"),
        ([[1, 2]], {0: "neutral", 1: "entailment", 2: "contradiction"}, "label count"),
        ([[2, 1, 0]], {0: "other", 1: "entailment", 2: "contradiction"}, "Unexpected"),
    ],
)
def test_inference_adapter_rejects_malformed_backend_output(
    model_module: ModuleType, scores: list[list[float]], labels: dict[int, str], error: str
) -> None:
    model_module.CrossEncoder = lambda *_args, **_kwargs: SimpleNamespace(
        config=SimpleNamespace(id2label=labels),
        predict=lambda *_args, **_kwargs: scores,
    )

    with pytest.raises(ValueError, match=error):
        CrossEncoderInference().classify([("Context.", "Claim.")])
