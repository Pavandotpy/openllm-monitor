import os

import pytest

from openllm_monitor import EvaluationInput, SemanticEvaluator

pytestmark = [
    pytest.mark.semantic_model,
    pytest.mark.skipif(
        os.environ.get("OPENLLM_MONITOR_RUN_MODEL_TESTS") != "1",
        reason="Enable the optional model smoke test explicitly.",
    ),
]


def test_cpu_models_rank_paraphrases_and_detect_a_contradiction() -> None:
    evaluator = SemanticEvaluator(
        local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
    )
    paraphrase = evaluator.evaluate(
        EvaluationInput(
            question="What happened to the door?",
            answer="The door was closed.",
            expected_answer="Someone shut the door.",
            context="The door was not closed.",
        )
    )
    unrelated = evaluator.evaluate(
        EvaluationInput(
            question="What happened to the door?",
            answer="The door was closed.",
            expected_answer="Whales live in the ocean.",
        )
    )
    supported = evaluator.evaluate(
        EvaluationInput(
            question="What happened to the door?",
            answer="The door was closed.",
            context="Someone shut the door.",
        )
    )

    assert paraphrase.reference_similarity is not None
    assert unrelated.reference_similarity is not None
    assert paraphrase.reference_similarity > unrelated.reference_similarity
    assert paraphrase.grounding is not None
    assert paraphrase.grounding.findings[0].status == "contradicted"
    assert supported.grounding is not None
    assert supported.grounding.findings[0].status == "supported"
