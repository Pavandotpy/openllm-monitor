"""Compare word overlap with semantic similarity and context grounding."""

import argparse

from openllm_monitor import EvaluationInput, Evaluator, SemanticEvaluator


def main() -> None:
    """Evaluate a contradiction whose words all appear in the context."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use cached models without downloading weights.",
    )
    args = parser.parse_args()

    sample = EvaluationInput(
        question="What happened to the door?",
        answer="The door was closed.",
        expected_answer="Someone shut the door.",
        context="The door was not closed.",
    )
    lexical = Evaluator().evaluate(sample)
    semantic = SemanticEvaluator(local_files_only=args.local_files_only).evaluate(sample)

    print("Lexical faithfulness:", lexical.scores["faithfulness"])
    print("Lexical hallucination risk:", lexical.scores["hallucination_risk"])
    print("Semantic reference similarity:", semantic.reference_similarity)
    if semantic.grounding is not None:
        for finding in semantic.grounding.findings:
            print(f"{finding.status}: {finding.claim} | passage: {finding.passage}")
        print(
            "Semantic hallucination-risk estimate:", semantic.grounding.estimated_hallucination_risk
        )


if __name__ == "__main__":
    main()
