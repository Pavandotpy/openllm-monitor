"""Run a complete and a partial evaluation through the public SDK."""

from openllm_monitor import EvaluationInput, Evaluator


def main() -> None:
    """Print the available scores and status for each example."""
    evaluator = Evaluator(threshold=0.7)
    sample = EvaluationInput(
        question="Retrieval augmented generation?",
        answer="Retrieval augmented generation retrieves external documents.",
        context="Retrieval augmented generation retrieves external documents before answering.",
        expected_answer="Retrieval augmented generation retrieves external documents.",
    )

    for label, evaluation_input in (
        ("Complete evidence", sample),
        ("Missing context", sample.model_copy(update={"context": None})),
    ):
        result = evaluator.evaluate(evaluation_input)
        print(f"{label}: {result.status} (passed={result.passed})")
        for metric, score in result.scores.items():
            detail = f"{score:.2f}" if score is not None else result.skipped[metric]
            print(f"  {metric}: {detail}")


if __name__ == "__main__":
    main()
