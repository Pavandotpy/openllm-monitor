# Changelog

## 0.1.0 · Core Evaluation SDK

First version of OpenLLM Monitor. Install the Python SDK from source and evaluate LLM and RAG answers locally.

- Added `EvaluationInput`, `EvaluationResult`, and `Evaluator` as the public Python API.
- Added deterministic lexical scores for correctness, relevance, faithfulness, and estimated hallucination risk.
- Added configurable thresholds and an inconclusive outcome that preserves available scores when evidence is missing.
- Included a runnable example, a core evaluation guide, and tests for the scoring and outcome rules.

Lexical scores measure word overlap and can miss paraphrases or contradictions. See the [core evaluation guide](docs/core-evaluation.md) for examples.
