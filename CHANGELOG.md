# Changelog

## 0.2.0 · Optional Semantic Evaluation

- Added a local `SemanticEvaluator` that accepts the existing `EvaluationInput` and reports reference cosine similarity.
- Added sentence-level grounding with ranked context passages, support and contradiction labels, and an evidence-gap estimate.
- Added the optional `semantic` install extra, a CPU example comparing the two evaluators, and an opt-in real-model smoke test.
- Added strict validation for semantic results, guards for malformed inference output, and static type checks for the SDK.

The default lexical evaluator keeps its existing API and threshold rules. See the [semantic evaluation guide](docs/semantic-evaluation.md) for the model and evidence assumptions.

## 0.1.0 · Core Evaluation SDK

First version of OpenLLM Monitor. Install the Python SDK from source and evaluate LLM and RAG answers locally.

- Added `EvaluationInput`, `EvaluationResult`, and `Evaluator` as the public Python API.
- Added deterministic lexical scores for correctness, relevance, faithfulness, and estimated hallucination risk.
- Added configurable thresholds and an inconclusive outcome that preserves available scores when evidence is missing.
- Included a runnable example, a core evaluation guide, and tests for the scoring and outcome rules.

Lexical scores measure word overlap and can miss paraphrases or contradictions. See the [core evaluation guide](docs/core-evaluation.md) for examples.
