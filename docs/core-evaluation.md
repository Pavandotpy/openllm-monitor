# Core evaluation design

An application passes a question, a generated answer, and any evidence into the SDK. The schemas validate the input at the boundary. The evaluator tokenizes each text field once, computes the available scores, and applies the threshold policy.

```mermaid
flowchart LR
    A[LLM or RAG application] --> B[EvaluationInput]
    B --> C[Evaluator]
    C --> D[Lexical metrics]
    D --> C
    C --> E[EvaluationResult]
```

## Data contracts

The models in `core/schemas.py` use Pydantic to validate strings and reject unknown fields. Context and the reference answer are optional because callers may still want the available scores. An empty generated answer remains a valid input so an evaluation can record the outcome. A question without any letters or numbers is invalid. Bad inputs and invalid thresholds raise Pydantic's `ValidationError`.

`EvaluationResult.scores` maps metric names to floats or `None`. `skipped` gives a reason for each unavailable score. `passed` is a Python property derived from `status`, giving both callers and serialized results one source for the outcome. When exporting with `model_dump()` or `model_dump_json()`, consumers can check whether `status` equals `passed`.

## Scoring and its limitations

`evaluation/metrics.py` uses Unicode normalization and case folding before extracting unique letter and number tokens. Sets support fast overlap calculations and keep repeated words from inflating scores. They also discard word order and frequency.

- **Correctness** uses token F1. With five answer tokens, four reference tokens, and three shared tokens, the score is `2 × 3 / (5 + 4)`, or about `0.67`. The symmetric formula penalizes both extra and missing tokens.
- **Relevance** measures question token coverage in the answer. For “What does RAG combine?” the answer “RAG combines retrieval with generation” shares only `rag`, so its score is `0.25`. Question wording and word inflections can make the score low for a relevant answer.
- **Faithfulness** measures answer token coverage in the context. All tokens from “mars has oceans” appear in “mars no longer has oceans,” so the score is `1.0` despite the change in meaning.
- **Hallucination risk** is the share of answer tokens absent from the context. It inherits the limitations of faithfulness. Rephrasing can raise the estimate, and contradictions can leave it at zero. It is unavailable when either the answer or context has no tokens.

Tokenization splits contractions such as `don't` into `don` and `t`. The [optional semantic evaluator](semantic-evaluation.md) handles similarity and evidence support as separate checks. Similarity can help identify paraphrases but does not establish that evidence supports a claim.

## Outcome policy

`evaluation/evaluator.py` owns the threshold policy and assembles the result. Correctness, relevance, and faithfulness each have to reach the threshold. Risk is derived from faithfulness and adds no independent vote. Keeping orchestration separate from the pure scoring functions lets the SDK test calculations and policy independently and reuse calculations in future adapters.

| Evidence and scores | Status | `passed` |
| --- | --- | --- |
| Complete evidence and all three required scores meet the threshold | `passed` | `True` |
| Complete evidence and a required score falls short, or the answer has no tokens | `failed` | `False` |
| Context or the reference answer has no tokens or is omitted | `inconclusive` | `False` |

The evaluator does not log or persist input text. It has no I/O or model calls and returns the same result for the same inputs and threshold.

## Interview practice

- **Why use sets and pure functions for the baseline?** Explain how sets simplify deduplication and intersection. Discuss the loss of word order and why deterministic functions are easy to verify.
- **Why model an inconclusive result?** Explain the difference between missing evidence and an observed score below threshold. Show how callers can safely gate on `passed` while reporting the specific reasons.
- **Why keep score calculation separate from the outcome policy?** Describe testing each calculation in isolation and changing a threshold rule without changing the metrics.
- **How would you test a more capable evaluator?** Start with labeled examples for paraphrase, contradiction, and incomplete context. Compare metric errors on the same examples and evaluate model costs and repeatability.
