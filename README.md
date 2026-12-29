# OpenLLM Monitor

**Evaluate LLM and RAG responses locally with repeatable scoring and a Python API.**

When you change a prompt, a model, or what your retriever returns, you need a way to check how the answers changed. OpenLLM Monitor gives you a baseline you can run on the same examples before and after a change. Pass in a question, the generated answer, and any reference answer or retrieved context you have. The SDK returns scores and tells you which checks ran.

[Quickstart](#quickstart) · [Evaluation scores](#evaluation-scores) · [Semantic evaluation](#optional-semantic-evaluation) · [Roadmap](#roadmap) · [Contributing](CONTRIBUTING.md) · [Release notes](CHANGELOG.md)

## What you can do today

- **Check answer quality.** Score an answer against a reference, measure overlap with the question, and see how much of the answer's wording appears in the retrieved context.
- **Use evaluation in a test or script.** Apply the same threshold to each required score and get a result of `passed`, `failed`, or `inconclusive`.
- **Compare meaning and inspect evidence.** Opt in to local models to compare an answer with a reference and see which supplied passages support or contradict individual claims.
- **Run on your machine.** Use Python 3.11 or newer. The base installation scores text without API keys, model downloads, or a network connection.

These first metrics use word overlap. They help surface cases to review, including words absent from the context. Paraphrases can score poorly, and contradictions can score well.

## Quickstart

From the repository root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe examples\evaluate_answer.py
```

```python
from openllm_monitor import EvaluationInput, Evaluator

evaluator = Evaluator(threshold=0.7)
result = evaluator.evaluate(
    EvaluationInput(
        question="Retrieval augmented generation?",
        answer="Retrieval augmented generation retrieves external documents.",
        context="Retrieval augmented generation retrieves external documents before answering.",
        expected_answer="Retrieval augmented generation retrieves external documents.",
    )
)

print(result.scores)
print(result.status, result.passed)
```

The example returns `passed True`. Try removing `context` to see scores for correctness and relevance alongside an `inconclusive` result. The [runnable example](examples/evaluate_answer.py) shows both cases.

## Evaluation scores

| Score | Calculation | Direction |
| --- | --- | --- |
| `correctness` | Token F1 against the reference answer | Higher means more overlap |
| `relevance` | Fraction of question tokens found in the answer | Higher means more overlap |
| `faithfulness` | Fraction of answer tokens found in the context | Higher means more overlap |
| `hallucination_risk` | One minus faithfulness when the answer has tokens | Higher means more answer tokens are absent from the context |

All scores use the range 0 to 1. A pass requires usable context and a reference answer, an answer with at least one token, and correctness, relevance, and faithfulness scores at or above the threshold. If context or the reference is missing or contains no tokens, the result is `inconclusive` and `passed` is `False`. Available scores are still returned. Unavailable scores are `None`, with reasons in `result.skipped`. With complete evidence, an empty or punctuation-only answer fails, even at a threshold of zero.

For worked examples, the architecture diagram, and interview questions, see the [core evaluation guide](docs/core-evaluation.md).

## Optional semantic evaluation

Install the semantic extra and run the side-by-side example on CPU.

```powershell
.\.venv\Scripts\python.exe -m pip install ".[semantic]"
.\.venv\Scripts\python.exe examples\compare_evaluators.py
```

`SemanticEvaluator().evaluate(input)` accepts the same `EvaluationInput` as the lexical evaluator. It reports cosine similarity to a reference answer and passage-level grounding findings when context is available. The first model-backed run downloads public model weights. Evaluation runs locally without an API key, and the weights can be reused from cache.

The risk estimate is the share of candidate claims with contradictory or insufficient evidence. Abbreviations can split a claim across sentences, and a contradiction among the selected passages takes precedence. See the [semantic evaluation guide](docs/semantic-evaluation.md) for model choices, offline use, and limitations.

## Roadmap

| Version | Status | What developers will be able to do |
| --- | --- | --- |
| `0.1.0` | Available in this repository | Score answers with a local Python SDK and check them against a threshold. |
| `0.2.0` | Available in this repository | Compare answer meaning and check support for claims in retrieved text with optional models. |
| `0.3.0` | Planned | Compare models on the same dataset, measure latency and token use, and export benchmark results. |
| `0.4.0` | Planned | Track experiments, traces, token use, and estimated costs over time, with PostgreSQL persistence. |
| `0.5.0` | Planned | Run evaluations through an API and explore scores, latency, costs, and history in a dashboard. |
| `0.6.0` | Planned | Run the stack with Docker Compose and verify changes through CI. |

## Contributing

Examples that expose a scoring limitation are especially welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks, and what to include in a change.

## License

OpenLLM Monitor uses the [MIT License](LICENSE).
