# Semantic evaluation

Use `SemanticEvaluator` when you need to compare the meaning of an answer with a reference or check what the retrieved context says about a claim. It takes the same `EvaluationInput` as the lexical evaluator and returns a separate `SemanticEvaluationResult`. Existing lexical thresholds still apply to the lexical result.

## Run locally

```powershell
.\.venv\Scripts\python.exe -m pip install ".[semantic]"
.\.venv\Scripts\python.exe examples\compare_evaluators.py
```

The default adapters run on CPU. They download each public model on its first use and cache the files. Subsequent runs can use `SemanticEvaluator(local_files_only=True)` or pass `--local-files-only` to the example. The evaluator sends no input text to a hosted inference service.

The default models are [MiniLM for embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [DeBERTa for natural language inference](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall). The adapters pin both weight revisions and use safetensors. The models are distributed separately under Apache 2.0.

## How results are produced

1. **Reference similarity.** Embed the full answer and reference, normalize their vectors, and compute the cosine similarity from −1 to 1. A high score indicates similar wording or meaning in the embedding space. Changes to a number, a name, or a negation can still carry less weight than the surrounding words.
2. **Evidence selection.** Split the answer and context at sentence boundaries or newlines. Treat distinct answer sentences as candidate claims, so exact repeats count once. Rank distinct context passages by similarity to each claim and send the top three by default to the inference model. Set `top_k` to adjust the number.
3. **Grounding.** For each selected passage, ask the model whether the passage supports the claim, contradicts it, or leaves it unresolved. Any contradiction among the selected passages takes priority, even if a supporting passage ranked higher. Within the same verdict, return the highest-ranked passage. An inconclusive finding shows the top candidate checked and means that the selected passages did not establish support or contradiction.
4. **Estimated hallucination risk.** Divide the number of contradicted or unresolved claims by the total number of candidate claims. The result measures gaps in the supplied evidence and can be high for a correct answer when context is incomplete. The evaluator returns counts and checked passages so the caller can inspect the estimate.

Reference similarity and grounding can run independently. If a check lacks usable inputs, it returns `None` and explains why in `skipped`. If neither check has enough information, neither model is loaded.

Import `SemanticEvaluationResult`, `GroundingResult`, `ClaimFinding`, and `ClaimStatus` from `openllm_monitor` to annotate code that consumes the result.

## Limits to consider

Sentence splitting can break at abbreviations such as “Dr. Smith,” creating an extra candidate claim, and can leave several facts in one candidate claim. The grounding model sees each selected passage separately, so evidence spread across passages can be missed. Model input length limits may truncate long sentences or answers. These English-oriented models can also misjudge technical, multilingual, or ambiguous examples. Check representative examples before using the results in automated decisions.

## Test and extend

Unit tests inject small embedding vectors and fixed inference labels. The adapter boundary allows tests to check ranking, evidence policy, and skipped results without downloads. The opt-in smoke test exercises the pinned models on CPU.

```powershell
.\.venv\Scripts\python.exe -m pip install ".[dev,semantic]"
$env:OPENLLM_MONITOR_RUN_MODEL_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -m semantic_model
Remove-Item Env:OPENLLM_MONITOR_RUN_MODEL_TESTS
```

For interview practice, explain why retrieval uses embeddings and evidence judgment uses an inference model, what increasing `top_k` costs, and how you would build labeled cases for paraphrases, contradictions, and unsupported claims.
