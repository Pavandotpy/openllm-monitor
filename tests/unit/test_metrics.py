import pytest

from openllm_monitor.evaluation.metrics import token_coverage, token_f1, tokenize


def test_tokenize_normalizes_unicode_and_deduplicates() -> None:
    assert tokenize("ＲＡＧ, RAG, Café, CAFE\u0301, 42!") == {"rag", "café", "42"}


def test_token_f1_penalizes_missing_and_extra_tokens() -> None:
    answer = tokenize("RAG retrieves documents")
    reference = tokenize("RAG retrieves external passages")

    assert token_f1(answer, reference) == pytest.approx(4 / 7)
    assert token_f1(reference, answer) == pytest.approx(4 / 7)
    assert token_f1(set(), set()) == 0.0


def test_coverage_uses_the_first_set_as_its_denominator() -> None:
    assert token_coverage({"rag", "documents"}, {"rag", "external", "sources"}) == 0.5
    assert token_coverage(set(), {"rag"}) == 0.0


def test_lexical_baselines_miss_paraphrases_and_contradictions() -> None:
    assert token_f1(tokenize("Cars need fuel"), tokenize("Automobiles require gasoline")) == 0.0
    assert token_coverage(tokenize("Mars has oceans"), tokenize("Mars no longer has oceans")) == 1.0
