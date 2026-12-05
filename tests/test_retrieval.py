from dataclasses import dataclass

import numpy as np
import pytest

from retrieval import RetrievalEngine


@dataclass(frozen=True)
class Case:
    id: str
    title: str = ""
    error_message: str = ""
    problem_description: str = ""
    solution: str = ""
    language: str = ""
    framework: str = ""
    error_type: str = ""
    version: str = ""


def test_bm25_finds_identifier_in_error_and_returns_case():
    case = Case("a", error_message="ModuleNotFoundError: no module named my_pkg")
    result = RetrievalEngine([case]).search("my_pkg", "bm25")
    assert [r.case for r in result] == [case]
    assert np.isfinite(result[0].score)


def test_bm25_matches_identifier_components_and_filters_nonoverlap():
    cases = [Case("a", title="foo.bar_baz AttributeError"), Case("b", title="unrelated")]
    engine = RetrievalEngine(cases)
    assert [r.case.id for r in engine.search("bar_baz", "bm25")] == ["a"]
    assert [r.case.id for r in engine.search("foo.bar_baz", "bm25")] == ["a"]
    assert engine.search("missing", "bm25") == []


def test_empty_corpus_and_invalid_requests():
    engine = RetrievalEngine([])
    for method in ("bm25", "dense", "hybrid"):
        assert engine.search("valid", method) == []
    for query, method, k in ((" ", "bm25", 5), ("q", "unknown", 5), ("q", "bm25", 0), ("q", "bm25", True)):
        with pytest.raises(ValueError):
            engine.search(query, method, k)


def test_bm25_ties_sort_by_case_id_even_when_scores_negative():
    engine = RetrievalEngine([Case("z", title="same"), Case("a", title="same")])
    assert [r.case.id for r in engine.search("same", "bm25")] == ["a", "z"]


class Encoder:
    def __init__(self, values):
        self.values = values
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.asarray([self.values[text] for text in texts], dtype=float)


def test_dense_normalizes_vectors_and_reuses_document_embeddings():
    cases = [Case("a", title="alpha"), Case("b", title="beta")]
    encoder = Encoder({"alpha       ": [100, 0], "beta       ": [0, 1], "query": [0, 4]})
    engine = RetrievalEngine(cases, encoder=encoder)
    assert encoder.calls == []
    first = engine.search("query", "dense")
    assert [r.case.id for r in first] == ["b", "a"]
    assert [r.score for r in first] == pytest.approx([1, 0])
    assert [r.case.id for r in engine.search("query", "dense")] == ["b", "a"]
    assert encoder.calls == [engine.texts, ["query"], ["query"]]


def test_invalid_dense_embeddings_raise_ui_facing_error():
    from retrieval import EmbeddingError

    class BadEncoder:
        def __init__(self, array):
            self.array = array

        def encode(self, texts):
            return self.array

    for output in (np.array([1, 2]), np.array([[float("nan"), 0]]), np.array([[0, 0]])):
        with pytest.raises(EmbeddingError):
            RetrievalEngine([Case("a", title="hello")], encoder=BadEncoder(output)).search("q", "dense")


def test_load_encoder_uses_verified_revision_cpu_and_safe_loader(monkeypatch):
    import retrieval
    import sentence_transformers
    from retrieval import load_encoder

    monkeypatch.setattr(retrieval, "_MODEL", None)

    calls = []
    sentinel = object()

    def build(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", build)
    assert load_encoder() is sentinel
    assert load_encoder() is sentinel
    assert calls == [(('sentence-transformers/all-MiniLM-L6-v2',), {
        "revision": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
        "device": "cpu", "trust_remote_code": False,
        "model_kwargs": {"use_safetensors": True},
    })]


def test_hybrid_rrf_uses_top_twenty_from_each_method_even_for_large_k():
    cases = [Case(f"{i:02}", title=f"common {i:02}") for i in range(50)]
    mapping = {"common %02d       " % i: [i + 1, 1] for i in range(50)}
    mapping["common"] = [1, 0]
    engine = RetrievalEngine(cases, Encoder(mapping))
    results = engine.search("common", "hybrid", k=50)
    assert len(results) == 40
    assert {r.case.id for r in results} == {f"{i:02}" for i in (*range(20), *range(30, 50))}
    assert results[0].case.id == "00"
    assert results[0].score == pytest.approx(1 / 61)
    assert results[1].case.id == "49"
    assert results[1].score == pytest.approx(1 / 61)


def test_hybrid_fails_closed_when_encoder_fails():
    from retrieval import EmbeddingError

    class FailedEncoder:
        def encode(self, texts):
            raise OSError("offline")

    engine = RetrievalEngine([Case("a", title="common")], FailedEncoder())
    assert engine.search("common", "bm25")
    with pytest.raises(EmbeddingError):
        engine.search("common", "hybrid")


def test_dense_rejects_mismatched_query_dimensions_without_caching_failure():
    from retrieval import EmbeddingError

    class VaryingEncoder:
        def __init__(self):
            self.calls = 0

        def encode(self, texts):
            self.calls += 1
            if self.calls == 1:
                return np.array([[1., 0.]])
            if self.calls == 2:
                return np.array([[1., 0., 0.]])
            return np.array([[0., 1.]])

    encoder = VaryingEncoder()
    engine = RetrievalEngine([Case("a", title="x")], encoder)
    with pytest.raises(EmbeddingError):
        engine.search("q", "dense")
    assert engine.search("q", "dense")[0].score == pytest.approx(0)
    assert encoder.calls == 3


def test_dense_ties_break_by_id_and_ignores_lexical_overlap():
    cases = [Case("z", title="irrelevant"), Case("a", title="also irrelevant")]
    encoder = Encoder({"irrelevant       ": [1, 0], "also irrelevant       ": [1, 0], "q": [1, 0]})
    assert [r.case.id for r in RetrievalEngine(cases, encoder).search("q", "dense")] == ["a", "z"]


def test_failed_model_load_surfaces_actionable_message_and_retries(monkeypatch):
    import retrieval
    import sentence_transformers
    from retrieval import EmbeddingError

    monkeypatch.setattr(retrieval, "_MODEL", None)
    calls = []

    def fail_then_work(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise OSError("offline")
        return Encoder({"x       ": [1, 0], "q": [1, 0]})

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", fail_then_work)
    engine = RetrievalEngine([Case("a", title="x")])
    with pytest.raises(EmbeddingError, match="network and model cache"):
        engine.search("q", "dense")
    assert engine.search("q", "dense")[0].case.id == "a"
    assert len(calls) == 2


def test_concurrent_dense_search_builds_document_vectors_once():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    class CountingEncoder:
        def __init__(self):
            self.calls = []
            self.lock = Lock()

        def encode(self, texts):
            with self.lock:
                self.calls.append(list(texts))
            return np.array([[1., 0.] for _ in texts])

    encoder = CountingEncoder()
    engine = RetrievalEngine([Case("a", title="x")], encoder)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: engine.search("q", "dense"), range(16)))
    assert all(r[0].case.id == "a" for r in results)
    assert encoder.calls.count(engine.texts) == 1
    assert len(encoder.calls) == 17
