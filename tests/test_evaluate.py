import csv
import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from evaluate import (
    evaluate,
    main,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    error_message: str = "error"
    problem_description: str = "problem"
    solution: str = "fix"
    language: str = "Python"
    framework: str = "test"
    error_type: str = "runtime"
    source_url: str = "https://example.org"
    source_attribution: str = "example"
    source_license: str = "example"
    version: str = ""


class FakeEngine:
    def __init__(self, cases):
        self.cases = {case.id: case for case in cases}
        self.calls = []

    def search(self, query, method, k=5):
        self.calls.append((query, method, k))
        ordering = {
            "bm25": ["a", "b", "c"],
            "dense": ["b", "c", "a"],
            "hybrid": ["c", "a", "b"],
        }[method]
        return [SimpleNamespace(case=self.cases[case_id], score=1.0 / rank)
                for rank, case_id in enumerate(ordering[:k], 1)]


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def fixture():
    cases = [Case("a", "A"), Case("b", "B"), Case("c", "C")]
    return cases, FakeEngine(cases), [{"query_id": "q1", "query": "broken agent"}]


def test_binary_metrics_use_grade_two_and_fixed_precision_denominator():
    grades = {"a": 2, "b": 1, "c": 2, "d": 2}
    ranked = ["b", "a", "c"]
    assert precision_at_k(ranked, grades, 5) == pytest.approx(2 / 5)
    assert recall_at_k(ranked, grades, 5) == pytest.approx(2 / 3)
    assert reciprocal_rank_at_k(ranked, grades, 10) == pytest.approx(1 / 2)
    assert reciprocal_rank_at_k(["b"], grades, 10) == 0


def test_ndcg_uses_exponential_gain_and_all_judged_cases_for_ideal():
    from math import log2

    grades = {"a": 2, "b": 1, "c": 2}
    actual = 1 + 3 / log2(3)  # b, a
    ideal = 3 + 3 / log2(3)  # a, c
    assert ndcg_at_k(["b", "a"], grades, 2) == pytest.approx(actual / ideal)
    assert ndcg_at_k([], grades, 10) == 0


def test_benchmark_writes_ranked_per_query_and_macro_aggregate(tmp_path):
    cases, engine, queries = fixture()
    judgments = {"q1": {"a": 2, "b": 1, "c": 0}}
    evaluate(cases, queries, judgments, engine, tmp_path)
    assert engine.calls == [("broken agent", method, 10) for method in ("bm25", "dense", "hybrid")]
    per_query = rows(tmp_path / "per_query.csv")
    metrics = rows(tmp_path / "metrics.csv")
    ranks = rows(tmp_path / "ranks.csv")
    assert len(per_query) == len(metrics) == 3
    assert len(ranks) == 9
    assert per_query[0]["method"] == "bm25"
    assert float(per_query[0]["precision_at_5"]) == pytest.approx(0.2)
    assert float(per_query[0]["mrr_at_10"]) == 1
    assert metrics[0]["method"] == "bm25"
    assert float(metrics[0]["precision_at_5"]) == pytest.approx(0.2)
    assert [(r["rank"], r["case_id"], r["grade"]) for r in ranks[:3]] == [
        ("1", "a", "2"), ("2", "b", "1"), ("3", "c", "0")]


def test_pool_exports_only_candidates_and_no_ranking_or_judgments(tmp_path):
    cases, engine, queries = fixture()
    path = tmp_path / "pool.jsonl"
    evaluate(cases, queries, None, engine, tmp_path, pool_path=path)
    pool = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["case_id"] for row in pool] == ["a", "b", "c"]
    assert pool[0]["query"] == "broken agent"
    assert pool[0]["title"] == "A"
    assert not ({"method", "rank", "score", "grade"} & pool[0].keys())
    assert not (tmp_path / "metrics.csv").exists()


def test_pool_refuses_to_overwrite_existing_file(tmp_path):
    cases, engine, queries = fixture()
    path = tmp_path / "judgments.jsonl"
    original = b'{"query_id":"q1","case_id":"a","grade":2}\n'
    path.write_bytes(original)
    with pytest.raises(FileExistsError):
        evaluate(cases, queries, None, engine, tmp_path, pool_path=path)
    assert path.read_bytes() == original


def test_repeated_runs_write_identical_csv_bytes(tmp_path):
    cases, engine, queries = fixture()
    judgments = {"q1": {"a": 2, "b": 1, "c": 0}}
    evaluate(cases, queries, judgments, engine, tmp_path)
    first = {name: (tmp_path / name).read_bytes()
             for name in ("metrics.csv", "per_query.csv", "ranks.csv")}
    evaluate(cases, queries, judgments, engine, tmp_path)
    assert first == {name: (tmp_path / name).read_bytes() for name in first}


@pytest.mark.parametrize("judgments,match", [
    ({"q1": {"a": 2, "b": 1}}, "missing.*c"),
    ({"q1": {"a": 0, "b": 1, "c": 0}}, "grade 2"),
    ({"q1": {"a": 2, "b": 1, "c": 0, "unknown": 2}}, "unknown"),
    ({"q1": {"a": 2, "b": 1, "c": 3}}, "invalid grade"),
    ({"q1": {"a": 2, "b": 1, "c": 0}, "unknown": {"a": 2}}, "unknown query_id"),
])
def test_benchmark_rejects_invalid_judgments_without_partial_output(tmp_path, judgments, match):
    cases, engine, queries = fixture()
    with pytest.raises(ValueError, match=match):
        evaluate(cases, queries, judgments, engine, tmp_path)
    assert not (tmp_path / "metrics.csv").exists()


def test_extra_known_judgment_counts_in_recall_denominator(tmp_path):
    cases, engine, queries = fixture()
    cases.append(Case("d", "D"))
    engine.cases["d"] = cases[-1]
    evaluate(cases, queries, {"q1": {"a": 2, "b": 0, "c": 0, "d": 2}}, engine, tmp_path)
    assert float(rows(tmp_path / "per_query.csv")[0]["recall_at_5"]) == 0.5


def test_macro_average_is_over_queries_not_retrieved_rows(tmp_path):
    cases, engine, queries = fixture()
    queries.append({"query_id": "q2", "query": "another failure"})
    judgments = {"q1": {"a": 2, "b": 0, "c": 0},
                 "q2": {"a": 0, "b": 2, "c": 0}}
    evaluate(cases, queries, judgments, engine, tmp_path)
    aggregate = rows(tmp_path / "metrics.csv")
    assert aggregate[0]["queries"] == "2"
    assert float(aggregate[0]["mrr_at_10"]) == pytest.approx(0.75)
    assert float(aggregate[1]["mrr_at_10"]) == pytest.approx(2 / 3)


def test_rejects_engine_results_past_requested_pool_depth(tmp_path):
    cases, engine, queries = fixture()
    original = engine.search
    extras = [Case(f"extra{index}", f"Extra {index}") for index in range(8)]

    def overfull(query, method, k=5):
        return original(query, method, k) + [SimpleNamespace(case=case, score=0) for case in extras]

    engine.search = overfull
    with pytest.raises(ValueError, match="more than 10"):
        evaluate(cases + extras, queries, None, engine, tmp_path,
                 pool_path=tmp_path / "pool.jsonl")
    assert not (tmp_path / "pool.jsonl").exists()


def test_cli_loads_seed_only_and_uses_given_jsonl_paths(tmp_path, monkeypatch):
    cases, engine, _ = fixture()
    calls = []
    import sys
    monkeypatch.setitem(sys.modules, "data_store", SimpleNamespace(load_cases=lambda **kwargs: calls.append(kwargs) or cases))
    monkeypatch.setitem(sys.modules, "retrieval", SimpleNamespace(RetrievalEngine=lambda actual: engine))
    (tmp_path / "queries.jsonl").write_text('{"query_id":"q1","query":"broken agent"}\n')
    (tmp_path / "qrels.jsonl").write_text(''.join(json.dumps({"query_id": "q1", "case_id": cid, "grade": grade}) + "\n" for cid, grade in [("a", 2), ("b", 1), ("c", 0)]))
    assert main(["--queries", str(tmp_path / "queries.jsonl"), "--qrels", str(tmp_path / "qrels.jsonl"), "--output-dir", str(tmp_path / "results")]) == 0
    assert calls == [{"local_path": None}]
    assert (tmp_path / "results" / "metrics.csv").exists()


def test_cli_rejects_duplicate_qrels(tmp_path, monkeypatch):
    cases, engine, _ = fixture()
    import sys
    monkeypatch.setitem(sys.modules, "data_store", SimpleNamespace(load_cases=lambda **kwargs: cases))
    monkeypatch.setitem(sys.modules, "retrieval", SimpleNamespace(RetrievalEngine=lambda actual: engine))
    (tmp_path / "queries.jsonl").write_text('{"query_id":"q1","query":"broken agent"}\n')
    line = '{"query_id":"q1","case_id":"a","grade":2}\n'
    (tmp_path / "qrels.jsonl").write_text(line + line)
    with pytest.raises(ValueError, match="duplicate"):
        main(["--queries", str(tmp_path / "queries.jsonl"), "--qrels", str(tmp_path / "qrels.jsonl"), "--output-dir", str(tmp_path / "results")])


def test_cli_pool_does_not_read_qrels(tmp_path, monkeypatch):
    cases, engine, _ = fixture()
    import sys
    monkeypatch.setitem(sys.modules, "data_store", SimpleNamespace(load_cases=lambda **kwargs: cases))
    monkeypatch.setitem(sys.modules, "retrieval", SimpleNamespace(RetrievalEngine=lambda actual: engine))
    (tmp_path / "queries.jsonl").write_text('{"query_id":"q1","query":"broken agent"}\n')
    pool = tmp_path / "pool.jsonl"
    assert main(["--queries", str(tmp_path / "queries.jsonl"), "--qrels", str(tmp_path / "absent.jsonl"),
                 "--pool", str(pool)]) == 0
    assert len(pool.read_text().splitlines()) == 3
