"""Reproducible retrieval evaluation against the immutable seed corpus.

First export a blinded candidate pool with --pool PATH, manually grade every
candidate, then run without --pool to create aggregate and per-query CSVs.
"""

import argparse
import csv
import json
from math import log2
from pathlib import Path


ROOT = Path(__file__).resolve().parent
METHODS = ("bm25", "dense", "hybrid")
METRICS = ("precision_at_5", "recall_at_5", "mrr_at_10", "ndcg_at_10")


def precision_at_k(ranked, grades, k):
    return sum(grades.get(case_id, 0) == 2 for case_id in ranked[:k]) / k


def recall_at_k(ranked, grades, k):
    total = sum(grade == 2 for grade in grades.values())
    return sum(grades.get(case_id, 0) == 2 for case_id in ranked[:k]) / total if total else 0.0


def reciprocal_rank_at_k(ranked, grades, k):
    return next((1 / rank for rank, case_id in enumerate(ranked[:k], 1)
                 if grades.get(case_id, 0) == 2), 0.0)


def ndcg_at_k(ranked, grades, k):
    def dcg(values):
        return sum((2 ** grade - 1) / log2(rank + 1)
                   for rank, grade in enumerate(values, 1))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return dcg([grades.get(case_id, 0) for case_id in ranked[:k]]) / ideal if ideal else 0.0


def _validate_queries(queries):
    ids = set()
    for row in queries:
        query_id, query = row.get("query_id"), row.get("query")
        if not isinstance(query_id, str) or not query_id.strip() or not isinstance(query, str) or not query.strip():
            raise ValueError("queries require nonblank query_id and query")
        if query_id in ids:
            raise ValueError(f"duplicate query_id: {query_id}")
        ids.add(query_id)
    if not ids:
        raise ValueError("no queries supplied")
    return ids


def _validate_judgments(judgments, query_ids, case_ids, pool):
    if judgments is None:
        raise ValueError("judgments required; export candidates with --pool first")
    for query_id, grades in judgments.items():
        if query_id not in query_ids:
            raise ValueError(f"unknown query_id in qrels: {query_id}")
        for case_id, grade in grades.items():
            if case_id not in case_ids:
                raise ValueError(f"unknown case_id in qrels: {case_id}")
            if type(grade) is not int or grade not in (0, 1, 2):
                raise ValueError(f"invalid grade for {query_id}/{case_id}: {grade}")
    for query_id in query_ids:
        grades = judgments.get(query_id, {})
        missing = pool[query_id] - grades.keys()
        if missing:
            raise ValueError(f"missing pool judgments for {query_id}: {', '.join(sorted(missing))}")
        if 2 not in grades.values():
            raise ValueError(f"no grade 2 directly relevant judgment for {query_id}")


def _write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(cases, queries, judgments, engine, output_dir, pool_path=None):
    """Search every method at depth 10; validate the complete pool before scoring."""
    query_ids = _validate_queries(queries)
    cases_by_id = {case.id: case for case in cases}
    if len(cases_by_id) != len(cases):
        raise ValueError("duplicate case IDs in corpus")
    rankings = {}
    pool = {}
    for row in queries:
        query_id = row["query_id"]
        rankings[query_id] = {}
        pool[query_id] = set()
        for method in METHODS:
            results = engine.search(row["query"], method=method, k=10)
            if len(results) > 10:
                raise ValueError(f"retrieval returned more than 10 candidates for {query_id}/{method}")
            ids = [result.case.id for result in results]
            if len(ids) != len(set(ids)) or any(case_id not in cases_by_id for case_id in ids):
                raise ValueError(f"invalid retrieval results for {query_id}/{method}")
            rankings[query_id][method] = results
            pool[query_id].update(ids)

    if pool_path is not None:
        path = Path(pool_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            for row in queries:
                query_id = row["query_id"]
                for case_id in sorted(pool[query_id]):
                    case = cases_by_id[case_id]
                    item = {"query_id": query_id, "query": row["query"], "case_id": case_id}
                    item.update({field: getattr(case, field, "") for field in (
                        "title", "error_message", "problem_description", "solution", "language",
                        "framework", "error_type", "source_url", "source_attribution",
                        "source_license", "version")})
                    file.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        return

    _validate_judgments(judgments, query_ids, cases_by_id.keys(), pool)
    per_query = []
    ranks = []
    for method in METHODS:
        for row in queries:
            query_id = row["query_id"]
            results = rankings[query_id][method]
            grades = judgments[query_id]
            ranked = [result.case.id for result in results]
            per_query.append({"method": method, "query_id": query_id,
                              "precision_at_5": precision_at_k(ranked, grades, 5),
                              "recall_at_5": recall_at_k(ranked, grades, 5),
                              "mrr_at_10": reciprocal_rank_at_k(ranked, grades, 10),
                              "ndcg_at_10": ndcg_at_k(ranked, grades, 10)})
            for rank, result in enumerate(results, 1):
                ranks.append({"method": method, "query_id": query_id, "rank": rank,
                              "case_id": result.case.id, "score": result.score,
                              "grade": grades[result.case.id]})
    aggregate = [{"method": method, "queries": len(queries), **{
        metric: sum(row[metric] for row in per_query if row["method"] == method) / len(queries)
        for metric in METRICS}} for method in METHODS]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "per_query.csv", ("method", "query_id", *METRICS), per_query)
    _write_csv(output_dir / "metrics.csv", ("method", "queries", *METRICS), aggregate)
    _write_csv(output_dir / "ranks.csv", ("method", "query_id", "rank", "case_id", "score", "grade"), ranks)


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"expected JSON object at {path}:{line_number}")
                yield row


def _read_qrels(path):
    judgments = {}
    for row in _read_jsonl(path):
        query_id, case_id, grade = row.get("query_id"), row.get("case_id"), row.get("grade")
        if not isinstance(query_id, str) or not query_id or not isinstance(case_id, str) or not case_id:
            raise ValueError("qrels require query_id and case_id")
        grades = judgments.setdefault(query_id, {})
        if case_id in grades:
            raise ValueError(f"duplicate qrel for {query_id}/{case_id}")
        grades[case_id] = grade
    return judgments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ROOT / "data/queries.jsonl")
    parser.add_argument("--qrels", type=Path, default=ROOT / "data/qrels.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--pool", type=Path, metavar="PATH", help="export blinded JSONL candidates to a new file; do not score")
    args = parser.parse_args(argv)
    from data_store import load_cases
    from retrieval import RetrievalEngine

    cases = load_cases(local_path=None)
    queries = list(_read_jsonl(args.queries))
    judgments = None if args.pool else _read_qrels(args.qrels)
    try:
        evaluate(cases, queries, judgments, RetrievalEngine(cases), args.output_dir, pool_path=args.pool)
    except FileExistsError:
        if args.pool is None:
            raise
        parser.error("pool output already exists; choose a new path")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
