"""Materialize the initial, assistant-drafted relevance matrix for seed release 1.

This is a judgment ledger, not a heuristic applied to rankings. Entries not
listed for a query received grade 0 in this first-pass review. Do not use the
ledger to overwrite adjudicated qrels. To score an existing matrix, use
`python evaluate.py`; this script is not required for evaluation.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Each tuple is (directly useful, partly useful), keyed by query ID.
JUDGMENTS = {
    "q01": (["python-module-not-found"], ["python-venv-activation", "jupyter-wrong-kernel"]),
    "q02": (["numpy-array-truth"], []),
    "q03": (["json-invalid-syntax"], []),
    "q04": (["python-relative-import-main"], []),
    "q05": (["numpy-broadcast"], ["numpy-reshape"]),
    "q06": (["openai-rate-limit", "openai-credits", "openai-project-spend"], []),
    "q07": (["jupyter-wrong-kernel", "python-module-not-found"], ["jupyter-kernel-overwrite", "python-venv-activation"]),
    "q08": (["langgraph-loop"], []),
    "q09": (["openai-stream-partial-arguments"], ["json-invalid-syntax", "langchain-parser"]),
    "q10": (["openai-credits", "openai-project-spend"], ["openai-rate-limit"]),
    "q11": (["pip-externally-managed"], ["python-venv-activation", "pip-user-in-venv"]),
    "q12": (["numpy-array-api", "numpy-dtype-abi"], ["numpy-cext-import", "pip-check-version"]),
    "q13": (["openai-stream-partial-arguments", "langchain-parser", "json-invalid-syntax"], ["json-custom-object", "langchain-missing-prompt"]),
    "q14": (["python-venv-activation", "python-module-not-found", "jupyter-wrong-kernel"], ["jupyter-kernel-overwrite", "python-venv-relocated", "pip-user-in-venv", "jupyter-command-missing", "pip-requirements-file"]),
    "q15": (["openai-auth-invalid", "openai-auth-typo", "openai-ip-allowlist"], ["openai-credits", "openai-project-spend", "openai-rate-limit", "openai-overloaded"]),
    "q16": (["pip-resolution-conflict", "pip-check-version"], ["pip-resolution-depth", "pip-check-missing"]),
    "q17": (["json-custom-object", "json-nan-strict"], ["json-repeated-dump", "json-invalid-syntax"]),
    "q18": (["openai-conversation-missing-history"], ["langchain-message"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new file; existing files are never overwritten")
    output = parser.parse_args().output
    cases = sorted(json.loads(line)["id"] for line in (ROOT / "data/cases.jsonl").read_text(encoding="utf-8").splitlines())
    queries = [json.loads(line)["query_id"] for line in (ROOT / "data/queries.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(cases) != 45 or len(set(cases)) != 45 or set(queries) != set(JUDGMENTS) or len(queries) != len(JUDGMENTS):
        raise ValueError("The draft ledger applies to the original 45-case, 18-query release only.")
    rows = []
    for query_id in queries:
        direct, partial = map(set, JUDGMENTS[query_id])
        if direct & partial or not (direct | partial) <= set(cases):
            raise ValueError(f"Invalid draft judgments for {query_id}")
        rows.extend({"query_id": query_id, "case_id": case_id,
                     "grade": 2 if case_id in direct else 1 if case_id in partial else 0}
                    for case_id in cases)
    with output.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} assistant-drafted judgments for {len(queries)} queries.")


if __name__ == "__main__":
    main()
