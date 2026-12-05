# AgentOverflow

AgentOverflow is a local search engine for developer troubleshooting. Paste an error or describe a problem, choose a retrieval method, and inspect up to five documented fixes. It retrieves existing cases; it does not generate answers, run commands, or decide which fix is safe for your environment.

## Run locally

Use **Python 3.11** and run these commands from the repository root.

**macOS/Linux**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` if Streamlit does not open a tab. Internet is needed for the dependency install and the first dense or hybrid search, which downloads a public model. No GPU or API key is required. BM25 needs no model and can run without internet once dependencies are installed. If model loading fails, check model-host access and cache write permission, or explicitly choose BM25; the app never substitutes one method for another.

## Use the app

1. Search `ValueError: operands could not be broadcast together` using **BM25**. Expand a result and inspect its source and version notes.
2. Try a description: `My install succeeded in the shell but the notebook can't see that library.` Switch to **Dense** and **Hybrid (RRF)** to compare the same submitted query.
3. In **Add a case**, enter an original solved case and select **Save case**. Search for its error string. Local cases survive restarts in `data/local_cases.jsonl`, separate from the checked-in seed and excluded from benchmarking. Remove private details before you paste logs or save a case.

See [the demo outline](docs/TUTORIAL.md) for a walkthrough and [data sources](DATA_SOURCES.md) for corpus provenance.

## Implementation

`data_store.py` validates the seed and local JSONL and writes local contributions. The search engine in `retrieval.py` is independent of Streamlit. `app.py` caches engines by corpus content; saving a case changes the cache key, while the model stays cached. The app reads the small corpus at each rerun, so there is no background crawl or vector database to set up.

The shared retrieval text includes title, error, description, solution, and technical metadata. It excludes the source URL and attribution, which are display metadata.

| Method | How it ranks |
| --- | --- |
| BM25 | Token overlap, term frequency, corpus rarity, and document-length normalization. The tokenizer preserves dotted paths and underscores and emits parts of compound identifiers. |
| Dense | A pinned CPU `sentence-transformers/all-MiniLM-L6-v2` model embeds the same document text. The engine L2-normalizes vectors so their dot product equals cosine similarity. Document vectors are computed once per engine, on the first dense or hybrid search. |
| Hybrid (RRF) | Fuse the top 20 candidates from each component with `1/(60 + rank)` per list in which the case appears. Ranks start at 1. This avoids mixing scores on different scales. |

Ties are resolved by case ID. These scores rank cases; they are not confidence estimates. Dense retrieval can return poor matches for an out-of-domain query, and hybrid can inherit lexical and semantic mistakes. Compare the source and relevant library versions before trying a fix.

## Evaluation

The benchmark compares all three methods on **45 seed cases and 18 queries**: six exact errors, six paraphrases, and six ambiguous descriptions. Local additions are excluded. Relevance grades are **2** for directly actionable, **1** for partially useful, and **0** for unrelated or misleading. Binary metrics count only grade 2 as relevant; nDCG uses all three grades.

The shipped `data/qrels.jsonl` contains a full 18 × 45 matrix of **assistant-drafted** judgments. These are preliminary, not independent student-validated labels. The evaluator also supports pooled judgments: it checks that every case in the union of all three top-ten rankings has a grade, and it accepts additional judged cases. A blinded review export omits ranks and methods. See [the judging guide](docs/JUDGING.md).

```sh
python evaluate.py                       # regenerate the three CSV files in results/
python evaluate.py --pool review.jsonl   # export blinded candidates to a new file (does not score)
```

- **Precision@5:** direct hits in the first five ranks divided by five, even when fewer than five results are returned.
- **Recall@5:** direct hits in the first five divided by all known direct hits for the query.
- **MRR@10:** inverse rank of the first direct hit, or zero if there is none in the first ten.
- **nDCG@10:** discounted sum of `2^grade - 1` gains normalized by the ideal ordering of known grades. The discount denominator is `log2(rank + 1)`.

### Preliminary results

| Method | Precision@5 | Recall@5 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.256 | 0.787 | 0.797 | 0.759 |
| Dense | 0.311 | 0.944 | 0.917 | 0.880 |
| Hybrid (RRF) | 0.311 | 0.935 | 0.870 | 0.827 |

Dense led on recall, MRR, and nDCG and tied hybrid on precision at the displayed precision. Hybrid performed best on the six ambiguous queries by nDCG@10 (0.849 vs. 0.814 dense and 0.771 BM25), but that subgroup is too small for a general claim.

- **Exact error (q04):** All three methods ranked the package-context case first for `ImportError: attempted relative import with no known parent package`. BM25's exact match was sufficient here; semantic matching added no benefit at rank one.
- **Paraphrase (q10):** For the exhausted allowance that retrying did not fix, dense put the credit and enforced spend-limit cases at ranks 1 and 2. BM25's first direct hit was at rank 8. Hybrid moved it to rank 3, below two irrelevant cases. This is an example where rank fusion preserved some lexical noise rather than improving the dense ranking.

All aggregate metrics are macro-averaged across queries. Recall is relative to known direct hits under the judgments, not relevance outside this corpus; when using a pool, it can also miss relevant items outside the pool. The seed includes cases selected to cover the benchmark's topic areas. These results measure a fixed small test set, not generalization. No listed fix was proven by the ranking experiment.

Run the automated checks using `python -m pytest -q` in the environment. The programmatic suite uses deterministic fixtures and does not require a model download. Running the evaluation with real dense embeddings does require the model on first use.

Install and runtime checks were performed on Python 3.11.13, macOS arm64, and Chrome. The Windows and Linux setup commands are provided but were not executed here. To repeat the optional browser smoke test with Chrome and `uv` installed:

```sh
uv run --no-project --python 3.11 --with playwright --with-requirements requirements.txt -- python tools/browser_smoke.py --output artifacts/browser-check
```

### References

- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009), DOI `10.1561/1500000019`.
- Cormack, Clarke, and Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (2009), DOI `10.1145/1571941.1572114`.
- Järvelin and Kekäläinen, *Cumulated Gain-Based Evaluation of IR Techniques* (2002), DOI `10.1145/582415.582418`.
- [MiniLM model card at the pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf).

[Assistance and review disclosure](docs/ASSISTANCE.md)
