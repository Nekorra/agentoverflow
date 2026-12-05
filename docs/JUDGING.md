# How to review benchmark judgments

Review pairs without looking at each method’s ranks or aggregate metrics. The benchmark pool is a union, so a candidate may have come from any of the three methods. Read the entire problem and proposed fix; grade usefulness to the query, not shared words.

- **2 — Directly useful:** the case addresses the likely failure mode and gives an actionable check or fix supported by the cited source. For a broad query, multiple plausible causes can receive a 2 when the case supplies a discriminating check.
- **1 — Partly useful:** a nearby remedy or diagnostic that could help, but the evidence in the query doesn’t establish the same cause or an important part of the solution is missing.
- **0 — Not useful:** unrelated, misleading for the stated symptom, or contradicts a named constraint. Matching an error class alone does not make a case relevant.

Examples of useful distinctions: an exhausted account budget differs from a short-term throughput limit, an installed package in the wrong interpreter differs from an uninstalled package, and a partial streamed JSON payload differs from malformed finished JSON.

Keep a grade for every pooled pair, including grade 0. Review the proposed grades and verify the applicability of any contested fixes against the linked docs. Record who did the review and when in your project notes. Freeze the resulting qrels before running or interpreting the metrics. If a final query has no directly useful case, document and resolve that issue before treating the benchmark as final; do not raise a grade merely to improve a metric. A first-pass assistant review is not independent human adjudication.
