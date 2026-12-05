# AgentOverflow demo: recording outline

Record the actual app, not slides alone. Aim for about four minutes. Use a clean local-additions file for the recording. Click the sources rather than promising that every suggested fix applies. Wait until the evaluation is validated before recording numbers.

| Time | Show | Explain |
|---|---|---|
| 0:00–0:25 | Repository and running app | AgentOverflow finds existing troubleshooting cases. It neither generates answers nor executes fixes. |
| 0:25–1:10 | Refresh the app; enter `ValueError: operands could not be broadcast together with shapes (7,3) (7,)` and choose **BM25**. Expand a result and open its source. | How BM25 matches error tokens, what the metadata means, and why the linked source matters. |
| 1:10–2:05 | Search a benchmark paraphrase. Without changing the submitted query, switch between **BM25**, **Dense**, and **Hybrid (RRF)**. | Dense retrieval uses local MiniLM embeddings. RRF combines ranks, not raw scores. Show what actually moved rather than assuming hybrid wins. |
| 2:05–2:55 | Open **Add a case**. Save the example below, then search `NotebookOrchidConfig` with BM25. Reload the page and search again. | Local contributions are visible without rebuilding the seed by hand and do not affect the benchmark. |
| 2:55–3:40 | Show `results/metrics.csv`, the README analysis, and the command to reproduce the evaluation. | Give the actual scope and result. Pooled recall is relative to known relevant cases, not an exhaustive relevance set. |
| 3:40–4:00 | Return to README setup and test commands. | No API key required. Internet is needed for setup and the first model download. |

## Non-sensitive example to enter

- **Title:** Load the notebook example’s project settings
- **Error message or symptom:** `NotebookOrchidConfig`
- **What was happening?** The demo notebook was started from a different folder, so its relative settings path pointed at the wrong directory.
- **What fixed it?** Start the notebook from the project folder or pass an explicit path to the settings file.
- **Language:** Python
- **Tool or framework:** Jupyter
- **Error type:** Configuration

This is an illustrative local contribution, not a sourced benchmark case. If recording again, use a fresh local file so you can show a new save. Rehearse all selectors against the running app and confirm the grader can play the uploaded recording before submitting.
