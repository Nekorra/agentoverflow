# AgentOverflow seed data: sources and reuse notes

## Scope and validation

- Seed corpus: **45 distinct cases**, **27 official source pages**. These are concise, newly written troubleshooting summaries, not excerpts, reproductions, or tested fixes. Source links are for reader verification; the app does not fetch them.
- All records have the required schema fields, a nonblank symptom/error field, a source attribution, terms field, and a public HTTPS source URL. `version` is present but empty unless a version distinction matters.
- Multiple cases can cite one source because they concern different failure modes, such as dependency impossibility versus resolver depth, a missing kernel versus a missing Jupyter launcher, and rate limits versus account credit/spend limits. Overlapping near-neighbors are deliberate for retrieval testing, not independently reproduced incidents.
- The error field is sometimes a short *symptom*, not a claimed literal exception; ellipses denote variable content, not a copied trace. No credentials, keys, live API requests, or exploit payloads are included.
- Source review: official documentation pages were searched/retrieved for their relevant guidance. This is documentation-supported curation, **not** package installation, runtime reproduction, student review, manual relevance grading, or a guarantee that every fix works in every version. Validate each fix for the actual runtime before applying it.

## Attribution and source ledger

Each row links the originating primary documentation and lists all case IDs it supports. Attribution in each JSONL record is the documentation project, not a claim that an individual authored this paraphrase.
- **OpenAI API documentation** — https://developers.openai.com/api/docs/guides/error-codes.md
  Cases: `openai-auth-invalid`, `openai-auth-typo`, `openai-ip-allowlist`, `openai-rate-limit`, `openai-credits`, `openai-server-error`, `openai-overloaded`.
- **OpenAI Help Center** — https://help.openai.com/en/articles/9186755-managing-projects-in-the-api-platform
  Cases: `openai-project-spend`.
- **LangChain documentation** — https://docs.langchain.com/oss/python/langchain/errors/INVALID_PROMPT_INPUT
  Cases: `langchain-missing-prompt`, `langchain-braces`.
- **LangChain documentation** — https://docs.langchain.com/oss/python/langchain/errors/MESSAGE_COERCION_FAILURE
  Cases: `langchain-message`.
- **LangChain documentation** — https://docs.langchain.com/oss/python/langchain/errors/OUTPUT_PARSING_FAILURE
  Cases: `langchain-parser`.
- **LangChain documentation** — https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT
  Cases: `langgraph-loop`.
- **Python Software Foundation documentation** — https://docs.python.org/3.11/library/exceptions.html
  Cases: `python-module-not-found`.
- **Python Software Foundation documentation** — https://docs.python.org/3.11/library/json.html
  Cases: `json-invalid-syntax`, `json-custom-object`, `json-repeated-dump`, `json-nan-strict`.
- **Python Software Foundation documentation** — https://docs.python.org/3.11/library/venv.html
  Cases: `python-venv-activation`, `python-venv-relocated`.
- **IPython project documentation** — https://ipython.readthedocs.io/en/stable/install/kernel_install.html
  Cases: `jupyter-wrong-kernel`, `jupyter-kernel-overwrite`.
- **Project Jupyter Notebook documentation** — https://jupyter-notebook.readthedocs.io/en/stable/troubleshooting.html
  Cases: `jupyter-command-missing`, `jupyter-notebook-missing`.
- **NumPy Developers documentation** — https://numpy.org/doc/stable/reference/generated/numpy.asarray.html
  Cases: `numpy-copy-false`.
- **NumPy Developers documentation** — https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html
  Cases: `numpy-concatenate`.
- **NumPy Developers documentation** — https://numpy.org/doc/stable/reference/generated/numpy.load.html
  Cases: `numpy-object-pickle`.
- **NumPy Developers documentation** — https://numpy.org/doc/stable/reference/generated/numpy.nanmean.html
  Cases: `numpy-allnan`.
- **NumPy Developers documentation** — https://numpy.org/doc/stable/reference/generated/numpy.reshape.html
  Cases: `numpy-reshape`.
- **NumPy Developers documentation** — https://numpy.org/doc/stable/user/basics.broadcasting.html
  Cases: `numpy-broadcast`.
- **NumPy Developers documentation** — https://numpy.org/doc/stable/user/troubleshooting-importerror.html
  Cases: `numpy-cext-import`, `numpy-array-api`, `numpy-dtype-abi`.
- **Python Packaging Authority pip documentation** — https://pip.pypa.io/en/stable/cli/pip_check/
  Cases: `pip-check-missing`, `pip-check-version`.
- **Python Packaging Authority pip documentation** — https://pip.pypa.io/en/stable/cli/pip_install/
  Cases: `pip-package-index`.
- **Python Packaging Authority pip documentation** — https://pip.pypa.io/en/stable/topics/dependency-resolution/
  Cases: `pip-resolution-conflict`, `pip-resolution-depth`.
- **Python Packaging Authority pip documentation** — https://pip.pypa.io/en/stable/user_guide/
  Cases: `pip-user-in-venv`, `pip-requirements-file`.

- **NumPy Developers documentation** — https://numpy.org/doc/stable/reference/arrays.ndarray.html
  Cases: `numpy-array-truth`.
- **Alyssa Coghlan, PEP 366** — https://peps.python.org/pep-0366/
  Cases: `python-relative-import-main`.
- **Python Packaging Authority, Python Packaging User Guide** — https://packaging.python.org/en/latest/specifications/externally-managed-environments/
  Cases: `pip-externally-managed`.
- **OpenAI API reference** — https://developers.openai.com/api/reference/resources/responses/streaming-events
  Cases: `openai-stream-partial-arguments`.
- **OpenAI API documentation** — https://developers.openai.com/api/docs/guides/conversation-state
  Cases: `openai-conversation-missing-history`.

## Terms and limits

- No verbatim documentation passages, code examples, or stack traces are reproduced. Case titles, problem statements and fixes are original summaries; technical identifiers and standard short error labels are retained for search. Links and project attribution are included per record.
- Python documentation states PSF License Version 2; NumPy states BSD-3-Clause. For pip, IPython, Jupyter Notebook, and LangChain, the dataset does **not** assume that a project source-code license also licenses its hosted documentation; documentation reuse terms remain to be confirmed if any text is copied. OpenAI documentation is subject to its published services/legal terms, with no redistribution grant assumed here. The records therefore paraphrase rather than reproduce page text.
- OpenAI HTTP status labels are not unique diagnoses: use the returned error `code`, authorization/billing configuration, and current API documentation. Never embed API keys in seed data. The static guide can change after collection; links should be rechecked during maintenance.
- NumPy 2 ABI and copy-related cases explicitly flag version sensitivity. LangChain/LangGraph APIs and error pages may move; source URLs are the checked references, not a pinned runtime compatibility guarantee. pip and Jupyter behavior also depends on interpreter and active environment.
- No Stack Overflow or GitHub issue text is redistributed here. No real user reports are represented. The student/coordinator must independently review cases and terms, grade benchmark relevance, and record actual evaluation results; this file does not claim those tasks are complete.
