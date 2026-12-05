"""Streamlit interface for the local AgentOverflow prototype."""

import hashlib
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

import streamlit as st

from data_store import LOCAL_PATH, SEED_PATH, CaseValidationError, add_case, load_cases
from retrieval import EmbeddingError, RetrievalEngine, load_encoder

METHODS = {"BM25": "bm25", "Dense": "dense", "Hybrid (RRF)": "hybrid"}
HELP = {
    "BM25": "Keyword match. Start here for an exact error or module name.",
    "Dense": "Semantic similarity. Useful when you can describe the issue but not name it.",
    "Hybrid (RRF)": "Combines the keyword and semantic rankings without mixing their scores.",
}


def data_path(variable, default):
    return Path(os.environ.get(variable, str(default))).expanduser()


@st.cache_resource(show_spinner=False)
def model():
    return load_encoder()


class CachedEncoder:
    def encode(self, texts):
        return model().encode(texts)


@st.cache_resource(max_entries=4, show_spinner=False)
def index(revision, _cases):
    return RetrievalEngine(_cases, encoder=CachedEncoder())


def corpus_revision(cases):
    payload = json.dumps([asdict(case) for case in cases], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def show_result(result, rank):
    case = result.case
    title = re.sub(r"([\\`*_{}\[\]()#+.!<>$|~])", r"\\\1", case.title)
    with st.container(border=True):
        st.subheader(f"{rank:02d} · {title}")
        st.text(" · ".join(value for value in (
            case.language, case.framework, case.error_type, case.version
        ) if value))
        st.code(case.error_message, language=None, wrap_lines=True)
        st.markdown("**Suggested fix**")
        st.text(case.solution)
        with st.expander("Problem and attribution"):
            st.text(case.problem_description)
            st.text(f"{case.source_attribution} · {case.source_license}")
        if case.source_url:
            st.link_button("Open source", case.source_url)
        else:
            st.caption("Local contribution · No external source")


def search_panel(cases):
    st.subheader("Find a fix")
    query = st.text_area(
        "Error or problem description",
        placeholder="Try: ValueError: operands could not be broadcast together",
        height=110,
        max_chars=4_000,
        key="query",
        help="Use only the relevant excerpt. Remove secrets and private information first.",
    )
    label = st.selectbox("Retrieval method", tuple(METHODS), key="method")
    st.caption(HELP[label])
    if st.button("Search", key="search", type="primary"):
        st.session_state.submitted_query = query.strip()
    if "submitted_query" not in st.session_state:
        st.caption("Results appear here once you search. Change the retrieval method to compare rankings for the same query.")
        return
    submitted = st.session_state.submitted_query
    if not submitted:
        st.warning("Paste an error or describe the problem before searching.")
        return
    if submitted != query.strip():
        st.caption("Showing results for the last submitted query. Select Search to use your edits.")
    with st.spinner("Searching… The first dense or hybrid search may download model files."):
        try:
            engine = index(corpus_revision(cases), cases)
            results = engine.search(submitted, METHODS[label])
        except EmbeddingError:
            st.error("Could not load or run the local embedding model. Check your connection or model cache, then retry. BM25 does not need the model.")
            return
        except ValueError:
            st.error("Could not process this query. Try a shorter description with the relevant error text.")
            return
    if not results:
        st.info("No matches. Try fewer words, a different identifier, or Dense for a paraphrase.")
        return
    st.caption(f"{len(results)} ranked {'case' if len(results) == 1 else 'cases'} · {label}. Check the source and version before applying a fix.")
    for rank, result in enumerate(results, 1):
        show_result(result, rank)


def contribution_panel(seed, local):
    st.subheader("Add a solved case")
    st.caption("Save a fix you have checked. This entry stays on this machine and is not included in the benchmark. Don’t paste credentials or private logs.")
    if st.session_state.pop("case_saved", False):
        st.success("Case saved. Search for it now in the Search tab.")
    with st.form("contribute", clear_on_submit=False):
        fields = {
            "title": st.text_input("Title", key="case_title", max_chars=180),
            "error_message": st.text_input("Error message or symptom", key="case_error_message", max_chars=600),
            "problem_description": st.text_area("What was happening?", key="case_problem_description", max_chars=4_000),
            "solution": st.text_area("What fixed it?", key="case_solution", max_chars=4_000),
        }
        left, right = st.columns(2)
        fields["language"] = left.text_input("Language", key="case_language", max_chars=80)
        fields["framework"] = right.text_input("Tool or framework", key="case_framework", max_chars=100)
        fields["error_type"] = left.text_input("Error type", key="case_error_type", max_chars=100)
        fields["version"] = right.text_input("Version (optional)", key="case_version", max_chars=100)
        saved = st.form_submit_button("Save case", type="primary")
    if not saved:
        return
    try:
        add_case({**fields, "source_url": "", "source_attribution": "Local contribution (original)",
                  "source_license": "Original local content"}, seed_path=seed, local_path=local)
    except CaseValidationError as exc:
        st.error(str(exc))
    except OSError:
        st.error("Could not save to the local case file. Check that the data folder is writable.")
    else:
        st.session_state.case_saved = True
        st.session_state.clear_case_form = True
        st.rerun()


def main():
    st.set_page_config(page_title="AgentOverflow", layout="centered")
    if st.session_state.pop("clear_case_form", False):
        for key in tuple(st.session_state):
            if isinstance(key, str) and key.startswith("case_") and key != "case_saved":
                del st.session_state[key]
    seed = data_path("AGENTOVERFLOW_SEED_PATH", SEED_PATH)
    local = data_path("AGENTOVERFLOW_LOCAL_PATH", LOCAL_PATH)
    st.caption("LOCAL TROUBLESHOOTING INDEX")
    st.title("AgentOverflow")
    st.markdown("Search documented fixes for Python, tools, and AI agent workflows. Compare three retrieval methods; no answers are generated.")
    try:
        cases = load_cases(seed_path=seed, local_path=local)
    except (OSError, CaseValidationError):
        st.error("Could not read the case index. Check that the seed and any local additions are valid JSONL and that the files are readable.")
        return
    st.caption(f"{len(cases)} searchable {'case' if len(cases) == 1 else 'cases'} · Queries stay on this machine")
    search_tab, add_tab = st.tabs(["Search", "Add a case"])
    with search_tab:
        search_panel(cases)
    with add_tab:
        contribution_panel(seed, local)


if __name__ == "__main__":
    main()
