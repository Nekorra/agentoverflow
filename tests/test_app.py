import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app_paths(tmp_path, monkeypatch):
    seed = tmp_path / "seed.jsonl"
    local = tmp_path / "additions.jsonl"
    seed.write_text(json.dumps({
        "id": "pandas-parser",
        "title": "Pandas delimiter mismatch",
        "error_message": "ParserError",
        "problem_description": "The CSV uses semicolons instead of commas.",
        "solution": "Set the delimiter explicitly.",
        "language": "Python",
        "framework": "pandas",
        "error_type": "Parsing",
        "source_url": "https://example.org/parser",
        "source_attribution": "Isolated test fixture",
        "source_license": "Original fixture",
    }) + "\n", encoding="utf-8")
    monkeypatch.setenv("AGENTOVERFLOW_SEED_PATH", str(seed))
    monkeypatch.setenv("AGENTOVERFLOW_LOCAL_PATH", str(local))
    return seed, local


def test_bm25_search_displays_provenance_without_downloading(app_paths):
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    app.selectbox(key="method").select("BM25")
    app.text_area(key="query").set_value("ParserError")
    app.button(key="search").click().run()
    assert not app.exception and not app.error
    assert any("Pandas delimiter mismatch" in heading.value for heading in app.subheader)
    assert any(item.url == "https://example.org/parser" for item in app.link_button)


def test_blank_query_explains_what_to_enter(app_paths):
    app = AppTest.from_file(str(APP)).run()
    app.button(key="search").click().run()
    assert not app.exception
    assert app.warning and "error or describe" in app.warning[0].value


def test_contribution_refreshes_warm_index_and_survives_new_session(app_paths):
    seed, local = app_paths
    original = seed.read_bytes()
    app = AppTest.from_file(str(APP)).run()
    app.text_area(key="query").set_value("OrchidsBuildError")
    app.button(key="search").click().run()
    assert app.info and "No matches" in app.info[0].value
    next(button for button in app.button if button.label == "Save case").click().run()
    assert app.error and not local.exists()
    fields = {
        "title": "Orchids build note",
        "error_message": "OrchidsBuildError",
        "problem_description": "The local build points at yesterday’s output directory.",
        "solution": "Point the local build at the new output directory.",
        "language": "Python",
        "framework": "Local tool",
        "error_type": "Configuration",
    }
    for field, value in fields.items():
        widget = app.text_area if field in {"problem_description", "solution"} else app.text_input
        widget(key=f"case_{field}").set_value(value)
    next(button for button in app.button if button.label == "Save case").click().run()
    assert not app.exception and not app.error
    assert app.success
    assert local.is_file() and seed.read_bytes() == original
    assert any("Orchids build note" in heading.value for heading in app.subheader)
    fresh = AppTest.from_file(str(APP)).run()
    fresh.text_area(key="query").set_value("OrchidsBuildError")
    fresh.button(key="search").click().run()
    assert not fresh.exception and not fresh.error
    assert any("Orchids build note" in heading.value for heading in fresh.subheader)
