"""Contract tests for the local JSONL case store."""
import json

import pytest

from data_store import CaseValidationError, add_case, load_cases


@pytest.fixture
def fields():
    return {
        "id": "seed-1", "title": "Import failure", "error_message": "ModuleNotFoundError: agentkit",
        "problem_description": "The agent cannot import the module", "solution": "Install the dependency",
        "language": "Python", "framework": "agentkit", "error_type": "ImportError",
        "source_url": "https://example.org/issues/1", "source_attribution": "Example documentation",
        "source_license": "CC BY 4.0", "version": "1.0",
    }


def write_jsonl(path, *records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_seed_loads_without_local_file_and_case_is_frozen(tmp_path, fields):
    seed = tmp_path / "seed.jsonl"
    write_jsonl(seed, fields)
    cases = load_cases(seed_path=seed, local_path=tmp_path / "missing.jsonl")
    assert len(cases) == 1
    assert cases[0].id == "seed-1"
    assert cases[0].version == "1.0"
    with pytest.raises(AttributeError):
        cases[0].title = "edited"


def test_missing_seed_is_error_even_if_local_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Seed"):
        load_cases(seed_path=tmp_path / "missing.jsonl", local_path=None)


def test_add_case_trims_and_persists_without_editing_seed(tmp_path, fields):
    seed, local = tmp_path / "seed.jsonl", tmp_path / "new" / "local.jsonl"
    write_jsonl(seed, fields)
    original_seed = seed.read_bytes()
    incoming = {**fields, "title": "  Different error  ", "id": "untrusted-id", "version": "  2.0  "}
    saved = add_case(incoming, seed_path=seed, local_path=local)
    assert saved.id != "untrusted-id"
    assert saved.title == "Different error"
    assert saved.version == "2.0"
    assert seed.read_bytes() == original_seed
    assert load_cases(seed_path=seed, local_path=local) == [load_cases(seed_path=seed, local_path=None)[0], saved]
    assert json.loads(local.read_text(encoding="utf-8").strip())["id"] == saved.id


@pytest.mark.parametrize("change,field", [
    ({"title": "  "}, "title"),
    ({"solution": ""}, "solution"),
    ({"framework": None}, "framework"),
    ({"source_url": "file:///etc/passwd"}, "source_url"),
    ({"source_url": "https://user:pass@example.org/x"}, "source_url"),
    ({"source_url": "https://example.org/\nmalicious"}, "source_url"),
    ({"title": "X" * 201}, "title"),
    ({"source_attribution": ""}, "source_attribution"),
    ({"source_license": ""}, "source_license"),
])
def test_invalid_seed_record_reports_field_without_content(tmp_path, fields, change, field):
    seed = tmp_path / "seed.jsonl"
    write_jsonl(seed, {**fields, **change})
    with pytest.raises(CaseValidationError) as caught:
        load_cases(seed_path=seed, local_path=None)
    assert field in str(caught.value)
    assert "seed.jsonl:1" in str(caught.value)
    assert "malicious" not in str(caught.value)
    assert "X" * 100 not in str(caught.value)


def test_original_local_case_can_have_blank_url(tmp_path, fields):
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, fields)
    saved = add_case({**fields, "title": "Original case", "source_url": "",
                      "source_attribution": "Original local case by student", "source_license": "Original work"},
                     seed_path=seed, local_path=local)
    assert saved.source_url == ""
    assert load_cases(seed_path=seed, local_path=local)[1] == saved


def test_blank_url_requires_explicit_original_attribution(tmp_path, fields):
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, fields)
    with pytest.raises(CaseValidationError, match="source_url"):
        add_case({**fields, "title": "Original case", "source_url": "",
                  "source_attribution": "Example documentation"}, seed_path=seed, local_path=local)
    assert not local.exists()


def test_duplicate_ids_across_seed_and_local_are_rejected(tmp_path, fields):
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, fields)
    write_jsonl(local, {**fields, "title": "Different", "solution": "Different fix"})
    with pytest.raises(CaseValidationError, match=r"local.jsonl:1: duplicate id"):
        load_cases(seed_path=seed, local_path=local)


def test_normalized_semantic_duplicates_are_rejected_on_load(tmp_path, fields):
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, fields)
    write_jsonl(local, {**fields, "id": "local-other", "title": "  IMPORT   failure ",
                        "source_url": "https://example.org/elsewhere"})
    with pytest.raises(CaseValidationError, match=r"local.jsonl:1: duplicate case"):
        load_cases(seed_path=seed, local_path=local)


def test_duplicate_addition_is_rejected_without_touching_local(tmp_path, fields):
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, fields)
    with pytest.raises(CaseValidationError, match="duplicate case"):
        add_case({**fields, "title": " import FAILURE "}, seed_path=seed, local_path=local)
    assert not local.exists()


def test_invalid_json_and_missing_field_have_bounded_location_errors(tmp_path, fields):
    seed = tmp_path / "seed.jsonl"
    seed.write_text(json.dumps(fields) + "\n{secret: invalid}\n", encoding="utf-8")
    with pytest.raises(CaseValidationError, match=r"seed.jsonl:2: invalid JSON") as caught:
        load_cases(seed_path=seed, local_path=None)
    assert "secret" not in str(caught.value)
    write_jsonl(seed, {key: value for key, value in fields.items() if key != "solution"})
    with pytest.raises(CaseValidationError, match=r"seed.jsonl:1: solution"):
        load_cases(seed_path=seed, local_path=None)


@pytest.mark.parametrize("field,secret", [
    ("solution", "Use sk-proj-abcdefghijklmnopqrstuvwx0123456789"),
    ("problem_description", "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"),
    ("error_message", "Authorization: Bearer verySecretValue123456789"),
    ("solution", "-----BEGIN PRIVATE KEY-----"),
    ("solution", "password = 'MySecretPassword123!'"),
])
def test_secret_guard_rejects_without_echoing_secret(tmp_path, fields, field, secret):
    seed = tmp_path / "seed.jsonl"
    write_jsonl(seed, {**fields, field: secret})
    with pytest.raises(CaseValidationError, match="sensitive content") as caught:
        load_cases(seed_path=seed, local_path=None)
    assert secret not in str(caught.value)


def test_concurrent_adds_keep_all_records(tmp_path, fields):
    from concurrent.futures import ThreadPoolExecutor
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, fields)
    def save(number):
        return add_case({**fields, "title": f"Issue {number}"}, seed_path=seed, local_path=local)
    with ThreadPoolExecutor(max_workers=8) as pool:
        added = list(pool.map(save, range(16)))
    loaded = load_cases(seed_path=seed, local_path=local)
    assert len(loaded) == 17
    assert {case.id for case in added} == {case.id for case in loaded[1:]}


def test_replace_failure_preserves_original_and_removes_temp(tmp_path, fields, monkeypatch):
    import data_store
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, fields)
    write_jsonl(local, {**fields, "id": "previous", "title": "Previous case"})
    original = local.read_bytes()
    def fail_replace(*args):
        raise OSError("replace failed")
    monkeypatch.setattr(data_store.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        add_case({**fields, "title": "New case"}, seed_path=seed, local_path=local)
    assert local.read_bytes() == original
    assert list(tmp_path.glob(".cases-*.tmp")) == []


def test_add_rejects_non_object_and_missing_fields_without_writing(tmp_path, fields):
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, fields)
    with pytest.raises(CaseValidationError, match="object"):
        add_case(["not a record"], seed_path=seed, local_path=local)
    with pytest.raises(CaseValidationError, match="solution"):
        add_case({key: value for key, value in fields.items() if key not in {"solution", "id"}},
                 seed_path=seed, local_path=local)
    assert not local.exists()


def test_optional_version_defaults_to_blank_and_seed_only_ignores_local(tmp_path, fields):
    seed, local = tmp_path / "seed.jsonl", tmp_path / "local.jsonl"
    write_jsonl(seed, {key: value for key, value in fields.items() if key != "version"})
    local.write_text("invalid json", encoding="utf-8")
    cases = load_cases(seed_path=seed, local_path=None)
    assert cases[0].version == ""
    with pytest.raises(CaseValidationError, match="local.jsonl:1"):
        load_cases(seed_path=seed, local_path=local)
