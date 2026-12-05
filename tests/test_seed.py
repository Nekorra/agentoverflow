from data_store import load_cases


def test_shipped_seed_loads_with_provenance():
    cases = load_cases(local_path=None)
    assert len(cases) >= 40
    assert all(case.source_url and case.source_attribution and case.source_license for case in cases)
