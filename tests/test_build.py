import json
from pathlib import Path

import pytest

from filing_extract import build
from filing_extract.store import Store

FIXTURE = Path(__file__).parent / "fixtures" / "rules.htm"
META = {"accession": "0000000001-26-000001", "cik": 1, "company": "Example", "form": "10-K",
        "filing_date": "2026-02-01", "report_date": "2025-12-31", "primary_document": "rules.htm", "url": "local"}


def _build(root: Path) -> dict:
    store = Store(root / "raw")
    try:
        store.record(META, store.write([FIXTURE.read_bytes()]))
    finally:
        store.close()
    return build.run(root, root / "pilot.md", log=lambda m: None, jobs=1)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("built")
    return root, _build(root)


def test_summary(built):
    _, s = built
    assert s["filings"] == 1
    assert s["totals"]["numeric_tags"] == 26 and s["totals"]["facts"] == 20
    assert sum(s["errors"].values()) == 6
    assert s["locations"] == {"hidden": 1, "table": 5, "table_prose": 1, "text": 13}
    assert s["scale_checks"]["word_disagrees"] == 1 and s["scale_checks"]["unstated"] == 1


def test_facts_table_has_one_row_per_fact(built):
    root, _ = built
    facts = build.read_table(root / "processed" / "facts").to_pylist()
    assert len(facts) == 20
    f3 = next(f for f in facts if f["fact_id"] == "F3")
    assert (f3["value"], f3["location"], f3["negated"], f3["unit"]) == ("-279000000", "table", True, "USD")


def test_passages_hold_their_facts_in_canonical_order(built):
    root, _ = built
    rows = build.read_table(root / "processed" / "passages").to_pylist()
    assert all(r["location"] in ("text", "table_prose") for r in rows)  # tables are not prose examples
    rev = next(r for r in rows if r["text"].startswith("Revenue was"))
    items = json.loads(rev["facts"])
    assert [(i["value"], i["period"]) for i in items] == [
        ("94000000000", {"start": "2025-01-01", "end": "2025-12-31"}),
        ("90100000000", {"start": "2024-01-01", "end": "2024-12-31"}),
    ]
    for r in rows:
        for i in json.loads(r["facts"]):
            assert r["text"][i["span"][0]:i["span"][1]] == i["shown"]


def test_build_is_deterministic(built, tmp_path):
    root, _ = built
    _build(tmp_path)
    names = [p.relative_to(root / "processed") for p in sorted((root / "processed").rglob("*.*"))]
    assert {str(n) for n in names} == {"facts/0000000001-26-000001.parquet", "passages/0000000001-26-000001.parquet",
                                       "report.json"}
    for name in names:
        assert (root / "processed" / name).read_bytes() == (tmp_path / "processed" / name).read_bytes(), name
    assert (root / "pilot.md").read_text() == (tmp_path / "pilot.md").read_text()


def test_parallel_build_writes_the_same_bytes(built, tmp_path):
    root, _ = built
    store = Store(tmp_path / "raw")
    try:
        store.record(META, store.write([FIXTURE.read_bytes()]))
        store.record({**META, "accession": "0000000001-26-000002"}, store.write([FIXTURE.read_bytes()]))
    finally:
        store.close()
    build.run(tmp_path, None, log=lambda m: None, jobs=2)
    a = root / "processed" / "passages" / "0000000001-26-000001.parquet"
    assert a.read_bytes() == (tmp_path / "processed" / "passages" / a.name).read_bytes()
    assert len(build.read_table(tmp_path / "processed" / "facts")) == 40


def test_a_rebuild_drops_rows_of_filings_no_longer_in_the_store(tmp_path):
    (tmp_path / "processed" / "passages").mkdir(parents=True)
    stale = tmp_path / "processed" / "passages" / "gone.parquet"
    stale.write_bytes(b"old")
    _build(tmp_path)
    assert not stale.exists()


def test_passage_facts_carry_their_scale_check(built):
    root, _ = built
    items = [i for r in build.read_table(root / "processed" / "passages").to_pylist() for i in json.loads(r["facts"])]
    assert {"word_disagrees", "unstated"} <= {i["scale_check"] for i in items}
