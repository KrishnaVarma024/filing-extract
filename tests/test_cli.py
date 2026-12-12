import json
from pathlib import Path

import pytest

from filing_extract import cli
from filing_extract.store import Store

FIXTURE = Path(__file__).parent / "fixtures" / "rules.htm"
META = {"accession": "0000000001-26-000001", "cik": 1, "company": "Example Corp", "form": "10-K",
        "filing_date": "2026-02-01", "report_date": "2025-12-31", "primary_document": "rules.htm", "url": "local"}


def test_show_filters_by_concept(capsys):
    assert cli.main(["show", str(FIXTURE), "--concept", "EarningsPerShare"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and "8.98" in out[0] and "USD/shares" in out[0]


def test_crosscheck_sample_labels_filings(tmp_path):
    pytest.importorskip("arelle")
    store = Store(tmp_path / "raw")
    try:
        store.record(META, store.write([FIXTURE.read_bytes()]))
    finally:
        store.close()
    out = tmp_path / "cc.json"
    cli.main(["crosscheck", "--sample", "5", "--data-dir", str(tmp_path), "--out", str(out)])
    report = json.loads(out.read_text())
    assert [r["document"] for r in report] == ["Example Corp 10-K filed 2026-02-01 (0000000001-26-000001)"]


def test_fetch_needs_a_selection():
    with pytest.raises(SystemExit):
        cli.main(["fetch"])
