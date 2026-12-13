import csv
import json
from argparse import Namespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from filing_extract import audit


def _split(root, name, n, pos_every=2):
    rows = [{"example_id": f"{name}{i:04d}", "split": name, "cik": i, "form": "10-K", "filing_date": "2025-03-01",
             "text": "Revenue was $5.0 million.", "n_target": 1 if i % pos_every == 0 else 0,
             "target": json.dumps([{"concept": "us-gaap:Revenues", "value": "5000000", "unit": "USD",
                                    "period": {"instant": "2025-12-31"}, "dims": []}] if i % pos_every == 0 else []),
             "evidence": json.dumps([{"span": [13, 16], "shown": "5.0", "scale_check": "word_agrees"}]
                                    if i % pos_every == 0 else [])} for i in range(n)]
    path = root / "processed" / "dataset" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.fixture
def data(tmp_path):
    for name in ("train", "dev", "test_entity", "test_time"):
        _split(tmp_path, name, 200)
    return tmp_path


def test_sample_is_stratified_and_never_touches_test_splits(data, tmp_path):
    rows, population = audit.sample(data, 50, seed=1)
    assert {r["split"] for r in rows} <= {"train", "dev"}
    assert sum(r["stratum"] == "positive" for r in rows) == 30 and population == {"positive": 200, "negative": 200}
    pos = next(r for r in rows if r["stratum"] == "positive")
    assert "[[5.0]]" in pos["passage"] and "us-gaap:Revenues = 5,000,000 USD for 2025-12-31" in pos["target"]
    assert audit.sample(data, 50, seed=1) == (rows, population)


def test_score_with_wilson_intervals_and_weights():
    rows = ([{"example_id": str(i), "stratum": "positive", "verdict": "correct", "error_type": ""} for i in range(45)]
            + [{"example_id": "w", "stratum": "positive", "verdict": "wrong", "error_type": "wrong_period"}] * 5
            + [{"example_id": str(i), "stratum": "negative", "verdict": "correct", "error_type": ""} for i in range(20)]
            + [{"example_id": "u", "stratum": "negative", "verdict": "unsure", "error_type": ""}])
    r = audit.score(rows, {"positive": 300, "negative": 700})
    assert r["strata"]["positive"]["agreement"] == 0.9 and r["strata"]["negative"]["judged"] == 20
    lo, hi = r["strata"]["positive"]["wilson95"]
    assert lo < 0.9 < hi and hi < 1.0
    assert r["weighted_agreement"] == pytest.approx(0.3 * 0.9 + 0.7 * 1.0)
    assert r["errors"] == {"wrong_period": 5} and r["unsure"] == 1


def test_an_unfinished_sheet_is_refused():
    with pytest.raises(ValueError, match="verdict"):
        audit.score([{"example_id": "1", "stratum": "positive", "verdict": "", "error_type": ""}], {"positive": 1})
    with pytest.raises(ValueError, match="error_type"):
        audit.score([{"example_id": "1", "stratum": "positive", "verdict": "wrong", "error_type": ""}], {"positive": 1})


def test_a_filled_sheet_is_never_overwritten(data, tmp_path):
    sheet = tmp_path / "audit" / "sheet.csv"
    args = Namespace(action="sample", data_dir=data, n=10, seed=0, sheet=str(sheet), out=str(tmp_path / "r.json"))
    assert audit.main(args) == 0
    with sheet.open() as f:
        assert len(list(csv.DictReader(f))) == 10
    assert audit.main(args) == 2
