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


def _sheet(data, tmp_path, n=10):
    sheet = tmp_path / "audit" / "sheet.csv"
    assert audit.main(Namespace(action="sample", data_dir=data, n=n, seed=0, sheet=str(sheet), out="unused")) == 0
    return sheet


def _script(*answers):
    """An `input` that gives these answers in order, then behaves like Ctrl-D."""
    queue, prompts = list(answers), []

    def ask(prompt):
        prompts.append(prompt)
        if not queue:
            raise EOFError
        return queue.pop(0)
    ask.prompts = prompts
    return ask


def _quiet(_=""):
    pass


def test_review_saves_every_answer_and_carries_on_where_it_stopped(data, tmp_path):
    sheet = _sheet(data, tmp_path)
    assert audit.review(sheet, [], ask=_script("c", "w", "4", "tagged as FY2023", "u", "", "q"), say=_quiet) == 0
    rows = audit.load(sheet)
    assert [(r["verdict"], r["error_type"], r["note"]) for r in rows[:3]] == [
        ("correct", "", ""), ("wrong", "wrong_period", "tagged as FY2023"), ("unsure", "", "")]
    assert not any(r["verdict"] for r in rows[3:])

    shown = []
    assert audit.review(sheet, [], ask=_script(*["c"] * 7), say=shown.append) == 0
    assert shown[0].splitlines()[1].startswith("Row 4 of 10  (3 done, 7 to go)")
    assert "All 10 have a verdict" in shown[-1]
    result = audit.score(audit.load(sheet), {"positive": 200, "negative": 200})
    assert result["checked"] == 10 and result["errors"] == {"wrong_period": 1} and result["unsure"] == 1


def test_review_changes_only_the_answer_columns(data, tmp_path):
    sheet = _sheet(data, tmp_path)
    before = audit.load(sheet)
    untouched = sheet.read_bytes()
    audit.save(sheet, audit.load(sheet))
    assert sheet.read_bytes() == untouched  # reading and saving is byte-for-byte
    audit.review(sheet, [], ask=_script("w", "1", "", "c"), say=_quiet)
    after = audit.load(sheet)
    keep = [c for c in audit.COLUMNS if c not in ("verdict", "error_type", "note")]
    assert [{c: r[c] for c in keep} for r in after] == [{c: r[c] for c in keep} for r in before]
    assert not (sheet.parent / "sheet.csv.tmp").exists()


def test_review_moves_back_skips_and_ignores_bad_keys(data, tmp_path):
    sheet = _sheet(data, tmp_path)
    shown = []
    # x is not a key; b on the first row stays there; w then Enter backs out of the error list unsaved;
    # s leaves row 1 for later; c judges row 2; b returns to row 2, where Enter keeps its verdict.
    audit.review(sheet, [], ask=_script("x", "b", "w", "", "s", "c", "b", "", "q"), say=shown.append)
    rows = audit.load(sheet)
    assert [r["verdict"] for r in rows[:3]] == ["", "correct", ""]
    assert any("current verdict: correct   (Enter keeps it)" in s for s in shown)
    assert "Saved. 1 of 10 have a verdict" in shown[-1]


def test_review_shows_the_concept_list_and_what_correct_means(data, tmp_path):
    sheet = _sheet(data, tmp_path)
    shown = []
    audit.review(sheet, ["us-gaap:Revenues", "dei:EntityPublicFloat"], ask=_script("l", "q"), say=shown.append)
    assert shown[0] == "The listed concepts (l shows them again):\n  us-gaap:Revenues\n  dei:EntityPublicFloat"
    assert "The listed concepts:\n  us-gaap:Revenues\n  dei:EntityPublicFloat" in shown
    rows = audit.load(sheet)
    neg = audit.render(rows, next(i for i, r in enumerate(rows) if r["stratum"] == "negative"))
    assert "TARGET: no listed facts" in neg and "states none of the listed concepts" in neg
    pos_i = next(i for i, r in enumerate(rows) if r["stratum"] == "positive")
    pos = audit.render(rows, pos_i)
    assert "[[5.0]]" in pos and "  1. us-gaap:Revenues = 5,000,000 USD for 2025-12-31" in pos
    assert "\x1b[1;33m[[5.0]]\x1b[0m" in audit.render(rows, pos_i, color=True)


def test_review_without_a_sample_says_what_to_run(tmp_path):
    shown = []
    assert audit.review(tmp_path / "none.csv", [], ask=_script(), say=shown.append) == 2
    assert "audit sample" in shown[0]


def test_review_through_the_command_line(data, tmp_path, monkeypatch):
    sheet = _sheet(data, tmp_path)
    concepts = tmp_path / "concepts.json"
    concepts.write_text(json.dumps({"concepts": [{"concept": "us-gaap:Revenues"}]}))
    monkeypatch.setattr("builtins.input", _script("c", "q"))
    args = Namespace(action="review", data_dir=data, n=10, seed=0, sheet=str(sheet), out="unused", concepts=str(concepts))
    assert audit.main(args) == 0
    assert audit.load(sheet)[0]["verdict"] == "correct"
