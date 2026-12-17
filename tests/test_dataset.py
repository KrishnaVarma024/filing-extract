"""The whole Phase 2 pipeline on a small synthetic corpus, then the leak check against planted leaks."""

import itertools
import json
import random
import shutil
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from filing_extract import card, dataset, leakcheck, power, sealed
from filing_extract.config import DatasetConfig
from synth import fact, passage

CONFIG_PATH = Path("configs/dataset.json")
CONFIG = DatasetConfig.load(CONFIG_PATH)
LISTED = ["us-gaap:Revenues", "us-gaap:NetIncomeLoss"]
VOCAB = [f"w{i}" for i in range(400)]


def ciks(group, n):
    gen = (c for c in range(1000, 10**6) if c not in CONFIG.force_train and CONFIG.group(c) == group)
    return list(itertools.islice(gen, n))


def prose(rng, amount):
    words = " ".join(rng.choice(VOCAB) for _ in range(40))
    return f"{words} revenue was ${amount} million in the period."


def filing(cik, filed, texts, accession=None):
    form = "10-K" if filed[5:7] in ("02", "03") else "10-Q"  # calendar-year companies: annual reports in Q1
    rows = []
    for t in texts:
        shown = t.split("$")[1].split(" ")[0]
        value = str(int(float(shown) * 1_000_000))
        rows.append(passage(t, [fact(t, shown, "us-gaap:Revenues", value, check="word_agrees")], cik=cik, filed=filed,
                            accession=accession, form=form))
    return rows


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    rng = random.Random(7)
    train, dev, entity, sealed_c = ciks("train", 3), ciks("dev", 2), ciks("test_entity", 2), ciks("sealed", 2)
    newcomer = ciks("train", 4)[3]  # a training-group company that first filed in test_time
    pilot = sorted(CONFIG.force_train)[0]
    rows = []
    for c in train:
        for filed in ("2025-02-01", "2025-05-01", "2026-05-01"):  # two history filings, one test_time
            rows += filing(c, filed, [prose(rng, rng.randint(1, 999)) for _ in range(4)])
    for c in dev:
        rows += filing(c, "2025-08-01", [prose(rng, rng.randint(1, 999)) for _ in range(4)])
    for c in entity:  # two 10-Ks and a 10-Q in history; the cap keeps the newer 10-K and the 10-Q
        for filed in ("2024-03-01", "2025-03-01", "2025-09-01"):
            rows += filing(c, filed, [prose(rng, rng.randint(1, 999)) for _ in range(3)])
    for c in sealed_c:
        rows += filing(c, "2026-11-02", [prose(rng, rng.randint(1, 999)) for _ in range(3)])
    # Planted: boilerplate a training company shares with a test_entity company.
    shared = prose(rng, 42)
    rows += filing(train[0], "2025-02-01", [shared], accession=f"{train[0]:010d}-25-900001")
    rows += filing(entity[0], "2025-09-01", [shared], accession=f"{entity[0]:010d}-25-900002")
    # Planted: the same passage in two of a training company's filings.
    repeat = prose(rng, 7)
    rows += filing(train[1], "2025-02-01", [repeat], accession=f"{train[1]:010d}-25-900003")
    rows += filing(train[1], "2025-05-01", [repeat], accession=f"{train[1]:010d}-25-900004")
    # Planted: a filing in the gap between history and test_time; a pilot company's test_time filing.
    rows += filing(train[2], "2026-02-01", [prose(rng, 5)])
    rows += filing(pilot, "2025-03-01", [prose(rng, 6)]) + filing(pilot, "2026-06-01", [prose(rng, 8)])
    rows += filing(newcomer, "2026-06-01", [prose(rng, 9), prose(rng, 10)])

    out = root / "data" / "processed" / "passages"
    out.mkdir(parents=True)
    by_acc = {}
    for r in rows:
        by_acc.setdefault(r["accession"], []).append(r)
    for acc, rs in by_acc.items():
        pq.write_table(pa.Table.from_pylist(rs), out / f"{acc}.parquet")
    companies = [{"cik": c, "ticker": f"T{c}", "name": f"Co {c}", "exchange": "NYSE", "group": CONFIG.group(c),
                  "rank": CONFIG.rank(c), "forced": c == pilot, "sic": "3571"}
                 for c in train + dev + entity + sealed_c + [pilot, newcomer]]
    (root / "universe.json").write_text(json.dumps({"selection_sha256": CONFIG.selection_sha256(), "companies": companies,
                                                    "rejected_by_reason": {}}))
    (root / "concepts.json").write_text(json.dumps({
        "config_sha256": CONFIG.sha256, "universe_sha256": dataset.file_sha256(root / "universe.json"), "rule": "test", "k": 2, "input": {"passages": 1, "companies": 1, "filings": 1},
        "concepts": [{"concept": c, "companies": 1, "facts": 1} for c in LISTED], "runners_up": []}))
    doc = dataset.run(root / "data", CONFIG_PATH, root / "universe.json", root / "concepts.json",
                      manifests=root / "manifests", log=lambda m: None)
    return root, doc, {"train": train, "dev": dev, "entity": entity, "sealed": sealed_c, "pilot": pilot,
                       "newcomer": newcomer}


def check(root, manifests=None):
    return leakcheck.check(manifests or root / "manifests", CONFIG_PATH, root / "universe.json", root / "concepts.json")


def test_splits_have_the_right_companies_and_drops_are_counted(corpus):
    root, doc, c = corpus
    s = doc["splits"]
    # train: three sampled companies plus the forced pilot company, whose history passage may train.
    assert (s["train"]["companies"], s["test_time"]["companies"], s["dev"]["companies"]) == (4, 3, 2)
    assert (s["test_entity"]["companies"], s["sealed"]["companies"]) == (2, 2)
    d = doc["dropped_passages"]
    assert d["near_duplicate:train->test_entity"] == 1  # the training copy gave way
    assert d["repeat_within:train"] == 1
    assert d["inspected_in_phase1"] == 1  # the pilot's test_time passage; its history passage trains
    assert d["test_time_company_not_in_train"] == 2  # the newcomer has nothing to be known from
    # The gap filing (1 passage) and each test_entity company's older 10-K (3 passages each). The
    # planted copy's extra 10-Q fits: test_entity keeps the newest 10-K and the newest two 10-Qs.
    assert d["outside_windows_or_cap"] == 1 + 2 * 3


def test_the_built_splits_pass_every_leak_check(corpus):
    root, _, _ = corpus
    assert check(root) == []


def test_build_is_deterministic(corpus, tmp_path):
    root, doc, _ = corpus
    again = dataset.run(root / "data", CONFIG_PATH, root / "universe.json", root / "concepts.json",
                        manifests=tmp_path, log=lambda m: None)
    assert again == doc
    assert (tmp_path / "examples.parquet").read_bytes() == (root / "manifests" / "examples.parquet").read_bytes()


def tampered(root, tmp_path, edit):
    m = tmp_path / "m"
    shutil.copytree(root / "manifests", m)
    rows = pq.read_table(m / "examples.parquet").to_pylist()
    edit(rows)
    dataset._write(rows, m / "examples.parquet", dataset.MANIFEST_COLUMNS)
    return check(root, m)


def _first(rows, split):
    return next(r for r in rows if r["split"] == split)


@pytest.mark.parametrize("name, edit, expect", [
    ("company crossing", lambda rows: _first(rows, "dev").update(cik=_first(rows, "test_entity")["cik"]), "companies:"),
    ("wrong window", lambda rows: _first(rows, "train").update(filing_date="2026-02-01"), "dates:"),
    ("exact copy", lambda rows: _first(rows, "train").update(content_sha=_first(rows, "sealed")["content_sha"]),
     "exact copies:"),
    ("near copy", lambda rows: _first(rows, "train").update(simhash=_first(rows, "test_time")["simhash"] ^ 0b101),
     "near copies:"),
    ("moved example", lambda rows: _first(rows, "dev").update(split="train"), "rules:"),
    ("swapped sealed content", lambda rows: _first(rows, "sealed").update(content_sha="0" * 32), "hashes:"),
    ("unfetched form", lambda rows: _first(rows, "dev").update(form="8-K"), "rules:"),
])
def test_each_planted_leak_is_caught(corpus, tmp_path, name, edit, expect):
    root, _, _ = corpus
    problems = tampered(root, tmp_path, edit)
    assert any(p.startswith(expect) for p in problems), (name, problems)


def test_a_hand_inspected_company_in_evaluation_is_caught(corpus, tmp_path):
    root, _, c = corpus

    def edit(rows):
        r = _first(rows, "test_time")
        r.update(cik=c["pilot"])
    assert any(p.startswith("inspected:") for p in tampered(root, tmp_path, edit))


def test_a_test_time_company_with_no_training_examples_is_caught(corpus, tmp_path):
    root, _, c = corpus
    problems = tampered(root, tmp_path, lambda rows: _first(rows, "test_time").update(cik=c["newcomer"]))
    assert any(p.startswith("companies:") and "no train examples" in p for p in problems)


def _config_with_family(tmp_path, family):
    raw = json.loads(CONFIG_PATH.read_text())
    raw["related_companies"]["families"].append(family)
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(raw))
    return DatasetConfig.load(path), path


def test_a_related_company_in_a_later_group_is_never_scored(tmp_path):
    # Entergy's case: a training company files the same combined document as a sealed company.
    train_c, sealed_c = ciks("train", 1)[0], ciks("sealed", 1)[0]
    cfg, _ = _config_with_family(tmp_path, [train_c, sealed_c])
    rng = random.Random(3)
    rows = filing(train_c, "2025-05-01", [prose(rng, 11)]) + filing(sealed_c, "2026-11-02", [prose(rng, 12)])
    groups = {train_c: "train", sealed_c: "sealed"}
    found, dropped, _ = dataset.candidates(rows, cfg, groups, set(LISTED))
    assert {e["split"] for e in found} == {"train"}
    assert dropped["related_to_a_company_in_an_earlier_group"] == 1


def test_related_companies_in_two_splits_are_caught(corpus, tmp_path):
    root, _, c = corpus
    _, path = _config_with_family(tmp_path, [c["train"][0], c["sealed"][0]])
    problems = leakcheck.check(root / "manifests", path, root / "universe.json", root / "concepts.json")
    assert any(p.startswith("companies: related companies") for p in problems)


def test_unlisted_related_companies_are_found_in_the_filing_index():
    train_c, sealed_c, other = ciks("train", 1)[0], ciks("sealed", 2)[0], ciks("test_entity", 1)[0]
    groups = {train_c: "train", sealed_c: "sealed", other: "test_entity"}

    def row(cik, accession, doc):
        return {"cik": cik, "accession": accession, "primary_document": doc}

    filed_by_the_other = [row(train_c, f"{sealed_c:010d}-25-000012", "abc-20241231.htm")]
    assert dataset.related_suspects(filed_by_the_other, groups, CONFIG) == [sorted([train_c, sealed_c])]
    same_documents = [row(train_c, f"{train_c:010d}-25-1", "xyz-20250930.htm"),
                      row(sealed_c, f"{sealed_c:010d}-26-1", "xyz-20260930.htm")]
    assert dataset.related_suspects(same_documents, groups, CONFIG) == [sorted([train_c, sealed_c])]
    # A filing agent's template (Toppan Merrill's tmb-) is shared by many companies: not a sign.
    template = [row(c_, f"{c_:010d}-25-1", "tmb-20250930x10q.htm") for c_ in (train_c, sealed_c, other, 1, 2)]
    assert dataset.related_suspects(template, {**groups, 1: "dev", 2: "dev"}, CONFIG) == []
    cfg, _ = _config_with_family(Path(tempfile.mkdtemp()), [train_c, sealed_c])
    assert dataset.related_suspects(same_documents, groups, cfg) == []  # listed: known, and handled


def test_a_concept_list_from_another_universe_is_refused(corpus, tmp_path):
    root, _, _ = corpus
    other = tmp_path / "universe.json"
    uni = json.loads((root / "universe.json").read_text())
    other.write_text(json.dumps({**uni, "companies": uni["companies"][:-1]}))
    with pytest.raises(SystemExit, match="different"):
        dataset.run(root / "data", CONFIG_PATH, other, root / "concepts.json", manifests=tmp_path / "m",
                    log=lambda m: None)
    problems = leakcheck.check(root / "manifests", CONFIG_PATH, other, root / "concepts.json")
    assert any("was chosen from a different" in p for p in problems)


def test_a_changed_config_is_caught(corpus, tmp_path):
    root, _, _ = corpus
    other = tmp_path / "dataset.json"
    other.write_text(CONFIG_PATH.read_text().replace('"k": 20', '"k": 21'))
    problems = leakcheck.check(root / "manifests", other, root / "universe.json", root / "concepts.json")
    assert any(p.startswith("provenance:") for p in problems)


# --- the sealed door ------------------------------------------------------------------------

def test_sealed_split_has_one_door(corpus, tmp_path):
    root, doc, _ = corpus
    with pytest.raises(PermissionError):
        dataset.load_split(root / "data", "sealed")
    with pytest.raises(sealed.SealedRefused):
        sealed.open(root / "data", manifests=root / "manifests", log=tmp_path / "log.jsonl")
    with pytest.raises(sealed.SealedRefused, match="why"):
        sealed.open(root / "data", final=True, manifests=root / "manifests", log=tmp_path / "log.jsonl")
    assert not (tmp_path / "log.jsonl").exists()
    t = sealed.open(root / "data", final=True, reason="test", manifests=root / "manifests", log=tmp_path / "log.jsonl")
    assert t.num_rows == doc["splits"]["sealed"]["examples"]
    sealed.open(root / "data", final=True, reason="again", manifests=root / "manifests", log=tmp_path / "log.jsonl")
    log = sealed.accesses(tmp_path / "log.jsonl")
    assert [e["access_number"] for e in log] == [1, 2] and log[1]["reason"] == "again"


def test_sealed_refuses_a_swapped_file(corpus, tmp_path):
    root, _, _ = corpus
    m = tmp_path / "m"
    shutil.copytree(root / "manifests", m)
    (m / "sealed.sha256").write_text("f" * 64 + "\n")
    with pytest.raises(sealed.SealedRefused, match="changed"):
        sealed.open(root / "data", final=True, reason="x", manifests=m, log=tmp_path / "log.jsonl")


def test_nothing_but_the_door_reads_the_sealed_file():
    readers = [p.name for p in Path("src/filing_extract").glob("*.py") if '"sealed.parquet"' in p.read_text()]
    assert sorted(readers) == ["dataset.py", "sealed.py"]  # dataset writes it; sealed reads it


# --- what reads the manifests ---------------------------------------------------------------

def test_power_and_card_run_on_the_manifests(corpus):
    root, doc, _ = corpus
    rows = pq.read_table(root / "manifests" / "examples.parquet").to_pylist()
    result = power.analyse(rows)
    assert result["splits"]["test_entity"]["all"]["clusters"] == 2
    # Each form gets its own power line: the evaluation splits are mostly 10-Qs.
    te = result["splits"]["test_entity"]
    assert te["10-K"]["examples"] + te["10-Q"]["examples"] == te["all"]["examples"]
    assert doc["splits"]["test_entity"]["examples_by_form"] == {"10-K": te["10-K"]["examples"],
                                                                "10-Q": te["10-Q"]["examples"]}
    uni = json.loads((root / "universe.json").read_text())
    con = json.loads((root / "concepts.json").read_text())
    text = card.render(CONFIG, uni, con, doc, result, None)
    assert "test_entity" in text and doc["splits"]["sealed"]["sha256"] in text
    assert "| test_entity, 10-K |" in text
    assert card.example_fact(con).startswith('{"concept":"us-gaap:Revenues"')  # always a listed concept


def test_the_card_names_a_company_without_a_listing_name_by_its_cik():
    # Exxon Mobil (34088): forced into train, but the SEC's ticker list gives XOM to its successor.
    assert card.company_label({"cik": 65984, "name": "ENTERGY CORP /DE/"}) == "ENTERGY CORP /DE/ (65984)"
    assert card.company_label({"cik": 34088, "name": None, "forced": True}) == "CIK 34088 (a Phase 1 pilot company)"
    assert card.company_label({"cik": 7, "name": None, "forced": False}) == "CIK 7"
