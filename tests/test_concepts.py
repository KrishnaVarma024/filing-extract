import itertools

from filing_extract import concepts
from filing_extract.config import DatasetConfig
from synth import fact, passage

CONFIG = DatasetConfig.load("configs/dataset.json")


def _cik(group: str, skip: int = 0) -> int:
    found = (c for c in range(100, 10**6) if c not in CONFIG.force_train and CONFIG.group(c) == group)
    return next(itertools.islice(found, skip, None))


def p(cik, concept, filed="2025-03-01", n=1, location="text"):
    text = "Amount was $5.0 million. " * n
    return passage(text, [fact(text, "5.0", concept, "5000000", at=i * 25) for i in range(n)], cik=cik, filed=filed,
                   location=location)


def test_breadth_beats_frequency():
    rows = [p(1, "us-gaap:Narrow", n=50)] + [p(c, "us-gaap:Broad") for c in (1, 2, 3)]
    ranked = concepts.rank(rows, {"us-gaap"})
    assert [r["concept"] for r in ranked] == ["us-gaap:Broad", "us-gaap:Narrow"]
    assert ranked[1] == {"concept": "us-gaap:Narrow", "companies": 1, "facts": 50}


def test_extensions_other_namespaces_and_tables_do_not_count():
    rows = [p(1, "abc:Custom"), p(1, "srt:Thing"), p(1, "us-gaap:InTable", location="table"), p(1, "us-gaap:Ok")]
    assert [r["concept"] for r in concepts.rank(rows, {"us-gaap", "dei"})] == ["us-gaap:Ok"]


def test_concepts_never_see_a_company_outside_training():
    train = [_cik("train", i) for i in range(3)]
    held_out = [_cik(g, i) for g in ("dev", "test_entity", "sealed") for i in range(5)]
    groups = {c: CONFIG.group(c) for c in train + held_out}
    rows = [p(c, "us-gaap:Everywhere") for c in train]
    # Planted: a concept every held-out company states, at their own dates. It must not be chosen.
    rows += [p(c, "us-gaap:OnlyInTest", filed="2025-03-01" if CONFIG.group(c) != "sealed" else "2026-11-01")
             for c in held_out]
    # And training companies' own later (test_time) filings must not count either.
    rows += [p(c, "us-gaap:OnlyLater", filed="2026-06-01") for c in train]
    chosen = concepts.select(concepts.train_rows(rows, CONFIG, groups), CONFIG)
    assert [c["concept"] for c in chosen["concepts"]] == ["us-gaap:Everywhere"]
    assert chosen["input"] == {"passages": 3, "companies": 3, "filings": 3}
