import json
from collections import Counter

import httpx
import pytest

from filing_extract import universe
from filing_extract.config import DatasetConfig
from filing_extract.ratelimit import TokenBucket
from filing_extract import edgar

CONFIG = DatasetConfig.load("configs/dataset.json")


def test_the_committed_config_is_consistent():
    assert CONFIG.check() == []


def test_test_time_starts_after_every_candidate_model_was_released():
    assert CONFIG.latest_model_release() < CONFIG.windows["test_time"][0]


def test_groups_are_a_pure_function_of_the_cik():
    assert CONFIG.group(12345) == CONFIG.group(12345)
    counts = Counter(CONFIG.group(c) for c in range(1, 20001))
    for name, fraction in zip(CONFIG.raw["groups"]["order"], CONFIG.raw["groups"]["fractions"]):
        assert abs(counts[name] / 20000 - fraction) < 0.02, name


def test_pilot_companies_are_forced_into_train():
    assert all(CONFIG.group(c) == "train" for c in CONFIG.force_train)
    assert CONFIG.exclude_from_evaluation <= CONFIG.force_train


@pytest.mark.parametrize("change, problem", [
    ({"windows": {"history": ["2024-01-01", "2026-05-01"], "test_time": ["2026-04-15", "2026-09-30"],
                  "sealed": ["2026-10-01", "2026-12-11"]}}, "history window must end"),
    ({"candidate_models": [{"name": "late", "released": "2026-06-01"}]}, "pretraining"),
    ({"groups": {**CONFIG.raw["groups"], "fractions": [0.5, 0.5, 0.5, 0.5]}}, "sum to 1"),
])
def test_config_check_names_each_inconsistency(change, problem):
    cfg = DatasetConfig({**CONFIG.raw, **change}, "x")
    assert any(problem in p for p in cfg.check())


def test_split_of_follows_group_and_window():
    cik = next(c for c in range(1, 10**6) if CONFIG.group(c) == "train" and c not in CONFIG.force_train)
    assert CONFIG.split_of(cik, "2025-03-01") == "train"
    assert CONFIG.split_of(cik, "2026-05-01") == "test_time"
    assert CONFIG.split_of(cik, "2026-02-01") is None  # the gap between history and test_time
    assert CONFIG.split_of(cik, "2026-11-01") is None  # train companies have no sealed window
    sealed = next(c for c in range(1, 10**6) if CONFIG.group(c) == "sealed")
    assert CONFIG.split_of(sealed, "2025-03-01") is None
    assert CONFIG.split_of(sealed, "2026-11-01") == "sealed"


def test_keep_filings_takes_the_most_recent_per_window_and_form():
    # A calendar-year company: its 10-K for 2024 is filed in February 2025, then three 10-Qs.
    filings = [("2024-11-01", "a", "10-Q"), ("2025-02-20", "k", "10-K"), ("2025-05-01", "b", "10-Q"),
               ("2025-08-01", "c", "10-Q"), ("2025-11-01", "d", "10-Q"), ("2026-05-01", "e", "10-Q")]
    for group in ("test_entity", "dev"):
        cik = next(c for c in range(1, 10**6) if CONFIG.group(c) == group)
        # The newest 10-K and the newest two 10-Qs in history; nothing outside it. With a plain cap of
        # 2 this was {"c", "d"}: no 10-K at all, which is how the held-out splits became 90% 10-Q.
        assert CONFIG.keep_filings(cik, filings) == {"k", "c", "d"}
    train = next(c for c in range(1, 10**6) if CONFIG.group(c) == "train")
    filings.append(("2025-12-01", "f", "10-Q"))
    assert CONFIG.keep_filings(train, filings) == {"b", "c", "d", "f", "e"}  # newest 4 in history, all of test_time


def test_a_company_without_a_10k_in_the_window_keeps_its_10qs():
    cik = next(c for c in range(1, 10**6) if CONFIG.group(c) == "test_entity")
    filings = [("2025-05-01", "b", "10-Q"), ("2025-08-01", "c", "10-Q"), ("2025-11-01", "d", "10-Q")]
    assert CONFIG.keep_filings(cik, filings) == {"c", "d"}


def test_the_universe_hash_ignores_settings_the_universe_does_not_use():
    raw = json.loads(json.dumps(CONFIG.raw))
    raw["max_filings"]["history"]["test_entity"] = 3
    raw["near_duplicates"]["threshold"] = 0.7
    assert DatasetConfig(raw, "x").selection_sha256() == CONFIG.selection_sha256()
    raw["seed"] = "another seed"  # moves every company's group
    assert DatasetConfig(raw, "x").selection_sha256() != CONFIG.selection_sha256()


def test_a_related_company_is_scored_only_in_its_familys_earliest_group():
    # The committed families: Entergy New Orleans (train) and Entergy Corp (sealed); Exxon Mobil
    # (a pilot, so train) and ExxonMobil Holdings (sealed).
    assert not CONFIG.scored_elsewhere(71508) and CONFIG.scored_elsewhere(65984)
    assert not CONFIG.scored_elsewhere(34088) and CONFIG.scored_elsewhere(2115436)
    assert not CONFIG.scored_elsewhere(320193)  # in no family
    raw = json.loads(json.dumps(CONFIG.raw))
    raw["related_companies"]["families"].append([65984, 1])  # Entergy Corp in two families
    assert any("related_companies" in p for p in DatasetConfig(raw, "x").check())


def test_a_cap_on_a_form_that_is_not_fetched_is_a_config_problem():
    raw = json.loads(json.dumps(CONFIG.raw))
    raw["max_filings"]["history"]["dev"] = {"10-K": 1, "20-F": 2}
    assert any("not fetched" in p for p in DatasetConfig(raw, "x").check())


# --- the universe walk, against a fake EDGAR ---------------------------------------------------

def _sub(cik, entity="operating", sic="3571", dates=("2025-05-01", "2025-08-01", "2026-05-01", "2026-11-02")):
    n = len(dates)
    return {"name": f"Co {cik}", "tickers": [f"T{cik}"], "entityType": entity, "sic": sic, "sicDescription": "x",
            "filings": {"files": [], "recent": {
                "accessionNumber": [f"{cik:010d}-26-{i:06d}" for i in range(n)], "filingDate": list(dates),
                "reportDate": [""] * n, "form": ["10-Q"] * n, "primaryDocument": ["d.htm"] * n,
                "isInlineXBRL": [1] * n}}}


def fake(ciks, special=None, seen=None):
    special = special or {}
    tickers = {"fields": ["cik", "name", "ticker", "exchange"],
               "data": [[c, f"Co {c}", f"T{c}", "OTC" if c % 50 == 0 else "Nasdaq"] for c in ciks]}

    def handler(request):
        path = request.url.path
        if seen is not None:
            seen.append(path)
        if path == universe.TICKERS_PATH:
            return httpx.Response(200, content=json.dumps(tickers).encode())
        cik = int(path.rsplit("CIK", 1)[1].split(".")[0])
        if cik in special.get("missing", ()):
            return httpx.Response(404)
        return httpx.Response(200, json=_sub(cik, **special.get(cik, {})))

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return edgar.Client(http=http, bucket=TokenBucket(10000), sleep=lambda s: None)


def small_config():
    # No forced companies, so the walk is only the sampled ones.
    raw = {**CONFIG.raw, "groups": {**CONFIG.raw["groups"], "force_train": []},
           "exclude_from_evaluation": {"ciks": [], "reason": ""}}
    return DatasetConfig(raw, "test")


CIKS = list(range(1, 301))


def test_universe_is_deterministic_and_accepts_only_qualifying_companies():
    special = {7: {"entity": "other"}, 8: {"sic": "6770"}, "missing": {9}}
    a = universe.select(fake(CIKS, special), small_config(), 40, today="2026-12-14", log=lambda m: None)
    b = universe.select(fake(CIKS, special), small_config(), 40, today="2026-12-14", log=lambda m: None)
    assert a == b
    chosen = {c["cik"] for c in a["companies"]}
    assert len(chosen) == 40
    assert not chosen & {7, 8, 9} and not any(c % 50 == 0 for c in chosen)  # OTC is not on the exchanges
    cfg = small_config()
    assert all(c["group"] == cfg.group(c["cik"]) for c in a["companies"])
    ranks = [c["rank"] for c in a["companies"]]
    assert ranks == sorted(ranks)


def test_a_bigger_universe_extends_the_smaller_one():
    cfg = small_config()
    small = universe.select(fake(CIKS), cfg, 30, today="2026-12-14", log=lambda m: None)
    seen = []
    big = universe.select(fake(CIKS, seen=seen), cfg, 60, previous=small, today="2026-12-14", log=lambda m: None)
    assert big["companies"][:30] == small["companies"]  # nobody moved or dropped out
    assert len(big["companies"]) == 60
    # Companies examined before are not asked about again.
    asked = {int(p.rsplit("CIK", 1)[1].split(".")[0]) for p in seen if "CIK" in p}
    assert not asked & {c["cik"] for c in small["companies"]}


def test_a_company_without_filings_in_its_groups_windows_is_rejected():
    cfg = small_config()
    sealed = next(c for c in CIKS if cfg.group(c) == "sealed")
    special = {sealed: {"dates": ("2025-05-01", "2026-05-01")}}  # nothing on or after 2026-10-01
    u = universe.select(fake(CIKS, special), cfg, 299, today="2026-12-14", log=lambda m: None)
    assert u["rejected"][str(sealed)]["reason"] == "no_filings_in_windows"


def test_fetch_reads_the_universe_with_each_groups_windows(tmp_path):
    from filing_extract import fetch

    cfg = small_config()
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(cfg.raw))
    real = DatasetConfig.load(path)
    sealed = next(c for c in CIKS if real.group(c) == "sealed")
    train = next(c for c in CIKS if real.group(c) == "train")
    uni = {"selection_sha256": real.selection_sha256(), "companies": [{"cik": sealed, "ticker": "S"}, {"cik": train, "ticker": "T"}]}
    (tmp_path / "u.json").write_text(json.dumps(uni))
    sel = fetch.load_universe(tmp_path / "u.json", path)
    assert sel["windows"][sealed] == [real.windows["sealed"]]
    assert sel["windows"][train] == [real.windows["history"], real.windows["test_time"]]
    (tmp_path / "u.json").write_text(json.dumps({**uni, "selection_sha256": "other"}))
    with pytest.raises(SystemExit, match="different"):
        fetch.load_universe(tmp_path / "u.json", path)
