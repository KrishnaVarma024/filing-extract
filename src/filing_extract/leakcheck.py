"""Check the committed manifests for every way information could cross a split boundary.

    uv run filing-extract leakcheck

Runs on the committed files alone (data/manifests/, configs/), so CI can run it on every pull
request without the filings. Each check names the examples or companies that broke it:

    provenance     the manifests were built from the committed config, universe and concepts
    rules          every example sits in the split its company's group and filing date give it
    companies      no company appears in two of {train + test_time}, dev, test_entity, sealed;
                   every test_time company also has train examples (test_time is about known ones)
    inspected      no company read by hand in Phase 1 appears in an evaluation split
    dates          every split's dates lie in its window, and test_time starts after the latest
                   candidate base model was released
    exact copies   no example content (text and target) appears in two splits
    near copies    no two examples in different splits have SimHashes within the configured
                   distance: a second detector, independent of the MinHash clustering that built
                   the splits
    hashes         each split's SHA-256 recomputes from the manifest rows, and the sealed hash
                   matches data/manifests/sealed.sha256

An empty list means the splits are leak-free by every test we know how to run. It cannot prove
the absence of leaks no check looks for; the design doc lists those.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from . import neardup
from .config import EVAL_SPLITS, DatasetConfig
from .dataset import SPLITS, file_sha256, split_hash

FAMILIES = {"train": "train", "test_time": "train", "dev": "dev", "test_entity": "test_entity", "sealed": "sealed"}


def _sample(items, n: int = 5) -> str:
    items = sorted(items)
    return ", ".join(map(str, items[:n])) + (f" and {len(items) - n} more" if len(items) > n else "")


def check(manifests: str | Path = "data/manifests", config: str | Path = "configs/dataset.json",
          universe: str | Path = "configs/universe.json", concepts: str | Path = "configs/concepts.json") -> list[str]:
    manifests = Path(manifests)
    cfg = DatasetConfig.load(config)
    doc = json.loads((manifests / "splits.json").read_text())
    rows = pq.read_table(manifests / "examples.parquet").to_pylist()
    problems: list[str] = [f"config: {p}" for p in cfg.check()]

    # provenance
    if doc["config_sha256"] != cfg.sha256:
        problems.append(f"provenance: splits.json was built with a different {config}")
    for name, path in (("universe", universe), ("concepts", concepts)):
        if doc[f"{name}_sha256"] != file_sha256(path):
            problems.append(f"provenance: splits.json was built with a different {path}")
    if json.loads(Path(concepts).read_text()).get("universe_sha256") != file_sha256(universe):
        problems.append(f"provenance: {concepts} was chosen from a different {universe}")
    uni = json.loads(Path(universe).read_text())
    groups = {int(c["cik"]): c["group"] for c in uni["companies"]}

    # rules
    ids = [r["example_id"] for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("rules: duplicate example ids")
    wrong = [r["example_id"] for r in rows if r["split"] not in SPLITS
             or cfg.split_of(r["cik"], r["filing_date"]) != r["split"]]
    if wrong:
        problems.append(f"rules: {len(wrong)} examples are not in the split their company and date give: {_sample(wrong)}")
    off = {r["cik"] for r in rows if groups.get(r["cik"]) != FAMILIES.get(r["split"])}
    if off:
        problems.append(f"rules: companies whose universe group disagrees with their split: {_sample(off)}")
    forms = {r.get("form") for r in rows}
    if not forms <= cfg.forms:
        problems.append(f"rules: forms the config doesn't fetch (or no form column): {sorted(map(str, forms - cfg.forms))}")

    # companies
    by_family: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        by_family[FAMILIES.get(r["split"], r["split"])].add(r["cik"])
    fams = sorted(by_family)
    for i, a in enumerate(fams):
        for b in fams[i + 1:]:
            shared = by_family[a] & by_family[b]
            if shared:
                problems.append(f"companies: {len(shared)} companies in both {a} and {b}: {_sample(shared)}")
    family_of = {r["cik"]: FAMILIES.get(r["split"], r["split"]) for r in rows}
    for related in cfg.related_families:
        seen = sorted({family_of[c] for c in related if c in family_of})
        if len(seen) > 1:
            problems.append(f"companies: related companies {related} appear in {', '.join(seen)}")

    unknown = ({r["cik"] for r in rows if r["split"] == "test_time"}
               - {r["cik"] for r in rows if r["split"] == "train"})
    if unknown:
        problems.append(f"companies: {len(unknown)} test_time companies have no train examples: {_sample(unknown)}")

    # inspected
    seen = {r["cik"] for r in rows if r["split"] in EVAL_SPLITS} & cfg.exclude_from_evaluation
    if seen:
        problems.append(f"inspected: hand-inspected companies in an evaluation split: {_sample(seen)}")

    # dates
    window_of = {"train": "history", "dev": "history", "test_entity": "history", "test_time": "test_time",
                 "sealed": "sealed"}
    for s in SPLITS:
        lo, hi = cfg.windows[window_of[s]]
        out = [r["example_id"] for r in rows if r["split"] == s and not lo <= r["filing_date"] <= hi]
        if out:
            problems.append(f"dates: {len(out)} {s} examples outside {lo}..{hi}: {_sample(out)}")
    if not doc["latest_candidate_model_release"] < cfg.windows["test_time"][0]:
        problems.append("dates: test_time does not start after the latest candidate model's release")

    # exact copies
    where: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        where[r["content_sha"]].add(r["split"])
    crossing = [h for h, s in where.items() if len(s) > 1]
    if crossing:
        problems.append(f"exact copies: {len(crossing)} contents appear in more than one split: {_sample(crossing)}")

    # near copies
    distance = cfg.raw["near_duplicates"]["simhash_max_distance"]
    pairs = neardup.simhash_pairs([r["simhash"] for r in rows], distance, groups=[r["split"] for r in rows])
    if pairs:
        shown = [f"{rows[a]['example_id']} ({rows[a]['split']}) ~ {rows[b]['example_id']} ({rows[b]['split']})"
                 for a, b in sorted(pairs)]
        problems.append(f"near copies: {len(pairs)} SimHash pairs within {distance} bits across splits: {_sample(shown, 3)}")

    # hashes
    for s in SPLITS:
        mine = [r for r in rows if r["split"] == s]
        expected = doc["splits"][s]
        if len(mine) != expected["examples"]:
            problems.append(f"hashes: {s} has {len(mine)} rows in the manifest but splits.json says {expected['examples']}")
        if split_hash(mine) != expected["sha256"]:
            problems.append(f"hashes: {s} does not hash to the value in splits.json")
    sealed = (manifests / "sealed.sha256").read_text().strip()
    if sealed != doc["splits"]["sealed"]["sha256"]:
        problems.append("hashes: sealed.sha256 differs from the sealed hash in splits.json")
    return problems


def main(args) -> int:
    problems = check(args.manifests, args.config, args.universe, args.concepts)
    for p in problems:
        print(f"LEAK {p}")
    if not problems:
        doc = json.loads((Path(args.manifests) / "splits.json").read_text())
        n = sum(d["examples"] for d in doc["splits"].values())
        print(f"no leaks: {n:,} examples in {len(doc['splits'])} splits pass every check")
    return 1 if problems else 0
