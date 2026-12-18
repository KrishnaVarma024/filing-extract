"""Build the frozen splits: examples, near-duplicate clusters, split assignment, manifests.

    uv run filing-extract dataset

Inputs: the per-filing passages from `build`, configs/dataset.json, configs/universe.json and
configs/concepts.json. Outputs:

    data/processed/dataset/<split>.parquet   train, dev, test_entity, test_time   (not in git)
    data/processed/sealed/sealed.parquet     the sealed split, read only by sealed.open  (not in git)
    data/manifests/examples.parquet          one row per example: id, split, company, filing, form,
                                             date, content hash, SimHash, number of target facts.
                                             No text, no answers.   (in git)
    data/manifests/splits.json               per split: counts, companies, dates, a SHA-256 over
                                             its sorted ids and content hashes; what was dropped (in git)
    data/manifests/sealed.sha256             the sealed split's hash, alone, so a swap is a diff (in git)

How a passage reaches a split, in order:

    1. Its company is in the universe, and its filing is one its group uses (window and cap).
    2. A company inspected by hand in Phase 1 may train but is never scored: its evaluation
       passages are dropped. So are those of a company related to one in an earlier group (the
       config's related_companies: the same combined filing, or a successor). Before anything,
       `related_suspects` looks for unlisted relations in the store's index and stops the build.
    3. examples.make turns it into an example, or drops it with a reason.
    3b. test_time measures known companies' later filings, so a training-group company with nothing
       in train (one that first filed in 2026, say) can't be in it: its test_time passages are
       dropped. Checked again after step 5, in case de-duplication emptied a company's train side.
    4. Near-duplicates (MinHash/LSH at the configured Jaccard, joined with SimHash pairs) form
       clusters. A cluster that spans splits goes wholly to the most protected one in `priority`
       (sealed first, train last): its copies elsewhere are dropped, so the training side gives way
       and evaluation keeps its natural distribution.
    5. Inside a split, one example per cluster is kept (the earliest filed): copies add no evidence.

Every drop is counted under its reason in splits.json. The output is deterministic.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import examples as ex
from . import neardup
from .config import EVAL_SPLITS, DatasetConfig

SPLITS = ("train", "dev", "test_entity", "test_time", "sealed")
PASSAGE_LEVEL = {"too_long", "label_mismatch", "conflicting_values"}
MANIFEST_COLUMNS = ("example_id", "split", "cik", "accession", "form", "filing_date", "content_sha", "simhash",
                    "n_target")


def split_hash(rows: list[dict]) -> str:
    """SHA-256 over the split's sorted "example_id content_sha" lines: changes if any example does."""
    lines = sorted(f"{r['example_id']} {r['content_sha']}\n" for r in rows)
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidates(passages: list[dict], cfg: DatasetConfig, groups: dict[int, str], concepts: set[str],
               max_chars: int = ex.MAX_CHARS, fetched: list[dict] | None = None) -> tuple[list[dict], Counter, Counter]:
    """Steps 1 to 3: (examples with their split, passages dropped by reason, facts dropped by reason).

    `fetched` is the store's index. The per-window filing cap counts every fetched filing, as fetch
    did, including one with no prose passages; without the index, the passages' filings stand in.
    """
    filings: dict[int, set[tuple[str, str]]] = defaultdict(set)
    for r in fetched if fetched is not None else passages:
        filings[int(r["cik"])].add((r["filing_date"], r["accession"], r["form"]))
    keep = {cik: cfg.keep_filings(cik, sorted(f)) for cik, f in filings.items() if cik in groups}
    out, dropped, facts_dropped = [], Counter(), Counter()
    for r in passages:
        cik = int(r["cik"])
        if cik not in groups:
            dropped["not_in_universe"] += 1
            continue
        if r["accession"] not in keep[cik]:
            dropped["outside_windows_or_cap"] += 1
            continue
        split = cfg.split_of(cik, r["filing_date"])
        if split in EVAL_SPLITS and cik in cfg.exclude_from_evaluation:
            dropped["inspected_in_phase1"] += 1
            continue
        if split != "train" and cfg.scored_elsewhere(cik):
            dropped["related_to_a_company_in_an_earlier_group"] += 1
            continue
        example, counts = ex.make(r, concepts, max_chars)
        for k, v in counts.items():
            (dropped if k in PASSAGE_LEVEL else facts_dropped)[k] += v
        if example:
            example["split"] = split
            out.append(example)
    out.sort(key=lambda e: e["example_id"])
    return out, dropped, facts_dropped


def related_suspects(fetched: list[dict], groups: dict[int, str], cfg: DatasetConfig) -> list[list[int]]:
    """Pairs of companies in different groups whose filings say they are related, not yet listed
    in the config (as a family, or as reviewed and unrelated). Two signs, both from the store's index:

    - one company's filing was filed by the other: the accession number starts with the filer's
      CIK (0000065984-25-000012 is Entergy Corp's combined 10-K, filed for Entergy New Orleans too);
    - their documents share a name stem that at most three companies use (xom-20260930.htm: Exxon
      Mobil, and the holding company that succeeded it in 2026). Filing agents' templates (tmb-)
      are shared by many companies and don't count.
    """
    pairs: set[tuple[int, int]] = set()
    stems: dict[str, set[int]] = defaultdict(set)
    for r in fetched:
        cik = int(r["cik"])
        filer = int(r["accession"][:10])
        if filer != cik and filer in groups:
            pairs.add((min(cik, filer), max(cik, filer)))
        m = re.match(r"([a-z][a-z0-9]*)-\d{8}", r.get("primary_document") or "")
        if m:
            stems[m.group(1)].add(cik)
    for ciks in stems.values():
        if 2 <= len(ciks) <= 3:
            ordered = sorted(ciks)
            pairs.update((a, b) for i, a in enumerate(ordered) for b in ordered[i + 1:])
    known = {tuple(sorted(p)) for p in cfg.reviewed_unrelated}
    for family in cfg.related_families:
        known.update((a, b) for a in family for b in family if a < b)
    return [list(p) for p in sorted(pairs)
            if p not in known and p[0] in groups and p[1] in groups and groups[p[0]] != groups[p[1]]]


def drop_unknown_test_time(examples: list[dict]) -> tuple[list[dict], int]:
    """Drop test_time examples of companies with no train example: those companies aren't known."""
    known = {e["cik"] for e in examples if e["split"] == "train"}
    kept = [e for e in examples if e["split"] != "test_time" or e["cik"] in known]
    return kept, len(examples) - len(kept)


def resolve(examples: list[dict], cfg: DatasetConfig) -> tuple[list[dict], Counter, dict]:
    """Steps 4 and 5: cluster near-duplicates, give each cluster one split and one example."""
    nd = cfg.raw["near_duplicates"]
    texts = [e["text"] for e in examples]
    sigs = neardup.signatures(texts, nd["shingle_words"], nd["num_perm"])
    uf = neardup.UnionFind(len(examples))
    minhash_links = neardup.similar_pairs(sigs, nd["bands"], nd["rows"], nd["threshold"])
    for a, b in minhash_links:
        uf.union(a, b)
    hashes = [neardup.simhash(t) for t in texts]
    simhash_links = neardup.simhash_pairs(hashes, nd["simhash_max_distance"])
    for a, b in simhash_links:
        uf.union(a, b)
    for e, h in zip(examples, hashes):
        e["simhash"] = h

    clusters: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(uf.labels()):
        clusters[label].append(i)
    priority = cfg.priority
    kept, dropped = [], Counter()
    multi = spanning = 0
    for idxs in clusters.values():
        splits = {examples[i]["split"] for i in idxs}
        multi += len(idxs) > 1
        spanning += len(splits) > 1
        winner = min(splits, key=priority.index)
        for i in idxs:
            if examples[i]["split"] != winner:
                dropped[f"near_duplicate:{examples[i]['split']}->{winner}"] += 1
        same = sorted((i for i in idxs if examples[i]["split"] == winner),
                      key=lambda i: (examples[i]["filing_date"], examples[i]["example_id"]))
        kept.append(same[0])
        if len(same) > 1:
            dropped[f"repeat_within:{winner}"] += len(same) - 1
    kept.sort()
    stats = {"minhash_links": len(minhash_links), "simhash_links": len(simhash_links),
             "clusters_with_copies": multi, "clusters_spanning_splits": spanning}
    out = [examples[i] for i in kept]
    flag_seen_templates(out, cfg)
    return out, dropped, stats


def flag_seen_templates(examples: list[dict], cfg: DatasetConfig, per_bucket: int = 5) -> None:
    """Mark evaluation examples whose template (numbers masked) is a near-copy of a training example.

    Not a leak: a new quarter's figures in last quarter's sentence is what deployment looks like.
    But the score on such passages can differ from the score on new wording, so Phase 3 reports both.
    """
    nd = cfg.raw["near_duplicates"]
    sigs = neardup.signatures([e["text"] for e in examples], nd["shingle_words"], nd["num_perm"], masked=True)
    for e in examples:
        e["template_seen_in_train"] = False
    for members in neardup.lsh_buckets(sigs, nd["bands"], nd["rows"]).values():
        train = [i for i in members if examples[i]["split"] == "train"][:per_bucket]
        if not train:
            continue
        for i in members:
            e = examples[i]
            if e["split"] != "train" and not e["template_seen_in_train"]:
                e["template_seen_in_train"] = any(
                    neardup.estimated_jaccard(sigs[i], sigs[t]) >= nd["threshold"] for t in train)


def _write(rows: list[dict], path: Path, columns: tuple[str, ...] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns) if columns else (list(rows[0]) if rows else ["example_id"])
    arrays = {}
    for c in names:
        values = [r[c] for r in rows]
        # SimHashes use all 64 bits; as signed integers half of them would overflow.
        arrays[c] = pa.array(values, type=pa.uint64()) if c == "simhash" else pa.array(values)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.table(arrays), tmp, compression="zstd")
    tmp.replace(path)


def summary(rows: list[dict]) -> dict:
    return {
        "examples": len(rows),
        "positives": sum(r["n_target"] > 0 for r in rows),
        "target_facts": sum(r["n_target"] for r in rows),
        "companies": len({r["cik"] for r in rows}),
        "filings": len({r["accession"] for r in rows}),
        "examples_by_form": dict(sorted(Counter(r["form"] for r in rows).items())),
        "first_filed": min((r["filing_date"] for r in rows), default=None),
        "last_filed": max((r["filing_date"] for r in rows), default=None),
        "template_seen_in_train": sum(bool(r.get("template_seen_in_train")) for r in rows),
        "sha256": split_hash(rows),
    }


def label_quality(rows: list[dict]) -> dict:
    """Automatic signs of label noise in one split, from the examples alone."""
    checks: Counter = Counter()
    dims = 0
    for r in rows:
        for e in json.loads(r["evidence"]):
            checks[e["scale_check"]] += 1
        dims += sum(bool(f["dims"]) for f in json.loads(r["target"]))
    pos = [r for r in rows if r["n_target"]]
    neg = [r for r in rows if not r["n_target"]]
    return {
        "target_fact_scale_checks": dict(sorted(checks.items())),
        "target_facts_with_dims": dims,
        "positives_with_unstated_scale": sum(r["has_unstated"] for r in pos),
        "positives_with_untagged_amounts": sum(r["untagged_amounts"] > 0 for r in pos),
        "negatives_with_untagged_amounts": sum(r["untagged_amounts"] > 0 for r in neg),
    }


def run(data_dir: str | Path, cfg_path: str | Path, universe_path: str | Path, concepts_path: str | Path,
        manifests: str | Path = "data/manifests", log=print) -> dict:
    from .build import read_table

    cfg = DatasetConfig.load(cfg_path)
    uni = json.loads(Path(universe_path).read_text())
    con = json.loads(Path(concepts_path).read_text())
    if not cfg.made_this_universe(uni):
        raise SystemExit(f"{universe_path} was made with different selection settings in {cfg_path}: "
                         "rerun `filing-extract universe`")
    if con["config_sha256"] != cfg.sha256:
        raise SystemExit(f"{concepts_path} was made with a different {cfg_path}: run `filing-extract concepts` again")
    if con.get("universe_sha256") != file_sha256(universe_path):
        raise SystemExit(f"{concepts_path} was chosen from a different {universe_path}: run `filing-extract concepts` "
                         "again, so the concept list comes from this universe's training companies")
    groups = {int(c["cik"]): c["group"] for c in uni["companies"]}
    concepts = {c["concept"] for c in con["concepts"]}

    data_dir = Path(data_dir)
    passages = read_table(data_dir / "processed" / "passages").to_pylist()
    log(f"{len(passages):,} prose passages")
    from .store import Store

    store = Store(data_dir / "raw")
    try:
        fetched = store.rows()
    finally:
        store.close()
    suspects = related_suspects(fetched, groups, cfg)
    if suspects:
        raise SystemExit(f"companies in different groups look related: {suspects}. Read their filings; then list "
                         f"each pair in {cfg_path} under related_companies, as a family or as reviewed_unrelated")
    found, dropped, facts_dropped = candidates(passages, cfg, groups, concepts, fetched=fetched or None)
    found, unknown = drop_unknown_test_time(found)
    log(f"{len(found):,} candidate examples; clustering near-duplicates")
    kept, nd_dropped, nd_stats = resolve(found, cfg)
    dropped.update(nd_dropped)
    kept, emptied = drop_unknown_test_time(kept)
    if unknown + emptied:
        dropped["test_time_company_not_in_train"] = unknown + emptied

    by_split = {s: [r for r in kept if r["split"] == s] for s in SPLITS}
    out = data_dir / "processed"
    for s in SPLITS:
        if s == "sealed":
            _write(by_split[s], out / "sealed" / "sealed.parquet")
        else:
            _write(by_split[s], out / "dataset" / f"{s}.parquet")
    manifests = Path(manifests)
    _write(kept, manifests / "examples.parquet", MANIFEST_COLUMNS)

    doc = {
        "version": cfg.raw["version"],
        "description": "Generated by `filing-extract dataset`. Do not edit by hand.",
        "config_sha256": cfg.sha256,
        "universe_sha256": file_sha256(universe_path),
        "concepts_sha256": file_sha256(concepts_path),
        "windows": cfg.raw["windows"],
        "latest_candidate_model_release": cfg.latest_model_release(),
        "priority": cfg.priority,
        "related_families": cfg.related_families,
        "splits": {s: summary(by_split[s]) for s in SPLITS},
        # Not for sealed: what is in it stays unread until the end, even in aggregate.
        "label_quality": {s: label_quality(by_split[s]) for s in SPLITS if s != "sealed"},
        "dropped_passages": dict(sorted(dropped.items())),
        "dropped_target_facts": dict(sorted(facts_dropped.items())),
        "near_duplicates": nd_stats,
        "input": {"passages": len(passages), "candidate_examples": len(found)},
    }
    (manifests / "splits.json").write_text(json.dumps(doc, indent=1) + "\n")
    (manifests / "sealed.sha256").write_text(doc["splits"]["sealed"]["sha256"] + "\n")
    return doc


def load_split(data_dir: str | Path, name: str) -> pa.Table:
    """Any split but sealed. The sealed split has one door: sealed.open, which logs who came in."""
    if name == "sealed":
        raise PermissionError("the sealed split is opened only through filing_extract.sealed.open(final=True)")
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; choose from {', '.join(s for s in SPLITS if s != 'sealed')}")
    return pq.read_table(Path(data_dir) / "processed" / "dataset" / f"{name}.parquet")


def main(args) -> int:
    doc = run(args.data_dir, args.config, args.universe, args.concepts, args.manifests)
    for s, d in doc["splits"].items():
        print(f"{s:12} {d['examples']:7,} examples ({d['positives']:,} with facts) from {d['companies']:4} companies, "
              f"{d['filings']:5,} filings, {d['first_filed']} .. {d['last_filed']}")
    print(f"dropped: {doc['dropped_passages']}")
    print(f"sealed sha256 {doc['splits']['sealed']['sha256']}")
    return 0
