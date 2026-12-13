"""The label-noise audit: how often is the gold label, the company's own tag, actually right?

    uv run filing-extract audit sample     write a sample of examples for a person to check
    uv run filing-extract audit score      score the filled-in sheet

The labels come free from the filings, which is the point of this project, and also the risk: a
company that tags "$94.0 billion" as millions, or tags last year's figure with this year's
period, hands us a wrong answer key, and every model is then scored against it. The dataset build
already drops what it can detect automatically (a magnitude word that contradicts the tag) and
counts the warning signs (no magnitude word at all, untagged amounts). What no rule can detect
needs a person: is this the right concept, period and value for these words?

The sample comes from train and dev only. Checking labels is not tuning a model, but the test sets
stay unread anyway; the audit estimates the noise of the labelling process, which is the same
process for every split. It is stratified: examples with facts (is each fact right? is one
missing?) and examples without (is a listed fact there that nobody tagged?), with the share of
each stratum recorded, so the overall rate can be weighted back to the population.

Each row gets a verdict: correct, wrong, or unsure (left out of the rate, and counted). A wrong
row gets an error type. The score is the agreement rate with a Wilson 95% interval, per stratum
and weighted overall.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

VERDICTS = ("correct", "wrong", "unsure")
ERRORS = ("wrong_value", "wrong_scale", "wrong_sign", "wrong_period", "wrong_concept", "wrong_dims",
          "missing_fact", "extra_fact", "other")
COLUMNS = ("example_id", "split", "stratum", "cik", "form", "filing_date", "passage", "target", "verdict",
           "error_type", "note")
POSITIVE_SHARE = 0.6


def marked(text: str, evidence: list[dict]) -> str:
    """The passage with each listed fact's number in [[double brackets]]."""
    out, last = [], 0
    for e in sorted(evidence, key=lambda e: e["span"][0]):
        s, t = e["span"]
        out += [text[last:s], "[[", text[s:t], "]]"]
        last = t
    return "".join(out + [text[last:]])


def readable(target: list[dict]) -> str:
    lines = []
    for f in target:
        p = f["period"]
        period = p.get("instant") or f"{p.get('start')}..{p.get('end')}"
        value = f["value"]
        try:
            shown = f"{float(value):,.10g}" if "." in value else f"{int(value):,}"
        except ValueError:
            shown = value
        dims = "; ".join(f"{a}={m}" for a, m in f["dims"])
        lines.append(f"{f['concept']} = {shown} {f['unit']} for {period}" + (f" [{dims}]" if dims else ""))
    return "\n".join(lines) or "(no listed facts)"


def sample(data_dir: str | Path, n: int, seed: int) -> tuple[list[dict], dict]:
    rows = []
    for split in ("train", "dev"):
        rows += pq.read_table(Path(data_dir) / "processed" / "dataset" / f"{split}.parquet").to_pylist()
    rows.sort(key=lambda r: r["example_id"])
    rng = random.Random(seed)
    strata = {"positive": [r for r in rows if r["n_target"]], "negative": [r for r in rows if not r["n_target"]]}
    take = {"positive": round(n * POSITIVE_SHARE), "negative": n - round(n * POSITIVE_SHARE)}
    chosen = []
    for name, pool in strata.items():
        for r in rng.sample(pool, min(take[name], len(pool))):
            chosen.append({
                "example_id": r["example_id"], "split": r["split"], "stratum": name, "cik": r["cik"], "form": r["form"],
                "filing_date": r["filing_date"], "passage": marked(r["text"], json.loads(r["evidence"])),
                "target": readable(json.loads(r["target"])), "verdict": "", "error_type": "", "note": "",
            })
    chosen.sort(key=lambda r: (r["stratum"], r["example_id"]))
    population = {k: len(v) for k, v in strata.items()}
    return chosen, population


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def score(rows: list[dict], population: dict[str, int]) -> dict:
    problems = [f"{r['example_id']}: verdict {r['verdict']!r}" for r in rows if r["verdict"] not in VERDICTS]
    problems += [f"{r['example_id']}: error_type {r['error_type']!r}" for r in rows
                 if r["verdict"] == "wrong" and r["error_type"] not in ERRORS]
    if problems:
        raise ValueError("the sheet isn't complete: " + "; ".join(problems[:10]))
    out = {"strata": {}, "errors": dict(Counter(r["error_type"] for r in rows if r["verdict"] == "wrong")),
           "unsure": sum(r["verdict"] == "unsure" for r in rows), "checked": len(rows)}
    weighted, var, total = 0.0, 0.0, sum(population.values())
    for name in sorted(population):
        mine = [r for r in rows if r["stratum"] == name and r["verdict"] != "unsure"]
        k = sum(r["verdict"] == "correct" for r in mine)
        lo, hi = wilson(k, len(mine))
        rate = k / len(mine) if mine else float("nan")
        out["strata"][name] = {"correct": k, "judged": len(mine), "agreement": round(rate, 4),
                               "wilson95": [round(lo, 4), round(hi, 4)], "population": population[name]}
        if mine:
            w = population[name] / total
            weighted += w * rate
            var += w * w * rate * (1 - rate) / len(mine)
    half = 1.959964 * math.sqrt(var)
    out["weighted_agreement"] = round(weighted, 4)
    out["weighted95"] = [round(max(0.0, weighted - half), 4), round(min(1.0, weighted + half), 4)]
    return out


def main(args) -> int:
    sheet = Path(args.sheet)
    meta_path = sheet.with_suffix(".population.json")
    if args.action == "sample":
        if sheet.exists():
            print(f"{sheet} exists; checking is work, so it is never overwritten. Move it aside first.")
            return 2
        rows, population = sample(args.data_dir, args.n, args.seed)
        sheet.parent.mkdir(parents=True, exist_ok=True)
        with sheet.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        meta_path.write_text(json.dumps({"seed": args.seed, "n": args.n, "population": population}, indent=1) + "\n")
        print(f"{len(rows)} examples to check -> {sheet}; verdicts: {', '.join(VERDICTS)}; "
              f"error types: {', '.join(ERRORS)}")
        return 0
    with sheet.open(newline="") as f:
        rows = list(csv.DictReader(f))
    result = score(rows, json.loads(meta_path.read_text())["population"])
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    for name, s in result["strata"].items():
        print(f"{name:9} {s['correct']}/{s['judged']} correct = {s['agreement']:.1%} "
              f"(95% {s['wilson95'][0]:.1%}..{s['wilson95'][1]:.1%})")
    print(f"weighted   {result['weighted_agreement']:.1%} (95% {result['weighted95'][0]:.1%}..{result['weighted95'][1]:.1%}); "
          f"errors {result['errors']}; unsure {result['unsure']}")
    return 0
