"""The label-noise audit: how often is the gold label, the company's own tag, actually right?

    uv run filing-extract audit sample     write a sample of examples for a person to check
    uv run filing-extract audit review     go through the sample one example at a time, in the terminal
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
import os
import random
import shutil
import sys
import textwrap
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


ERROR_HELP = {
    "wrong_value": "the number is not the one in the passage",
    "wrong_scale": "right digits, wrong magnitude (thousands vs millions, % vs ratio)",
    "wrong_sign": "positive where the passage means negative, or the reverse",
    "wrong_period": "the date or period is not the one the passage talks about",
    "wrong_concept": "the number is real but tagged as the wrong concept",
    "wrong_dims": "wrong member: another note, segment, class of stock...",
    "missing_fact": "the passage states a listed concept that the target lacks",
    "extra_fact": "the target holds a fact the passage does not state",
    "other": "anything else (say what in the note)",
}
KEYS = {"c": "correct", "w": "wrong", "u": "unsure"}
PROMPT = "[c]orrect  [w]rong  [u]nsure   [b]ack  [s]kip  [l]ist concepts  [q]uit > "


def load(sheet: Path) -> list[dict]:
    with sheet.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(sheet: Path, rows: list[dict]) -> None:
    """Write to a temporary file, then rename it over the sheet: an interrupted save can't leave half a sheet."""
    tmp = sheet.with_name(sheet.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(sheet)


def render(rows: list[dict], i: int, width: int = 100, color: bool = False) -> str:
    r = rows[i]
    done = sum(bool(x["verdict"]) for x in rows)
    facts = [] if r["target"] == "(no listed facts)" else r["target"].split("\n")
    head = (f"Row {i + 1} of {len(rows)}  ({done} done, {len(rows) - done} to go)  ·  {r['split']}  ·  {r['form']}"
            f"  ·  CIK {r['cik']}  ·  filed {r['filing_date']}  ·  id {r['example_id']}")
    passage = "\n".join(textwrap.fill(p, width) if p.strip() else "" for p in r["passage"].split("\n"))
    if color:
        passage = passage.replace("[[", "\x1b[1;33m[[").replace("]]", "]]\x1b[0m")
    out = ["─" * min(width, 100), head]
    if r["verdict"]:
        out.append(f"current verdict: {r['verdict']}" + (f" ({r['error_type']})" if r["error_type"] else "")
                   + (f", note: {r['note']}" if r["note"] else "") + "   (Enter keeps it)")
    out += ["", "PASSAGE (tagged numbers in [[ ]])", passage, ""]
    if facts:
        out.append(f"TARGET: {len(facts)} fact{'s' if len(facts) > 1 else ''}")
        out += [f"  {k}. {f}" for k, f in enumerate(facts, 1)]
        out += ["", "Correct only if every fact is right (value, scale, sign, period, concept, member)",
                "and no listed concept stated in the passage is missing."]
    else:
        out += ["TARGET: no listed facts",
                "", "Correct if the passage states none of the listed concepts (l shows them)."]
    return "\n".join(out)


def _pick_error(ask, say) -> str | None:
    names = list(ERROR_HELP)
    say("\n".join(f"  {k}. {n:14} {ERROR_HELP[n]}" for k, n in enumerate(names, 1)))
    say("  Several errors? Pick the first or worst, and name the others in the note.")
    while True:
        a = ask(f"error type 1-{len(names)} (Enter to go back) > ").strip()
        if not a:
            return None
        if a.isdigit() and 1 <= int(a) <= len(names):
            return names[int(a) - 1]
        say(f"  type a number from 1 to {len(names)}")


def review(sheet: Path, concepts: list[str], ask=None, say=print, width: int = 100, color: bool = False) -> int:
    """Go through the sheet one example at a time, saving after every answer.

    Starts at the first row without a verdict, so it picks up where the last session stopped.
    """
    if not sheet.exists():
        say(f"{sheet} doesn't exist yet: run `filing-extract audit sample` first.")
        return 2
    ask = ask or input
    rows = load(sheet)
    i = next((k for k, r in enumerate(rows) if not r["verdict"]), len(rows))
    if concepts and i < len(rows):
        say("The listed concepts (l shows them again):\n" + "\n".join(f"  {c}" for c in concepts))
    try:
        while i < len(rows):
            r = rows[i]
            say(render(rows, i, width, color))
            a = ask(PROMPT).strip().lower()
            if a == "q":
                break
            if a == "b":
                i = max(0, i - 1)
                continue
            if a == "s" or (a == "" and r["verdict"]):
                i += 1
                continue
            if a == "l":
                say("The listed concepts:\n" + "\n".join(f"  {c}" for c in concepts))
                continue
            if a not in KEYS:
                say("  c, w, u to judge; b, s to move; l for the concept list; q to stop (your answers are saved)")
                continue
            verdict, error = KEYS[a], ""
            if verdict == "wrong":
                error = _pick_error(ask, say)
                if error is None:
                    continue
            note = ask("note (Enter for none) > ").strip() if verdict != "correct" else ""
            r.update(verdict=verdict, error_type=error, note=note)
            save(sheet, rows)
            i += 1
    except (EOFError, KeyboardInterrupt):
        say("")
    left = sum(not r["verdict"] for r in rows)
    if left:
        say(f"Saved. {len(rows) - left} of {len(rows)} have a verdict; `filing-extract audit review` carries on from "
            f"the first of the {left} left.")
    else:
        say(f"All {len(rows)} have a verdict. Next: `filing-extract audit score`.")
    return 0


def main(args) -> int:
    sheet = Path(args.sheet)
    meta_path = sheet.with_suffix(".population.json")
    if args.action == "review":
        concepts = [c["concept"] for c in json.loads(Path(args.concepts).read_text())["concepts"]]
        width = min(shutil.get_terminal_size((100, 24)).columns, 100)
        color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        return review(sheet, concepts, width=width, color=color)
    if args.action == "sample":
        if sheet.exists():
            print(f"{sheet} exists; checking is work, so it is never overwritten. Move it aside first.")
            return 2
        rows, population = sample(args.data_dir, args.n, args.seed)
        sheet.parent.mkdir(parents=True, exist_ok=True)
        save(sheet, rows)
        meta_path.write_text(json.dumps({"seed": args.seed, "n": args.n, "population": population}, indent=1) + "\n")
        print(f"{len(rows)} examples to check -> {sheet}; verdicts: {', '.join(VERDICTS)}; "
              f"error types: {', '.join(ERRORS)}")
        return 0
    rows = load(sheet)
    result = score(rows, json.loads(meta_path.read_text())["population"])
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    for name, s in result["strata"].items():
        print(f"{name:9} {s['correct']}/{s['judged']} correct = {s['agreement']:.1%} "
              f"(95% {s['wilson95'][0]:.1%}..{s['wilson95'][1]:.1%})")
    print(f"weighted   {result['weighted_agreement']:.1%} (95% {result['weighted95'][0]:.1%}..{result['weighted95'][1]:.1%}); "
          f"errors {result['errors']}; unsure {result['unsure']}")
    return 0
