"""Turn a passage and its tagged facts into one training example: the passage and the JSON target.

The target is the list of facts in the passage whose concept is on the list, each as

    {"concept": "us-gaap:Revenues", "value": "94036000000", "unit": "USD",
     "period": {"start": "2025-06-29", "end": "2025-09-27"}, "dims": []}

in one canonical order (where the number appears, then concept, period, dims), serialised one
canonical way. There is then exactly one right string, and exact match means something.

A passage with tagged facts but none on the list is kept with the target [] : the model has to
learn to return nothing rather than invent a fact. Passages with no tags at all are never used,
because companies tag their financial statements and notes but not the rest of the filing (the
MD&A, for instance), so an untagged passage may hold a listed fact nobody tagged: its target []
would be a wrong label.

Some passages are left out, each counted under a reason, never silently:

    label_mismatch      a listed fact whose words contradict its tag ("$94.0 billion" tagged as
                        millions): the gold label is wrong, so neither answer can be scored
    conflicting_values  the same concept, period and breakdown tagged with two values
    too_long            longer than max_chars: not a passage a reader takes in at once

and some facts are dropped from a kept target, also counted: a listed fact tagged nil (no value to
extract), and a second tag of a fact already in the target (the same fact, said twice).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

MAX_CHARS = 4000
# A money amount or a percentage: the kind of number a listed fact is. Years, dates and "Level 2"
# are numbers too, but they are never facts, so counting them would hide the signal.
AMOUNT = re.compile(
    r"\$\s?\(?\d[\d,]*(?:\.\d+)?\)?(?:\s?(?:thousand|million|billion|trillion)\b)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b|(?:thousand|million|billion|trillion)\b)",
    re.IGNORECASE,
)


def canonical_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _key(item: dict) -> tuple:
    return (item["concept"], item["unit"], canonical_json(item["period"]), canonical_json(item["dims"]))


def untagged_amounts(text: str, spans: list[list[int]]) -> int:
    """Money amounts and percentages in the passage that no tag covers.

    Companies must tag every number in their statements and notes, so an untagged "$12 million" in
    a tagged passage is either a number the rules let them skip or a fact nobody tagged, which
    would make this example's target incomplete. The audit samples these to find out which.
    """
    count = 0
    for m in AMOUNT.finditer(text):
        s, e = m.span()
        if not any(a < e and s < b for a, b in spans):
            count += 1
    return count


def make(row: dict, concepts: set[str], max_chars: int = MAX_CHARS) -> tuple[dict | None, Counter]:
    """(example or None, counts of what was left out and why)."""
    counts: Counter = Counter()
    if row["n_chars"] > max_chars:
        counts["too_long"] += 1
        return None, counts
    items = json.loads(row["facts"])
    target, evidence, seen = [], [], {}
    for i in items:
        if i["concept"] not in concepts:
            continue
        if i["value"] is None:
            counts["nil_target_fact"] += 1
            continue
        if i["scale_check"].endswith("_disagrees"):
            counts["label_mismatch"] += 1
            counts[f"label_mismatch_fact:{i['scale_check']}"] += 1
            return None, counts
        fact = {"concept": i["concept"], "value": i["value"], "unit": i["unit"], "period": i["period"],
                "dims": sorted([list(d) for d in i["dims"]])}
        k = _key(fact)
        if k in seen:
            if seen[k] != fact["value"]:
                counts["conflicting_values"] += 1
                return None, counts
            counts["duplicate_target_fact"] += 1
            continue
        seen[k] = fact["value"]
        target.append((i["span"][0], k, fact))
        evidence.append({"span": i["span"], "shown": i["shown"], "scale_check": i["scale_check"],
                         "fact_id": i.get("fact_id")})
    order = sorted(range(len(target)), key=lambda n: target[n][:2])
    facts = [target[n][2] for n in order]
    evidence = [evidence[n] for n in order]
    target_json = canonical_json(facts)
    text = row["text"]
    example = {
        "example_id": row["passage_id"],
        "cik": int(row["cik"]), "accession": row["accession"], "form": row["form"], "filing_date": row["filing_date"],
        "location": row["location"], "text": text, "target": target_json, "evidence": canonical_json(evidence),
        "n_target": len(facts), "n_other_facts": len(items) - len(facts),
        "has_unstated": any(e["scale_check"] == "unstated" for e in evidence),
        "untagged_amounts": untagged_amounts(text, [i["span"] for i in items]),
        "content_sha": hashlib.sha256(f"{text}\n{target_json}".encode()).hexdigest()[:32],
    }
    return example, counts
