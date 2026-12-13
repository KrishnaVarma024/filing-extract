"""Synthetic passages rows, shaped like build's passages table, for testing what comes after it."""

from __future__ import annotations

import hashlib
import json


def fact(text: str, shown: str, concept: str = "us-gaap:Revenues", value: str | None = "94000000000",
         period=None, dims=(), unit: str = "USD", check: str = "word_agrees", at: int = 0) -> dict:
    start = text.index(shown, at)
    return {"concept": concept, "value": value, "unit": unit,
            "period": period or {"start": "2025-01-01", "end": "2025-12-31"}, "dims": [list(d) for d in dims],
            "shown": shown, "span": [start, start + len(shown)], "fact_id": None,
            "is_extension": not concept.startswith(("us-gaap:", "dei:")), "decimals": "-8", "scale_check": check}


def passage(text: str, facts: list[dict], cik: int = 1, filed: str = "2025-02-01", accession: str | None = None,
            location: str = "text", form: str = "10-K") -> dict:
    accession = accession or f"{cik:010d}-{filed[2:4]}-{int(hashlib.sha256(filed.encode()).hexdigest()[:5], 16):06d}"
    pid = hashlib.sha256(f"{accession}:{text}".encode()).hexdigest()[:16]
    return {"accession": accession, "cik": cik, "form": form, "filing_date": filed, "passage_id": pid,
            "location": location, "text": text, "n_chars": len(text), "n_facts": len(facts),
            "facts": json.dumps(facts)}
