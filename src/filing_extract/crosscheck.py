"""Check our parser against independent readers of the same filing.

Two references, both written by other people for other reasons:

- Arelle, the open-source reference XBRL processor. It reads the inline document itself and applies
  the same transformation rules, scale and sign with its own code. We run it offline: it needs no
  taxonomy to compute an inline fact's value, and offline it can't silently download anything.
- The SEC's own extracted instance: for every inline filing EDGAR publishes `<document>_htm.xml`,
  the plain XBRL it derived from the inline document. Optional, when you have that file.

A fact is compared on (concept, context id, unit id, value). Concepts are compared by namespace
URI, not prefix, so a prefix difference can't hide or cause a mismatch.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from lxml import etree

from . import ixbrl

Key = tuple[str, str, str, str]  # (concept as {namespace}local, context id, unit id, value or "nil")


def _value(text: str | None, is_nil: bool) -> str:
    if is_nil:
        return "nil"
    try:
        return ixbrl.canonical(Decimal((text or "").strip()))
    except InvalidOperation:
        return f"unreadable:{text!r}"


SEC_TRANSFORMS = "{http://www.sec.gov/inlineXBRL/transformation/2015-08-31}"


def ours(doc: ixbrl.ParsedDocument, skip_sec_transforms: bool = False) -> Counter:
    keys = Counter()
    for f in doc.facts:
        if skip_sec_transforms and (f.format or "").startswith(SEC_TRANSFORMS):
            continue
        local = f.concept.rpartition(":")[2]
        keys[(f"{{{f.namespace}}}{local}", f.context.id, f.unit.id, "nil" if f.is_nil else f.value_text)] += 1
    return keys


def arelle(path: str | Path) -> tuple[Counter, int]:
    """Every ix:nonFraction fact as Arelle reads it, offline (values don't need the taxonomy).

    Returns the facts, minus those using the SEC's own transformation rules ("two" -> 2), and how
    many those were: Arelle moved the SEC rules into its separate EDGAR plugin, so plain Arelle
    can't check them. The SEC instance check covers them instead.
    """
    try:
        from arelle import Cntlr
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise SystemExit("Arelle isn't installed: run `uv sync --extra crosscheck`") from e
    data = Path(path).read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        if data.lstrip() != data and data.lstrip().startswith(b"<?xml"):
            # Give Arelle the same repaired bytes our loader reads (see ixbrl.load).
            path = Path(tmp) / Path(path).name
            path.write_bytes(data.lstrip())
        cntlr = Cntlr.Cntlr(logFileName="logToBuffer")
        cntlr.webCache.workOffline = True
        model = cntlr.modelManager.load(str(path))
        try:
            keys, sec = Counter(), 0
            for f in model.facts:
                if f.localName != "nonFraction":
                    continue
                fmt = f.get("format")
                if fmt and ":" in fmt and f"{{{f.nsmap.get(fmt.split(':')[0])}}}" == SEC_TRANSFORMS:
                    sec += 1
                    continue
                keys[(f.qname.clarkNotation, f.contextID, f.unitID, _value(f.value, f.isNil))] += 1
            return keys, sec
        finally:
            model.close()
            cntlr.close()


def sec_instance(path: str | Path) -> Counter:
    """Numeric facts from EDGAR's extracted instance (the `_htm.xml` file): values already final."""
    root = ixbrl.load(path)[0]
    keys = Counter()
    for el in root:
        if not isinstance(el.tag, str) or el.get("unitRef") is None or el.get("contextRef") is None:
            continue
        nil = el.get(ixbrl.XSI_NIL) in ("true", "1")
        keys[(el.tag, el.get("contextRef"), el.get("unitRef"), _value(el.text, nil))] += 1
    return keys


def compare(a: Counter, b: Counter, as_sets: bool = False, samples: int = 5) -> dict:
    """How far two readings agree. With as_sets, a fact repeated in one and once in the other agrees."""
    if as_sets:
        a, b = Counter(set(a)), Counter(set(b))
    both = a & b
    only_a, only_b = a - b, b - a
    return {
        "ours": sum(a.values()),
        "theirs": sum(b.values()),
        "agree": sum(both.values()),
        "only_ours": sum(only_a.values()),
        "only_theirs": sum(only_b.values()),
        "only_ours_samples": [list(k) for k in sorted(only_a)[:samples]],
        "only_theirs_samples": [list(k) for k in sorted(only_b)[:samples]],
    }


def run(path: str | Path, instance: str | Path | None = None, use_arelle: bool = True, label: str | None = None) -> dict:
    doc = ixbrl.parse(path)
    result = {
        "document": label or Path(path).name,
        "elements": doc.elements_seen,
        "parse_errors": dict(doc.errors),
        "repairs": doc.repairs,
    }
    if use_arelle:
        theirs, sec = arelle(path)
        result["arelle"] = compare(ours(doc, skip_sec_transforms=True), theirs)
        result["arelle"]["not_checked_sec_transforms"] = sec
    if instance:
        # EDGAR's instance holds each distinct fact once, so compare distinct facts.
        result["sec_instance"] = compare(ours(doc), sec_instance(instance), as_sets=True)
    return result


def main(paths: list[str], instances: list[str] | None, use_arelle: bool, out: str | None,
         labels: list[str | None] | None = None) -> int:
    instances, labels = instances or [], labels or []
    results = []
    for i, p in enumerate(paths):
        results.append(run(p, instances[i] if i < len(instances) else None, use_arelle,
                           labels[i] if i < len(labels) else None))
    for r in results:
        line = f"{r['document']}: {r['elements']} numeric tags"
        for ref in ("arelle", "sec_instance"):
            if ref in r:
                c = r[ref]
                line += f"; {ref}: {c['agree']} agree, {c['only_ours']} only ours, {c['only_theirs']} only theirs"
                if c.get("not_checked_sec_transforms"):
                    line += f" ({c['not_checked_sec_transforms']} use SEC-only rules Arelle lacks)"
        if r["parse_errors"]:
            line += f"; our parse errors: {r['parse_errors']}"
        print(line)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(results, indent=2) + "\n")
    disagreements = sum(r.get(ref, {}).get(k, 0) for r in results for ref in ("arelle", "sec_instance")
                        for k in ("only_ours", "only_theirs"))
    return 1 if disagreements else 0
