"""Read an inline XBRL document and pull out every tagged number, with its meaning, as exact values.

A tagged number in a filing looks like this:

    (<ix:nonFraction name="us-gaap:NonoperatingIncomeExpense" contextRef="c-20" unitRef="usd"
        decimals="-6" scale="6" sign="-" format="ixt:num-dot-decimal">279</ix:nonFraction>)

and means: other income/(expense) was -279,000,000 US dollars over the period that context c-20
describes. Getting there takes five steps, each a place a parser can be quietly wrong:

1. name -> concept. "us-gaap" is only a prefix, bound by an xmlns declaration to a namespace that
   changes every year (http://fasb.org/us-gaap/2024). We resolve the prefix and name the concept by
   its namespace, so a document that binds "gaap:" instead still yields us-gaap concepts.
2. contextRef -> period and breakdown: an instant or a start and end date, and any dimensions
   (segment members) that make the fact a breakdown rather than a total.
3. unitRef -> unit: USD, shares, or a ratio like USD per share.
4. text -> number: the format rule (transforms.py), then times 10**scale, then the sign.
5. anything that doesn't resolve is counted under a named error with samples, never dropped
   silently: every ix:nonFraction element ends up either as a fact or as an error.

Values are Decimals, never floats: 0.1 + 0.2 must not be the reason two facts disagree.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from lxml import etree

from . import transforms

IX_NAMESPACES = ("http://www.xbrl.org/2013/inlineXBRL", "http://www.xbrl.org/2008/inlineXBRL")
XBRLI = "http://www.xbrl.org/2003/instance"
XBRLDI = "http://xbrl.org/2006/xbrldi"
ISO4217 = "http://www.xbrl.org/2003/iso4217"
UTR = "http://www.xbrl.org/2009/utr"
XSI_NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
XHTML = "http://www.w3.org/1999/xhtml"

# Standard taxonomies, named by namespace, so the prefix a document happens to use doesn't matter.
# The year in the namespace is the taxonomy version; we keep it separately on the fact.
_STANDARD = [
    (re.compile(r"^http://fasb\.org/(us-gaap|srt)/(\d{4})(?:-\d\d-\d\d)?$"), None),
    (re.compile(r"^http://xbrl\.sec\.gov/([a-z-]+)/(\d{4})(?:-\d\d-\d\d)?$"), None),
    (re.compile(r"^https?://xbrl\.ifrs\.org/taxonomy/(\d{4})-\d\d-\d\d/ifrs-full$"), "ifrs-full"),
]

SAMPLES_PER_ERROR = 5


@dataclass(frozen=True)
class Context:
    id: str
    entity: str  # the identifier's value: for SEC filers, the CIK
    period_type: str  # "instant", "duration" or "forever"
    start: str | None  # dates exactly as written; a date-only endDate means the end of that day
    end: str | None
    instant: str | None
    dims: tuple[tuple[str, str], ...]  # (dimension, member), sorted; empty means a total

    @property
    def signature(self) -> tuple:
        """What makes two contexts the same context, whatever their ids."""
        return (self.entity, self.period_type, self.start, self.end, self.instant, self.dims)


@dataclass(frozen=True)
class Unit:
    id: str
    measure: str  # "USD", "shares", "pure", "USD/shares"


@dataclass
class Fact:
    index: int  # position among the document's ix:nonFraction elements
    id: str | None
    concept: str  # canonical "us-gaap:Revenues"; extensions keep the document's prefix
    namespace: str
    taxonomy_year: str | None  # "2024" for us-gaap 2024; None for extensions
    is_extension: bool
    context: Context
    unit: Unit
    shown: str  # the text a reader sees inside the tag
    format: str | None  # "{namespace}name" of the transformation rule, or None
    scale: int
    negated: bool  # sign="-"
    decimals: str | None  # "INF", an integer as text, or None
    value: Decimal | None  # None only when nil
    is_nil: bool
    hidden: bool  # inside ix:hidden: tagged, but not displayed anywhere in the document
    sourceline: int | None
    element: etree._Element = field(repr=False, compare=False)

    @property
    def value_text(self) -> str | None:
        return None if self.value is None else canonical(self.value)


@dataclass
class ParsedDocument:
    facts: list[Fact]
    contexts: dict[str, Context]
    units: dict[str, Unit]
    elements_seen: int  # ix:nonFraction elements; always == len(facts) + sum(errors.values())
    errors: Counter
    error_samples: dict[str, list[dict]]
    dei: dict[str, str]  # document and entity information: form, period end, CIK, fiscal year
    formats: Counter
    repairs: list[str]
    root: etree._Element = field(repr=False)

    def duplicates(self) -> dict:
        """Facts reported more than once for the same concept, period, breakdown and unit.

        Filings repeat numbers on purpose (revenue appears on the income statement and again in a
        note), so duplicates are normal. They must agree, though, in the sense XBRL International
        defines (see `_consistent`).
        """
        groups = defaultdict(list)
        for f in self.facts:
            if not f.is_nil:
                groups[(f.concept, f.context.signature, f.unit.measure)].append(f)
        multi = [g for g in groups.values() if len(g) > 1]
        inconsistent = [g for g in multi if not _consistent(g)]
        return {
            "groups": len(multi),
            "facts_in_groups": sum(len(g) for g in multi),
            "inconsistent_groups": len(inconsistent),
            "inconsistent_samples": [
                {"concept": g[0].concept, "context": g[0].context.id, "values": [f.value_text for f in g],
                 "decimals": [f.decimals for f in g]}
                for g in inconsistent[:SAMPLES_PER_ERROR]
            ],
        }


def canonical(value: Decimal) -> str:
    """One spelling per number: 1234000000, 0.125, 0 (never 1.234E+9, 0.1250 or -0)."""
    if value == 0:
        return "0"
    s = format(value.normalize(), "f")
    return s


def _interval(value: Decimal, decimals: str | None) -> tuple[Decimal, Decimal]:
    """The values a reported number stands for: 2,500 at decimals -2 means anything in [2450, 2550]."""
    if decimals in (None, "INF"):
        return value, value
    half = Decimal(5).scaleb(-int(decimals) - 1)
    return value - half, value + half


def _consistent(group: list[Fact]) -> bool:
    """Consistent duplicates, as "Handling Duplicate Facts in XBRL and Inline XBRL 1.0" (XBRL
    International, 2025) defines them: the closed intervals the values stand for overlap, and
    values reported to the same accuracy are equal.

    Rounding the more precise value to the less precise one's decimals and comparing is not the
    same: a rounded number can't be rounded again. 2,346,000 is reported as 2,350,000 (decimals -4)
    and 2,300,000 (-5); re-rounding 2,350,000 to -5 gives 2,400,000, a false alarm. The first full
    build had 89 of those among 117 alarms.
    """
    by_accuracy: dict = defaultdict(set)
    for f in group:
        by_accuracy[f.decimals].add(f.value)
    if any(len(values) > 1 for values in by_accuracy.values()):
        return False
    lows, highs = zip(*(_interval(f.value, f.decimals) for f in group))
    return max(lows) <= min(highs)


class _Errors:
    def __init__(self) -> None:
        self.counts: Counter = Counter()
        self.samples: dict[str, list[dict]] = defaultdict(list)

    def add(self, kind: str, el: etree._Element, detail: str) -> None:
        self.counts[kind] += 1
        if len(self.samples[kind]) < SAMPLES_PER_ERROR:
            self.samples[kind].append(
                {"id": el.get("id"), "name": el.get("name"), "line": el.sourceline,
                 "text": "".join(el.itertext())[:80], "detail": detail}
            )


def resolve_qname(qname: str, el: etree._Element) -> tuple[str, str, str]:
    """'us-gaap:Revenues' -> (namespace, prefix as written, local name), using el's in-scope bindings."""
    prefix, _, local = qname.strip().rpartition(":")
    ns = el.nsmap.get(prefix or None)
    if ns is None:
        raise KeyError(f"prefix {prefix!r} is not bound")
    return ns, prefix, local


def canonical_concept(ns: str, prefix: str, local: str) -> tuple[str, str | None, bool]:
    """Name a concept by its namespace: -> (canonical "prefix:local", taxonomy year, is_extension)."""
    for pattern, fixed in _STANDARD:
        m = pattern.match(ns)
        if m:
            if fixed:
                return f"{fixed}:{local}", m.group(1), False
            return f"{m.group(1)}:{local}", m.group(2), False
    return f"{prefix}:{local}", None, True


def _measure(el: etree._Element) -> str:
    ns, prefix, local = resolve_qname(el.text or "", el)
    if ns in (ISO4217, XBRLI):
        return local
    if ns == UTR:
        return f"utr:{local}"
    return f"{prefix}:{local}"


def _parse_units(root: etree._Element) -> tuple[dict[str, Unit], dict[str, str]]:
    units, bad = {}, {}
    for u in root.iter(f"{{{XBRLI}}}unit"):
        try:
            divide = u.find(f"{{{XBRLI}}}divide")
            if divide is not None:
                num = sorted(_measure(m) for m in divide.find(f"{{{XBRLI}}}unitNumerator").iter(f"{{{XBRLI}}}measure"))
                den = sorted(_measure(m) for m in divide.find(f"{{{XBRLI}}}unitDenominator").iter(f"{{{XBRLI}}}measure"))
                measure = "*".join(num) + "/" + "*".join(den)
            else:
                measure = "*".join(sorted(_measure(m) for m in u.findall(f"{{{XBRLI}}}measure")))
        except (KeyError, AttributeError) as e:
            bad[u.get("id")] = f"unit {u.get('id')!r} doesn't resolve: {e}"
            continue
        units[u.get("id")] = Unit(u.get("id"), measure)
    return units, bad


def _text(el: etree._Element | None) -> str | None:
    return None if el is None or el.text is None else el.text.strip()


def _parse_context(c: etree._Element) -> Context:
    entity = _text(c.find(f"{{{XBRLI}}}entity/{{{XBRLI}}}identifier")) or ""
    period = c.find(f"{{{XBRLI}}}period")
    if period is None:
        raise ValueError("no period")
    instant = _text(period.find(f"{{{XBRLI}}}instant"))
    start = _text(period.find(f"{{{XBRLI}}}startDate"))
    end = _text(period.find(f"{{{XBRLI}}}endDate"))
    if instant:
        ptype = "instant"
    elif start and end:
        ptype = "duration"
    elif period.find(f"{{{XBRLI}}}forever") is not None:
        ptype = "forever"
    else:
        raise ValueError("a period needs an instant, a start and an end, or forever")
    dims = []
    # Dimensions may sit in the entity's segment or in a scenario; SEC filings use segment.
    for holder in (f"{{{XBRLI}}}entity/{{{XBRLI}}}segment", f"{{{XBRLI}}}scenario"):
        box = c.find(holder)
        if box is None:
            continue
        for m in box.iter(f"{{{XBRLDI}}}explicitMember"):
            dim = canonical_concept(*resolve_qname(m.get("dimension") or "", m))[0]
            member = canonical_concept(*resolve_qname(m.text or "", m))[0]
            dims.append((dim, member))
        for m in box.iter(f"{{{XBRLDI}}}typedMember"):
            dim = canonical_concept(*resolve_qname(m.get("dimension") or "", m))[0]
            dims.append((dim, " ".join("".join(m.itertext()).split())))
    return Context(c.get("id"), entity, ptype, start, end, instant, tuple(sorted(dims)))


def _parse_contexts(root: etree._Element) -> tuple[dict[str, Context], dict[str, str]]:
    contexts, bad = {}, {}
    for c in root.iter(f"{{{XBRLI}}}context"):
        try:
            contexts[c.get("id")] = _parse_context(c)
        except (KeyError, ValueError) as e:
            bad[c.get("id")] = f"context {c.get('id')!r} doesn't resolve: {e}"
    return contexts, bad


def _inside(el: etree._Element, tags: set[str]) -> bool:
    return any(a.tag in tags for a in el.iterancestors())


DEI_FIELDS = (
    "DocumentType", "DocumentPeriodEndDate", "EntityCentralIndexKey", "EntityRegistrantName",
    "DocumentFiscalYearFocus", "DocumentFiscalPeriodFocus", "AmendmentFlag", "CurrentFiscalYearEndDate",
)


def load(source: str | Path | bytes) -> tuple[etree._Element, list[str]]:
    """Parse the document as XML; return the root and the list of repairs that were needed.

    Inline XBRL is XHTML, so it must be well-formed, and namespaces matter. resolve_entities=False
    and no_network=True because a filing is untrusted input: an XML parser that expands entities or
    fetches DTDs can be made to read local files or hang (XXE, "billion laughs").

    The one repair: whitespace before the XML declaration, which XML forbids but some filing tools
    (or the copies of their output found in the wild) leave in. It's recorded, never silent.
    """
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    repairs = []
    stripped = data.lstrip()
    if stripped is not data and len(stripped) != len(data) and stripped.startswith(b"<?xml"):
        data = stripped
        repairs.append("whitespace_before_xml_declaration")
    parser = etree.XMLParser(huge_tree=True, resolve_entities=False, no_network=True, load_dtd=False)
    return etree.fromstring(data, parser), repairs


def parse(source: str | Path | bytes) -> ParsedDocument:
    root, repairs = load(source)
    contexts, bad_contexts = _parse_contexts(root)
    units, bad_units = _parse_units(root)
    errors = _Errors()
    hidden_tags = {f"{{{ns}}}hidden" for ns in IX_NAMESPACES}
    facts: list[Fact] = []
    formats: Counter = Counter()
    seen = 0

    elements = [el for ns in IX_NAMESPACES for el in root.iter(f"{{{ns}}}nonFraction")]
    for index, el in enumerate(elements):
        seen += 1
        try:
            ns, prefix, local = resolve_qname(el.get("name") or "", el)
        except KeyError as e:
            errors.add("unbound_concept_prefix", el, str(e))
            continue
        concept, year, is_ext = canonical_concept(ns, prefix, local)

        context = contexts.get(el.get("contextRef"))
        if context is None:
            ref = el.get("contextRef")
            if ref in bad_contexts:
                errors.add("bad_context", el, bad_contexts[ref])
            else:
                errors.add("missing_context", el, f"contextRef={ref!r}")
            continue
        unit = units.get(el.get("unitRef"))
        if unit is None:
            ref = el.get("unitRef")
            if ref in bad_units:
                errors.add("bad_unit", el, bad_units[ref])
            else:
                errors.add("missing_unit", el, f"unitRef={ref!r}")
            continue

        shown = "".join(el.itertext())
        is_nil = el.get(XSI_NIL) in ("true", "1")
        fmt_attr = el.get("format")
        fmt_ns = fmt_name = fmt_key = None
        if fmt_attr:
            try:
                fmt_ns, _, fmt_name = resolve_qname(fmt_attr, el)
            except KeyError as e:
                errors.add("unbound_format_prefix", el, str(e))
                continue
            fmt_key = f"{{{fmt_ns}}}{fmt_name}"
        formats[fmt_key] += 1

        try:
            scale = int(el.get("scale", "0"))
        except ValueError:
            errors.add("bad_scale", el, f"scale={el.get('scale')!r}")
            continue
        sign = el.get("sign")
        if sign not in (None, "-"):
            errors.add("bad_sign", el, f"sign={sign!r}")
            continue

        if not is_nil and el.get("decimals") is None:
            # XBRL 2.1 requires decimals or precision on every non-nil number; EDGAR filings use decimals.
            # Without it we can't judge duplicates, so refuse rather than assume the value is exact.
            errors.add("missing_decimals", el, "no decimals attribute on a non-nil number")
            continue

        value = None
        if not is_nil:
            try:
                value = transforms.apply(fmt_ns, fmt_name, shown)
            except transforms.TransformError as e:
                kind = "unsupported_format" if "unsupported" in str(e) else "bad_value"
                errors.add(kind, el, str(e))
                continue
            value = value.scaleb(scale)
            if sign == "-" and value != 0:
                value = -value

        facts.append(Fact(
            index=index, id=el.get("id"), concept=concept, namespace=ns, taxonomy_year=year,
            is_extension=is_ext, context=context, unit=unit, shown=shown, format=fmt_key, scale=scale,
            negated=sign == "-", decimals=el.get("decimals"), value=value, is_nil=is_nil,
            hidden=_inside(el, hidden_tags), sourceline=el.sourceline, element=el,
        ))

    dei: dict[str, str] = {}
    for ns in IX_NAMESPACES:
        for el in root.iter(f"{{{ns}}}nonNumeric"):
            try:
                cns, _, local = resolve_qname(el.get("name") or "", el)
            except KeyError:
                continue
            if local in DEI_FIELDS and canonical_concept(cns, "", local)[0].startswith("dei:") and local not in dei:
                dei[local] = " ".join("".join(el.itertext()).split())

    return ParsedDocument(facts, contexts, units, seen, errors.counts, dict(errors.samples), dei, formats, repairs, root)
