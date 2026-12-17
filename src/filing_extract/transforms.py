"""Inline XBRL transformation rules for numbers: turn the text a reader sees into a number.

A filing shows "1,234" or "—" or "three"; the tag's `format` attribute names the rule that turns that
text into a number. The rule lives in a Transformation Registry, identified by its namespace. The SEC
accepts the four registries below (https://www.sec.gov/files/ixbrl-transform-registries.json).

Every function here returns a non-negative Decimal, or raises TransformError. A number's sign never
comes from its text: it comes from the tag's `sign="-"` attribute, which the parser applies later.
That is why "(1,234)" has no rule here: the parentheses sit outside the tag, in the HTML.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

TR3 = "http://www.xbrl.org/inlineXBRL/transformation/2015-02-26"
TR4 = "http://www.xbrl.org/inlineXBRL/transformation/2020-02-12"
TR5 = "http://www.xbrl.org/inlineXBRL/transformation/2022-02-16"
SEC = "http://www.sec.gov/inlineXBRL/transformation/2015-08-31"


class TransformError(ValueError):
    """The text doesn't fit the format the tag declares, or the format isn't a numeric one we know."""


# Digit separators the registries allow between groups: comma or dot (whichever isn't the decimal
# mark), space and no-break space. TR5 adds the apostrophe variants, for Swiss-style 1'234.5.
_SPACES = "  "
_FULLWIDTH = str.maketrans("０１２３４５６７８９，", "0123456789,")


def _decimal(digits: str, fraction: str = "") -> Decimal:
    if not digits and not fraction:
        raise TransformError("no digits")
    try:
        return Decimal(f"{digits or '0'}.{fraction or '0'}")
    except InvalidOperation as e:  # pragma: no cover - the patterns only let digits through
        raise TransformError(str(e)) from e


def _separated(text: str, group_seps: str, decimal_mark: str) -> Decimal:
    """Digits with any of `group_seps` between them, then optionally the decimal mark and digits.

    This is the registry's own pattern for num-dot-decimal and friends, `[, \\xa00-9]*(\\.[ \\xa00-9]+)?`:
    deliberately loose about where separators sit, because the registry is. We read filings; we
    don't validate them.
    """
    text = text.strip()
    seps = re.escape(group_seps)
    m = re.fullmatch(rf"([{seps}0-9]*)(?:{re.escape(decimal_mark)}([{re.escape(_SPACES)}0-9]+))?", text)
    if not m or not re.search(r"[0-9]", text):
        raise TransformError(f"not a number in this format: {text!r}")
    integer = re.sub(rf"[{seps}]", "", m.group(1))
    fraction = re.sub(rf"[{re.escape(_SPACES)}]", "", m.group(2) or "")
    if m.group(2) is not None and not fraction:
        raise TransformError(f"a decimal mark needs digits after it: {text!r}")
    return _decimal(integer, fraction)


def num_dot_decimal(text: str) -> Decimal:
    """1,234,567.89 -> 1234567.89 (comma, space or no-break space between groups)."""
    return _separated(text, "," + _SPACES, ".")


def num_comma_decimal(text: str) -> Decimal:
    """1.234.567,89 -> 1234567.89 (the European convention)."""
    return _separated(text, "." + _SPACES, ",")


def num_dot_decimal_apos(text: str) -> Decimal:
    """1'234'567.89 -> 1234567.89 (TR5)."""
    return _separated(text, ",'’" + _SPACES, ".")


def num_comma_decimal_apos(text: str) -> Decimal:
    """1'234'567,89 -> 1234567.89 (TR5)."""
    return _separated(text, ".'’" + _SPACES, ",")


def num_unit_decimal(text: str) -> Decimal:
    """'5 dollars 50 cents' -> 5.50: an integer, a unit word, then at most two digits of fraction."""
    t = text.strip().translate(_FULLWIDTH)
    m = re.fullmatch(r"([0-9.,]+)([^0-9.,][^0-9]*)(?:([0-9]{1,2})([^0-9]*))?", t)
    if not m:
        raise TransformError(f"not a number with a unit: {text!r}")
    integer = re.sub(r"[.,]", "", m.group(1))
    fraction = (m.group(3) or "").rjust(2, "0") if m.group(3) else ""
    return _decimal(integer, fraction)


def fixed_zero(text: str) -> Decimal:
    """Any text means zero. Used for the dash in a table cell: '—' -> 0."""
    return Decimal(0)


_SMALL = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}


def num_words_en(text: str) -> Decimal:
    """'twenty-one' -> 21, 'no' / 'none' / 'nil' -> 0 (the SEC's ixt-sec:numwordsen).

    Filings use it for small counts in prose: "three reportable segments", "no material weaknesses",
    "depreciation expense was nil". The SEC's own implementation (Arelle's EDGAR plugin,
    transform/__init__.py) reads the zero words as ([Nn]o(ne)?|[Nn]il); refusing "nil" cost the
    first full build 211 facts from 35 companies.
    """
    words = re.sub(r"[-,]", " ", text.strip().lower()).split()
    words = [w for w in words if w != "and"]
    if words in (["no"], ["none"], ["nil"]):
        return Decimal(0)
    if not words:
        raise TransformError("no words")
    total, current = 0, 0
    for w in words:
        if w in _SMALL:
            current += _SMALL[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        elif w in _SCALES:
            total += (current or 1) * _SCALES[w]
            current = 0
        else:
            raise TransformError(f"not an English number: {text!r}")
    return Decimal(total + current)


# (registry namespace, rule name) -> function. TR3 names the same rules without hyphens.
NUMERIC_RULES = {
    (TR3, "numdotdecimal"): num_dot_decimal,
    (TR3, "numcommadecimal"): num_comma_decimal,
    (TR3, "numunitdecimal"): num_unit_decimal,
    (TR3, "zerodash"): fixed_zero,
    (TR4, "num-dot-decimal"): num_dot_decimal,
    (TR4, "num-comma-decimal"): num_comma_decimal,
    (TR4, "num-unit-decimal"): num_unit_decimal,
    (TR4, "fixed-zero"): fixed_zero,
    (TR5, "num-dot-decimal"): num_dot_decimal,
    (TR5, "num-comma-decimal"): num_comma_decimal,
    (TR5, "num-unit-decimal"): num_unit_decimal,
    (TR5, "num-dot-decimal-apos"): num_dot_decimal_apos,
    (TR5, "num-comma-decimal-apos"): num_comma_decimal_apos,
    (TR5, "fixed-zero"): fixed_zero,
    (SEC, "numwordsen"): num_words_en,
}


def plain_decimal(text: str) -> Decimal:
    """No format attribute: the text must already be a plain non-negative decimal, like 1234.5."""
    t = text.strip()
    if not re.fullmatch(r"[0-9]+(\.[0-9]*)?|\.[0-9]+", t):
        raise TransformError(f"not a plain non-negative decimal: {text!r}")
    return Decimal(t)


def apply(namespace: str | None, name: str | None, text: str) -> Decimal:
    """Run the rule `{namespace}name` on `text`; no format at all means a plain decimal."""
    if name is None:
        return plain_decimal(text)
    rule = NUMERIC_RULES.get((namespace, name))
    if rule is None:
        raise TransformError(f"unsupported numeric format {{{namespace}}}{name}")
    return rule(text)
