"""The parser, rule by rule, against tests/fixtures/rules.htm (one tag per rule, each with an id)."""

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from filing_extract import ixbrl

FIXTURE = Path(__file__).parent / "fixtures" / "rules.htm"


@pytest.fixture(scope="module")
def doc():
    return ixbrl.parse(FIXTURE)


@pytest.fixture(scope="module")
def by_id(doc):
    return {f.id: f for f in doc.facts}


@pytest.mark.parametrize(
    "fact_id, concept, value, unit",
    [
        ("F1", "us-gaap:Revenues", "94000000000", "USD"),  # 94.0, scale 9: "$94.0 billion"
        ("F2", "us-gaap:Revenues", "90100000000", "USD"),  # the prior-year figure in the same sentence
        ("F3", "us-gaap:NonoperatingIncomeExpense", "-279000000", "USD"),  # (279) with sign="-"
        ("F4", "us-gaap:PaymentsForRepurchaseOfCommonStock", "86390000000", "USD"),  # (86,390), no sign
        ("F5", "us-gaap:EarningsPerShareDiluted", "8.98", "USD/shares"),  # a ratio unit, scale 0
        ("F6", "us-gaap:GoodwillImpairmentLoss", "0", "USD"),  # a dash, negated: still plain 0, never -0
        ("F10", "us-gaap:EffectiveIncomeTaxRateContinuingOperations", "0.165", "pure"),  # 16.5%, scale -2
        ("F11", "us-gaap:NumberOfReportableSegments", "3", "pure"),  # "three"
        ("F12", "dei:EntityCommonStockSharesOutstanding", "14935826000", "shares"),
        ("F13", "us-gaap:Liabilities", "308030000000", "USD"),  # written as gaap:Liabilities
        ("F14", "ex:OtherReserves", "1234500", "USD"),  # 1.234,5 (TR3 comma decimal), scale 3
        ("F19", "us-gaap:Revenues", "94012000000", "USD"),
    ],
)
def test_values(by_id, fact_id, concept, value, unit):
    f = by_id[fact_id]
    assert (f.concept, f.value_text, f.unit.measure) == (concept, value, unit)


def test_values_are_exact_decimals(by_id):
    assert isinstance(by_id["F10"].value, Decimal)
    assert by_id["F10"].value == Decimal("0.165")  # a float would give 0.16499999999999998


def test_parentheses_are_not_a_sign(by_id):
    # The trap from the warm-up: (86,390) in a cash flow statement is a positive payment. Only
    # sign="-" makes a value negative; the parentheses are presentation, outside the tag.
    assert by_id["F4"].value > 0 and not by_id["F4"].negated
    assert by_id["F3"].value < 0 and by_id["F3"].negated


def test_periods(by_id):
    assert by_id["F1"].context.period_type == "duration"
    assert (by_id["F1"].context.start, by_id["F1"].context.end) == ("2025-01-01", "2025-12-31")
    assert (by_id["F2"].context.start, by_id["F2"].context.end) == ("2024-01-01", "2024-12-31")
    assert by_id["F13"].context.period_type == "instant" and by_id["F13"].context.instant == "2025-12-31"


def test_dimensions_mark_a_breakdown(by_id):
    assert by_id["F1"].context.dims == ()
    assert by_id["F8"].context.dims == (("us-gaap:StatementBusinessSegmentsAxis", "ex:CloudMember"),)


def test_concepts_are_named_by_namespace_not_prefix(by_id):
    f = by_id["F13"]
    assert f.concept == "us-gaap:Liabilities"
    assert f.namespace == "http://fasb.org/us-gaap/2025" and f.taxonomy_year == "2025"
    assert not f.is_extension


def test_extension_concepts_are_marked(by_id):
    assert by_id["F14"].is_extension and by_id["F14"].taxonomy_year is None
    assert not by_id["F1"].is_extension


def test_nested_tags_are_two_facts_with_the_same_number(by_id):
    assert by_id["F8"].value == by_id["F9"].value == Decimal("12500000000")
    assert {by_id["F8"].concept, by_id["F9"].concept} == {"us-gaap:Revenues", "ex:CloudRevenue"}


def test_nil_has_no_value(by_id):
    f = by_id["F7"]
    assert f.is_nil and f.value is None and f.value_text is None


def test_hidden_facts_are_marked(by_id):
    assert by_id["F12"].hidden
    assert not by_id["F1"].hidden


def test_every_tag_is_a_fact_or_a_named_refusal(doc):
    assert doc.elements_seen == len(doc.facts) + sum(doc.errors.values())
    assert dict(doc.errors) == {
        "missing_context": 1,  # F15: contextRef points nowhere
        "unsupported_format": 1,  # F16: a format rule no registry defines
        "bad_value": 1,  # F17: "12a" isn't a number in the declared format
        "bad_context": 1,  # F18: its context uses an unbound prefix
        "unbound_concept_prefix": 1,  # F24: "nope:Assets"
        "missing_unit": 1,  # F25: unitRef points nowhere
    }
    refused = {s["id"] for samples in doc.error_samples.values() for s in samples}
    assert refused == {"F15", "F16", "F17", "F18", "F24", "F25"}


def test_duplicates_consistent_and_inconsistent(doc):
    d = doc.duplicates()
    # F1 (94.0 billion, decimals -8) and F19 (94,012 million, decimals -6) stand for overlapping
    # ranges. The two contexts have different ids but the same content, which makes them one fact.
    # F20a and F20b (1,000 and 1,100 million, both -6) can't both be right.
    assert d["groups"] == 2
    assert d["inconsistent_groups"] == 1
    assert d["inconsistent_samples"][0]["concept"] == "us-gaap:NetIncomeLoss"


def _facts(*pairs):
    return [SimpleNamespace(value=Decimal(v), decimals=d) for v, d in pairs]


@pytest.mark.parametrize(
    "pairs, consistent",
    [
        # From the first full build. Cencora: a value exactly halfway, which round-half-even sends the
        # other way (4,296.5 hundred-thousands -> 4,296); the ranges still touch at 429,650,000.
        ((("429650000", "-3"), ("429700000", "-5")), True),
        # Aemetis: 2,346,000 reported as 2,350,000 and as 2,300,000. Re-rounding 2,350,000 to -5
        # gives 2,400,000; the ranges [2,345,000, 2,355,000] and [2,250,000, 2,350,000] overlap.
        ((("2350000", "-4"), ("2300000", "-5")), True),
        ((("368500", "INF"), ("369000", "-3")), True),  # an exact value inside the rounded one's range
        ((("0", "-3"), ("1000", "-3")), False),  # same accuracy, different values: ranges touch, still wrong
        # MSC Income Fund: two holdings under one copied identifier.
        ((("6384000", "-3"), ("3905000", "-3")), False),
        ((("94000000000", "-8"), ("95000000000", "-6")), False),  # far outside the rounded range
    ],
)
def test_consistent_duplicates_follow_the_interval_rule(pairs, consistent):
    assert ixbrl._consistent(_facts(*pairs)) is consistent


NIL_IN_PROSE = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"
      xmlns:ixt-sec="http://www.sec.gov/inlineXBRL/transformation/2015-08-31"
      xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:iso4217="http://www.xbrl.org/2003/iso4217"
      xmlns:us-gaap="http://fasb.org/us-gaap/2025"><body>
<div style="display:none"><ix:header><ix:resources>
  <xbrli:context id="q3"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">1</xbrli:identifier>
  </xbrli:entity><xbrli:period><xbrli:startDate>2025-07-01</xbrli:startDate><xbrli:endDate>2025-09-30</xbrli:endDate>
  </xbrli:period></xbrli:context>
  <xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
</ix:resources></ix:header></div>
<p>Depreciation expense was <ix:nonFraction name="us-gaap:Depreciation" contextRef="q3" unitRef="usd"
   decimals="INF" scale="0" format="ixt-sec:numwordsen" id="dep">nil</ix:nonFraction> for the three months
   ended September 30, 2025.</p>
</body></html>"""


def test_nil_in_words_is_a_zero_fact_not_a_refusal(tmp_path):
    # From the first full build: 211 tags read "nil", which the SEC's numwordsen accepts. Refusing
    # them dropped a dev example's target fact (Depreciation = 0) without a trace in the passage.
    from filing_extract.passages import passages

    path = tmp_path / "nil.htm"
    path.write_text(NIL_IN_PROSE)
    doc = ixbrl.parse(path)
    assert dict(doc.errors) == {}
    (fact,) = doc.facts
    assert fact.value == 0
    location, _ = passages(doc.root, doc.facts, "acc-nil")
    assert location[fact.index] == "text"


def test_document_information(doc):
    assert doc.dei["DocumentType"] == "10-K"
    assert doc.dei["EntityCentralIndexKey"] == "0000000001"


def test_canonical_spelling():
    assert ixbrl.canonical(Decimal("1.234E+9")) == "1234000000"
    assert ixbrl.canonical(Decimal("0.1250")) == "0.125"
    assert ixbrl.canonical(Decimal("-0")) == "0"
    assert ixbrl.canonical(Decimal("100")) == "100"


def test_whitespace_before_the_xml_declaration_is_repaired_and_recorded():
    doc = ixbrl.parse(b"\n  " + FIXTURE.read_bytes())
    assert doc.repairs == ["whitespace_before_xml_declaration"]
    assert len(doc.facts) == 20


def test_entities_are_not_expanded():
    # A filing is untrusted input: an external entity must not pull in a local file.
    evil = (b'<?xml version="1.0"?><!DOCTYPE html [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&x;</p></body></html>')
    root, _ = ixbrl.load(evil)
    assert "root:" not in "".join(root.itertext())


def test_malformed_attributes_are_refused_by_name():
    head = (b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL" '
            b'xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:iso4217="http://www.xbrl.org/2003/iso4217" '
            b'xmlns:us-gaap="http://fasb.org/us-gaap/2025"><body><ix:header><ix:resources>'
            b'<xbrli:context id="c"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier></xbrli:entity>'
            b'<xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>'
            b'<xbrli:unit id="u"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
            b'</ix:resources></ix:header><p>')
    tags = (b'<ix:nonFraction name="us-gaap:Assets" contextRef="c" unitRef="u" decimals="0" scale="six">1</ix:nonFraction>'
            b'<ix:nonFraction name="us-gaap:Assets" contextRef="c" unitRef="u" decimals="0" sign="+">1</ix:nonFraction>'
            b'<ix:nonFraction name="us-gaap:Assets" contextRef="c" unitRef="u" decimals="0" format="zz:num">1</ix:nonFraction>'
            b'<ix:nonFraction name="us-gaap:Assets" contextRef="c" unitRef="u" decimals="0">-1</ix:nonFraction>'
            b'<ix:nonFraction name="us-gaap:Assets" contextRef="c" unitRef="u">7</ix:nonFraction>'
            b'<ix:nonFraction name="us-gaap:Assets" contextRef="c" unitRef="u" xsi:nil="true" '
            b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"/>')
    doc = ixbrl.parse(head + tags + b"</p></body></html>")
    assert dict(doc.errors) == {"bad_scale": 1, "bad_sign": 1, "unbound_format_prefix": 1, "bad_value": 1,
                                "missing_decimals": 1}
    assert [f.is_nil for f in doc.facts] == [True]  # a nil fact needs no decimals
