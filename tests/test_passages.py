from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from filing_extract import ixbrl
from filing_extract.passages import passages, scale_check

FIXTURE = Path(__file__).parent / "fixtures" / "rules.htm"


@pytest.fixture(scope="module")
def located():
    doc = ixbrl.parse(FIXTURE)
    location, found = passages(doc.root, doc.facts, "acc-1")
    by_id = {f.id: f for f in doc.facts}
    passage_of = {}
    for p in found:
        for idx in p.spans:
            passage_of[idx] = p
    return doc, by_id, location, found, passage_of


def test_locations(located):
    _, by_id, location, _, _ = located
    assert location[by_id["F1"].index] == "text"
    assert location[by_id["F3"].index] == "table"
    assert location[by_id["F23"].index] == "table_prose"  # a footnote laid out as a table cell
    assert location[by_id["F12"].index] == "hidden"


def test_passage_text_is_clean_and_spans_are_exact(located):
    _, by_id, _, _, passage_of = located
    p = passage_of[by_id["F1"].index]
    # No-break spaces and line breaks collapse to single spaces; the ix:header is not in any passage.
    assert p.text == "Revenue was $94.0 billion in 2025, up from $90.1 billion in 2024."
    for fid, shown in (("F1", "94.0"), ("F2", "90.1")):
        s, e = p.spans[by_id[fid].index]
        assert p.text[s:e] == shown


def test_both_nested_facts_have_the_same_span(located):
    _, by_id, _, _, passage_of = located
    p = passage_of[by_id["F8"].index]
    assert p.spans[by_id["F8"].index] == p.spans[by_id["F9"].index]
    s, e = p.spans[by_id["F8"].index]
    assert p.text[s:e] == "12,500"


def test_every_visible_fact_with_text_has_a_span(located):
    doc, _, location, _, passage_of = located
    for f in doc.facts:
        if location[f.index] != "hidden" and not f.is_nil:
            assert f.index in passage_of, f.id


def test_passage_ids_are_stable(located):
    doc, _, _, found, _ = located
    again = passages(doc.root, doc.facts, "acc-1")[1]
    assert [p.id for p in found] == [p.id for p in again]
    assert len({p.id for p in found}) == len(found)


@pytest.mark.parametrize(
    "fact_id, expected",
    [
        ("F1", "word_agrees"),  # $94.0 billion, scale 9
        ("F19", "word_agrees"),  # $94,012 million, scale 6
        ("F10", "percent_agrees"),  # 16.5%, scale -2
        ("F11", "plain"),  # "three", scale 0
        ("F21", "unstated"),  # $25,000 tagged as thousands: the text alone says $25,000
        ("F22", "word_disagrees"),  # "$5.2 million" tagged with scale 9: a label error
    ],
)
def test_scale_check(located, fact_id, expected):
    _, by_id, _, _, passage_of = located
    f = by_id[fact_id]
    p = passage_of[f.index]
    assert scale_check(p.text, p.spans[f.index], f) == expected


@pytest.mark.parametrize(
    "text, value, scale, expected",
    [
        # Found in the pilot: a negative shown in parentheses puts ")" between number and word.
        ("were $20 million and $(12) million respectively", "-12000000", 6, "word_agrees"),
        ("(189) thousand vested", "189000", 3, "word_agrees"),
        ("an increase of (2.5)% over the year", "-0.025", -2, "percent_agrees"),
        # Zero is zero whatever the scale: "No goodwill was impaired" tagged with scale 6.
        ("No goodwill was impaired", "0", 6, "zero"),
        ("ranges from 3 to 5 percent", "0.03", -2, "unstated"),  # a range: the word is too far away
        ("reduced interest by 1,076 bps and", "0.1076", -4, "bp_agrees"),
        ("by approximately two percentage points", "0.02", -2, "percent_agrees"),
        ("a spread of 45 basis points", "0.0045", -2, "bp_disagrees"),
    ],
)
def test_scale_check_cases_from_the_pilot(text, value, scale, expected):
    number = {"-12000000": "12", "189000": "189", "-0.025": "2.5", "0": "No", "0.03": "3", "0.1076": "1,076",
              "0.02": "two", "0.0045": "45"}[value]
    start = text.index(number)
    fact = SimpleNamespace(value=Decimal(value), scale=scale)
    assert scale_check(text, (start, start + len(number)), fact) == expected


DIV_TABLE = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"
      xmlns:ixt="http://www.xbrl.org/inlineXBRL/transformation/2020-02-12"
      xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:iso4217="http://www.xbrl.org/2003/iso4217"
      xmlns:us-gaap="http://fasb.org/us-gaap/2025"><body>
<div style="display:none"><ix:header><ix:resources>
  <xbrli:context id="c"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">1</xbrli:identifier>
  </xbrli:entity><xbrli:period><xbrli:instant>2025-06-30</xbrli:instant></xbrli:period></xbrli:context>
  <xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
</ix:resources></ix:header></div>
<div><div>Total deposits</div>
  <div><ix:nonFraction name="us-gaap:Deposits" contextRef="c" unitRef="usd" decimals="-3" scale="3"
       format="ixt:num-dot-decimal" id="cell">117,236</ix:nonFraction></div></div>
<p>&#8226;Loss on divestiture of $<ix:nonFraction name="us-gaap:GainLossOnSaleOfBusiness" contextRef="c"
   unitRef="usd" decimals="-8" scale="9" sign="-" format="ixt:num-dot-decimal" id="bullet">0.2</ix:nonFraction> billion.</p>
</body></html>"""


def test_a_number_alone_in_a_div_is_a_fragment_not_prose(tmp_path):
    # Found in the first full build: some filers draw tables with <div>s, so each cell became a
    # one-number "paragraph" (one 10-Q gave 1,700 of them). A short bullet is still prose.
    path = tmp_path / "div.htm"
    path.write_text(DIV_TABLE)
    doc = ixbrl.parse(path)
    location, found = passages(doc.root, doc.facts, "acc-div")
    by_id = {f.id: f for f in doc.facts}
    assert location[by_id["cell"].index] == "fragment"
    assert location[by_id["bullet"].index] == "text"
    assert {p.location for p in found} == {"fragment", "text"}
