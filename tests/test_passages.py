from pathlib import Path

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
