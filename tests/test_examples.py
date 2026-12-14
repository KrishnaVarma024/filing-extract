import json

from filing_extract import examples
from synth import fact, passage

LISTED = {"us-gaap:Revenues", "us-gaap:NetIncomeLoss"}
TEXT = "Revenue was $94.0 billion in 2025, up from $90.1 billion in 2024; net income was $3.2 billion."


def row(facts, text=TEXT, **kw):
    return passage(text, facts, **kw)


def test_target_is_canonical_ordered_and_minimal():
    facts = [
        fact(TEXT, "3.2", "us-gaap:NetIncomeLoss", "3200000000"),
        fact(TEXT, "90.1", value="90100000000", period={"start": "2024-01-01", "end": "2024-12-31"}),
        fact(TEXT, "94.0"),
        fact(TEXT, "2025", "us-gaap:SomethingElse", "2025", check="plain"),  # not on the list
    ]
    ex, counts = examples.make(row(facts), LISTED)
    target = json.loads(ex["target"])
    assert [f["value"] for f in target] == ["94000000000", "90100000000", "3200000000"]  # order of appearance
    assert list(target[0]) == ["concept", "value", "unit", "period", "dims"]
    assert ex["target"] == examples.canonical_json(target)  # one way to write it
    assert (ex["n_target"], ex["n_other_facts"]) == (3, 1)
    assert [e["shown"] for e in json.loads(ex["evidence"])] == ["94.0", "90.1", "3.2"]
    assert not counts


def test_a_passage_with_only_unlisted_facts_is_a_negative():
    ex, _ = examples.make(row([fact(TEXT, "94.0", "us-gaap:Other")]), LISTED)
    assert ex["target"] == "[]" and ex["n_target"] == 0 and ex["n_other_facts"] == 1


def test_a_contradicted_magnitude_drops_the_passage():
    ex, counts = examples.make(row([fact(TEXT, "94.0", check="word_disagrees"), fact(TEXT, "90.1")]), LISTED)
    assert ex is None and counts["label_mismatch"] == 1 and counts["label_mismatch_fact:word_disagrees"] == 1


def test_nil_and_repeated_facts_are_dropped_from_the_target_and_counted():
    facts = [fact(TEXT, "94.0"), fact(TEXT, "90.1", value=None), fact(TEXT, "94.0")]
    ex, counts = examples.make(row(facts), LISTED)
    assert ex["n_target"] == 1 and counts == {"nil_target_fact": 1, "duplicate_target_fact": 1}


def test_two_values_for_one_fact_drop_the_passage():
    ex, counts = examples.make(row([fact(TEXT, "94.0"), fact(TEXT, "90.1", value="90100000000")]), LISTED)
    assert ex is None and counts["conflicting_values"] == 1


def test_dims_are_part_of_the_fact_and_sorted():
    f1 = fact(TEXT, "94.0", dims=[("srt:ProductOrServiceAxis", "us-gaap:ServiceMember")])
    f2 = fact(TEXT, "90.1", value="90100000000", dims=[("us-gaap:StatementBusinessSegmentsAxis", "x:CloudMember"),
                                                      ("srt:ProductOrServiceAxis", "us-gaap:ServiceMember")])
    ex, _ = examples.make(row([f1, f2]), LISTED)
    target = json.loads(ex["target"])
    assert target[1]["dims"] == sorted(target[1]["dims"]) and len(target) == 2  # different dims: two facts


def test_too_long_is_dropped():
    text = "Revenue was $94.0 billion. " + "x " * 3000
    ex, counts = examples.make(passage(text, [fact(text, "94.0")]), LISTED)
    assert ex is None and counts["too_long"] == 1


def test_untagged_amounts_count_money_and_percent_not_years():
    text = "In 2025, revenue was $94.0 billion and margin 12%; we also paid $3 million in fees on March 31, 2025."
    tagged = [fact(text, "94.0")["span"]]
    assert examples.untagged_amounts(text, tagged) == 2  # "12%" and "$3 million"; years and dates don't count
