from collections import Counter
from pathlib import Path

import pytest

from filing_extract import crosscheck, ixbrl

FIXTURE = Path(__file__).parent / "fixtures" / "rules.htm"


def test_compare_counts_both_sides():
    a = Counter({("c", "x", "u", "1"): 2, ("c", "y", "u", "2"): 1})
    b = Counter({("c", "x", "u", "1"): 1, ("c", "z", "u", "3"): 1})
    r = crosscheck.compare(a, b)
    assert (r["agree"], r["only_ours"], r["only_theirs"]) == (1, 2, 1)
    r = crosscheck.compare(a, b, as_sets=True)  # a fact repeated on one side only once on the other
    assert (r["agree"], r["only_ours"], r["only_theirs"]) == (1, 1, 1)


def test_arelle_agrees_on_every_fact_we_accept():
    pytest.importorskip("arelle")
    r = crosscheck.run(FIXTURE)["arelle"]
    # Everything we read, Arelle reads identically: concept, context, unit and exact value.
    assert r["only_ours"] == 0 and r["agree"] == 19
    # "three" uses the SEC's own rule, which plain Arelle doesn't implement.
    assert r["not_checked_sec_transforms"] == 1
    # The rest of Arelle's facts are tags we refuse on purpose: it reads values against contexts
    # and units that don't exist ('c-nope', 'eur') or don't resolve ('c-bad'), and marks the two
    # bad formats as transform errors. Refusing is the point: a guess would become a gold label.
    for concept, context, unit, value in r["only_theirs_samples"]:
        assert concept.endswith("}Assets")
        assert context in ("c-nope", "c-bad") or unit == "eur" or value.startswith("unreadable")


def test_sec_instance_reader(tmp_path):
    inst = tmp_path / "x_htm.xml"
    inst.write_text(
        '<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:us-gaap="http://fasb.org/us-gaap/2025" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<us-gaap:Revenues contextRef="c-dur" unitRef="usd" decimals="-8">94000000000</us-gaap:Revenues>'
        '<us-gaap:NonoperatingIncomeExpense contextRef="c-dur" unitRef="usd" decimals="-6">-279000000</us-gaap:NonoperatingIncomeExpense>'
        '<us-gaap:CommitmentsAndContingencies contextRef="c-inst" unitRef="usd" xsi:nil="true"/>'
        '<us-gaap:DocumentText contextRef="c-dur">not numeric: no unitRef</us-gaap:DocumentText>'
        "</xbrli:xbrl>"
    )
    keys = crosscheck.sec_instance(inst)
    ns = "{http://fasb.org/us-gaap/2025}"
    assert keys == Counter({
        (f"{ns}Revenues", "c-dur", "usd", "94000000000"): 1,
        (f"{ns}NonoperatingIncomeExpense", "c-dur", "usd", "-279000000"): 1,
        (f"{ns}CommitmentsAndContingencies", "c-inst", "usd", "nil"): 1,
    })
    ours = crosscheck.ours(ixbrl.parse(FIXTURE))
    assert all(k in ours for k in keys)


def test_cli_exit_code_reflects_disagreement(tmp_path):
    pytest.importorskip("arelle")
    out = tmp_path / "cc.json"
    # The fixture includes refused tags Arelle reads anyway, so this file disagrees: exit 1.
    assert crosscheck.main([str(FIXTURE)], None, True, str(out)) == 1
    assert out.exists()
