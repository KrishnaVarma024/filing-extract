from decimal import Decimal

import pytest

from filing_extract import transforms as t


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,234,567.89", "1234567.89"),
        ("94.0", "94.0"),
        ("1 234", "1234"),
        ("1 234.5", "1234.5"),  # no-break space between groups, as Word exports it
        (" 12 ", "12"),  # surrounding whitespace is not part of the number
        ("0.5", "0.5"),
        ("1,23,456", "123456"),  # the registry doesn't insist on groups of three, so neither do we
    ],
)
def test_num_dot_decimal(text, expected):
    assert t.num_dot_decimal(text) == Decimal(expected)


@pytest.mark.parametrize("text", ["", "abc", "-5", "1.2.3", "1,234.", "12a", "(279)"])
def test_num_dot_decimal_refuses(text):
    # A sign or parentheses inside the tag is not allowed: the sign belongs in sign="-".
    with pytest.raises(t.TransformError):
        t.num_dot_decimal(text)


def test_comma_decimal_and_apostrophe_variants():
    assert t.num_comma_decimal("1.234.567,89") == Decimal("1234567.89")
    assert t.num_comma_decimal("1 234,5") == Decimal("1234.5")
    assert t.num_dot_decimal_apos("1'234'567.5") == Decimal("1234567.5")
    assert t.num_comma_decimal_apos("1'234,5") == Decimal("1234.5")


def test_num_unit_decimal_reads_the_fraction_as_hundredths():
    assert t.num_unit_decimal("5 dollars 50 cents") == Decimal("5.50")
    assert t.num_unit_decimal("5 dollars 5 cents") == Decimal("5.05")
    assert t.num_unit_decimal("1,200 euros") == Decimal("1200")


@pytest.mark.parametrize("text", ["—", "-", "–", "nil", ""])
def test_fixed_zero_ignores_the_text(text):
    assert t.fixed_zero(text) == 0


@pytest.mark.parametrize(
    "text, expected",
    [("two", 2), ("Three", 3), ("twenty-one", 21), ("one hundred and five", 105), ("no", 0), ("None", 0),
     ("nil", 0), ("Nil", 0), (" nil ", 0),  # the SEC accepts nil; the first build found it 211 times
     ("three million", 3_000_000), ("twelve thousand five hundred", 12_500)],
)
def test_num_words_en(text, expected):
    assert t.num_words_en(text) == expected


def test_num_words_en_refuses_non_numbers():
    with pytest.raises(t.TransformError):
        t.num_words_en("several")


def test_plain_decimal_has_no_separators_and_no_sign():
    assert t.plain_decimal("1234.50") == Decimal("1234.50")
    for bad in ("1,234", "-5", "1e3", ""):
        with pytest.raises(t.TransformError):
            t.plain_decimal(bad)


def test_tr3_and_tr4_names_are_the_same_rules():
    assert t.apply(t.TR3, "numdotdecimal", "1,234.5") == t.apply(t.TR4, "num-dot-decimal", "1,234.5")
    assert t.apply(t.TR3, "zerodash", "—") == t.apply(t.TR4, "fixed-zero", "—") == 0
    assert t.apply(t.TR5, "num-dot-decimal", "7") == 7


def test_unknown_rule_is_unsupported_not_guessed():
    with pytest.raises(t.TransformError, match="unsupported"):
        t.apply(t.TR4, "num-roman", "XII")
    # The right name in the wrong registry is also unknown: TR4 has no "numdotdecimal".
    with pytest.raises(t.TransformError, match="unsupported"):
        t.apply(t.TR4, "numdotdecimal", "1")
