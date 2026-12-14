import math

import pytest

from filing_extract import power


def test_independent_examples_give_the_textbook_answer():
    # 2,000 examples, 15% disagreement, no clustering: z = 1.96 + 0.84; delta = sqrt(z^2 p / (n + z^2)).
    z = 1.959964 + 0.841621
    assert power.mde([1] * 2000, 0.15, 0.0) == pytest.approx(math.sqrt(z * z * 0.15 / (2000 + z * z)), rel=1e-4)


def test_design_effect():
    assert power.design_effect([10] * 5, 0.05) == pytest.approx(1 + 9 * 0.05)
    assert power.m_eff([1, 9]) == pytest.approx((1 + 81) / 10)  # unequal clusters weigh by size
    assert power.design_effect([1] * 100, 0.3) == 1.0


def test_more_passages_from_the_same_companies_stop_helping():
    few = power.mde([50] * 100, 0.15, 0.05)
    many = power.mde([5000] * 100, 0.15, 0.05)
    more_companies = power.mde([50] * 400, 0.15, 0.05)
    assert many > 0.75 * few  # 100x the passages, barely better
    assert more_companies < 0.55 * few  # 4x the companies, about half the detectable difference
    z = 1.959964 + 0.841621
    assert many == pytest.approx(math.sqrt(z * z * 0.15 * 0.05 / 100), rel=0.02)  # the k / rho ceiling


def test_required_examples_inverts_mde():
    n = power.required_examples(0.02, 0.15, 0.05, cluster_size=40)
    sizes = [40] * math.ceil(n / 40)
    assert power.mde(sizes, 0.15, 0.05) == pytest.approx(0.02, rel=0.01)


def test_analyse_uses_companies_or_filings_as_clusters():
    rows = [{"split": "test_entity", "cik": c, "accession": f"{c}-{f}", "n_target": i % 2}
            for c in range(10) for f in range(3) for i in range(4)]
    rows += [{"split": "test_time", "cik": c, "accession": f"{c}-{f}", "n_target": 1}
             for c in range(10) for f in range(3) for _ in range(4)]
    r = power.analyse(rows)["splits"]
    assert (r["test_entity"]["all"]["clusters"], r["test_time"]["all"]["clusters"]) == (10, 30)
    assert r["test_entity"]["positives"]["examples"] == 60
    assert r["test_entity"]["all"]["meets_target"] is False
