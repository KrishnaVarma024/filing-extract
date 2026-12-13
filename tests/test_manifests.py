"""The leak checks and the power target, on the real committed manifests.

These run in CI on every pull request. Until the first full build is committed they skip; after
that, a pull request that leaks, or shrinks a test split below its power target, cannot merge.
"""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from filing_extract import leakcheck, power

MANIFESTS = Path("data/manifests")
pytestmark = pytest.mark.skipif(not (MANIFESTS / "splits.json").exists(),
                                reason="no committed manifests yet: they arrive with the first full build")


def test_committed_splits_pass_every_leak_check():
    assert leakcheck.check(MANIFESTS) == []


def test_committed_test_splits_meet_their_power_target():
    rows = pq.read_table(MANIFESTS / "examples.parquet", columns=["split", "cik", "accession", "n_target"]).to_pylist()
    result = power.analyse(rows)["splits"]
    for split in power.TARGET_POINTS:
        assert result[split]["all"]["meets_target"], (split, result[split]["all"]["mde_points"])
