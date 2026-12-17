"""The dataset's decisions, read from configs/dataset.json, and the pure functions built on them.

Everything that decides where a filing ends up lives here, as a function of the config and the
filing's own fields (its company and its filing date), never of anything we learn by reading it.
That's what makes the splits impossible to tune by peeking: a company's group is a hash of its CIK,
fixed before a single filing is downloaded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT = Path("configs/dataset.json")
# What the universe depends on (see DatasetConfig.selection_sha256).
SELECTION_KEYS = ("seed", "forms", "universe", "groups", "windows", "group_windows")
EVAL_SPLITS = ("test_entity", "test_time", "sealed")


def _unit(seed: str, purpose: str, cik: int) -> float:
    """A number in [0, 1) that depends only on the seed, the purpose and the CIK."""
    digest = hashlib.sha256(f"{seed}|{purpose}|{int(cik)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


@dataclass(frozen=True)
class DatasetConfig:
    raw: dict
    sha256: str  # of the file's bytes: manifests record it, so a changed config is a visible diff

    @classmethod
    def load(cls, path: str | Path = DEFAULT) -> DatasetConfig:
        data = Path(path).read_bytes()
        return cls(json.loads(data), hashlib.sha256(data).hexdigest())

    @property
    def seed(self) -> str:
        return self.raw["seed"]

    @property
    def forms(self) -> set[str]:
        return set(self.raw["forms"])

    @property
    def windows(self) -> dict[str, tuple[str, str]]:
        return {k: (v[0], v[1]) for k, v in self.raw["windows"].items()}

    @property
    def force_train(self) -> set[int]:
        return {int(c) for c in self.raw["groups"]["force_train"]}

    @property
    def exclude_from_evaluation(self) -> set[int]:
        return {int(c) for c in self.raw["exclude_from_evaluation"]["ciks"]}

    @property
    def priority(self) -> list[str]:
        return list(self.raw["priority"])

    def rank(self, cik: int) -> float:
        """Where the company sits in the sampling order. Taking more companies extends the same order."""
        return _unit(self.seed, "order", cik)

    def group(self, cik: int) -> str:
        """train, dev, test_entity or sealed: a hash of the CIK, so it never depends on the data."""
        if int(cik) in self.force_train:
            return "train"
        u, edge = _unit(self.seed, "group", cik), 0.0
        order, fractions = self.raw["groups"]["order"], self.raw["groups"]["fractions"]
        for name, fraction in zip(order, fractions):
            edge += fraction
            if u < edge:
                return name
        return order[-1]  # rounding: fractions summing to 0.9999...

    def group_windows(self, group: str) -> list[tuple[str, str]]:
        return [self.windows[w] for w in self.raw["group_windows"][group]]

    def split_of(self, cik: int, filed: str) -> str | None:
        """The split a filing belongs to, or None when its date is outside its company's windows."""
        group = self.group(cik)
        for name in self.raw["group_windows"][group]:
            lo, hi = self.windows[name]
            if lo <= filed <= hi:
                if group == "train":
                    return "train" if name == "history" else "test_time"
                return group
        return None

    def keep_filings(self, cik: int, filings: list[tuple[str, str, str]]) -> set[str]:
        """Of a company's (filing_date, accession, form) triples, the accessions its group uses.

        Inside each of the group's windows, the most recent filings up to the window's cap, newest
        first by date then accession. A cap is a number (that many of any form) or a number per form
        ({"10-K": 1, "10-Q": 2}). A pure function of EDGAR's history, so fetching and building agree
        on the same filings without talking to each other.
        """
        group = self.group(cik)
        keep: set[str] = set()
        for name in self.raw["group_windows"][group]:
            lo, hi = self.windows[name]
            inside = sorted((f for f in filings if lo <= f[0] <= hi), reverse=True)
            cap = self.raw.get("max_filings", {}).get(name, {}).get(group)
            if cap is None:
                chosen = inside
            elif isinstance(cap, dict):
                chosen = [f for form, n in cap.items() for f in [g for g in inside if g[2] == form][:n]]
            else:
                chosen = inside[:cap]
            keep.update(f[1] for f in chosen)
        return keep

    def selection_sha256(self) -> str:
        """A hash of the parts of this config the universe depends on: which companies qualify, and
        each one's group and windows. The universe records it instead of the whole file's hash, so
        changing a filing cap or a near-duplicate setting doesn't send it back to EDGAR (where
        listings change: re-selecting months later could pick different companies)."""
        part = {k: self.raw[k] for k in SELECTION_KEYS}
        return hashlib.sha256(json.dumps(part, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def made_this_universe(self, universe: dict) -> bool:
        return universe.get("selection_sha256") == self.selection_sha256()

    @property
    def related_families(self) -> list[list[int]]:
        return [[int(c) for c in fam] for fam in self.raw.get("related_companies", {}).get("families", [])]

    @property
    def reviewed_unrelated(self) -> list[list[int]]:
        return [sorted(int(c) for c in pair) for pair in self.raw.get("related_companies", {}).get("reviewed_unrelated", [])]

    def scored_elsewhere(self, cik: int) -> bool:
        """True for a company related to one in an earlier group (in the order train, dev,
        test_entity, sealed): it files the same combined document, or succeeded it. The model has
        seen its family's filings there, so its examples can't test a new company."""
        order = self.raw["groups"]["order"]
        for family in self.related_families:
            if int(cik) in family:
                return order.index(self.group(cik)) > min(order.index(self.group(c)) for c in family)
        return False

    def latest_model_release(self) -> str:
        return max(m["released"] for m in self.raw["candidate_models"])

    def check(self) -> list[str]:
        """Problems with the config itself; an empty list means it is consistent."""
        problems = []
        w = self.windows
        if abs(sum(self.raw["groups"]["fractions"]) - 1) > 1e-9:
            problems.append("group fractions do not sum to 1")
        if not w["history"][1] < w["test_time"][0]:
            problems.append("the history window must end before test_time starts")
        if not w["test_time"][1] < w["sealed"][0]:
            problems.append("test_time must end before the sealed window starts")
        if not self.latest_model_release() < w["test_time"][0]:
            problems.append(f"test_time starts {w['test_time'][0]}, not after the latest candidate model's release "
                            f"({self.latest_model_release()}): a candidate may have seen it in pretraining")
        if not self.exclude_from_evaluation <= self.force_train:
            problems.append("companies excluded from evaluation must be forced into train")
        members = [c for family in self.related_families for c in family]
        if len(members) != len(set(members)) or any(len(f) < 2 for f in self.related_families):
            problems.append("related_companies.families: each family needs two or more companies, each in one family")
        for window, caps in self.raw.get("max_filings", {}).items():
            for group, cap in caps.items():
                if isinstance(cap, dict) and not set(cap) <= self.forms:
                    problems.append(f"max_filings.{window}.{group} names forms that are not fetched: "
                                    f"{sorted(set(cap) - self.forms)}")
        return problems
