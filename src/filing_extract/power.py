"""How small a difference between two models can each evaluation split detect?

    uv run filing-extract power

Phase 3 onward compares models on the same examples (a paired comparison). Per example, the
difference in exact match is d = +1 (B right, A wrong), -1, or 0. Its mean is the difference in
accuracy, delta; its variance is p_disc - delta^2, where p_disc is the share of examples where the
models disagree. With n independent examples, a two-sided test at level alpha has power 1 - beta
to detect delta when

    delta = z * sqrt((p_disc - delta^2) / n),   z = z(1 - alpha/2) + z(1 - beta)

so the minimum detectable effect (MDE) is delta = sqrt(z^2 p_disc / (n + z^2)).

Examples are not independent. Passages from one company share its writing, its boilerplate and its
tagging habits, so if a model fails on one it is likelier to fail on the next. With clusters of
sizes m_1..m_k and intra-cluster correlation rho, the variance grows by the design effect

    DE = 1 + (m_eff - 1) rho,    m_eff = sum(m_i^2) / sum(m_i)

and n is replaced by the effective sample size n / DE. Which clusters? The unit that was sampled.
test_entity, dev and sealed sample companies (new ones), so their clusters are companies. test_time
uses every training company and samples their later filings, so its clusters are filings.

The consequence, and the reason this module exists before any model does: as n grows with the
number of companies k fixed, n / DE approaches k / rho. More passages from the same companies stop
helping; only more companies do. That is why configs/dataset.json gives the held-out groups as
many companies as training, with few filings each.

p_disc and rho aren't known until two models exist. The planning values below are assumptions,
stated here and in the dataset card, with a grid around them. Phase 3 measures both on dev from its
baselines and reruns this analysis with the measured values.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import pyarrow.parquet as pq

PLANNING = {"p_disc": 0.15, "icc": 0.05, "alpha": 0.05, "power": 0.80}
TARGET_POINTS = {"test_entity": 2.0, "test_time": 2.0}  # sealed and dev: reported, not required
CLUSTER = {"dev": "cik", "test_entity": "cik", "sealed": "cik", "test_time": "accession"}
GRID_P = (0.05, 0.10, 0.15, 0.25)
GRID_ICC = (0.0, 0.02, 0.05, 0.10)


def _z(alpha: float, power: float) -> float:
    nd = NormalDist()
    return nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)


def m_eff(sizes: list[int]) -> float:
    total = sum(sizes)
    return sum(m * m for m in sizes) / total if total else 0.0


def design_effect(sizes: list[int], icc: float) -> float:
    return 1 + (m_eff(sizes) - 1) * icc


def mde(sizes: list[int], p_disc: float, icc: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """The smallest true accuracy difference (a fraction) detected with the given power."""
    n = sum(sizes)
    if n == 0:
        return math.inf
    z = _z(alpha, power)
    n_eff = n / design_effect(sizes, icc)
    return math.sqrt(z * z * p_disc / (n_eff + z * z))


def required_examples(delta: float, p_disc: float, icc: float, cluster_size: float,
                      alpha: float = 0.05, power: float = 0.80) -> float:
    """Examples needed to detect `delta`, in clusters of `cluster_size`; inf if no number suffices."""
    z = _z(alpha, power)
    n_eff = z * z * (p_disc - delta * delta) / (delta * delta)
    de_per = (cluster_size - 1) * icc
    return n_eff * (1 + de_per)


def analyse(rows: list[dict]) -> dict:
    """rows: the manifest (split, cik, accession, n_target, and form if present). Returns a result per
    evaluation split: all examples, those with facts, and each form on its own. The evaluation splits
    are mostly 10-Qs (test_time and sealed by the calendar), so a 10-K score needs its own power."""
    out = {"planning": PLANNING, "target_points": TARGET_POINTS, "cluster_unit": CLUSTER, "splits": {}}
    for split, unit in CLUSTER.items():
        mine = [r for r in rows if r["split"] == split]
        subsets = [("all", mine), ("positives", [r for r in mine if r["n_target"]])]
        subsets += [(form, [r for r in mine if r["form"] == form])
                    for form in sorted({r["form"] for r in mine if "form" in r})]
        for subset, chosen in subsets:
            sizes = sorted(Counter(r[unit] for r in chosen).values())
            plan = mde(sizes, PLANNING["p_disc"], PLANNING["icc"], PLANNING["alpha"], PLANNING["power"])
            entry = {
                "examples": len(chosen), "clusters": len(sizes), "m_eff": round(m_eff(sizes), 2),
                "design_effect": round(design_effect(sizes, PLANNING["icc"]), 3),
                "mde_points": round(100 * plan, 2),
                "grid_mde_points": {f"p={p:.2f}": {f"icc={r:.2f}": round(100 * mde(sizes, p, r), 2) for r in GRID_ICC}
                                    for p in GRID_P},
            }
            if subset == "all" and split in TARGET_POINTS:
                entry["meets_target"] = entry["mde_points"] <= TARGET_POINTS[split]
            out["splits"].setdefault(split, {})[subset] = entry
    return out


def main(args) -> int:
    path = Path(args.manifests) / "examples.parquet"
    columns = ["split", "cik", "accession", "n_target"]
    columns += ["form"] if "form" in pq.read_schema(path).names else []
    rows = pq.read_table(path, columns=columns).to_pylist()
    result = analyse(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    p = PLANNING
    print(f"planning: disagreement {p['p_disc']:.0%}, intra-cluster correlation {p['icc']}, "
          f"alpha {p['alpha']}, power {p['power']:.0%}")
    ok = True
    for split, r in result["splits"].items():
        a = r["all"]
        verdict = ""
        if "meets_target" in a:
            verdict = "meets" if a["meets_target"] else "MISSES"
            verdict += f" the {TARGET_POINTS[split]:.1f}-point target"
            ok &= a["meets_target"]
        print(f"{split:12} {a['examples']:7,} examples in {a['clusters']:5,} clusters ({CLUSTER[split]}), "
              f"design effect {a['design_effect']:.2f}: detects {a['mde_points']:.2f} points  {verdict}")
        for form in (k for k in r if k not in ("all", "positives")):
            f = r[form]
            print(f"  {form:10} {f['examples']:7,} examples in {f['clusters']:5,} clusters: "
                  f"detects {f['mde_points']:.2f} points (reported, no target)")
    return 0 if ok else 1
