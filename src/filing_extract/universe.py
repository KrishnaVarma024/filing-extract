"""Choose the companies: a deterministic sample of listed operating companies, each with its group.

    uv run filing-extract universe --size 400

Reads the SEC's list of companies with their tickers and exchanges, keeps those on the configured
exchanges, and walks them in the order of a seeded hash of their CIK. Each company's group (train,
dev, test_entity or sealed) is another seeded hash of its CIK. A company is accepted when its
submissions file shows an operating company, not a blank-check shell, with at least one inline-XBRL
10-K or 10-Q in its group's date windows. The walk stops once `size` companies are accepted.

Two properties follow, and the tests check both:

    Deterministic:   the same company list and the same EDGAR history give the same universe.
    Prefix-stable:   asking for more companies extends the list; no accepted company changes group
                     or drops out, because neither the order nor the groups depend on the size.

The result, configs/universe.json, is committed: the EDGAR company list changes daily, so the record
of which companies were chosen, and why others weren't, has to live in the repo.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

import httpx

from . import edgar
from .config import DatasetConfig

TICKERS_PATH = "/files/company_tickers_exchange.json"


def listed_companies(payload: dict, exchanges: set[str]) -> dict[int, dict]:
    """CIK -> {ticker, name, exchange}, for companies with a ticker on one of the exchanges.

    A company with several share classes appears once per ticker; the first listed wins.
    """
    fields = payload["fields"]
    out: dict[int, dict] = {}
    for row in payload["data"]:
        r = dict(zip(fields, row))
        if r.get("exchange") in exchanges and int(r["cik"]) not in out:
            out[int(r["cik"])] = {"ticker": r["ticker"], "name": r["name"], "exchange": r["exchange"]}
    return out


def _windows_hit(rows: list[dict], windows: list[tuple[str, str]]) -> int:
    return sum(1 for r in rows if any(lo <= r["filing_date"] <= hi for lo, hi in windows))


def examine(client: edgar.Client, cfg: DatasetConfig, cik: int, data_base: str) -> tuple[str | None, dict]:
    """(reason to reject or None, facts about the company)."""
    try:
        sub = client.get_json(edgar.submissions_url(cik, data_base))
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return "no_submissions", {}
        raise
    info = {"sic": sub.get("sic") or None, "sic_description": sub.get("sicDescription") or None,
            "entity_type": sub.get("entityType")}
    u = cfg.raw["universe"]
    if sub.get("entityType") != u["entity_type"]:
        return "not_operating", info
    if (sub.get("sic") or "") in set(u["exclude_sic"]):
        return "excluded_sic", info
    windows = cfg.group_windows(cfg.group(cik))
    since, until = min(w[0] for w in windows), max(w[1] for w in windows)
    listing = edgar.list_filings(client, cik, cfg.forms, since, until, base=data_base)
    hits = _windows_hit(listing.filings, windows)
    if hits == 0:
        return "no_filings_in_windows", info
    return None, {**info, "filings_in_windows": hits}


def select(
    client: edgar.Client,
    cfg: DatasetConfig,
    size: int,
    previous: dict | None = None,
    data_base: str = edgar.DATA_BASE,
    www_base: str = edgar.ARCHIVES_BASE,
    today: str | None = None,
    log=print,
) -> dict:
    """Walk the candidates in hash order until `size` sampled companies are accepted."""
    raw = b"".join(client.stream(www_base + TICKERS_PATH) or [])
    if not raw:
        raise RuntimeError(f"{www_base + TICKERS_PATH} is missing")
    listed = listed_companies(json.loads(raw), set(cfg.raw["universe"]["exchanges"]))
    previous = previous or {}
    examined: dict[int, dict] = {int(c["cik"]): c for c in previous.get("companies", [])}
    examined.update({int(k): v for k, v in previous.get("rejected", {}).items()})

    def accept(cik: int, meta: dict, forced: bool) -> dict:
        group = cfg.group(cik)
        return {"cik": cik, "ticker": meta.get("ticker"), "name": meta.get("name"), "exchange": meta.get("exchange"),
                "group": group, "rank": round(cfg.rank(cik), 12), "forced": forced}

    companies = [c for c in previous.get("companies", [])]
    rejected = dict(previous.get("rejected", {}))
    have = {int(c["cik"]) for c in companies}

    for cik in sorted(cfg.force_train):
        if cik in have:
            continue
        reason, info = examine(client, cfg, cik, data_base)
        if reason:
            raise RuntimeError(f"forced company {cik} was rejected ({reason}): fix configs/dataset.json")
        companies.append({**accept(cik, listed.get(cik, {}), True), **info})
        have.add(cik)
        log(f"forced  {cik} {listed.get(cik, {}).get('ticker')}: train")

    sampled = sum(1 for c in companies if not c["forced"])
    for cik in sorted(listed, key=cfg.rank):
        if sampled >= size:
            break
        if cik in examined or cik in have:
            continue
        reason, info = examine(client, cfg, cik, data_base)
        if reason:
            rejected[str(cik)] = {"reason": reason, "ticker": listed[cik]["ticker"]}
            log(f"reject  {cik} {listed[cik]['ticker']}: {reason}")
            continue
        companies.append({**accept(cik, listed[cik], False), **info})
        have.add(cik)
        sampled += 1
        log(f"accept  {cik} {listed[cik]['ticker']}: {cfg.group(cik)} ({sampled}/{size})")

    if sampled < size:
        log(f"only {sampled} companies qualified; the list is exhausted")
    companies.sort(key=lambda c: (not c["forced"], c["rank"]))
    return {
        "description": "Generated by `filing-extract universe`. Do not edit by hand: extend with a larger --size.",
        "selection_sha256": cfg.selection_sha256(),
        "source": {"url_path": TICKERS_PATH, "sha256": hashlib.sha256(raw).hexdigest(),
                   "retrieved": today or date.today().isoformat(), "listed_on_exchanges": len(listed)},
        "size": size,
        "groups": dict(sorted(Counter(c["group"] for c in companies).items())),
        "rejected_by_reason": dict(sorted(Counter(r["reason"] for r in rejected.values()).items())),
        "companies": companies,
        "rejected": dict(sorted(rejected.items(), key=lambda kv: int(kv[0]))),
    }


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def main(args) -> int:
    cfg = DatasetConfig.load(args.config)
    problems = cfg.check()
    if problems:
        for p in problems:
            print(f"config: {p}")
        return 2
    out = Path(args.out)
    previous = load(out) if out.exists() else None
    if previous and not cfg.made_this_universe(previous):
        print(f"{out} was made with different selection settings in {args.config} (seed, forms, universe, "
              "groups or windows); groups may differ. Move it aside to start over.")
        return 2
    client = edgar.Client.create(edgar.user_agent(), rate=args.rate)
    try:
        result = select(client, cfg, args.size or cfg.raw["universe"]["default_size"], previous,
                        data_base=args.data_base_url, www_base=args.archives_base_url)
    except edgar.EdgarRefused as e:
        print(f"stopped: {e}")
        return 2
    finally:
        client.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{len(result['companies'])} companies {result['groups']}; rejected {result['rejected_by_reason']} -> {out}")
    return 0
