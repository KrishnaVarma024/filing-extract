"""Download the inline-XBRL 10-K and 10-Q filings for a list of companies, resumably.

    uv run filing-extract fetch --pilot configs/pilot.json

Stop it at any moment (Ctrl-C, a crash, a closed laptop) and run the same command again: filings
already in the index are skipped, a half-written download is discarded, and nothing finished is
fetched twice. See store.py for why that holds.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import edgar
from .store import Store


@dataclass
class FetchReport:
    companies: int = 0
    listed: int = 0
    skipped: int = 0
    fetched: int = 0
    bytes: int = 0
    skipped_by_reason: Counter = field(default_factory=Counter)  # filings left out of the listing
    missing: list[str] = field(default_factory=list)  # 404: listed by the SEC but not there
    failed: list[str] = field(default_factory=list)  # broke mid-download; the next run retries
    instances: int = 0  # SEC instances fetched (with_instance)
    missing_instances: list[str] = field(default_factory=list)
    leftovers_cleaned: int = 0
    requests: int = 0
    retries: int = 0
    seconds: float = 0.0


class WrongCompany(RuntimeError):
    """The CIK in the config belongs to a company without the configured ticker."""


def load_pilot(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    return {
        "ciks": [int(c["cik"]) for c in cfg["companies"]],
        "tickers": {int(c["cik"]): c["ticker"] for c in cfg["companies"] if c.get("ticker")},
        "forms": set(cfg["forms"]),
        "since": cfg["since"],
        "until": cfg["until"],
    }


def run(
    client: edgar.Client,
    store: Store,
    ciks: list[int],
    forms: set[str],
    since: str,
    until: str,
    data_base: str = edgar.DATA_BASE,
    archives_base: str = edgar.ARCHIVES_BASE,
    log=print,
    tickers: dict[int, str] | None = None,
    with_instance: bool = False,
    windows: dict[int, list[tuple[str, str]]] | None = None,
    keep_filings=None,
) -> FetchReport:
    """Fetch each company's filings in [since, until], or, for a company in `windows`, only those
    filed inside one of its windows (a sealed company needs nothing from before its window)."""
    t0 = time.monotonic()
    rep = FetchReport(companies=len(ciks))
    rep.leftovers_cleaned = store.clean_tmp()
    if rep.leftovers_cleaned:
        log(f"discarded {rep.leftovers_cleaned} partial download(s) from an interrupted run")
    for cik in ciks:
        mine = (windows or {}).get(cik)
        lo, hi = (min(w[0] for w in mine), max(w[1] for w in mine)) if mine else (since, until)
        listing = edgar.list_filings(client, cik, forms, lo, hi, base=data_base)
        expected = (tickers or {}).get(cik)
        if expected and not listing.tickers:
            # Some issuers list only preferred shares or notes (Pacific Gas & Electric's PCG-PE) and the
            # SEC gives their submissions file no tickers: nothing to confirm, and nothing contradicts.
            log(f"CIK {cik} ({listing.company}): its submissions file lists no tickers, so {expected} can't be checked")
        elif expected and expected.upper() not in {t.upper() for t in listing.tickers}:
            raise WrongCompany(f"CIK {cik} is {listing.company!r} (tickers {listing.tickers}), not {expected}")
        name, filings = listing.company, listing.filings
        if mine:
            keep = keep_filings(cik, [(f["filing_date"], f["accession"], f["form"]) for f in filings]) if keep_filings else {
                f["accession"] for f in filings if any(a <= f["filing_date"] <= b for a, b in mine)}
            if len(keep) < len(filings):
                listing.skipped["outside_windows_or_cap"] += len(filings) - len(keep)
            filings = [f for f in filings if f["accession"] in keep]
        rep.listed += len(filings)
        rep.skipped_by_reason.update(listing.skipped)
        todo = [f for f in filings if not store.have(f["accession"])]
        rep.skipped += len(filings) - len(todo)
        left_out = ", ".join(f"{n} {k}" for k, n in sorted(listing.skipped.items()))
        log(f"{name or cik}: {len(filings)} filings, {len(filings) - len(todo)} already here"
            + (f"; left out: {left_out}" if left_out else ""))
        for f in filings:
            f["url"] = edgar.document_url(cik, f["accession"], f["primary_document"], base=archives_base)
            if f in todo:
                try:
                    body = client.stream(f["url"])
                    if body is None:
                        rep.missing.append(f["accession"])
                        log(f"  {f['accession']} {f['form']}: not found (404)")
                        continue
                    stored = store.write(body)
                except httpx.HTTPError as e:
                    rep.failed.append(f["accession"])
                    log(f"  {f['accession']} {f['form']}: failed mid-download ({type(e).__name__}); rerun to retry")
                    continue
                store.record(f, stored)
                rep.fetched += 1
                rep.bytes += stored.bytes
                log(f"  {f['accession']} {f['form']} {f['filing_date']}: {stored.bytes / 1e6:.1f} MB")
            if with_instance and not store.instance(f["accession"]):
                try:
                    body = client.stream(edgar.instance_url(f["url"]))
                    if body is None:
                        rep.missing_instances.append(f["accession"])
                        continue
                    store.record_instance(f["accession"], store.write(body, suffix=".xml"))
                    rep.instances += 1
                except httpx.HTTPError:
                    rep.failed.append(f["accession"] + " (instance)")
    rep.requests, rep.retries = client.requests, client.retries
    rep.seconds = round(time.monotonic() - t0, 1)
    return rep


def load_universe(path: str | Path, config: str | Path) -> dict:
    """The universe's companies, each with the date windows its group needs."""
    from .config import DatasetConfig

    cfg = DatasetConfig.load(config)
    uni = json.loads(Path(path).read_text())
    if not cfg.made_this_universe(uni):
        raise SystemExit(f"{path} was made with different selection settings in {config}: rerun `filing-extract universe`")
    companies = uni["companies"]
    return {
        "ciks": [int(c["cik"]) for c in companies],
        "tickers": {int(c["cik"]): c["ticker"] for c in companies if c.get("ticker")},
        "forms": cfg.forms,
        "since": min(w[0] for w in cfg.windows.values()),
        "until": max(w[1] for w in cfg.windows.values()),
        "windows": {int(c["cik"]): cfg.group_windows(cfg.group(int(c["cik"]))) for c in companies},
        "keep_filings": cfg.keep_filings,
    }


def main(args) -> int:
    if args.universe:
        sel = load_universe(args.universe, args.config)
    elif args.pilot:
        sel = load_pilot(args.pilot)
    else:
        sel = {"ciks": [int(c) for c in args.ciks.split(",")], "forms": set(args.forms.split(",")),
               "since": args.since, "until": args.until}
    client = edgar.Client.create(edgar.user_agent(), rate=args.rate)
    store = Store(Path(args.data_dir) / "raw")
    try:
        rep = run(client, store, sel["ciks"], sel["forms"], sel["since"], sel["until"],
                  data_base=args.data_base_url, archives_base=args.archives_base_url, tickers=sel.get("tickers"),
                  with_instance=args.with_instance, windows=sel.get("windows"),
                  keep_filings=sel.get("keep_filings"))
    except (edgar.EdgarRefused, WrongCompany) as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 2
    finally:
        client.close()
        store.close()
    print(
        f"done in {rep.seconds}s: {rep.fetched} fetched ({rep.bytes / 1e6:.1f} MB), {rep.skipped} already here, "
        f"{len(rep.missing)} missing, {len(rep.failed)} failed; {rep.requests} requests, {rep.retries} retries"
    )
    if rep.skipped_by_reason:
        print("left out of listings: " + ", ".join(f"{n} {k}" for k, n in sorted(rep.skipped_by_reason.items())))
    return 1 if rep.failed else 0
