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
    missing: list[str] = field(default_factory=list)  # 404: listed by the SEC but not there
    failed: list[str] = field(default_factory=list)  # broke mid-download; the next run retries
    leftovers_cleaned: int = 0
    requests: int = 0
    retries: int = 0
    seconds: float = 0.0


def load_pilot(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    return {
        "ciks": [int(c["cik"]) for c in cfg["companies"]],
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
) -> FetchReport:
    t0 = time.monotonic()
    rep = FetchReport(companies=len(ciks))
    rep.leftovers_cleaned = store.clean_tmp()
    if rep.leftovers_cleaned:
        log(f"discarded {rep.leftovers_cleaned} partial download(s) from an interrupted run")
    for cik in ciks:
        name, filings = edgar.list_filings(client, cik, forms, since, until, base=data_base)
        rep.listed += len(filings)
        todo = [f for f in filings if not store.have(f["accession"])]
        rep.skipped += len(filings) - len(todo)
        log(f"{name or cik}: {len(filings)} filings, {len(filings) - len(todo)} already here")
        for f in todo:
            f["url"] = edgar.document_url(cik, f["accession"], f["primary_document"], base=archives_base)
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
    rep.requests, rep.retries = client.requests, client.retries
    rep.seconds = round(time.monotonic() - t0, 1)
    return rep


def main(args) -> int:
    if args.pilot:
        sel = load_pilot(args.pilot)
    else:
        sel = {"ciks": [int(c) for c in args.ciks.split(",")], "forms": set(args.forms.split(",")),
               "since": args.since, "until": args.until}
    client = edgar.Client.create(edgar.user_agent(), rate=args.rate)
    store = Store(Path(args.data_dir) / "raw")
    try:
        rep = run(client, store, sel["ciks"], sel["forms"], sel["since"], sel["until"],
                  data_base=args.data_base_url, archives_base=args.archives_base_url)
    except edgar.EdgarRefused as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 2
    finally:
        client.close()
        store.close()
    print(
        f"done in {rep.seconds}s: {rep.fetched} fetched ({rep.bytes / 1e6:.1f} MB), {rep.skipped} already here, "
        f"{len(rep.missing)} missing, {len(rep.failed)} failed; {rep.requests} requests, {rep.retries} retries"
    )
    return 1 if rep.failed else 0
