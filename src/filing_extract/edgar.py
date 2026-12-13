"""Talking to EDGAR politely: who we are, how fast we go, and what we do when it says no.

The SEC's fair-access rules (https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data):
every request declares who is asking in its User-Agent, with a contact email, and a client stays
under 10 requests a second. A client that breaks them gets 403s, and then its whole network may be
blocked for a while. So the User-Agent is required (we refuse to start without one), the rate limit
is a token bucket, and a 403 or 429 means waiting longer, never retrying in a tight loop.

The User-Agent comes from the SEC_USER_AGENT environment variable and is never written to the repo,
the logs or the index: it holds your email.
"""

from __future__ import annotations

import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import httpx

from .ratelimit import TokenBucket

DATA_BASE = "https://data.sec.gov"
ARCHIVES_BASE = "https://www.sec.gov"
RETRY_STATUSES = {403, 429, 500, 502, 503, 504}


class EdgarRefused(RuntimeError):
    """EDGAR kept refusing after every retry: stop the run instead of hammering it."""


def user_agent(env: dict | None = None) -> str:
    ua = (env if env is not None else os.environ).get("SEC_USER_AGENT", "").strip()
    if not re.fullmatch(r".+\s+\S+@\S+\.\S+", ua):
        raise SystemExit(
            "Set SEC_USER_AGENT to your name and email, as the SEC requires, e.g.\n"
            '  export SEC_USER_AGENT="Jane Doe jane@example.com"\n'
            "It stays in your environment: nothing here writes it to disk."
        )
    return ua


@dataclass
class Client:
    """An HTTP client that is rate-limited, retries with backoff, and streams large bodies."""

    http: httpx.Client
    bucket: TokenBucket
    max_attempts: int = 6
    base_delay: float = 1.0
    max_delay: float = 60.0
    sleep: Callable[[float], None] = time.sleep
    requests: int = 0
    retries: int = 0

    @classmethod
    def create(cls, ua: str, rate: float = 8.0, timeout: float = 60.0, **kw) -> Client:
        http = httpx.Client(
            headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"},
            timeout=timeout,
            follow_redirects=True,
        )
        return cls(http=http, bucket=TokenBucket(rate), **kw)

    def close(self) -> None:
        self.http.close()

    def _delay(self, attempt: int, response: httpx.Response | None) -> float:
        retry_after = response.headers.get("Retry-After") if response is not None else None
        if retry_after and retry_after.isdigit():
            return min(self.max_delay, float(retry_after))
        # Exponential backoff with jitter, so many clients that failed together don't retry together.
        return min(self.max_delay, self.base_delay * 2**attempt) * (0.5 + random.random() / 2)

    def _send(self, url: str, stream: bool) -> httpx.Response:
        last = None
        for attempt in range(self.max_attempts):
            self.bucket.acquire()
            self.requests += 1
            try:
                request = self.http.build_request("GET", url)
                response = self.http.send(request, stream=stream)
            except httpx.TransportError as e:
                last, response = e, None
            else:
                if response.status_code not in RETRY_STATUSES:
                    return response
                response.close()
                last = response
            if attempt < self.max_attempts - 1:  # no point waiting after the last attempt
                self.retries += 1
                self.sleep(self._delay(attempt, response))
        if isinstance(last, httpx.Response):
            hint = " (403 usually means a missing or rejected User-Agent)" if last.status_code == 403 else ""
            raise EdgarRefused(f"{url}: HTTP {last.status_code} after {self.max_attempts} attempts{hint}")
        raise EdgarRefused(f"{url}: {last!r} after {self.max_attempts} attempts")

    def get_json(self, url: str) -> dict:
        r = self._send(url, stream=False)
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _body(r: httpx.Response) -> Iterator[bytes]:
        try:
            yield from r.iter_bytes(1 << 16)
        finally:
            r.close()

    def stream(self, url: str) -> Iterator[bytes] | None:
        """The body in chunks, or None for a 404. Other errors raise."""
        r = self._send(url, stream=True)
        if r.status_code == 404:
            r.close()
            return None
        if r.status_code != 200:
            r.close()
            r.raise_for_status()
        return self._body(r)


def submissions_url(cik: int, base: str = DATA_BASE) -> str:
    return f"{base}/submissions/CIK{cik:010d}.json"


def document_url(cik: int, accession: str, document: str, base: str = ARCHIVES_BASE) -> str:
    return f"{base}/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{document}"


def instance_url(document_url: str) -> str:
    """EDGAR's extracted XBRL instance for an inline document: aapl-20260926.htm -> aapl-20260926_htm.xml."""
    base, dot, ext = document_url.rpartition(".")
    return f"{base}_{ext}.xml"


def _columns_to_rows(cols: dict) -> list[dict]:
    keys = list(cols)
    return [dict(zip(keys, values)) for values in zip(*(cols[k] for k in keys))]


@dataclass
class Listing:
    company: str
    tickers: list[str]
    filings: list[dict]
    skipped: Counter  # reason -> how many filings were left out, so nothing disappears silently


def _reason(row: dict, forms: set[str], since: str, until: str) -> str | None:
    """Why a filing is left out, or None to keep it."""
    form = row["form"]
    if form not in forms:
        return "amendment" if form.endswith("/A") and form[:-2] in forms else "other_form"
    if not since <= row["filingDate"] <= until:
        return "outside_dates"
    if row.get("isInlineXBRL") != 1:
        return "not_inline"
    return None


def list_filings(
    client: Client, cik: int, forms: set[str], since: str, until: str, base: str = DATA_BASE
) -> Listing:
    """The company's inline-XBRL filings of the given forms filed in [since, until], and what was left out.

    The submissions file lists the most recent filings (at least a year's, or 1,000); older ones
    are in extra pages named in `files`, which we read when their date range overlaps ours.
    """
    data = client.get_json(submissions_url(cik, base))
    rows = _columns_to_rows(data["filings"]["recent"])
    for page in data["filings"].get("files", []):
        if page["filingTo"] >= since and page["filingFrom"] <= until:
            rows += _columns_to_rows(client.get_json(f"{base}/submissions/{page['name']}"))
    chosen, skipped = [], Counter()
    for r in rows:
        reason = _reason(r, forms, since, until)
        if reason:
            skipped[reason] += 1
            continue
        chosen.append({
            "accession": r["accessionNumber"], "cik": cik, "company": data.get("name"), "form": r["form"],
            "filing_date": r["filingDate"], "report_date": r.get("reportDate") or None,
            "primary_document": r["primaryDocument"],
        })
    chosen.sort(key=lambda r: (r["filing_date"], r["accession"]))
    return Listing(data.get("name", ""), list(data.get("tickers") or []), chosen, skipped)
