import httpx
import pytest

from filing_extract import edgar
from filing_extract.ratelimit import TokenBucket


def client(handler, sleeps=None):
    sleeps = sleeps if sleeps is not None else []
    http = httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": "Test test@example.com"})
    return edgar.Client(http=http, bucket=TokenBucket(1000), sleep=sleeps.append, max_attempts=4)


@pytest.mark.parametrize("ua", ["", "jane@example.com", "Jane Doe", "Jane Doe jane@example"])
def test_user_agent_needs_a_name_and_an_email(ua):
    with pytest.raises(SystemExit):
        edgar.user_agent({"SEC_USER_AGENT": ua})


def test_user_agent_accepted():
    assert edgar.user_agent({"SEC_USER_AGENT": " Jane Doe jane@example.com "}) == "Jane Doe jane@example.com"


def test_retries_a_429_after_the_server_says_how_long():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json={"ok": True})

    sleeps = []
    c = client(handler, sleeps)
    assert c.get_json("https://data.sec.gov/x") == {"ok": True}
    assert sleeps == [7.0] and c.retries == 1
    assert calls[0].headers["User-Agent"] == "Test test@example.com"


def test_backs_off_exponentially_then_gives_up():
    sleeps = []
    c = client(lambda r: httpx.Response(403), sleeps)
    with pytest.raises(edgar.EdgarRefused, match="403.*User-Agent"):
        c.get_json("https://data.sec.gov/x")
    assert len(sleeps) == 3  # 4 attempts, 3 waits: nothing to wait for after the last one
    # Jitter makes each delay between half and all of 1, 2 and 4 seconds.
    for s, cap in zip(sleeps, (1, 2, 4)):
        assert cap / 2 <= s <= cap


def test_network_errors_are_retried():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            raise httpx.ConnectError("reset")
        return httpx.Response(200, content=b"body")

    assert b"".join(client(handler).stream("https://www.sec.gov/doc.htm")) == b"body"


def test_404_means_missing_not_retried():
    calls = []
    c = client(lambda r: calls.append(1) or httpx.Response(404))
    assert c.stream("https://www.sec.gov/gone.htm") is None
    assert len(calls) == 1


def _submissions(forms, dates, inline=None):
    n = len(forms)
    return {
        "accessionNumber": [f"0000000001-26-{i:06d}" for i in range(n)], "filingDate": dates,
        "reportDate": ["2025-12-31"] * n, "form": forms, "primaryDocument": [f"d{i}.htm" for i in range(n)],
        "isInlineXBRL": inline or [1] * n,
    }


def test_list_filings_filters_and_reads_older_pages():
    recent = _submissions(["10-K", "4", "10-Q", "10-Q", "8-K"], ["2026-02-01", "2026-02-02", "2026-05-01", "2026-08-01", "2026-03-01"],
                          inline=[1, 0, 1, 0, 1])
    older = _submissions(["10-Q", "10-Q"], ["2025-11-01", "2024-05-01"])
    older["accessionNumber"] = ["0000000001-25-000001", "0000000001-24-000001"]
    pages = {
        "/submissions/CIK0000000001.json": {"name": "Example Corp", "filings": {"recent": recent, "files": [
            {"name": "CIK0000000001-submissions-001.json", "filingFrom": "2020-01-01", "filingTo": "2025-12-31"}]}},
        "/submissions/CIK0000000001-submissions-001.json": older,
    }
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json=pages[request.url.path])

    listing = edgar.list_filings(client(handler), 1, {"10-K", "10-Q"}, "2025-06-01", "2026-12-31")
    name, rows = listing.company, listing.filings
    assert name == "Example Corp"
    # Kept: inline 10-K and 10-Q in range, oldest first. Dropped: the Form 4 and 8-K (other forms),
    # the 2026-08 10-Q (not inline XBRL), the 2024 10-Q (before the range).
    assert [(r["form"], r["filing_date"]) for r in rows] == [("10-Q", "2025-11-01"), ("10-K", "2026-02-01"), ("10-Q", "2026-05-01")]
    assert len(seen) == 2
    # Nothing disappears silently: every row that wasn't kept is counted under a reason.
    assert listing.skipped == {"other_form": 2, "not_inline": 1, "outside_dates": 1}
    assert len(rows) + sum(listing.skipped.values()) == 7


def test_amendments_are_counted_separately():
    sub = {"name": "E", "filings": {"files": [], "recent": _submissions(["10-K/A", "10-Q/A", "S-1"], ["2026-02-01"] * 3)}}
    listing = edgar.list_filings(client(lambda r: httpx.Response(200, json=sub)), 1, {"10-K", "10-Q"}, "2026-01-01", "2026-12-31")
    assert listing.filings == [] and listing.skipped == {"amendment": 2, "other_form": 1}


def test_older_pages_outside_the_range_are_not_fetched():
    pages = {"/submissions/CIK0000000001.json": {"name": "E", "filings": {"recent": _submissions(["10-K"], ["2026-02-01"]),
             "files": [{"name": "old.json", "filingFrom": "1994-01-01", "filingTo": "2015-01-01"}]}}}
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json=pages[request.url.path])

    edgar.list_filings(client(handler), 1, {"10-K"}, "2025-01-01", "2026-12-31")
    assert seen == ["/submissions/CIK0000000001.json"]


def test_document_url():
    assert edgar.document_url(320193, "0000320193-26-000026", "aapl-20260926.htm") == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm")
