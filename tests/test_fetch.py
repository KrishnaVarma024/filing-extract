"""The fetcher end to end: against a fake EDGAR in-process, and killed with SIGKILL mid-download."""

import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from filing_extract import edgar, fetch
from filing_extract.ratelimit import TokenBucket
from filing_extract.store import Store, sha256_file

N_DOCS = 6
STALL = 3  # the server stops halfway through this document until the test lets it go


def accession(i):
    return f"0000000001-26-{i:06d}"


def body(i):
    return hashlib.sha256(str(i).encode()).digest() * 4096  # 128 KiB, different for each document


def submissions():
    return {"name": "Example Corp", "tickers": ["EXMP"], "filings": {"files": [], "recent": {
        "accessionNumber": [accession(i) for i in range(N_DOCS)],
        "filingDate": [f"2026-0{1 + i % 9}-15" for i in range(N_DOCS)],
        "reportDate": ["2025-12-31"] * N_DOCS, "form": ["10-Q"] * N_DOCS,
        "primaryDocument": [f"doc{i}.htm" for i in range(N_DOCS)], "isInlineXBRL": [1] * N_DOCS}}}


_SUBMISSIONS = submissions


def doc_index(path):
    return int(path.rsplit("doc", 1)[1].split(".")[0])


# --- in-process, with httpx's mock transport ---------------------------------------------------

def fake_client(requests, fail_once=()):
    failed = set()

    def handler(request):
        requests.append(request.url.path)
        if request.url.path.endswith(".json"):
            return httpx.Response(200, json=submissions())
        if request.url.path.endswith("_htm.xml"):
            i = int(request.url.path.rsplit("doc", 1)[1].split("_")[0])
            return httpx.Response(404) if i == 0 else httpx.Response(200, content=b"<xbrl>%d</xbrl>" % i)
        i = doc_index(request.url.path)
        if i in fail_once and i not in failed:
            failed.add(i)

            def broken():
                yield body(i)[:1000]
                raise httpx.ReadError("connection reset")
            return httpx.Response(200, content=broken())
        return httpx.Response(200, content=body(i))

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return edgar.Client(http=http, bucket=TokenBucket(1000), sleep=lambda s: None)


def _run(tmp_path, requests, fail_once=()):
    store = Store(tmp_path / "raw")
    try:
        return fetch.run(fake_client(requests, fail_once), store, [1], {"10-Q"}, "2026-01-01", "2026-12-31", log=lambda m: None)
    finally:
        store.close()


def test_rerun_skips_everything_already_fetched(tmp_path):
    requests = []
    first = _run(tmp_path, requests)
    assert (first.fetched, first.skipped) == (N_DOCS, 0)
    requests.clear()
    second = _run(tmp_path, requests)
    assert (second.fetched, second.skipped) == (0, N_DOCS)
    assert requests == ["/submissions/CIK0000000001.json"]  # only the listing, no documents


def test_a_broken_download_is_retried_by_the_next_run(tmp_path):
    requests = []
    first = _run(tmp_path, requests, fail_once={2})
    assert first.failed == [accession(2)] and first.fetched == N_DOCS - 1
    second = _run(tmp_path, requests)
    assert second.fetched == 1 and not second.failed
    store = Store(tmp_path / "raw")
    try:
        assert store.verify() == {"ok": N_DOCS, "missing": [], "corrupt": []}
    finally:
        store.close()


# --- a real process, a real socket, and kill -9 ------------------------------------------------

class FakeEdgar(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.hits: dict[str, int] = {}
        self.stalled = threading.Event()  # set when the server is holding the STALL document open
        self.release = threading.Event()
        self.stall_once = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):  # noqa: N802
        srv = self.server
        srv.hits[self.path] = srv.hits.get(self.path, 0) + 1
        if self.path.endswith(".json"):
            data = json.dumps(submissions()).encode()
        else:
            data = body(doc_index(self.path))
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            if self.path.endswith(f"doc{STALL}.htm") and srv.stall_once:
                srv.stall_once = False
                self.wfile.write(data[: len(data) // 2])
                self.wfile.flush()
                srv.stalled.set()
                srv.release.wait(30)
                return
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def server():
    srv = FakeEdgar()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.release.set()
    srv.shutdown()


def _cli(server, data_dir):
    url = f"http://127.0.0.1:{server.server_address[1]}"
    env = {**os.environ, "SEC_USER_AGENT": "Test Runner test@example.com"}
    return subprocess.Popen(
        [sys.executable, "-m", "filing_extract.cli", "fetch", "--ciks", "1", "--forms", "10-Q",
         "--since", "2026-01-01", "--until", "2026-12-31", "--data-dir", str(data_dir), "--rate", "50",
         "--data-base-url", url, "--archives-base-url", url],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )


def _indexed(data_dir):
    db = data_dir / "raw" / "index.sqlite"
    con = sqlite3.connect(db)
    try:
        return {r[0] for r in con.execute("SELECT accession FROM filings")}
    finally:
        con.close()


def test_fetch_resumes_after_kill_9(server, tmp_path):
    proc = _cli(server, tmp_path)
    assert server.stalled.wait(30), proc.communicate()[0]
    raw = tmp_path / "raw"
    deadline = time.monotonic() + 30
    while not list((raw / "tmp").glob("*.part")) and time.monotonic() < deadline:
        time.sleep(0.01)  # the server has sent half; wait until the client has started writing it
    # The process is now halfway through document 3, with 0-2 finished. Kill it without warning.
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(10)

    assert _indexed(tmp_path) == {accession(i) for i in range(STALL)}
    assert len(list((raw / "tmp").glob("*.part"))) == 1  # the half-written download, under a temp name
    for obj in (raw / "objects").rglob("*.htm"):
        assert sha256_file(obj) == obj.stem  # nothing incomplete ever reached objects/

    server.release.set()
    proc = _cli(server, tmp_path)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0, out
    assert "discarded 1 partial download" in out
    assert _indexed(tmp_path) == {accession(i) for i in range(N_DOCS)}
    assert list((raw / "tmp").glob("*.part")) == []

    docs = {p: n for p, n in server.hits.items() if p.endswith(".htm")}
    assert docs[f"/Archives/edgar/data/1/{accession(STALL).replace('-', '')}/doc{STALL}.htm"] == 2
    assert sum(docs.values()) == N_DOCS + 1  # only the interrupted document was fetched twice

    verify = subprocess.run([sys.executable, "-m", "filing_extract.cli", "verify", "--data-dir", str(tmp_path)],
                            capture_output=True, text=True)
    assert verify.returncode == 0 and f"{N_DOCS} files match" in verify.stdout


def test_fetch_refuses_to_start_without_a_user_agent(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "SEC_USER_AGENT"}
    r = subprocess.run([sys.executable, "-m", "filing_extract.cli", "fetch", "--ciks", "1", "--data-dir", str(tmp_path)],
                       env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "SEC_USER_AGENT" in r.stderr
    assert not (tmp_path / "raw").exists()  # refused before touching anything


def test_a_cik_that_belongs_to_another_company_stops_the_run(tmp_path):
    requests = []
    store = Store(tmp_path / "raw")
    try:
        with pytest.raises(fetch.WrongCompany, match="not MSFT"):
            fetch.run(fake_client(requests), store, [1], {"10-Q"}, "2026-01-01", "2026-12-31",
                      log=lambda m: None, tickers={1: "MSFT"})
    finally:
        store.close()
    assert requests == ["/submissions/CIK0000000001.json"]  # stopped before downloading anything


def test_a_company_whose_submissions_list_no_tickers_is_fetched_with_a_note(tmp_path, monkeypatch):
    # Found in the first full fetch: Pacific Gas & Electric (CIK 75488) is listed by the SEC under its
    # preferred shares (PCG-PE), but its submissions file has "tickers": [].
    monkeypatch.setitem(globals(), "submissions", lambda: {**_SUBMISSIONS(), "tickers": []})
    notes, requests = [], []
    store = Store(tmp_path / "raw")
    try:
        rep = fetch.run(fake_client(requests), store, [1], {"10-Q"}, "2026-01-01", "2026-12-31",
                        log=notes.append, tickers={1: "PCG-PE"})
    finally:
        store.close()
    assert rep.fetched == N_DOCS and any("can't be checked" in n for n in notes)


def test_with_instance_fetches_and_records_each_instance(tmp_path):
    requests = []
    store = Store(tmp_path / "raw")
    try:
        rep = fetch.run(fake_client(requests), store, [1], {"10-Q"}, "2026-01-01", "2026-12-31",
                        log=lambda m: None, with_instance=True)
        assert rep.instances == N_DOCS - 1 and rep.missing_instances == [accession(0)]
        sha = store.instance(accession(2))
        assert store.path(sha, ".xml").read_bytes() == b"<xbrl>2</xbrl>"
        again = fetch.run(fake_client(requests), store, [1], {"10-Q"}, "2026-01-01", "2026-12-31",
                          log=lambda m: None, with_instance=True)
        assert again.instances == 0 and again.fetched == 0  # only the missing one is asked for again
    finally:
        store.close()


def test_an_old_index_gains_the_instance_column(tmp_path):
    import sqlite3
    (tmp_path / "raw").mkdir()
    con = sqlite3.connect(tmp_path / "raw" / "index.sqlite")
    con.executescript(
        "CREATE TABLE filings (accession TEXT PRIMARY KEY, cik INTEGER NOT NULL, company TEXT, form TEXT NOT NULL,"
        " filing_date TEXT NOT NULL, report_date TEXT, primary_document TEXT NOT NULL, url TEXT NOT NULL,"
        " sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, fetched_at TEXT NOT NULL);")
    con.execute("INSERT INTO filings VALUES ('a',1,'E','10-Q','2026-01-01',NULL,'d.htm','u','s',1,'t')")
    con.commit(); con.close()
    store = Store(tmp_path / "raw")
    try:
        assert store.rows()[0]["instance_sha256"] is None and store.instance("a") is None
    finally:
        store.close()


def test_a_company_with_windows_gets_only_the_filings_its_group_uses(tmp_path):
    # Documents 0..5 are filed 2026-01-15 .. 2026-06-15; the window keeps March to May, capped at 2.
    requests = []
    store = Store(tmp_path / "raw")
    keep = lambda cik, filings: {acc for d, acc, _ in sorted(filings, reverse=True) if "2026-03-01" <= d <= "2026-05-31"}  # noqa: E731
    try:
        rep = fetch.run(fake_client(requests), store, [1], {"10-Q"}, "2026-01-01", "2026-12-31", log=lambda m: None,
                        windows={1: [("2026-03-01", "2026-05-31")]},
                        keep_filings=lambda cik, f: set(sorted(keep(cik, f))[-2:]))
        assert rep.fetched == 2 and rep.skipped_by_reason == {"outside_dates": 3, "outside_windows_or_cap": 1}
        assert sorted(r["filing_date"] for r in store.rows()) == ["2026-04-15", "2026-05-15"]
    finally:
        store.close()
