"""Where fetched filings live: files named by their SHA-256, and an index of what we have.

Two rules make a crash at any moment harmless:

1. A file is written under a temporary name, flushed to disk, and only then renamed to its hash.
   A rename within one filesystem is atomic, so `objects/` only ever holds complete files, and a
   file's name proves its content (`verify` checks exactly that).
2. The index row is committed after the rename. If we die between the two, the file is there
   without a row; the next run downloads it again and the rename lands on identical bytes. The
   opposite order would be the bug: a row saying we have a file that was never finished.

Content addressing also means a document fetched twice is stored once, and a changed document can't
silently overwrite the old one: it gets a different name.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS filings (
    accession        TEXT PRIMARY KEY,   -- 0000320193-26-000026: the SEC's id for one filing
    cik              INTEGER NOT NULL,   -- the company
    company          TEXT,
    form             TEXT NOT NULL,      -- 10-K or 10-Q
    filing_date      TEXT NOT NULL,      -- when the SEC received it
    report_date      TEXT,               -- the period it reports on
    primary_document TEXT NOT NULL,
    url              TEXT NOT NULL,
    sha256           TEXT NOT NULL,      -- the stored file is objects/<sha256[:2]>/<sha256>.htm
    bytes            INTEGER NOT NULL,
    fetched_at       TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Stored:
    sha256: str
    bytes: int


class Store:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.objects = self.root / "objects"
        self.tmp = self.root / "tmp"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "index.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        # Migration: indexes made before instances were fetched lack the column. Add it, never rebuild.
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(filings)")}
        if "instance_sha256" not in columns:
            with self.db:
                self.db.execute("ALTER TABLE filings ADD COLUMN instance_sha256 TEXT")

    def close(self) -> None:
        self.db.close()

    def path(self, sha256: str, suffix: str = ".htm") -> Path:
        return self.objects / sha256[:2] / f"{sha256}{suffix}"

    def clean_tmp(self) -> int:
        """Delete partial downloads a killed run left behind. Returns how many there were."""
        leftovers = list(self.tmp.glob("*.part"))
        for p in leftovers:
            p.unlink(missing_ok=True)
        return len(leftovers)

    def write(self, chunks: Iterable[bytes], suffix: str = ".htm") -> Stored:
        """Stream chunks to disk, hashing as we go; the file appears under its hash only when complete."""
        tmp = self.tmp / f"{uuid.uuid4().hex}.part"
        digest, size = hashlib.sha256(), 0
        try:
            with open(tmp, "wb") as f:
                for chunk in chunks:
                    f.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                f.flush()
                os.fsync(f.fileno())
            sha = digest.hexdigest()
            final = self.path(sha, suffix)
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, final)
            _fsync_dir(final.parent)
            return Stored(sha, size)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def have(self, accession: str) -> bool:
        """True when the index has the filing and its file is on disk at the recorded size."""
        row = self.db.execute("SELECT sha256, bytes FROM filings WHERE accession = ?", (accession,)).fetchone()
        if row is None:
            return False
        p = self.path(row[0])
        return p.exists() and p.stat().st_size == row[1]

    def record(self, row: dict, stored: Stored) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO filings (accession, cik, company, form, filing_date, report_date, "
                "primary_document, url, sha256, bytes, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (row["accession"], row["cik"], row.get("company"), row["form"], row["filing_date"],
                 row.get("report_date"), row["primary_document"], row["url"], stored.sha256, stored.bytes,
                 datetime.now(UTC).isoformat(timespec="seconds")),
            )

    def instance(self, accession: str) -> str | None:
        row = self.db.execute("SELECT instance_sha256 FROM filings WHERE accession = ?", (accession,)).fetchone()
        return row[0] if row else None

    def record_instance(self, accession: str, stored: Stored) -> None:
        with self.db:
            self.db.execute("UPDATE filings SET instance_sha256 = ? WHERE accession = ?", (stored.sha256, accession))

    def rows(self) -> list[dict]:
        cur = self.db.execute("SELECT * FROM filings ORDER BY cik, filing_date, accession")
        names = [c[0] for c in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def verify(self) -> dict:
        """Rehash every indexed file. Anything that doesn't match its name is reported, not repaired."""
        missing, corrupt, ok = [], [], 0
        for r in self.rows():
            p = self.path(r["sha256"])
            if not p.exists():
                missing.append(r["accession"])
            elif sha256_file(p) != r["sha256"]:
                corrupt.append(r["accession"])
            else:
                ok += 1
        return {"ok": ok, "missing": missing, "corrupt": corrupt}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fsync_dir(path: Path) -> None:
    """Make the rename itself durable (POSIX); a no-op where directories can't be opened."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - Windows
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def opened(root: str | Path) -> Iterator[Store]:
    s = Store(root)
    try:
        yield s
    finally:
        s.close()
