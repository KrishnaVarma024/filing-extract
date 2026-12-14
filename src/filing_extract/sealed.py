"""The sealed split's one door, and the log of everyone who came through it.

A test set you can look at whenever you like stops being a test set: every look that changes a
decision tunes the model to it. So the sealed split is built once, its hash committed before any
training (data/manifests/sealed.sha256), and read only here:

    open(final=True, reason=...)   checks the file still has the committed hash, appends a line to
                                   reports/sealed-access.jsonl (time, git commit, reason), then
                                   returns the table. Without final=True it refuses.

The log is committed and append-only. Phase 9's report prints the number of accesses next to the
sealed results; the target is one. Nothing else in the code reads the sealed directory, and a test
greps the source to keep it that way.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .dataset import split_hash

LOG = Path("reports/sealed-access.jsonl")


class SealedRefused(PermissionError):
    pass


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def accesses(log: str | Path = LOG) -> list[dict]:
    p = Path(log)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def open(data_dir: str | Path = "data", *, final: bool = False, reason: str = "",  # noqa: A001 - it is a door
         manifests: str | Path = "data/manifests", log: str | Path = LOG) -> pa.Table:
    if not final:
        raise SealedRefused("the sealed split opens only with final=True, for the final evaluation (Phase 9)")
    if not reason.strip():
        raise SealedRefused("say why it is being opened: the reason goes in the committed access log")
    expected = (Path(manifests) / "sealed.sha256").read_text().strip()
    table = pq.read_table(Path(data_dir) / "processed" / "sealed" / "sealed.parquet")
    actual = split_hash(table.select(["example_id", "content_sha"]).to_pylist())
    if actual != expected:
        raise SealedRefused(f"sealed.parquet has hash {actual[:12]}..., but {expected[:12]}... was committed: "
                            "the sealed set changed since it was frozen")
    entry = {"opened_at": datetime.now(UTC).isoformat(timespec="seconds"), "commit": _commit(),
             "reason": reason.strip(), "sha256": actual, "examples": table.num_rows,
             "access_number": len(accesses(log)) + 1}
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with Path(log).open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return table
