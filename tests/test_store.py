import hashlib

import pytest

from filing_extract.store import Store

ROW = {"accession": "0000000001-26-000001", "cik": 1, "company": "Example", "form": "10-K",
       "filing_date": "2026-02-01", "report_date": "2025-12-31", "primary_document": "ex.htm", "url": "u"}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "raw")
    yield s
    s.close()


def test_a_file_is_named_by_its_hash(store):
    stored = store.write([b"hello ", b"world"])
    assert stored.sha256 == hashlib.sha256(b"hello world").hexdigest()
    assert store.path(stored.sha256).read_bytes() == b"hello world"


def test_have_needs_both_the_row_and_the_file(store):
    assert not store.have(ROW["accession"])
    stored = store.write([b"x" * 10])
    assert not store.have(ROW["accession"])  # a file without its row: fetched again next run
    store.record(ROW, stored)
    assert store.have(ROW["accession"])
    store.path(stored.sha256).unlink()
    assert not store.have(ROW["accession"])  # a row without its file: fetched again too


def test_an_interrupted_write_leaves_nothing_behind(store):
    def body():
        yield b"half of a filing"
        raise ConnectionError("network dropped")

    with pytest.raises(ConnectionError):
        store.write(body())
    assert list(store.objects.rglob("*.htm")) == []
    assert list(store.tmp.iterdir()) == []


def test_leftovers_from_a_killed_run_are_cleaned(store):
    (store.tmp / "abc.part").write_bytes(b"partial")
    assert store.clean_tmp() == 1
    assert list(store.tmp.iterdir()) == []


def test_verify_finds_corruption_and_missing_files(store):
    a = store.write([b"first"])
    store.record(ROW, a)
    b = store.write([b"second"])
    store.record({**ROW, "accession": "0000000001-26-000002"}, b)
    assert store.verify() == {"ok": 2, "missing": [], "corrupt": []}
    store.path(a.sha256).write_bytes(b"tampered")
    store.path(b.sha256).unlink()
    r = store.verify()
    assert r["corrupt"] == [ROW["accession"]] and r["missing"] == ["0000000001-26-000002"]
