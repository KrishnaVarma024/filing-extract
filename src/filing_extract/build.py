"""Turn fetched filings into a table of facts, a table of passages with their facts, and a report.

    uv run filing-extract build [--jobs N]

Reads every filing in data/raw/index.sqlite and writes, one Parquet file per filing:

    data/processed/facts/<accession>.parquet     one row per tagged number, wherever it is
    data/processed/passages/<accession>.parquet  one row per prose passage holding tagged numbers,
                                                 with the facts in it in one canonical order
    data/processed/report.json                   counts for everything, including what was left out
    reports/phase1/pilot.md                      the same report, readable (optional)

One file per filing keeps memory flat: a worker holds one filing's tree and rows, never the
whole corpus, and filings are independent, so they parse in parallel. Read a table back with
`read_table(dir)`, which concatenates the files in sorted order.

The output is deterministic: the same filings give byte-identical files and report, whatever --jobs is.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import ixbrl
from .passages import passages, scale_check
from .store import Store


def _period(c: ixbrl.Context) -> dict:
    if c.period_type == "instant":
        return {"instant": c.instant}
    if c.period_type == "duration":
        return {"start": c.start, "end": c.end}
    return {"forever": True}


def filing_rows(doc: ixbrl.ParsedDocument, meta: dict) -> tuple[list[dict], list[dict], dict]:
    location, found = passages(doc.root, doc.facts, meta["accession"])
    span_of, passage_of, text_of = {}, {}, {}
    for p in found:
        for idx, span in p.spans.items():
            span_of[idx], passage_of[idx] = span, p.id
        text_of[p.id] = p.text

    base = {k: meta[k] for k in ("accession", "cik", "form", "filing_date")}
    facts, checks = [], Counter()
    for f in doc.facts:
        span = span_of.get(f.index)
        pid = passage_of.get(f.index)
        check = scale_check(text_of[pid], span, f) if pid and location[f.index] in ("text", "table_prose") else "n/a"
        if location[f.index] in ("text", "table_prose"):
            checks[check] += 1
        facts.append({
            **base,
            "fact_index": f.index, "fact_id": f.id, "concept": f.concept, "is_extension": f.is_extension,
            "taxonomy_year": f.taxonomy_year, "context_id": f.context.id, "period_type": f.context.period_type,
            "start": f.context.start, "end": f.context.end, "instant": f.context.instant,
            "dims": json.dumps(f.context.dims), "unit": f.unit.measure, "shown": f.shown, "format": f.format,
            "scale": f.scale, "negated": f.negated, "decimals": f.decimals, "value": f.value_text,
            "is_nil": f.is_nil, "location": location[f.index], "passage_id": pid,
            "span_start": span[0] if span else None, "span_end": span[1] if span else None,
            "scale_check": check,
        })

    by_index = {f.index: f for f in doc.facts}
    check_of = {f["fact_index"]: f["scale_check"] for f in facts}
    rows = []
    for p in found:
        if p.location in ("table", "fragment"):
            continue
        items = []
        for idx, (s, e) in p.spans.items():
            f = by_index[idx]
            items.append({
                "concept": f.concept, "value": f.value_text, "unit": f.unit.measure, "period": _period(f.context),
                "dims": [list(d) for d in f.context.dims], "shown": p.text[s:e], "span": [s, e],
                "fact_id": f.id, "is_extension": f.is_extension, "decimals": f.decimals,
                "scale_check": check_of[idx],
            })
        # One canonical order, so there is exactly one right answer to compare against.
        items.sort(key=lambda d: (d["span"][0], d["concept"], json.dumps(d["period"], sort_keys=True)))
        rows.append({**base, "passage_id": p.id, "location": p.location, "text": p.text,
                     "n_chars": len(p.text), "n_facts": len(items), "facts": json.dumps(items)})
    rows.sort(key=lambda r: r["passage_id"])

    loc = Counter(location.values())
    report = {
        **base, "dei_document_type": doc.dei.get("DocumentType"), "dei_period_end": doc.dei.get("DocumentPeriodEndDate"),
        "numeric_tags": doc.elements_seen, "facts": len(doc.facts), "errors": dict(sorted(doc.errors.items())),
        "error_samples": doc.error_samples, "repairs": doc.repairs, "nil": sum(f.is_nil for f in doc.facts),
        "extension_facts": sum(f.is_extension for f in doc.facts), "dimensional_facts": sum(bool(f.context.dims) for f in doc.facts),
        "locations": dict(sorted(loc.items())), "scale_checks": dict(sorted(checks.items())),
        "formats": {str(k): v for k, v in sorted(doc.formats.items(), key=lambda kv: str(kv[0]))},
        "duplicates": doc.duplicates(), "prose_passages": len(rows),
        "no_span": sum(1 for f in doc.facts if location[f.index] != "hidden" and f.index not in span_of and not f.is_nil),
    }
    return facts, rows, report


def _write_parquet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp)
    tmp.replace(path)


def summarise(reports: list[dict]) -> dict:
    total = Counter()
    errors, locs, checks, forms, formats = Counter(), Counter(), Counter(), Counter(), Counter()
    for r in reports:
        for k in ("numeric_tags", "facts", "nil", "extension_facts", "dimensional_facts", "prose_passages", "no_span"):
            total[k] += r[k]
        total["duplicate_groups"] += r["duplicates"]["groups"]
        total["inconsistent_duplicate_groups"] += r["duplicates"]["inconsistent_groups"]
        errors.update(r["errors"])
        locs.update(r["locations"])
        checks.update(r["scale_checks"])
        forms[r["form"]] += 1
        formats.update(r["formats"])
    return {"filings": len(reports), "forms": dict(sorted(forms.items())), "companies": len({r["cik"] for r in reports}),
            "totals": dict(total), "errors": dict(sorted(errors.items())), "locations": dict(sorted(locs.items())),
            "scale_checks": dict(sorted(checks.items())), "formats": dict(sorted(formats.items()))}


def markdown(summary: dict, reports: list[dict], title: str = "Phase 1 pilot: filings to facts") -> str:
    t = summary["totals"]
    lines = [
        f"# {title}",
        "",
        "Generated by `uv run filing-extract build` from the filings in `data/raw/index.sqlite`. Do not edit by hand.",
        "",
        f"{summary['filings']} filings ({', '.join(f'{v} {k}' for k, v in summary['forms'].items())}) "
        f"from {summary['companies']} companies.",
        "",
        "| | Count |",
        "| --- | ---: |",
        f"| Numeric tags (`ix:nonFraction`) | {t.get('numeric_tags', 0):,} |",
        f"| Parsed into facts | {t.get('facts', 0):,} |",
        f"| Refused, with a named reason | {sum(summary['errors'].values()):,} |",
        f"| Nil (tagged as having no value) | {t.get('nil', 0):,} |",
        f"| Company-specific (extension) concepts | {t.get('extension_facts', 0):,} |",
        f"| Breakdowns (facts with dimensions) | {t.get('dimensional_facts', 0):,} |",
        f"| Duplicate groups / of them inconsistent | {t.get('duplicate_groups', 0):,} / {t.get('inconsistent_duplicate_groups', 0):,} |",
        f"| Prose passages with at least one fact | {t.get('prose_passages', 0):,} |",
        f"| Visible facts with no text span | {t.get('no_span', 0):,} |",
        "",
        "## Where the facts are",
        "",
        "| Location | Facts |",
        "| --- | ---: |",
        *[f"| {k} | {v:,} |" for k, v in summary["locations"].items()],
        "",
        "## Does the prose state the magnitude the tag applies?",
        "",
        "For facts in prose: `word_agrees` means \"$94.0 billion\" tagged with scale 9; `word_disagrees` is a"
        " labelling error; `unstated` means a scaled number with no magnitude word after it.",
        "",
        "| Check | Facts |",
        "| --- | ---: |",
        *[f"| {k} | {v:,} |" for k, v in summary["scale_checks"].items()],
        "",
        "## Refusals",
        "",
        *(["None."] if not summary["errors"] else
          ["| Reason | Tags |", "| --- | ---: |", *[f"| {k} | {v:,} |" for k, v in summary["errors"].items()]]),
        "",
        "## Formats",
        "",
        "| Rule | Tags |",
        "| --- | ---: |",
        *[f"| `{k}` | {v:,} |" for k, v in summary["formats"].items()],
        "",
        "## Per filing",
        "",
        "| CIK | Form | Filed | Tags | Facts | Refused | Text | Table | Prose passages |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[f"| {r['cik']} | {r['form']} | {r['filing_date']} | {r['numeric_tags']:,} | {r['facts']:,} | "
          f"{sum(r['errors'].values()):,} | {r['locations'].get('text', 0):,} | {r['locations'].get('table', 0):,} | "
          f"{r['prose_passages']:,} |" for r in reports],
        "",
    ]
    return "\n".join(lines)


def read_table(directory: str | Path) -> pa.Table:
    """Every per-filing Parquet file in a directory, concatenated in file-name order."""
    files = sorted(Path(directory).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no Parquet files in {directory}; run `filing-extract build` first")
    return pa.concat_tables([pq.read_table(f) for f in files], promote_options="default")


def _one(path: str, meta: dict, out: str) -> dict:
    """Parse one filing and write its rows. Runs in a worker process; returns the small report."""
    doc = ixbrl.parse(path)
    facts, rows, report = filing_rows(doc, meta)
    del doc  # the lxml tree is the biggest thing we hold; drop it before writing
    _write_parquet(facts, Path(out) / "facts" / f"{meta['accession']}.parquet")
    if rows:
        _write_parquet(rows, Path(out) / "passages" / f"{meta['accession']}.parquet")
    return report


def run(data_dir: str | Path, report_md: str | Path | None, log=print, jobs: int | None = None,
        title: str = "Phase 1 pilot: filings to facts") -> dict:
    data_dir = Path(data_dir)
    out = data_dir / "processed"
    for sub in ("facts", "passages"):  # a filing dropped since the last build must not leave its rows behind
        shutil.rmtree(out / sub, ignore_errors=True)
    store = Store(data_dir / "raw")
    try:
        metas = store.rows()
        paths = [str(store.path(m["sha256"])) for m in metas]
    finally:
        store.close()
    jobs = jobs or os.cpu_count() or 1

    def done(meta: dict, report: dict) -> dict:
        log(f"{meta['accession']} {meta['form']}: {report['facts']} facts, {report['prose_passages']} prose passages"
            + (f", refused {report['errors']}" if report["errors"] else ""))
        return report

    if jobs == 1:
        reports = [done(m, _one(p, m, str(out))) for p, m in zip(paths, metas)]
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_one, p, m, str(out)) for p, m in zip(paths, metas)]
            reports = [done(m, f.result()) for m, f in zip(metas, futures)]  # in index order, whatever finishes first
    summary = summarise(reports)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"summary": summary, "filings": reports}, indent=2, sort_keys=True) + "\n")
    if report_md:
        Path(report_md).parent.mkdir(parents=True, exist_ok=True)
        Path(report_md).write_text(markdown(summary, reports, title))
    return summary
