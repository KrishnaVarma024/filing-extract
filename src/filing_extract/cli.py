"""filing-extract: one command, a subcommand per step.

Phase 1, filings to facts:
    filing-extract fetch --pilot configs/pilot.json   download filings (needs SEC_USER_AGENT)
    filing-extract verify                             rehash every downloaded file
    filing-extract build                              filings -> facts, passages, report
    filing-extract show FILE [--concept NAME]         print one document's facts, for reading
    filing-extract crosscheck FILE... | --sample N    compare our parser with Arelle (and the SEC)

Phase 2, the leak-proof dataset (in this order):
    filing-extract universe                           choose companies -> configs/universe.json
    filing-extract fetch --universe configs/universe.json
    filing-extract build
    filing-extract concepts                           from training companies -> configs/concepts.json
    filing-extract dataset                            examples, near-duplicates, splits, manifests
    filing-extract leakcheck                          every leak test, on the committed manifests
    filing-extract power                              what difference each test split can detect
    filing-extract audit sample | score               label-noise audit (a human checks a sample)
    filing-extract card                               the dataset card, from all of the above
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from . import edgar


def _fetch(args) -> int:
    from . import fetch

    return fetch.main(args)


def _verify(args) -> int:
    from .store import Store

    store = Store(Path(args.data_dir) / "raw")
    try:
        r = store.verify()
    finally:
        store.close()
    print(f"{r['ok']} files match their hashes; {len(r['missing'])} missing; {len(r['corrupt'])} corrupt")
    for kind in ("missing", "corrupt"):
        for acc in r[kind]:
            print(f"  {kind}: {acc}")
    return 0 if not r["missing"] and not r["corrupt"] else 1


def _build(args) -> int:
    from . import build

    s = build.run(args.data_dir, args.report, jobs=args.jobs, title=args.title)
    t = s["totals"]
    print(f"{s['filings']} filings: {t.get('facts', 0):,} facts from {t.get('numeric_tags', 0):,} numeric tags, "
          f"{sum(s['errors'].values()):,} refused; {t.get('prose_passages', 0):,} prose passages")
    return 0


def _show(args) -> int:
    from . import ixbrl

    doc = ixbrl.parse(args.file)
    for f in doc.facts:
        if args.concept and args.concept not in f.concept:
            continue
        c = f.context
        period = c.instant if c.period_type == "instant" else f"{c.start}..{c.end}"
        dims = " " + ",".join(m for _, m in c.dims) if c.dims else ""
        sign = " sign=-" if f.negated else ""
        print(f"{f.concept:60.60} {f.value_text or 'nil':>18} {f.unit.measure:12} {period}{dims}  "
              f"[shown {f.shown!r} scale={f.scale}{sign}]")
    print(f"{len(doc.facts)} facts from {doc.elements_seen} numeric tags; refused: {dict(doc.errors) or 'none'}",
          file=sys.stderr)
    return 0


def _crosscheck(args) -> int:
    from . import crosscheck
    from .store import Store

    files = list(args.files)
    labels: list[str | None] = [None] * len(files)
    instances = list(args.instance or [])
    if args.all_instances:
        store = Store(Path(args.data_dir) / "raw")
        try:
            for r in store.rows():
                if r.get("instance_sha256"):
                    files.append(str(store.path(r["sha256"])))
                    instances.append(str(store.path(r["instance_sha256"], ".xml")))
                    labels.append(f"{r['company'] or r['cik']} {r['form']} filed {r['filing_date']} ({r['accession']})")
        finally:
            store.close()
        args.no_arelle = True  # this mode is the SEC check; run Arelle with --sample
    if args.sample:
        store = Store(Path(args.data_dir) / "raw")
        try:
            rows = store.rows()
            picked = random.Random(args.seed).sample(rows, min(args.sample, len(rows)))
            for r in sorted(picked, key=lambda r: r["accession"]):
                files.append(str(store.path(r["sha256"])))
                labels.append(f"{r['company'] or r['cik']} {r['form']} filed {r['filing_date']} ({r['accession']})")
        finally:
            store.close()
    if not files:
        print("give files, or --sample N to check N fetched filings", file=sys.stderr)
        return 2
    return crosscheck.main(files, instances, not args.no_arelle, args.out, labels)


def _module_main(name: str):
    def run(args) -> int:
        import importlib

        return importlib.import_module(f"filing_extract.{name}").main(args)
    return run


def _common(p: argparse.ArgumentParser, *names: str) -> None:
    defaults = {"config": "configs/dataset.json", "universe": "configs/universe.json",
                "concepts": "configs/concepts.json", "data_dir": "data", "manifests": "data/manifests"}
    for n in names:
        p.add_argument("--" + n.replace("_", "-"), dest=n, default=defaults[n])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="filing-extract", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download inline-XBRL 10-K and 10-Q filings from EDGAR")
    f.add_argument("--universe", help="configs/universe.json: each company with the windows its group needs")
    f.add_argument("--config", default="configs/dataset.json", help="the dataset config the universe was made with")
    f.add_argument("--pilot", help="a JSON file listing companies, forms and dates (configs/pilot.json)")
    f.add_argument("--ciks", help="comma-separated CIKs, instead of --pilot")
    f.add_argument("--forms", default="10-K,10-Q")
    f.add_argument("--since", default="2026-01-01")
    f.add_argument("--until", default="2026-12-31")
    f.add_argument("--data-dir", default="data")
    f.add_argument("--rate", type=float, default=8.0, help="requests per second (the SEC allows at most 10)")
    f.add_argument("--with-instance", action="store_true", help="also fetch the SEC's extracted instance (_htm.xml)")
    # For tests: point both hosts at a local server.
    f.add_argument("--data-base-url", default=edgar.DATA_BASE, help=argparse.SUPPRESS)
    f.add_argument("--archives-base-url", default=edgar.ARCHIVES_BASE, help=argparse.SUPPRESS)
    f.set_defaults(func=_fetch)

    v = sub.add_parser("verify", help="rehash every downloaded filing against its name")
    v.add_argument("--data-dir", default="data")
    v.set_defaults(func=_verify)

    b = sub.add_parser("build", help="parse every downloaded filing into facts and passages")
    b.add_argument("--data-dir", default="data")
    b.add_argument("--report", default="reports/phase2/build.md", help="readable report to write (committed)")
    b.add_argument("--title", default="Filings to facts")
    b.add_argument("--jobs", type=int, default=0, help="worker processes (default: one per CPU)")
    b.set_defaults(func=_build)

    s = sub.add_parser("show", help="print the facts in one inline XBRL document")
    s.add_argument("file")
    s.add_argument("--concept", help="only concepts whose name contains this")
    s.set_defaults(func=_show)

    c = sub.add_parser("crosscheck", help="compare our parser with Arelle, and with the SEC's instance")
    c.add_argument("files", nargs="*")
    c.add_argument("--instance", action="append", help="the SEC's <document>_htm.xml, one per file, in order")
    c.add_argument("--sample", type=int, default=0, help="also check N fetched filings, chosen with --seed")
    c.add_argument("--all-instances", action="store_true", help="check every filing whose SEC instance was fetched")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--data-dir", default="data")
    c.add_argument("--no-arelle", action="store_true")
    c.add_argument("--out", help="write the full comparison as JSON")
    c.set_defaults(func=_crosscheck)

    u = sub.add_parser("universe", help="choose the companies and their groups -> configs/universe.json")
    u.add_argument("--size", type=int, default=0, help="sampled companies (default: the config's default_size)")
    u.add_argument("--config", default="configs/dataset.json")
    u.add_argument("--out", default="configs/universe.json")
    u.add_argument("--rate", type=float, default=8.0)
    u.add_argument("--data-base-url", default=edgar.DATA_BASE, help=argparse.SUPPRESS)
    u.add_argument("--archives-base-url", default=edgar.ARCHIVES_BASE, help=argparse.SUPPRESS)
    u.set_defaults(func=_module_main("universe"))

    k = sub.add_parser("concepts", help="choose the concept list from training companies -> configs/concepts.json")
    _common(k, "config", "universe", "data_dir")
    k.add_argument("--out", default="configs/concepts.json")
    k.set_defaults(func=_module_main("concepts"))

    d = sub.add_parser("dataset", help="examples, near-duplicate clusters, splits and manifests")
    _common(d, "config", "universe", "concepts", "data_dir", "manifests")
    d.set_defaults(func=_module_main("dataset"))

    lk = sub.add_parser("leakcheck", help="run every leak test on the committed manifests")
    _common(lk, "config", "universe", "concepts", "manifests")
    lk.set_defaults(func=_module_main("leakcheck"))

    pw = sub.add_parser("power", help="the smallest difference each evaluation split can detect")
    _common(pw, "manifests")
    pw.add_argument("--out", default="reports/phase2/power.json")
    pw.set_defaults(func=_module_main("power"))

    a = sub.add_parser("audit", help="label-noise audit: automatic checks, and a sample for a human to check")
    a.add_argument("action", choices=["sample", "review", "score"])
    _common(a, "data_dir", "concepts")
    a.add_argument("--n", type=int, default=150)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--sheet", default="reports/phase2/audit/sheet.csv", help="the sample to review, then score")
    a.add_argument("--out", default="reports/phase2/audit/result.json")
    a.set_defaults(func=_module_main("audit"))

    cd = sub.add_parser("card", help="write the dataset card from the manifests and reports")
    _common(cd, "config", "universe", "concepts", "manifests")
    cd.add_argument("--out", default="reports/phase2/dataset-card.md")
    cd.set_defaults(func=_module_main("card"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "fetch" and not (args.universe or args.pilot or args.ciks):
        parser().error("fetch needs --universe, --pilot or --ciks")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
