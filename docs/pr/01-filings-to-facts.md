# Phase 1: fetch SEC filings and read their inline XBRL into exact facts and passages

## Summary

The data pipeline every later phase stands on. It downloads 10-K and 10-Q filings from EDGAR within
the SEC's fair-access rules, reads every tagged number into an exact fact (concept, value, unit,
period, breakdown), and finds the passage of text each fact sits in, with its character span.
Against Arelle and the SEC's own extracted instances it agrees on every fact both sides read:
3,254 numeric tags across three real filings, zero disagreements.

## Why

These facts become the gold labels for training and evaluation. A parser bug here doesn't crash
anything; it produces plausible wrong labels that every later number inherits. So the parser is
checked against independent readers of the same files, and refuses (with a named reason) anything
it can't resolve instead of guessing.

## What changed

| File | What it does | Worth a close look |
| --- | --- | --- |
| `ixbrl.py` | Contexts, units, facts; values as Decimals; nested, hidden, nil and duplicate tags | Concepts named by namespace, not prefix; the order format, then scale, then sign |
| `transforms.py` | Number formats from Transformation Registries 3, 4, 5 and the SEC's | No sign handling at all: the sign lives in `sign="-"`, never in the text |
| `passages.py` | Nearest block as clean text; exact spans; text / table / table prose / hidden; the scale check | Spans recorded during whitespace collapsing, so they can't drift |
| `store.py` | Content-addressed files, written to a temp name and renamed; SQLite index | The row is committed after the rename, never before |
| `edgar.py`, `ratelimit.py` | Rate-limited, retrying client; filing lists including older pages | Bucket capacity 1, and why that matters |
| `fetch.py` | Resumable download of a company list | |
| `build.py` | Facts and passages to Parquet, and a report counting everything left out | Deterministic output, checked byte for byte |
| `crosscheck.py` | Our facts against Arelle (offline) and EDGAR's `_htm.xml` | SEC-only format rules reported apart, not counted as agreement |
| `cli.py` | `fetch`, `verify`, `build`, `show`, `crosscheck` | |

1,714 lines of code, 915 of tests, and a 149-line hand-written fixture with one tag per rule. The
design note is `docs/design/01-filings-to-facts.md`.

## Results

**Cross-check during development**, on the real filings reachable from the build machine (from the
`edgartools` project's test fixtures, commit `f41751b`):

| Filing | Numeric tags | Arelle agrees | Disagree | SEC-only rules | SEC instance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple 10-Q, Q2 fiscal 2025 | 674 | 672 | 0 | 2 | not available |
| AEON Biopharma 10-Q, Q3 2023 | 1,002 | 968 | 0 | 34 | 844 of 844 distinct facts |
| Microsoft 10-K, fiscal 2024 | 1,578 | 1,574 | 0 | 4 | 1,455 of 1,455 distinct facts |

"SEC-only rules" are tags such as "two" in `ixt-sec:numwordsen`, which plain Arelle doesn't
implement; the SEC instance covers them for AEON and Microsoft. A fourth file, a copy of IBM's 10-K
with its namespace declarations missing, is refused tag by tag (62 of 62, as unbound prefixes),
where Arelle reads 60 of them by tolerating the unbound prefixes.

**Pilot (to run on your Mac):** ten companies' 2026 filings, `configs/pilot.json`. The report
(`reports/phase1/pilot.md`) and the cross-check on a sample of 10 (`reports/phase1/crosscheck.json`)
get committed to this PR once run.

## Decisions a reviewer may question

- **Strict where Arelle is lenient.** Unbound prefixes, missing contexts and units are refused.
  A guessed namespace becomes a gold label; a refusal becomes a count in the report.
- **SQLite for the fetch index** (the Phase 0 plan said Parquet). It's appended to row by row while
  the process may be killed; SQLite commits rows atomically and Parquet can't be appended to.
- **Arelle offline.** Inline values don't need the taxonomy, and offline it can't download anything
  behind our back. The cost: it doesn't validate concepts. We don't need it to.
- **Primary document only.** Companies that put their financials in an exhibit (IBM's EX-13) will
  show few facts. The pilot avoids them; Phase 2 decides.
- **Default rate 8 a second.** The limit is 10; fetching isn't the bottleneck.

## Alternatives considered

- **Arelle or edgartools as the parser.** Both work. But the parser defines the labels, so we want
  code we can test rule by rule and explain when it differs, with Arelle as the reference.
- **The SEC's companyfacts API instead of parsing HTML.** It gives values but not the passages they
  sit in, and only one value per concept and period, without breakdowns.
- **Requests in parallel.** The SEC limit is per client, so parallelism buys nothing but bursts.

## Test plan

```bash
uv sync --extra crosscheck
uv run pytest -q                                   # 107 passed, no network

export SEC_USER_AGENT="Your Name you@example.com"
uv run filing-extract fetch --pilot configs/pilot.json
uv run filing-extract verify
uv run filing-extract build                        # writes reports/phase1/pilot.md
uv run filing-extract crosscheck --sample 10 --out reports/phase1/crosscheck.json
```

- `test_fetch_resumes_after_kill_9` kills the real command with SIGKILL halfway through a download
  from a local server, then reruns it: no corrupt file in the store, the partial download
  discarded, and only the interrupted document requested twice.
- Every format rule, refusal reason, the sign and scale arithmetic, nested, hidden, nil and
  duplicate tags have a case in `tests/fixtures/rules.htm`.
- The build is run twice and its Parquet files and reports compared byte for byte.

## Limitations

- Numbers only (`ix:nonFraction`); text facts are read just for the document's type, period and CIK.
- The development cross-check is three usable filings. The pilot sample is the real gate.
- `build` holds all rows in memory; fine for the pilot, to be split per filing before Phase 2.
