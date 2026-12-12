# filing-extract

[![tests](https://github.com/KrishnaVarma024/filing-extract/actions/workflows/tests.yml/badge.svg)](https://github.com/KrishnaVarma024/filing-extract/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Fine-tune a small open model to pull financial facts out of SEC filings as JSON, and evaluate it
rigorously enough to trust: splits nobody can leak across, confidence intervals on every number,
and a sealed test set opened once.

**Status: Phase 1 of 9 (filings to facts).** The data pipeline every later number stands on:
download filings from EDGAR within the SEC's rules, read their inline XBRL tags into exact facts,
and find the passage of text each fact sits in.

## Results so far

On a pilot of 39 filings (every 2026 10-K and 10-Q from ten large companies in ten industries):

| | |
| --- | --- |
| Numeric tags read into facts | 84,574 of 84,574, none refused |
| Agreement with Arelle, the reference XBRL processor (10-filing sample) | 17,733 of 17,733 comparable facts; 0 disagreements |
| Facts in prose / in tables | 5,841 (6.9%) / 78,604 (93%) |
| Prose passages holding at least one fact | 2,109 |
| Prose facts whose text contradicts the tag's magnitude / doesn't state it | 0 / 13 of 5,898 (one of the 13 is a clear tagging error) |
| Build reproducibility | byte-identical output on macOS (arm64) and Linux (x86) |
| Fetch | 39 filings, 156.7 MB, 17 s, no retries |

Full report: [`reports/phase1/pilot.md`](reports/phase1/pilot.md). How it was built and checked:
[`docs/design/01-filings-to-facts.md`](docs/design/01-filings-to-facts.md).

## Why the labels are free and exact

Since 2019 to 2021 (by company size), US public companies tag the numbers in their 10-K and 10-Q
filings with inline XBRL: machine-readable tags in the same HTML a reader sees. So every filing
comes with exact facts, tagged by the company's own accountants. From Apple's 10-Q for the quarter
ended 29 March 2025:

```text
Other income/(expense), net   (279)
                                └─ <ix:nonFraction name="us-gaap:NonoperatingIncomeExpense"
                                       contextRef="c-20" unitRef="usd" scale="6" sign="-">279</ix:nonFraction>

   -> concept us-gaap:NonoperatingIncomeExpense, value -279,000,000, unit USD,
      period 2024-12-29 to 2025-03-29 (from context c-20)
```

The parentheses are outside the tag: they're presentation. The value is negative because of
`sign="-"`, and in millions because of `scale="6"`. A parser that gets a rule like this wrong
doesn't crash; it quietly produces wrong gold labels for every later phase. That's why the parser
is checked fact by fact against independent readers.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the pinned dependencies.

```bash
git clone https://github.com/KrishnaVarma024/filing-extract.git
cd filing-extract
uv sync --extra crosscheck
uv run pytest -q                                  # 115 tests, no network needed
```

To fetch real filings, the SEC requires a User-Agent with your name and email. Keep it in your
shell profile, never in the repo:

```bash
export SEC_USER_AGENT="Your Name you@example.com"
uv run filing-extract fetch --pilot configs/pilot.json
uv run filing-extract verify
uv run filing-extract build
uv run filing-extract crosscheck --sample 10 --out reports/phase1/crosscheck.json
```

`fetch` can be stopped at any point and rerun: finished filings are skipped and a half-written
download is discarded.

## Usage

| Command | What it does |
| --- | --- |
| `filing-extract fetch --pilot FILE` | Download the inline-XBRL 10-K and 10-Q filings a config lists (or `--ciks`, `--since`, `--until`) |
| `filing-extract verify` | Rehash every downloaded file against its SHA-256 name |
| `filing-extract build` | Parse every downloaded filing into `data/processed/` and write `reports/phase1/pilot.md` |
| `filing-extract show FILE [--concept NAME]` | Print one document's facts, for reading |
| `filing-extract crosscheck FILE... \| --sample N` | Compare our facts with Arelle's (and with the SEC's `_htm.xml`, via `--instance`) |

## How it works

```mermaid
flowchart LR
    E[EDGAR] -->|"≤ 8 req/s, declared User-Agent"| F[fetch]
    F --> S[("data/raw: files named by SHA-256,<br/>index.sqlite")]
    S --> P[parse: ixbrl.py + transforms.py]
    P --> L[locate: passages.py]
    L --> B[build]
    B --> O[("data/processed:<br/>facts.parquet, passages.parquet")]
    B --> R[reports/phase1/pilot.md]
    S --> C[crosscheck]
    A[Arelle, offline] --> C
```

1. **Fetch.** A token bucket spaces requests under the SEC's limit; 403, 429 and 5xx responses back
   off exponentially. Each file is written under a temporary name and renamed to its SHA-256 before
   its index row is committed, so a crash can't leave a corrupt file that looks complete.
2. **Parse.** Each tag's concept is resolved by namespace (not prefix), its context gives the period
   and any breakdown, its unit is resolved, and its value is computed exactly: format rule, then
   scale, then sign. A tag that doesn't resolve is refused with a named reason, never guessed.
3. **Locate.** Each fact's paragraph or table cell becomes clean text, with the fact's exact
   character span, and is checked for whether the text states the magnitude the tag applies.
4. **Check.** Arelle reads the same file independently; the two readings must match.

## Project layout

```text
src/filing_extract/
  edgar.py, ratelimit.py   EDGAR client: User-Agent, rate limit, retries, filing lists
  store.py, fetch.py       content-addressed storage and the resumable download
  transforms.py            number formats (Transformation Registries 3, 4, 5 and the SEC's)
  ixbrl.py                 contexts, units and facts; refusals; duplicates
  passages.py              passages, spans, the magnitude check
  build.py                 Parquet tables and the report
  crosscheck.py            comparison with Arelle and the SEC instance
  cli.py                   the filing-extract command
tests/                     115 tests; fixtures/rules.htm has one hand-written tag per rule
configs/pilot.json         the Phase 1 pilot companies
docs/design/               one design note per phase
reports/                   generated results, one folder per phase
```

## Development

```bash
uv run pytest -q              # the whole suite, about 2 seconds
```

CI runs the same suite on every pull request, installed from `uv.lock`, with no calls to EDGAR:
the SEC is faked, in-process and as a local server, and one test kills the fetcher mid-download
and checks that it resumes cleanly.

## Roadmap

| # | Phase | Status |
| --- | --- | --- |
| 1 | Filings to facts: fetcher, parser, passages, cross-check | In review |
| 2 | Leak-proof dataset: concept list, near-duplicates, company and date splits, sealed test set | |
| 3 | The evaluator and baselines | |
| 4 | LoRA fine-tuning, reproducibly | |
| 5 | The leakage experiment | |
| 6 | QLoRA and efficiency | |
| 7 | RL with verifiable rewards | |
| 8 | Calibration and robustness | |
| 9 | Final evaluation and release | |

## License

[MIT](LICENSE). SEC filings are public records; none are stored in this repository.
