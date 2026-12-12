# filing-extract

Fine-tune a small open model to pull financial facts out of SEC filings as JSON, and build an
evaluation rigorous enough to trust: splits nobody can leak across, confidence intervals on every
number, and a sealed test set opened once.

**Status: Phase 1 of 9, filings to facts.** The data pipeline that every later number stands on:
download filings from EDGAR within the SEC's rules, read their inline XBRL tags into exact facts,
and find the passage of text each fact sits in.

## Why the labels are free and exact

Since 2019 to 2021 (by company size), US public companies tag the numbers in their 10-K and 10-Q
filings with inline XBRL: machine-readable tags in the same HTML a reader sees. So for every
filing we have the text and, from the company's own accountants, the exact facts in it. From
Apple's 10-Q for the quarter ended 29 March 2025:

```text
Other income/(expense), net   (279)
                                └─ <ix:nonFraction name="us-gaap:NonoperatingIncomeExpense"
                                       contextRef="c-20" unitRef="usd" scale="6" sign="-">279</ix:nonFraction>

   -> concept us-gaap:NonoperatingIncomeExpense, value -279,000,000, unit USD,
      period 2024-12-29 to 2025-03-29 (from context c-20)
```

The parentheses are outside the tag: they're presentation. The value is negative because of
`sign="-"`, and in millions because of `scale="6"`. Getting rules like these exactly right is
Phase 1's job, because a parser bug here would silently become wrong gold labels in every
later phase.

## Quickstart

```bash
uv sync --extra crosscheck                      # Python 3.12 and dependencies, pinned by uv.lock
uv run pytest -q                                # 107 tests, no network needed

# The SEC requires a User-Agent with your name and email. Keep it in your shell, not in the repo:
export SEC_USER_AGENT="Your Name you@example.com"

uv run filing-extract fetch --pilot configs/pilot.json   # 10 companies' 2026 10-Ks and 10-Qs
uv run filing-extract verify                             # every file matches its SHA-256
uv run filing-extract build                              # facts and passages, and the report
uv run filing-extract crosscheck --sample 10 --out reports/phase1/crosscheck.json
```

`fetch` can be stopped at any point and rerun: finished filings are skipped and a half-written
download is discarded. To read one filing's facts yourself:

```bash
uv run filing-extract show tests/fixtures/rules.htm --concept Revenues
```

## How it fits together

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

| Module | What it does |
| --- | --- |
| `edgar.py`, `ratelimit.py` | Lists a company's filings and downloads them: token-bucket rate limit, backoff on 403/429/5xx, honours `Retry-After` |
| `store.py` | Writes each file under a temporary name, then renames it to its SHA-256; the index row is committed after the rename |
| `transforms.py` | The inline XBRL number formats the SEC accepts (Transformation Registries 3, 4, 5 and the SEC's own) |
| `ixbrl.py` | Resolves each tag's concept (by namespace, not prefix), period, breakdown and unit; computes the exact value; refuses what doesn't resolve, with a named reason |
| `passages.py` | The paragraph or table cell each fact sits in, as clean text with the fact's exact character span |
| `build.py` | Every fetched filing into two Parquet tables and a report that counts everything left out |
| `crosscheck.py` | Our facts against Arelle's reading of the same file, and against the SEC's own extracted instance |

Design notes for each phase are in [`docs/design/`](docs/design/); this one is
[`01-filings-to-facts.md`](docs/design/01-filings-to-facts.md).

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
