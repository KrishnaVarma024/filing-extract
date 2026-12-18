# filing-extract

[![tests](https://github.com/KrishnaVarma024/filing-extract/actions/workflows/tests.yml/badge.svg)](https://github.com/KrishnaVarma024/filing-extract/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Fine-tune a small open model to pull financial facts out of SEC filings as JSON, and evaluate it
rigorously enough to trust: splits nobody can leak across, confidence intervals on every number,
and a sealed test set opened once.

**Status: Phase 2 of 9 (a leak-proof dataset), in review.** Phase 1 built the data pipeline:
download filings from EDGAR within the SEC's rules, read their inline XBRL tags into exact facts,
and find the passage each fact sits in. Phase 2 turns those passages into the dataset every later
number is measured on: a concept list chosen from training companies only, near-duplicate clusters,
splits by company and by date, a sealed test set with a committed hash, a label-noise audit and a
power analysis. Its full build runs on a Mac against EDGAR; the design and the checks are in
[`docs/design/02-leak-proof-dataset.md`](docs/design/02-leak-proof-dataset.md).

## Results so far

**Phase 2**, from 3,310 filings of 1,010 listed companies (full card:
[`reports/phase2/dataset-card.md`](reports/phase2/dataset-card.md)):

| Split | What it measures | Companies | Examples (with facts) | Detects |
| --- | --- | ---: | ---: | ---: |
| train | | 310 | 44,107 (8,421) | |
| dev | model selection | 105 | 12,929 (2,689) | 2.75 pts |
| test_entity | companies never trained on | 285 | 35,740 (7,238) | 1.71 pts |
| test_time | known companies, filings after every candidate model's release | 298 | 21,821 (4,578) | 1.36 pts |
| sealed | both, opened once at the end | 294 | 13,773 (2,779) | 1.89 pts |

"Detects" is the smallest difference in exact match between two models each split can detect with
80% power, under stated planning assumptions. `leakcheck` finds no company, near-copy or date
crossing a split boundary, and CI reruns it on every pull request. dev and test_entity are about
half 10-K, like train; test_time and sealed are about 90% 10-Q because of the calendar, so the card
gives power for each form separately.

**Phase 1**, on a pilot of 39 filings (every 2026 10-K and 10-Q from ten large companies in ten industries):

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
uv run pytest -q                                  # no network needed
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

The Phase 2 dataset, from company list to dataset card:

```bash
uv run filing-extract universe                    # companies and their groups -> configs/universe.json
uv run filing-extract fetch --universe configs/universe.json
uv run filing-extract verify
uv run filing-extract build
uv run filing-extract concepts                    # from training companies only -> configs/concepts.json
uv run filing-extract dataset                     # examples, near-duplicates, splits, manifests
uv run filing-extract leakcheck
uv run filing-extract power
uv run filing-extract card
```

## Usage

| Command | What it does |
| --- | --- |
| `filing-extract fetch --pilot FILE` | Download the inline-XBRL 10-K and 10-Q filings a config lists (or `--ciks`, `--since`, `--until`) |
| `filing-extract verify` | Rehash every downloaded file against its SHA-256 name |
| `filing-extract build [--jobs N]` | Parse every downloaded filing, in parallel, into `data/processed/` (one Parquet file per filing) and write a report |
| `filing-extract show FILE [--concept NAME]` | Print one document's facts, for reading |
| `filing-extract crosscheck FILE... \| --sample N` | Compare our facts with Arelle's (and with the SEC's `_htm.xml`, via `--instance` or `--all-instances`) |
| `filing-extract universe [--size N]` | Sample listed operating companies in seeded-hash order, each with its hash-assigned group |
| `filing-extract fetch --universe FILE` | Download only the filings each company's group uses (its date windows and filing caps) |
| `filing-extract concepts` | Choose the concept list from training companies' prose, by breadth |
| `filing-extract dataset` | Build examples, cluster near-duplicates, assign splits, write manifests and the sealed hash |
| `filing-extract leakcheck` | Rerun every leak check from the committed manifests alone |
| `filing-extract power` | The smallest difference each evaluation split can detect, clustered by company or filing |
| `filing-extract audit sample \| review \| score` | Draw a sample for a person to check; go through it one example at a time in the terminal; score the verdicts with Wilson intervals |
| `filing-extract card` | Write the dataset card from the configs, manifests and reports |

## How it works

```mermaid
flowchart LR
    E[EDGAR] -->|"≤ 8 req/s, declared User-Agent"| F[fetch]
    F --> S[("data/raw: files named by SHA-256,<br/>index.sqlite")]
    S --> P[parse: ixbrl.py + transforms.py]
    P --> L[locate: passages.py]
    L --> B[build]
    B --> O[("data/processed:<br/>facts/, passages/")]
    S --> C[crosscheck]
    A[Arelle, offline] --> C
    U[universe] --> F
    O --> K[concepts] --> D[dataset]
    O --> D
    D --> M[("data/manifests<br/>(in git)")]
    M --> LK[leakcheck, power, card]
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
5. **Split.** Companies get a group from a hash of their CIK before anything is read. Passages become
   examples (the listed facts as canonical JSON, or `[]`), near-copies are clustered with MinHash and
   SimHash, and a cluster that crosses splits goes to the most protected one. Only ids, hashes and
   dates go into git, which is enough for CI to recheck every rule.

## Project layout

```text
src/filing_extract/
  edgar.py, ratelimit.py   EDGAR client: User-Agent, rate limit, retries, filing lists
  store.py, fetch.py       content-addressed storage and the resumable download
  transforms.py            number formats (Transformation Registries 3, 4, 5 and the SEC's)
  ixbrl.py                 contexts, units and facts; refusals; duplicates
  passages.py              passages, spans, the magnitude check
  build.py                 per-filing Parquet tables and the report
  crosscheck.py            comparison with Arelle and the SEC instance
  config.py                the dataset decisions: groups, windows, caps, candidate models
  universe.py              the company sample
  concepts.py              the concept list, from training companies only
  examples.py              passage + facts -> example with a canonical target
  neardup.py               MinHash, LSH, SimHash, union-find
  dataset.py               splits, manifests, the sealed hash
  sealed.py                the sealed split's one door and its access log
  leakcheck.py, power.py   leak checks and the power analysis
  audit.py, card.py        the label-noise audit and the dataset card
  cli.py                   the filing-extract command
tests/                     unit tests; planted leaks; fixtures/rules.htm has one hand-written tag per rule
configs/                   pilot.json (Phase 1); dataset.json, universe.json, concepts.json (Phase 2)
data/manifests/            committed split manifests: ids, hashes, dates, no text
docs/design/               one design note per phase
reports/                   generated results, one folder per phase
```

## Development

```bash
uv run pytest -q              # the whole suite, a few seconds
```

CI runs the same suite on every pull request, installed from `uv.lock`, with no calls to EDGAR:
the SEC is faked, in-process and as a local server, and one test kills the fetcher mid-download
and checks that it resumes cleanly. Once the manifests are committed, CI also reruns every leak
check on them and fails a change that shrinks a test split below its power target.

## Roadmap

| # | Phase | Status |
| --- | --- | --- |
| 1 | Filings to facts: fetcher, parser, passages, cross-check | Done |
| 2 | Leak-proof dataset: concept list, near-duplicates, company and date splits, sealed test set | In review |
| 3 | The evaluator and baselines | |
| 4 | LoRA fine-tuning, reproducibly | |
| 5 | The leakage experiment | |
| 6 | QLoRA and efficiency | |
| 7 | RL with verifiable rewards | |
| 8 | Calibration and robustness | |
| 9 | Final evaluation and release | |

## License

[MIT](LICENSE). SEC filings are public records; none are stored in this repository.
