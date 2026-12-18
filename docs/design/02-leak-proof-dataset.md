# Phase 2: a leak-proof dataset

Phase 1 turned filings into exact facts and the passages that state them. Phase 2 turns those
passages into the dataset every later number is measured on: a fixed list of concepts, examples
with one canonical answer each, and five splits that no company, near-copy or date can cross.

**Done when** (from the Phase 0 plan): CI leak checks pass on the real manifests; the test set is
sized to detect a stated difference; the sealed hash is committed.

| Condition | Status |
| --- | --- |
| Leak checks in CI on the real manifests | Met: `tests/test_manifests.py` and the `leakcheck` step run on `data/manifests/` (128,370 examples, no leaks). |
| Test splits sized for a stated difference | Met: test_entity detects 1.71 points of exact match and test_time 1.36, against a 2-point target at 80% power. CI fails a change that breaks this. |
| Sealed hash committed | Met: `data/manifests/sealed.sha256` (`1b2e3d14...`). |

The full build ran on the Mac, because EDGAR refuses requests from cloud machines. What the
first build found is under "The first full build"; the committed manifests are from "The
rebuild", after the fixes in "Fixed before training".

## The pipeline

```mermaid
flowchart LR
    U[universe] -->|configs/universe.json| F[fetch --universe]
    F --> B[build]
    B -->|passages, one file per filing| K[concepts]
    K -->|configs/concepts.json| D[dataset]
    B --> D
    D -->|data/processed: splits| X[(not in git)]
    D -->|data/manifests: ids, hashes, dates| M[(in git)]
    M --> L[leakcheck]
    M --> P[power]
    D --> A[audit sample / score]
    M --> C[card]
    P --> C
    A --> C
```

Every decision below is a value in `configs/dataset.json`. The manifests record that file's hash,
so changing a decision changes the hashes, and `leakcheck` refuses manifests built from another config.

## Decisions

### Which companies

Listed operating companies on NYSE and Nasdaq, walked in the order of a seeded hash of their CIK.
A company is accepted when its submissions file says it is an operating company, not a blank-check
shell (SIC 6770), with at least one inline-XBRL 10-K or 10-Q in the date windows of its group.

The walk is **prefix-stable**: asking for 800 companies after 660 extends the same list, because
neither the order nor a company's group depends on how many are taken. That matters because the
right size is only known after a first build (see Power). `configs/universe.json` is committed
with every rejection and its reason, because the SEC's company list changes daily.

The ten Phase 1 pilot companies are forced into training, and their filings are never scored:
we read their 2026 filings by hand while building Phase 1, which is the kind of inspection that
quietly shapes later choices.

### Which group: a hash, decided before reading anything

| Group | Share of sampled companies | Filings per company | What it is for |
| --- | ---: | --- | --- |
| train | 30% | newest 4 in history, every one in test_time | training, and the test_time split |
| dev | 10% | newest 10-K and newest two 10-Qs in history | choosing models and settings |
| test_entity | 30% | newest 10-K and newest two 10-Qs in history | new companies |
| sealed | 30% | every one in the sealed window | new companies and new dates, opened once |

A company's group is `sha256(seed | "group" | CIK)` mapped onto these shares: a function of the CIK
alone, fixed before any filing is downloaded, so nobody can move a company after seeing how it scores.

The shares look odd (as many test companies as training ones) until you see the power analysis:
detecting a difference on new companies is limited by how many companies there are, not by how many
passages each contributes. So held-out groups get many companies with few filings each, and the cap
on filings keeps the download small.

The held-out cap counts forms, not just filings. The first build used "newest 2", and for a
calendar-year company the newest two history filings are its second- and third-quarter 10-Qs: dev and
test_entity came out 10% 10-K, against 46% in train. A 10-K yields about 2.6 times as many passages
as a 10-Q, and some listed concepts live only in 10-Ks (the public float is printed only on a 10-K
cover), so the held-out score was mostly a 10-Q score. train's "newest 4" already holds one 10-K and
three 10-Qs for most companies.

### Which dates

| Window | Dates | Used by |
| --- | --- | --- |
| history | 2024-01-01 to 2025-12-31 | train, dev, test_entity |
| (gap) | 2026-01-01 to 2026-04-14 | nobody |
| test_time | 2026-04-15 to 2026-09-30 | training companies' later filings |
| sealed | 2026-10-01 to 2026-12-11 | sealed companies |

test_time must start after every candidate base model was released, so no candidate can have read
those filings in pretraining. Their sentences are another matter: companies repeat last quarter's
wording, and their earlier filings were public before every candidate's training cutoff. The candidates are frozen now, before Phase 3's bake-off:

| Candidate | Released |
| --- | --- |
| Llama-3.2-1B | 2024-09-25 |
| Qwen3-0.6B-Base, Qwen3-1.7B-Base | 2025-04-29 |
| Qwen3.5-0.8B-Base, Qwen3.5-2B-Base | 2026-03-02 |
| gemma-4-E2B | 2026-04-02 |

A model released later can't join the bake-off without moving test_time, rebuilding the splits and
committing new hashes. `DatasetConfig.check` enforces the ordering, and CI runs it.

A training-group company that first filed in 2026 (an IPO, say) has no history-window filings to
offer, so its test_time filings would come from a company the model never saw. Those are
dropped (`test_time_company_not_in_train`), and `leakcheck` requires every test_time company to have
train examples. The first full fetch showed why: Cerebras, among others, files only from June 2026.

test_entity's filings predate every candidate's release, so pretraining may have seen them. That is
deliberate: test_entity isolates one question (does fine-tuning generalise to companies it wasn't
trained on?) and test_time isolates the other (to text from after the model existed). sealed has both.

The sealed window ends on a fixed past date, not "today", so a rebuild next month finds the same
filings and the same hash.

### Which concepts

Twenty, chosen by **breadth**: how many training companies state the concept in prose in the
history window. In the Phase 1 pilot the most frequent prose concepts came from one to three
companies each (RestructuringCharges: 143 facts from 3 companies); counting facts would pick concepts
one company repeats. Only standard namespaces (`us-gaap`, `dei`) qualify: an extension concept is one
company's private name and can't be learned from others.

The list is computed from training passages only, and `tests/test_concepts.py` plants a concept that
every held-out company uses, and checks it is never chosen. Choosing labels by looking at the test
set is a leak like any other. `configs/concepts.json` records the hash of the universe it was chosen
from; `dataset` and `leakcheck` refuse a list chosen for a different universe, so growing the
universe forces the concepts to be chosen again.

### What an example is

A passage (a paragraph, or a long table cell that reads as prose) with at least one tagged fact,
and as target the facts in it whose concept is listed:

```json
[{"concept":"us-gaap:LongTermDebtFairValue","value":"21800000000","unit":"USD",
  "period":{"instant":"2026-03-31"},
  "dims":[["us-gaap:FairValueByMeasurementBasisAxis","us-gaap:EstimateOfFairValueFairValueDisclosureMember"]]}]
```

Ordered by where the number appears, serialised one way (`examples.canonical_json`), so exact match
compares two strings. Values are exact decimals as text, never floats.

- **Passages need words.** The first full build found filers that draw tables with `<div>`s
  instead of `<table>`, so each cell (`(11,701)`) arrived as a "paragraph" of its own: one bank's
  10-Q gave 1,724 passages, none longer than 80 characters, and its two filings were 8% of
  test_entity's examples. A block outside a table with fewer than three words is now a `fragment`,
  like a table cell, and never an example.
- **Negatives.** A tagged passage with no listed facts has target `[]`, and stays in: the model must
  learn to return nothing. Untagged passages are never used: companies tag their statements and
  notes but not, for example, the MD&A, so an untagged passage can state a listed fact that nobody
  tagged, and its `[]` would be a wrong label.
- **Breakdowns (dims) stay in the target.** In the pilot run below, 75% of listed facts carry one,
  so dropping them would make most targets ambiguous (two "revenues" for two segments).
  Many members are company-specific; Phase 3 scores dims as a field of its own.
- **Left out, and counted:** a listed fact whose magnitude word contradicts its tag
  (`label_mismatch`: the gold answer is wrong), two values for the same fact (`conflicting_values`,
compared exactly: stricter than the duplicate rule in the build report, on purpose, since a target
holds one value per fact),
  passages over 4,000 characters. Dropped from a target, also counted: nil facts and second tags of
  the same fact.

### Near-duplicates

MinHash over 5-word shingles, 128 hashes in 16 bands of 8, joined at an estimated Jaccard of 0.8.
A pair at similarity s becomes a candidate with probability 1 - (1 - s^8)^16:

| s | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P(candidate) | 0.06 | 0.24 | 0.61 | 0.95 | 1.00 |

SimHash (64 bits over 3-word shingles, at most 3 bits apart) is a second detector, built on a
different idea (bit votes, not set overlap). Both detectors' links are joined into clusters with
union-find. Shingles keep the numbers, so "the same sentence with this quarter's figures" is usually
**not** a near-duplicate: that is what deployment looks like. Usually, because one changed number
alters only the five shingles that contain it: a 90-word passage with one new figure is still at
about 0.88, above the threshold. Instead, `template_seen_in_train` marks
evaluation passages whose numbers-masked wording matches a training passage, so Phase 3 can report
scores with and without them.

A cluster that spans splits goes wholly to the most protected one: sealed, then test_entity,
test_time, dev, train. The training copy gives way, so evaluation sets keep their natural mix of
passages instead of losing exactly the common ones. Inside a split, one example per cluster is
kept (the earliest filed).

### The sealed split

Written to its own directory and read by exactly one function, `sealed.open(final=True, reason=...)`,
which checks the file against the committed hash and appends a line to the committed
`reports/sealed-access.jsonl`. `dataset.load_split("sealed")` refuses, and a test greps the source
for anything else that opens the file. Even the label-quality statistics skip sealed; only its
sizes and hash are read.

### What is in git

`data/manifests/examples.parquet`: per example its id, split, CIK, accession, filing date, form, a
128-bit content hash and its SimHash. No text, no answers. Enough for CI to recheck every rule
without the filings, and small (about 42 bytes an example). `splits.json` holds per-split counts,
dates and a SHA-256 over sorted ids and content hashes, plus every drop by reason.

### The leak checks

`leakcheck` reruns everything from the committed files: provenance (manifests built from the
committed config, universe and concepts); every example in the split its company and date give;
no company in two families; no hand-inspected company scored; dates inside windows and test_time
after the last model release; no identical content in two splits; no SimHash near-copy across
splits; every split hash recomputes. `tests/test_dataset.py` plants one leak of each kind and checks
each is caught.

What they can't catch: paraphrases below both detectors' thresholds; a fact repeated in different
words across splits (a training passage and a test passage stating the same revenue figure);
pretraining contamination of test_entity (by design, above). Phase 3's error analysis watches for
the second.

### Power: how big is big enough

A paired comparison of two models on per-example exact match can detect a difference delta with
80% power at alpha 0.05 when delta = sqrt(z^2 p / (n_eff + z^2)), z = 1.96 + 0.84, p the share of
examples where the models disagree, and n_eff = n / (1 + (m_eff - 1) rho) for clusters of
effective size m_eff and intra-cluster correlation rho.

The cluster is the unit that was sampled: companies for test_entity, dev and sealed, filings for
test_time. That is stricter than the Phase 0 plan's "resample whole filings", and Phase 3's
bootstrap follows it: two filings of one company aren't independent evidence about new companies.

With k companies, n_eff can't exceed k / rho however many passages each has. At the planning values
(p = 0.15, rho = 0.05) detecting 2 points needs about 2,900 effective examples, so at least about 150
companies in a company-sampled test split even with unlimited passages. Hence 30% of the universe
in test_entity and in sealed.

p and rho are assumptions until two models exist. Phase 3 measures them on dev from its baselines
and reruns `filing-extract power`. CI requires test_entity and test_time to meet the 2-point target
at the planning values; sealed and dev are reported.

### The label-noise audit

Automatic, in every build (not sealed): how many listed facts' magnitude words agree with their
tags, how many have no magnitude word, how many passages hold amounts no tag covers. By hand:
`audit sample` draws 150 examples from train and dev (60% with facts, 40% without), with each listed
number marked; a person marks each correct, wrong (with an error type) or unsure, one example at a
time with `audit review` (it saves after every answer and resumes where it stopped); `audit score`
gives agreement with Wilson intervals per stratum and weighted to the population. Never from test
or sealed.

## Checked so far: the pipeline on the Phase 1 pilot

A full build needs the Mac. To exercise every step first, the pilot's 39 filings were run through
it with a test config whose windows fit 2026 (all ten companies hashed into groups, none forced).
These numbers check the machinery, not the dataset:

| | |
| --- | --- |
| Prose passages in, candidate examples | 2,109, 1,196 (the rest outside windows or caps) |
| Examples per split | train 369, dev 96, test_entity 384, test_time 183, sealed 77 |
| Near-duplicate clusters with copies, spanning splits | 73, 37 |
| Training copies of test_time passages dropped | 49 (later 10-Qs repeating a figure verbatim) |
| `leakcheck` | no leaks |
| Build time | 2.6 s for the dataset step |

The 49 is worth noticing: about one training passage in eight was a near-verbatim copy of one in
the same company's next filings (comparatives repeated with the same numbers). A random split would
have scored the model on those.

## The first full build

1,010 companies, 2,936 filings, 3,871,219 numeric tags (217 refused with a named reason), 136,850
prose passages. From `filing-extract dataset` and `power` (superseded by "The rebuild" below; kept
here because the findings refer to these numbers):

| Split | Companies | Filings | Examples | With facts | Detects (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 310 | 1,210 | 44,117 | 8,431 | |
| dev | 104 | 206 | 7,013 | 1,466 | 2.93 |
| test_entity | 285 | 563 | 20,216 | 4,130 | 1.83 |
| test_time | 298 | 595 | 21,799 | 4,576 | 1.36 |
| sealed | 296 | 298 | 13,885 | 2,793 | 1.89 |

It took three runs, and they found four things the synthetic tests had not:

1. **Companies that only exist in 2026.** Training-group companies that first filed in 2026
   (Cerebras, Yesway) had no training examples, so their test_time passages would have tested
   unknown companies under the known-company label. They are now dropped (1,194 passages), and
   `leakcheck` requires every test_time company to have train examples.
2. **Tables drawn with `<div>`s.** One bank's 10-Q produced 1,724 passages, none longer than 80
   characters; its two filings were 1,068 of test_entity's 13,873 examples, and bare numbers ("100,000")
   matched across unrelated companies as near-duplicates (421 dev passages dropped as copies of
   test_entity ones; 9 after the fix). Blocks with fewer than three words are now `fragment`s.
3. **Power was short.** With 660 sampled companies test_entity detected 2.85 points (target 2.0).
   Removing the fragments was estimated to bring that to about 2.3; growing the universe to 1,000
   companies gave 1.83. The power analysis predicted it: only more companies help.
4. **A ticker check that couldn't be satisfied.** Pacific Gas & Electric is listed by its preferred
   shares (PCG-PE) and its submissions file has no tickers, which stopped the fetch. An empty list
   is now noted, not treated as a different company. And a concept list chosen from the 670-company
   universe was briefly reused for the 1,010-company one; `dataset` now refuses that.

The biggest drop is `near_duplicate:train->test_time` (8,898): passages training companies repeat
in their 2026 filings. Rebuilding the clusters for 15 training companies (566 dropped copies) shows
what they are: 80% carry no listed fact at all, 17% carry exactly the facts their test_time copy
holds (mostly debt terms and segment counts; par values rarely), and 3% the same concepts with
new numbers. Kept in train, that 17% would put test answers in the training set. Separately, 5,998 of test_time's 21,799 passages
share a training passage's wording with new numbers (`template_seen_in_train`); Phase 3 reports
scores with and without them.

## Fixed before training

Working through the Phase 2 exercises turned up five problems, fixed together because each one
means a rebuild, and a rebuild is only allowed before Phase 3 trains anything:

1. **"nil" refused.** All 211 `bad_value` refusals were the word "nil" under the SEC's
   `numwordsen`, which the SEC's own implementation (Arelle's EDGAR plugin) reads as zero. Phase 1's
   crosscheck couldn't catch it: plain Arelle skips the SEC's transforms. One dev example had lost
   its target fact ("Depreciation expense was nil..."), and two tags sat in a sealed filing. The six
   `unsupported_format` refusals stay refused: they are typed-wrong US numbers under Indian-grouping
   formats, and reading them would give values off by 10 and 1,000 times.
2. **The duplicate rule.** The build report called duplicates consistent when they agreed after
   rounding to the less precise one's decimals. 89 of its 117 alarms were false: a rounded number
   can't be rounded again (2,350,000 at -4 and 2,300,000 at -5 both come from, say, 2,346,000). Now
   it follows XBRL International's note on duplicate facts: the ranges the values stand for overlap,
   and values with the same decimals are equal. The 28 left are real, all in three business
   development companies' schedules of investments. Targets keep the exact comparison.
3. **The held-out filing cap**, now per form (see "Which group").
4. **The universe's hash.** `configs/universe.json` recorded the whole config's hash, so changing a
   cap would have meant selecting the universe again from EDGAR, where listings change. It now records
   `selection_sha256`, a hash of only the settings it depends on (seed, forms, universe, groups,
   windows); the committed file was restamped after checking that those settings are unchanged.

5. **Related companies across groups.** A company's group is a hash of its CIK, so two CIKs that
   are really one business can land in different groups. The filing index shows two such pairs.
   Entergy New Orleans (train) files Entergy Corp's combined 10-K and 10-Qs: the same documents,
   filed by Entergy Corp (accessions 0000065984-...), and Entergy Corp's own third-quarter 10-Q is in
   sealed. ExxonMobil Holdings (sealed) files Exxon Mobil's documents (xom-*.htm) and now holds the
   XOM ticker; Exxon Mobil is a Phase 1 pilot company. Both sealed companies' examples would have
   tested a "new" company the model had read. `configs/dataset.json` now lists them as families,
   and a family member in a later group than another is never scored. `dataset` looks for unlisted
   pairs in the index (a filer that is another universe company; a document name only two or three
   companies share) and refuses to run until each is listed, as a family or as reviewed and
   unrelated; `leakcheck` fails if a family spans two splits. A relation that leaves neither sign,
   such as two funds run by one sponsor, is not caught.

The manifests also gain each example's form, and `power` and the card report every evaluation split
per form: test_time and sealed stay about 90% 10-Q by the calendar (calendar-year 10-Ks are filed in
February and March, in the gap), so their 10-K scores describe companies with other fiscal years.

## The rebuild

After the five fixes, from `build`, `dataset`, `leakcheck` and `power` on the Mac: 3,310 filings
(735 10-K, 2,575 10-Q; 2,936 before, because dev and test_entity now take a 10-K each), 4,454,449
numeric tags, 161,488 prose passages, 128,370 examples, no leaks. The concept list didn't change.

| Split | Companies | Filings | Examples | From 10-Ks | With facts | Detects (points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 310 | 1,210 | 44,107 | 46% | 8,421 | |
| dev | 105 | 308 | 12,929 | 53% | 2,689 | 2.75 |
| test_entity | 285 | 834 | 35,740 | 52% | 7,238 | 1.71 |
| test_time | 298 | 595 | 21,821 | 10% | 4,578 | 1.36 |
| sealed | 294 | 296 | 13,773 | 9% | 2,779 | 1.89 |

What changed, and why:

- **The parser fixes worked.** Refusals fell from 217 to 6, all `unsupported_format`. Inconsistent
  duplicate groups fell from 117 to 28, the business development companies' collisions.
- **dev and test_entity are half 10-K now** (53% and 52%, against train's 46%), and have 84% and 77%
  more examples (dev 7,013 to 12,929; test_entity 20,216 to 35,740).
- **More examples bought little power.** test_entity went from 1.83 points to 1.71 with 77% more
  examples, because it still has 285 companies. The new passages come from the same companies, so
  the design effect rose from 5.78 to 8.89 and the effective sample only from about 3,500 to 4,000,
  under the ceiling of 285 / 0.05 = 5,700 described in "Power". Only more companies move it far.
- **Per-form scores on new companies now have power.** test_entity's 10-K and 10-Q lines detect 1.80
  and 1.85 points, both under the 2-point target. test_time's and sealed's 10-K lines don't: 5.02
  points from 36 filings and 7.10 from 15 companies, so a 10-K comparison there shows only a
  difference of five to seven points.
- **Two sealed companies left.** The related-company rule dropped 115 examples, all from Entergy
  Corp and ExxonMobil Holdings, the two later-group family members; sealed has 294 companies, from
  296. Its hash changed with its contents (`a3835f27...` to `1b2e3d14...`). Nothing had opened it:
  `reports/sealed-access.jsonl` doesn't exist yet.
- The biggest drop is still `near_duplicate:train->test_time` (8,895, from 8,898).

## Running it (on the Mac)

```bash
export SEC_USER_AGENT="Your Name you@example.com"
uv run filing-extract universe                         # 1,000 to 2,000 requests: a few minutes
uv run filing-extract fetch --universe configs/universe.json
uv run filing-extract verify
uv run filing-extract build                            # parallel; one worker per core
uv run filing-extract concepts
uv run filing-extract dataset
uv run filing-extract leakcheck
uv run filing-extract power
uv run filing-extract audit sample
uv run filing-extract audit review                     # by hand: a verdict for every example
uv run filing-extract audit score
uv run filing-extract card
```

Measured on the first fetch: 1,937 filings, 5.1 GB, 20 minutes at 8 requests a second; the full
universe is 3,310 filings since the per-form caps (2,936 before). If
`power` reports a missed target, `universe --size N` with a larger N extends the list without moving
anyone; then fetch, build, and rerun everything from `concepts`.

## Open items

- The hand audit: 150 examples from train and dev, checked by a person (`audit sample`, `audit
  review`, then `audit score`), in a follow-up pull request. The sample is committed (#4); the
  verdicts aren't yet. Until then the card reports automatic checks only.
- Phase 3 replaces the power analysis' planning values with measured ones.
- The manifest's `n_target` column tells, for every sealed example, how many facts it holds. The
  power analysis needs it to count positives; computing sealed's power inside `dataset` and
  committing only the result would let the column go for sealed rows.
- A fact-level leak check (the same fact in two splits, in different words). On the non-sealed
  splits no pair of companies shares two distinct rare facts; the check belongs in `leakcheck`,
  with sealed's side computed inside `dataset` and only counts committed. It would also catch
  related companies that leave no trace in the filing index.
