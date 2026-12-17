# Phase 1: filings to facts

## Goal

Every later number in this project, from a baseline's F1 to the leakage experiment's inflation,
is measured against gold labels that come out of this phase. A parser that reads "(279)" as 279,
or "94.0" in a sentence about billions as 94 million, doesn't crash: it produces plausible wrong
labels, and every model trained or scored on them inherits the error without anyone noticing. So
the bar for Phase 1 is not "it runs" but "it agrees, fact for fact, with independent readers of the
same filings, and it refuses what it can't read instead of guessing".

Done when: the parser agrees with Arelle on a sample of real filings; every normalisation rule has
a test; the fetcher resumes after being killed. All three are met: on a sample of 10 pilot filings,
17,733 of 17,733 comparable facts agree and none disagree; see "What the pilot showed".

## What was built

| Part | File | Notes |
| --- | --- | --- |
| EDGAR client | `edgar.py`, `ratelimit.py` | Requires a User-Agent with a name and email. Token bucket at 8 requests a second with capacity 1. Retries 403, 429, 5xx and network errors with jittered exponential backoff, honouring `Retry-After`; gives up after 6 attempts and stops the run rather than continuing to hammer. |
| Filing list | `edgar.list_filings` | Reads the company's submissions file and, when the date range reaches back past it, the older pages it names. Keeps inline-XBRL 10-K and 10-Q filings in the range. |
| Store | `store.py` | Content-addressed: `objects/<sha[:2]>/<sha256>.htm`. Stream to a temporary file, fsync, rename, fsync the directory, then commit the index row in SQLite. |
| Formats | `transforms.py` | The numeric rules of Transformation Registries 3, 4 and 5 and the SEC's registry: the four namespaces EDGAR accepts. |
| Parser | `ixbrl.py` | Contexts, units and facts; values as exact Decimals; nested and hidden tags; duplicates checked for consistency; anything unresolvable counted under a named reason with samples. |
| Passages | `passages.py` | Each fact's nearest block-level ancestor as clean text, with the fact's exact character span; facts located as text, table, table prose or hidden. |
| Build | `build.py` | All fetched filings into `facts.parquet`, `passages.parquet`, `report.json` and `reports/phase1/pilot.md`, deterministically. |
| Cross-check | `crosscheck.py` | Our facts against Arelle's reading of the same file, and against EDGAR's extracted instance when given one. |

## Reading a tag, step by step

**The concept is named by its namespace.** `us-gaap:Revenues` only means US GAAP revenue because
the document binds the prefix `us-gaap` to `http://fasb.org/us-gaap/2025`. A document may bind any
prefix it likes, and the namespace changes every year. So the parser resolves each prefix through
the element's in-scope bindings and names standard concepts by namespace: the fixture's
`gaap:Liabilities` comes out as `us-gaap:Liabilities`, with taxonomy year 2025. Concepts in any
other namespace are the company's own extensions; they keep the document's prefix and are marked
`is_extension`, because a model can't be expected to know `aapl:NumberOfSignificantVendors`.

**The period and breakdown come from the context.** A context is an instant or a start and end
date, plus optional dimension members. A fact with no dimensions is a total; with dimensions
(for example `StatementBusinessSegmentsAxis = CloudMember`) it's a breakdown. Two contexts with
different ids but the same content are the same context, which matters for duplicates.

**The value takes three steps, in this order.** The format rule turns the shown text into a
non-negative number (`"86,390"` to 86390, `"—"` to 0, `"three"` to 3). Then `scale` multiplies by
a power of ten (6 for millions, -2 for a percentage stored as a ratio). Then `sign="-"` negates it.
Parentheses never enter into it: they are characters in the HTML, outside the tag. The fixture has
both cases: `(279)` with `sign="-"` is -279,000,000, and `(86,390)` without it is +86,390,000,000.
Zero negated is written `0`, never `-0`. Values are Decimals end to end, so 16.5 with scale -2 is
exactly 0.165.

**What doesn't resolve is refused, by name.** A tag whose context or unit doesn't exist, whose
prefix isn't bound, whose text doesn't fit its format, or whose format no registry defines is
counted under one of `missing_context`, `missing_unit`, `bad_context`, `bad_unit`,
`unbound_concept_prefix`, `unbound_format_prefix`, `unsupported_format`, `bad_value`, `bad_scale`
or `bad_sign`, with up to five samples each. Every `ix:nonFraction` element ends up as exactly one
fact or one refusal, and a test checks that invariant.

**Duplicates must be consistent.** Filings repeat numbers on purpose. XBRL International calls
duplicates consistent when the ranges their values stand for overlap and values with the same
`decimals` are equal: "$94.0 billion" (decimals -8, so anything from 93.95 to 94.05 billion) and
"$94,012 million" (decimals -6) agree. The report counts inconsistent groups; Phase 2 decides what to
do with them. (This note first said "equal after rounding to the less precise one's decimals"; the
first full build showed why that's wrong: a rounded number can't be rounded again. See the Phase 2
note, "Fixed before training".)

**Nested and hidden tags.** One number can carry two tags, one inside the other; both are facts,
with the same value and the same span. Tags inside `ix:hidden` are real facts that appear nowhere
in the visible document, so no passage can contain them; they're marked `hidden`.

## Passages

A fact's passage is its nearest block-level ancestor: a paragraph, div, list item or table cell.
Its text is rendered with no-break spaces as spaces and runs of whitespace collapsed, and the
fact's span is recorded while rendering, from its first visible character to its last, so the
collapsing can't shift it. Tests check `text[start:end] == shown` for every fact in a prose passage.

Facts land in four places. **Text** is prose, and the material for training examples. **Table**
facts take their magnitude from a header such as "(in millions)", so they're kept in the facts
table but not as prose passages. **Table prose** is a table cell of 20 or more words: usually a
footnote laid out with a table, which reads as prose. **Hidden** facts have no passage.

For prose, the scale check asks whether the passage itself states the magnitude the tag applies.
"$94.0 billion" with scale 9 agrees; "$5.2 million" with scale 9 disagrees, which is a labelling
error; "$25,000" with scale 3 is unstated, because the passage alone says twenty-five thousand
dollars and the tag says twenty-five million. Percentages (scale -2) and basis points (scale -4)
are checked the same way, a closing parenthesis may sit between number and word ("$(12) million"),
and zero ("No goodwill was impaired") is its own answer, because zero is zero at any scale. The
last three rules came from reading the pilot's first results: before them, 146 prose facts looked
unstated, and almost all were the check's mistakes, not the filings'.

Unstated cases are not hypothetical. AEON Biopharma's 10-Q for September 2023 says its sponsor
bought the founder shares "for $25,000", and the tag applies scale 3, making the labelled value
$25,000,000 (`filing-extract show` on that file, concept `ProceedsFromIssuanceInitialPublicOffering`).
The pilot found another; see below.

## The fetcher, and why a crash can't corrupt it

A download streams into `tmp/<random>.part` while it's hashed, is flushed to disk, and is renamed
to `objects/<hash[:2]>/<hash>.htm`. A rename within one filesystem is atomic, so `objects/` only
ever holds complete files, and a file's name proves its content: `verify` rehashes everything.
The index row is committed only after the rename. Dying between the two leaves a complete file with
no row; the next run downloads it again and the rename lands on identical bytes. The reverse order
would be the real bug: a row claiming a file that was never finished.

`test_fetch_resumes_after_kill_9` runs the real command against a local HTTP server that stalls
halfway through the fourth document, kills the process with SIGKILL, and checks: the first three
filings are indexed, the half-written download is a `.part` file, and every file in `objects/`
matches its hash. Rerun, it discards the partial file, fetches the rest, and the server's log
shows only the interrupted document was requested twice.

The rate limit is a token bucket with capacity 1, meaning requests are spaced 1/rate apart. With a
larger capacity, an idle client could send a burst on top of the steady rate: capacity 10 at 10 a
second lets 19 requests into one second, and a test shows exactly that. At 8 a second with capacity
1, no one-second window can exceed the SEC's 10.

## Checking the parser against independent readers

Arelle is the open-source reference XBRL processor. It reads the inline document with its own
code for formats, scale and sign. We run it offline: an inline fact's value doesn't need the
taxonomy, and offline it can't download anything behind our back. EDGAR also publishes, for every
inline filing, the plain XBRL instance it extracted (`<document>_htm.xml`): a second reference,
written by the SEC.

During development, the check ran on four public filings from the test fixtures of the open-source
`edgartools` project (commit `f41751b`), the only real filings reachable from the build machine:

| Filing | Numeric tags | Arelle agrees | Disagree | SEC-rule tags | SEC instance agrees (distinct facts) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple 10-Q, quarter ended 2025-03-29 | 674 | 672 | 0 | 2 | (not available) |
| AEON Biopharma 10-Q, 2023-09-30 | 1,002 | 968 | 0 | 34 | 844 of 844 |
| Microsoft 10-K, fiscal 2024 | 1,578 | 1,574 | 0 | 4 | 1,455 of 1,455 |

```bash
uv run filing-extract crosscheck aapl-20250329.htm
uv run filing-extract crosscheck aeon-20230930x10q.htm msft-20240630.htm \
    --instance aeon-20230930x10q_htm.xml --instance msft-20240630_htm.xml
```

Two details. **SEC-only rules:** "two" tagged with `ixt-sec:numwordsen` is a rule from the SEC's
own registry, which Arelle moved into its separate EDGAR plugin, so plain Arelle returns a
transform error. Those tags are reported separately, not counted as agreement; the SEC instance
covers them for AEON and Microsoft. **A broken copy:** the same project also has a copy of IBM's
10-K with most namespace declarations missing. We refuse all 62 of its numeric tags with named
reasons (unbound prefixes); Arelle reads 60 of them by tolerating the unbound prefixes. That
difference is deliberate: a guessed namespace would become a gold label.

## What the pilot showed

The pilot is every inline 10-K and 10-Q filed in 2026 by ten large companies in ten industries
(`configs/pilot.json`): 39 filings, because Exxon Mobil's filing list on EDGAR has no third-quarter
10-Q for 2026. Fetching took 17 seconds: 156.7 MB in 49 requests (ten filing lists and 39
documents), no retries. The report is `reports/phase1/pilot.md`.

**The parser read everything.** 84,574 numeric tags, 84,574 facts, none refused, no repairs needed.
On a sample of 10 filings (seed 0), Arelle agrees on 17,733 of 17,733 facts it can read; 83 more
use the SEC's own number-word rule, which plain Arelle lacks (`reports/phase1/crosscheck.json`).

**The build is reproducible across machines.** The pilot was built on an Apple-silicon Mac and
again, from the same 39 files, on a Linux x86 machine: `facts.parquet`, `passages.parquet` and
`report.json` came out byte-identical.

**Most facts aren't in prose.** 78,604 facts (93%) sit in tables, 5,841 (6.9%) in paragraphs,
57 in footnote-style table cells, 72 in hidden tags. The prose facts fall into 2,109 passages.
That's the raw material for training examples, and it's much smaller than the tag count suggests:
Phase 2 sizes the dataset from this, not from 84,574.

**Breakdowns dominate.** 59,344 facts (70%) carry dimensions (by segment, product, geography),
and 10,961 (13%) use company-specific concepts. A concept list built only from us-gaap totals
would see a small slice of what filings tag.

**Duplicates are consistent.** 5,040 groups of facts reported more than once, none inconsistent.

**Two kinds of label trouble in prose.** Of 5,898 prose facts, none has a magnitude word that
contradicts its tag. Thirteen have a scale the text doesn't state:

- Four are ranges ("3 to 5 percent"), where the word is too far from the first number for the check.
- Eight are Johnson & Johnson's: "property, plant and equipment, net ... of $23,169 and $20,518"
  means millions, but only by the document's convention. The label is right; the passage alone
  can't tell a model so. Phase 2 has to decide whether such passages are fair to train and test on.
- One is a plain labelling error. Microsoft's 10-K filed 2026-07-29 says a trading plan permits an
  executive "to sell (i) up to 48,700 shares", and tags the number with `scale="6"`: 48.7 billion
  shares, more than six times the 7.4 billion shares the same filing says are outstanding.

## Decisions a reviewer may question

- **Our own parser, not Arelle or edgartools.** Both are good. But the parser defines the gold
  labels, so we need to be able to test it rule by rule and explain any disagreement. Arelle is
  kept as the reference it's best at being.
- **Strict where Arelle is lenient.** Unbound prefixes, missing contexts and missing units are
  refused, not read. The cost is losing facts from malformed documents; the report shows how many.
- **SQLite for the fetch index, not Parquet as the Phase 0 plan said.** The index is appended to
  one row at a time while a download may be killed; SQLite commits each row atomically and Parquet
  can't be appended to. Parquet stays for the derived tables, which are written once.
- **Primary document only.** Some companies (IBM, for example) put their financial statements in an
  exhibit (EX-13) rather than the 10-K itself; those filings will show few facts. The pilot list
  avoids them; Phase 2 decides whether exhibits are worth fetching.
- **Nearest block as the passage.** Simple and exact, but some paragraphs run to 2,000 characters
  and some cells hold one number. Phase 2 sets the passage length the model trains on.
- **The scale check reads only the next word.** "$1.2 billion" agrees; a magnitude stated earlier in
  the sentence ("in millions of dollars, 1,234") counts as unstated. It's a filter for an audit,
  not a verdict.
- **Rate 8 a second.** Under the SEC's 10 with room for clock jitter. Fetching is not the
  bottleneck: the pilot's 39 filings took 17 seconds.

## The four questions

**What breaks at 100 times the data?** The pilot is 39 filings; Phase 2 will want thousands.
Fetching scales linearly at 8 a second, about 20 minutes per 10,000 requests, and resumes, so
that's fine. Storage does too: the pilot averaged 4 MB a filing, so 4,000 filings is about 16 GB. `build` holds every row in memory before writing one Parquet file: at thousands of
filings and millions of facts that becomes gigabytes. The fix is writing one Parquet file per
filing (or a row group per filing) and reading them as a dataset. The parser itself holds one
document at a time.

**What happens on failure?** A killed fetch resumes; a broken download is counted and retried on
the next run; EDGAR refusing after six attempts stops the run with a message instead of
continuing. A malformed document's tags are refused with reasons, and the build carries on with
the rest. A corrupted file on disk fails `verify`, because its content no longer matches its name.

**How do we know it's correct?** Every format rule, the scale and sign arithmetic, contexts, units,
prefixes, nested, hidden, nil and duplicate tags have a hand-written case in `tests/fixtures/rules.htm`
with its expected value. The whole parser is checked against Arelle and the SEC's instance on real
filings and a pilot sample, with zero disagreements on everything both sides read. The passage
spans are checked character for character, and the build is byte-identical across two machines.

**What would we change?** Fetch the SEC's `_htm.xml` alongside each filing, so every filing can be
checked against the SEC and not just a sample against Arelle. And split `build`'s output per filing
before Phase 2 multiplies the data.

## Limits

- One machine, one process; fetching is sequential, which the rate limit makes the right choice.
- Only `ix:nonFraction` (numbers). Text facts (`ix:nonNumeric`) are read only for the document's
  type, period and CIK.
- The cross-check compares 10 of the 39 pilot filings with Arelle, and 2 development filings with
  the SEC's own instance. Every filing would be better.
- The scale check reads only the words right after a number; it can't see a range's shared word
  or a document-wide "in millions".
