"""Find the passage each tagged number sits in, as plain text, with the number's exact position.

The model in later phases reads a passage and must produce the facts in it, so a passage has to be
text a person would read as one unit, and each fact's position in it has to be exact: the target
"the number 94.0 at characters 41-45" is only useful if characters 41-45 really are "94.0".

A fact's passage is its nearest block-level ancestor (a paragraph, div, list item or table cell),
rendered as text: no-break spaces become spaces, runs of whitespace become one space, and
the ix:header (the hidden part of the document) is skipped. Facts are then placed in one of five
locations:

    text         in a paragraph: the material for training examples
    table        in a table cell: its magnitude comes from a header like "(in millions)"
    table_prose  a long table cell, usually a footnote laid out with a table: really prose
    fragment     a block outside any table with fewer than three words, such as "(11,701)": almost
                 always a table cell drawn with <div>s instead of <table>, so not prose either
    hidden       in ix:hidden: tagged but shown nowhere, so no passage can contain it
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from lxml import etree

from .ixbrl import IX_NAMESPACES, XHTML, Fact

BLOCK_TAGS = {
    f"{{{XHTML}}}{t}"
    for t in "p div li td th h1 h2 h3 h4 h5 h6 dd dt caption blockquote pre body section article".split()
}
TABLE = f"{{{XHTML}}}table"
BREAK = f"{{{XHTML}}}br"
SKIP = {f"{{{ns}}}header" for ns in IX_NAMESPACES}
PROSE_CELL_WORDS = 20  # a table cell with at least this many words reads as prose
PROSE_MIN_WORDS = 3  # a block with fewer words is a number laid out alone, not a sentence
WORD = re.compile(r"[A-Za-z]{2,}")

SCALE_WORDS = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12}


@dataclass
class Passage:
    id: str
    block: etree._Element
    location: str  # text, table, table_prose or fragment
    text: str
    spans: dict[int, tuple[int, int]]  # fact index -> (start, end) in text


def block_of(el: etree._Element) -> etree._Element | None:
    for a in el.iterancestors():
        if a.tag in BLOCK_TAGS:
            return a
    return None


def render(block: etree._Element, tracked: dict[int, int]) -> tuple[str, dict[int, tuple[int, int]]]:
    """The block's text with whitespace collapsed, and the span of each tracked element in it.

    `tracked` maps id(element) -> fact index. A fact's span starts at its first visible character
    and ends after its last, so collapsing whitespace can't shift it.
    """
    out: list[str] = []
    n = 0
    pending_space = False
    open_facts: list[int] = []
    awaiting_start: list[int] = []
    spans: dict[int, list[int]] = {}

    def emit(s: str | None) -> None:
        nonlocal n, pending_space
        if not s:
            return
        for ch in s:
            if ch.isspace():
                pending_space = n > 0
                continue
            if pending_space:
                out.append(" ")
                n += 1
                pending_space = False
            for i in awaiting_start:
                spans[i] = [n, n]
            awaiting_start.clear()
            out.append(ch)
            n += 1
            for i in open_facts:
                if i in spans:
                    spans[i][1] = n

    def visit(el: etree._Element, is_root: bool) -> None:
        nonlocal pending_space
        if not isinstance(el.tag, str) or el.tag in SKIP:
            return
        separate = not is_root and (el.tag in BLOCK_TAGS or el.tag == BREAK)
        if separate:
            pending_space = n > 0
        idx = tracked.get(id(el))
        if idx is not None:
            open_facts.append(idx)
            awaiting_start.append(idx)
        emit(el.text)
        for child in el:
            visit(child, False)
            emit(child.tail)
        if idx is not None:
            open_facts.remove(idx)
            if idx in awaiting_start:
                awaiting_start.remove(idx)
        if separate:
            pending_space = n > 0

    visit(block, True)
    return "".join(out), {i: (s, e) for i, (s, e) in spans.items()}


def passages(doc_root: etree._Element, facts: list[Fact], doc_key: str) -> tuple[dict[int, str], list[Passage]]:
    """Locate every fact: returns fact index -> location, and the passages that hold visible facts."""
    location: dict[int, str] = {}
    by_block: dict[int, tuple[etree._Element, list[Fact]]] = {}
    for f in facts:
        if f.hidden:
            location[f.index] = "hidden"
            continue
        block = block_of(f.element)
        if block is None:
            location[f.index] = "hidden"
            continue
        by_block.setdefault(id(block), (block, []))[1].append(f)

    tree = doc_root.getroottree()
    out = []
    for block, block_facts in by_block.values():
        text, spans = render(block, {id(f.element): f.index for f in block_facts})
        in_table = any(a.tag == TABLE for a in block.iterancestors()) or block.tag in (
            f"{{{XHTML}}}td", f"{{{XHTML}}}th")
        words = len(WORD.findall(text))
        if not in_table:
            loc = "text" if words >= PROSE_MIN_WORDS else "fragment"
        elif words >= PROSE_CELL_WORDS:
            loc = "table_prose"
        else:
            loc = "table"
        for f in block_facts:
            location[f.index] = loc
        pid = hashlib.sha256(f"{doc_key}:{tree.getpath(block)}".encode()).hexdigest()[:16]
        out.append(Passage(pid, block, loc, text, spans))
    return location, out


def scale_check(text: str, span: tuple[int, int] | None, fact: Fact) -> str:
    """Does the passage itself state the magnitude the tag applies?

    "$94.0 billion" tagged with scale 9 agrees; "$94.0 billion" with scale 6 disagrees (a label
    error); "1,234" with scale 6 and no word after it is "unstated": the reader can't know it means
    millions from this passage alone, which matters for what a model can be asked to extract.
    Percentages (scale -2) and basis points (scale -4) are checked the same way. A negative shown
    as "$(12) million" has its closing parenthesis between number and word. Zero ("No goodwill was
    impaired", a dash) is zero at any scale, so it gets its own answer.
    """
    if span is None:
        return "no_span"
    if fact.value is not None and fact.value == 0:
        return "zero"
    after = text[span[1]: span[1] + 24]
    m = re.match(r"\s*\)?\s*(thousand|million|billion|trillion)s?\b", after, re.IGNORECASE)
    if m:
        return "word_agrees" if SCALE_WORDS[m.group(1).lower()] == fact.scale else "word_disagrees"
    if re.match(r"\s*\)?\s*(%|percent\b|percentage points?\b)", after, re.IGNORECASE):
        return "percent_agrees" if fact.scale == -2 else "percent_disagrees"
    if re.match(r"\s*\)?\s*(bps\b|basis points?\b)", after, re.IGNORECASE):
        return "bp_agrees" if fact.scale == -4 else "bp_disagrees"
    return "plain" if fact.scale == 0 else "unstated"
