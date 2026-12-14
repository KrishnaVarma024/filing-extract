"""Find passages that are near-copies of each other, so a copy can never sit on both sides of a split.

A company's 10-Q repeats most of its last 10-Q, and many companies share boilerplate. If one copy is
in training and another in a test set, the model is scored on text it has memorised. Exact hashing
misses copies that differ by a comma; comparing every pair is quadratic. MinHash with
locality-sensitive hashing (LSH) finds similar pairs in roughly linear time:

    shingles     the passage as a set of overlapping 5-word sequences
    MinHash      for each of 128 hash functions, the smallest hash over the set. Two sets agree on
                 one function with probability equal to their Jaccard similarity |A n B| / |A u B|,
                 so the fraction of the 128 that agree estimates it.
    LSH          cut the 128 values into 16 bands of 8. Passages that agree on a whole band land in
                 the same bucket. A pair with similarity s shares at least one band with probability
                 1 - (1 - s^8)^16: 1.00 at s = 0.9, 0.95 at 0.8, 0.61 at 0.7, 0.06 at 0.5. Only pairs
                 in a shared bucket are compared, and only pairs whose estimate reaches the threshold
                 are joined. So the cut is soft around 0.8; near-verbatim copies (0.9 and up) are
                 essentially never missed, and SimHash backs that up.
    clusters     joined pairs merge with union-find, so copies of copies end up in one cluster.

SimHash is a second, independent detector: one 64-bit fingerprint per passage, where near-identical
text differs in few bits. The split builder joins its pairs too, and the CI leak check recomputes
cross-split SimHash pairs from the committed manifest. A copy that slipped past one method has to
slip past a different one as well.

Every hash here is seeded and computed from bytes (zlib's CRC-32), never Python's hash(), which
changes between runs. The same passages always give the same clusters.
"""

from __future__ import annotations

import re
import zlib
from collections import defaultdict

import numpy as np

PRIME = (1 << 31) - 1  # a Mersenne prime above every 31-bit value; with 32-bit inputs, a*x + b fits in 64 bits
TOKEN = re.compile(r"\d[\d,.]*\d|\d|[a-z]+")


def tokens(text: str) -> list[str]:
    """Lowercased words and whole numbers ("1,234.5" is one token)."""
    return TOKEN.findall(text.lower())


def mask_numbers(toks: list[str]) -> list[str]:
    """The passage's template: every number becomes "#", so quarters with new figures look alike."""
    return ["#" if t[0].isdigit() else t for t in toks]


def shingle_hashes(toks: list[str], k: int) -> np.ndarray:
    """32-bit hashes of the distinct k-word shingles; a passage shorter than k is one shingle."""
    if not toks:
        return np.array([0], dtype=np.uint64)
    grams = {" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1))}
    return np.fromiter((zlib.crc32(g.encode()) for g in sorted(grams)), dtype=np.uint64, count=len(grams))


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, PRIME, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, size=num_perm, dtype=np.uint64)

    def signature(self, hashes: np.ndarray) -> np.ndarray:
        return ((self.a[:, None] * hashes[None, :] + self.b[:, None]) % PRIME).min(axis=1).astype(np.uint32)


def signatures(texts: list[str], k: int = 5, num_perm: int = 128, masked: bool = False) -> np.ndarray:
    mh = MinHasher(num_perm)
    out = np.empty((len(texts), num_perm), dtype=np.uint32)
    for i, t in enumerate(texts):
        toks = tokens(t)
        out[i] = mh.signature(shingle_hashes(mask_numbers(toks) if masked else toks, k))
    return out


def estimated_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a == b))


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)  # the smaller index is the root: deterministic

    def labels(self) -> list[int]:
        return [self.find(i) for i in range(len(self.parent))]


def lsh_buckets(sigs: np.ndarray, bands: int, rows: int) -> dict[tuple[int, bytes], list[int]]:
    if bands * rows != sigs.shape[1]:
        raise ValueError(f"{bands} bands of {rows} rows need {bands * rows} hashes, not {sigs.shape[1]}")
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for i in range(sigs.shape[0]):
        for band in range(bands):
            buckets[(band, sigs[i, band * rows:(band + 1) * rows].tobytes())].append(i)
    return buckets


def similar_pairs(sigs: np.ndarray, bands: int, rows: int, threshold: float) -> set[tuple[int, int]]:
    """Pairs (i < j) in a shared bucket whose estimated similarity reaches the threshold.

    Inside a bucket each member is checked against the bucket's first member and its neighbour in
    index order, not against every other member: a bucket of a thousand identical boilerplate
    paragraphs costs a thousand comparisons, not half a million. Union-find then joins the chain.
    """
    pairs: set[tuple[int, int]] = set()
    for members in lsh_buckets(sigs, bands, rows).values():
        if len(members) < 2:
            continue
        members = sorted(set(members))
        first = members[0]
        for prev, cur in zip(members, members[1:]):
            for a in {first, prev}:
                if a != cur and estimated_jaccard(sigs[a], sigs[cur]) >= threshold:
                    pairs.add((a, cur))
    return pairs


# --- SimHash ---------------------------------------------------------------------------------

BITS = np.arange(64, dtype=np.uint64)


def simhash(text: str, k: int = 3) -> int:
    """64-bit SimHash over 3-word shingles: each bit is the majority vote of the shingles' hash bits."""
    toks = tokens(text)
    grams = sorted({" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1))}) if toks else [""]
    h = np.fromiter(((zlib.crc32(g.encode()) << 32) | zlib.crc32(g.encode(), 0x9E3779B9) for g in grams),
                    dtype=np.uint64, count=len(grams))
    ones = ((h[:, None] >> BITS[None, :]) & np.uint64(1)).sum(axis=0)
    bits = ones * 2 > len(grams)
    return int(sum(1 << i for i in range(64) if bits[i]))


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def simhash_pairs(hashes: list[int], max_distance: int = 3, groups: list[str] | None = None) -> set[tuple[int, int]]:
    """Links between passages whose SimHashes are within max_distance bits.

    Without `groups`, enough links to connect every such passage to its near-copies (for clustering):
    identical hashes are chained, and close hashes are linked through one member each. With
    `groups`, one pair per crossing between different groups (for the leak check), so a leak is
    reported without listing every pair of a thousand copies.

    Pigeonhole: cut 64 bits into max_distance + 1 blocks; two hashes at most max_distance bits apart
    agree exactly on at least one block, so only hashes sharing a block value are compared.
    """
    blocks = max_distance + 1
    width = 64 // blocks
    mask = (1 << width) - 1
    members_of: dict[int, list[int]] = defaultdict(list)
    for i, h in enumerate(hashes):
        members_of[h].append(i)
    index: dict[tuple[int, int], list[int]] = defaultdict(list)
    for h in members_of:
        for b in range(blocks):
            index[(b, (h >> (b * width)) & mask)].append(h)

    def first_by_group(h: int) -> dict[str, int]:
        out: dict[str, int] = {}
        for m in members_of[h]:
            out.setdefault(groups[m] if groups is not None else "", m)
        return out

    pairs: set[tuple[int, int]] = set()
    if groups is None:
        for ms in members_of.values():
            pairs.update(zip(ms, ms[1:]))
    else:
        for h in members_of:
            reps = sorted(first_by_group(h).values())
            pairs.update((a, b) for x, a in enumerate(reps) for b in reps[x + 1:])
    seen: set[tuple[int, int]] = set()
    for values in index.values():
        values = sorted(set(values))
        for x in range(len(values)):
            for y in range(x + 1, len(values)):
                vx, vy = values[x], values[y]
                if (vx, vy) in seen or hamming(vx, vy) > max_distance:
                    continue
                seen.add((vx, vy))
                if groups is None:
                    a, b = members_of[vx][0], members_of[vy][0]
                    pairs.add((min(a, b), max(a, b)))
                else:
                    for ga, ia in first_by_group(vx).items():
                        for gb, ib in first_by_group(vy).items():
                            if ga != gb:
                                pairs.add((min(ia, ib), max(ia, ib)))
    return pairs
