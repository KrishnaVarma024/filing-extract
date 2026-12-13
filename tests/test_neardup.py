import os
import random
import subprocess
import sys
import time

from filing_extract import neardup

WORDS = ("revenue income tax debt cash shares lease goodwill segment interest expense quarter fiscal year "
         "company acquisition notes credit facility increase decrease primarily due to compared with").split()


def text(seed: int, n: int = 60) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(n))


def linked(a: str, b: str) -> bool:
    sigs = neardup.signatures([a, b])
    return (0, 1) in neardup.similar_pairs(sigs, 16, 8, 0.8)


def test_identical_and_lightly_edited_passages_are_linked():
    t = text(1)
    assert linked(t, t)
    words = t.split()
    words[30] = "zebra"
    assert linked(t, " ".join(words))  # one word in sixty


def test_different_passages_are_not():
    assert not linked(text(1), text(2))


def test_estimated_jaccard_tracks_the_true_value():
    a = set(range(0, 100))
    b = set(range(20, 120))  # Jaccard 80 / 120
    mh = neardup.MinHasher(512)
    import numpy as np
    est = neardup.estimated_jaccard(mh.signature(np.array(sorted(a), dtype=np.uint64)),
                                    mh.signature(np.array(sorted(b), dtype=np.uint64)))
    assert abs(est - 80 / 120) < 0.06


def test_masking_numbers_reveals_the_template():
    # Next year's 10-K: same sentence, new figures. Not the same passage; the same template.
    q1 = "As of December 31, 2025, we had $1,234 million of cash and 512 employees in our lending group."
    q2 = "As of December 31, 2024, we had $1,377 million of cash and 530 employees in our lending group."
    plain = neardup.signatures([q1, q2])
    masked = neardup.signatures([q1, q2], masked=True)
    assert neardup.estimated_jaccard(plain[0], plain[1]) < 0.5
    assert neardup.estimated_jaccard(masked[0], masked[1]) == 1.0


def test_signatures_do_not_depend_on_pythons_hash_seed():
    code = ("from filing_extract import neardup; s = neardup.signatures(['net revenue rose 5 percent to 12 million']); "
            "print(s[0][:8].tolist(), neardup.simhash('net revenue rose 5 percent'))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2")}
    assert len(outs) == 1


def test_simhash_distance_is_small_for_near_copies_and_large_otherwise():
    t = text(3, 120)
    words = t.split()
    words[60] = "zebra"
    assert neardup.hamming(neardup.simhash(t), neardup.simhash(t)) == 0
    assert neardup.hamming(neardup.simhash(t), neardup.simhash(" ".join(words))) <= 6
    assert neardup.hamming(neardup.simhash(text(3, 120)), neardup.simhash(text(4, 120))) > 15


def test_simhash_pairs_finds_crossings_between_groups_only():
    far = (1 << 63) | (1 << 50) | (1 << 40) | (1 << 30) | (1 << 20)
    h = [0b1011, 0b1011, 0b1010, far]
    assert neardup.simhash_pairs(h, 3, groups=["a", "a", "a", "b"]) == set()
    assert neardup.simhash_pairs(h, 3, groups=["a", "b", "a", "b"]) == {(0, 1), (1, 2)}


def test_a_thousand_copies_cost_linear_time_not_quadratic():
    h = [12345] * 3000 + [12345 ^ 1]
    t0 = time.monotonic()
    links = neardup.simhash_pairs(h, 3)
    assert time.monotonic() - t0 < 2
    uf = neardup.UnionFind(len(h))
    for a, b in links:
        uf.union(a, b)
    assert len(set(uf.labels())) == 1  # still one cluster
    crossing = neardup.simhash_pairs(h, 3, groups=["train"] * 3000 + ["test"])
    assert crossing == {(0, 3000)}  # one pair reports the leak


def test_union_find_is_deterministic():
    uf = neardup.UnionFind(5)
    uf.union(3, 1)
    uf.union(4, 3)
    assert uf.labels() == [0, 1, 2, 1, 1]
