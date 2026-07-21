"""Support lexicographic order (Def 2.4) and ``first`` (Def 2.12 / Claim 2.13).

The paper's order on finite subsets of the naturals is SIZE-FIRST: if
``|S| < |T|`` then S precedes T, regardless of elements — the empty set
precedes everything and e.g. {3} precedes {1, 2} (paper-notes §13.1; this
deliberately differs from the standard lex order on sets). On equal sizes the
paper's rule is equivalent to ordinary tuple-lex comparison of the sorted
element tuples (equivalence argued in paper-notes §3 and property-tested
against the literal Def 2.4 in tests/test_lexorder.py).

``first`` is needed by the paper-faithful "strict mode" and the Phase 2
Lemma 2.8 tests; the decision path itself replaces it with selector Booleans
(paper-notes §9).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from nnr.linalg import RationalLike, to_vector

__all__ = ["first", "lex_key", "lex_less", "support"]


def support(vector: Sequence[RationalLike]) -> tuple[int, ...]:
    """supp(v): indices of nonzero entries, sorted increasing."""
    return tuple(i for i, x in enumerate(to_vector(vector)) if x != 0)


def lex_key(subset: Iterable[int]) -> tuple[int, tuple[int, ...]]:
    """Sort key realizing the Def 2.4 order: (size, sorted element tuple).

    The input is treated as a set: duplicates collapse, order is irrelevant.
    ``sorted(subsets, key=lex_key)`` lists subsets lexicographically in the
    paper's sense.
    """
    canonical = tuple(sorted(set(subset)))
    for element in canonical:
        if not isinstance(element, int):
            raise TypeError(f"subset elements must be ints, got {type(element).__name__}")
    return (len(canonical), canonical)


def lex_less(s: Iterable[int], t: Iterable[int]) -> bool:
    """Is S strictly lexicographically before T (Def 2.4, size-first)?"""
    return lex_key(s) < lex_key(t)


def first(vectors: Sequence[Sequence[RationalLike]]) -> int | None:
    """Def 2.12 ``first`` on a collection of vectors, returning an index.

    Returns the index of the vector with lexicographically minimal support
    among the *nonnegative* vectors (the smallest index, if that winning
    vector occurs several times), or ``None`` — the paper's FAIL — when
    either no vector is nonnegative or two *distinct* nonnegative vectors tie
    for the minimal support (Claim 2.13's tie condition).

    Tie semantics: the paper applies ``first`` to a *set* of candidates
    ``{B_1 M^U_i, ...}``, and Lemma 2.14 relies on the winner being "the
    unique vector". Distinct ensemble members whose bases both contain
    supp(W_i) produce the identical vector W_i, so equal vectors must
    collapse — FAILing on vector-level duplicates would falsify Lemma 2.14.
    Hence only ties between distinct vectors FAIL (paper-notes §3).
    """
    vecs = [to_vector(v) for v in vectors]
    if vecs and any(len(v) != len(vecs[0]) for v in vecs):
        raise ValueError("vectors must all have the same length")
    nonnegative = [(i, v) for i, v in enumerate(vecs) if all(x >= 0 for x in v)]
    if not nonnegative:
        return None
    best = min(lex_key(support(v)) for _, v in nonnegative)
    winners = [(i, v) for i, v in nonnegative if lex_key(support(v)) == best]
    winner_index, winner = winners[0]
    if any(v != winner for _, v in winners[1:]):
        return None  # two distinct nonnegative vectors tied for lex-min support
    return winner_index
