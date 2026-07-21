"""Phase 1 tests for nnr.lexorder.

The implementation uses (size, sorted tuple) comparison; the oracle here is
the paper's literal Definition 2.4, transcribed verbatim. paper-notes §3
argues their equivalence — these tests check it exhaustively-ish, plus the
total-order laws and the Def 2.12 / Claim 2.13 ``first`` semantics.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nnr.lexorder import first, lex_key, lex_less, support

Subset = tuple[int, ...]


def paper_lex_before(s: Subset, t: Subset) -> bool:
    """Def 2.4, literally: for equal sizes k, S is before T iff there is an
    i in [k] with s_j <= t_j for all j < i and s_i < t_i; for unequal sizes,
    S is before T iff |S| < |T|. Inputs must be sorted increasing."""
    if len(s) != len(t):
        return len(s) < len(t)
    return any(s[i] < t[i] and all(s[j] <= t[j] for j in range(i)) for i in range(len(s)))


subsets = st.frozensets(st.integers(0, 9), max_size=7).map(lambda fs: tuple(sorted(fs)))


# --- the order ------------------------------------------------------------------


@given(subsets, subsets)
def test_matches_paper_definition(s: Subset, t: Subset) -> None:
    assert lex_less(s, t) == paper_lex_before(s, t)


@given(subsets, subsets)
def test_trichotomy(s: Subset, t: Subset) -> None:
    assert (lex_less(s, t), lex_less(t, s), s == t).count(True) == 1


@given(subsets, subsets, subsets)
def test_transitivity(s: Subset, t: Subset, u: Subset) -> None:
    if lex_less(s, t) and lex_less(t, u):
        assert lex_less(s, u)


def test_size_first_pitfall_cases() -> None:
    # paper-notes §13.1: size dominates — the empty set precedes everything,
    # {3} precedes {1, 2}. Standard lex order would get these wrong.
    assert lex_less((), (0,))
    assert lex_less((3,), (1, 2))
    assert not lex_less((1, 2), (3,))
    assert lex_less((0, 3), (1, 2))  # equal size: tuple-lex
    assert lex_less((0, 1, 2), (0, 1, 3))
    assert not lex_less((1, 2), (1, 2))
    assert sorted([(1, 2), (3,), (0, 1, 2), ()], key=lex_key) == [
        (),
        (3,),
        (1, 2),
        (0, 1, 2),
    ]


def test_lex_key_canonicalizes() -> None:
    assert lex_key([2, 1, 2]) == (2, (1, 2))  # duplicates collapse, order ignored
    assert lex_key(()) == (0, ())
    with pytest.raises(TypeError):
        lex_key(["a"])  # type: ignore[list-item]


# --- support --------------------------------------------------------------------


def test_support() -> None:
    assert support([0, Fraction(1, 2), 0, -3]) == (1, 3)
    assert support([]) == ()
    assert support([0, 0]) == ()
    assert support(["0/7", "2/3"]) == (1,)
    with pytest.raises(TypeError):
        support([0.0])  # type: ignore[list-item]


# --- first (Def 2.12 with Claim 2.13's tie condition) -----------------------------


def test_first_basic_cases() -> None:
    assert first([]) is None  # no nonnegative vector
    assert first([(-1, 0), (0, -2)]) is None  # no nonnegative vector
    assert first([(1, 1), (0, 1)]) == 1  # support {1} beats {0, 1}
    assert first([(1, 0), (0, 0)]) == 1  # the zero vector (support {}) beats all
    assert first([(2, 3)]) == 0


def test_first_minimizes_among_nonnegative_only() -> None:
    # A negative vector with lex-smaller support must not block the winner:
    # the minimum is taken among nonnegative vectors only (Def 2.12).
    assert first([(-1, 0), (1, 1)]) == 1


def test_first_size_first_order() -> None:
    # supports {2} vs {0, 1}: size-first puts {2} first.
    assert first([(0, 0, 5), (1, 1, 0)]) == 0


def test_first_tie_semantics() -> None:
    # Distinct nonnegative vectors tied for lex-min support: FAIL (Claim 2.13).
    assert first([(0, 1), (0, 2)]) is None
    # Duplicates of a single vector are NOT a tie (the paper's first() takes a
    # set of vectors): the smallest index of the winner is returned.
    assert first([(0, 1), (0, 1)]) == 0
    assert first([(1, 0, 2), (2, 0, 1)]) is None  # distinct, same support {0, 2}
    assert first([(1, 0, 2), (2, 0, 1), (0, 0, 1)]) == 2  # a smaller support wins anyway
    # A tie among non-minimal supports is irrelevant.
    assert first([(1, 1), (2, 2), (0, 3)]) == 2


def test_first_rejects_mixed_lengths_and_floats() -> None:
    with pytest.raises(ValueError):
        first([(1,), (1, 2)])
    with pytest.raises(TypeError):
        first([(0.5,)])  # type: ignore[list-item]


vectors_lists = st.lists(
    st.lists(
        st.fractions(min_value=-3, max_value=3, max_denominator=3), min_size=3, max_size=3
    ).map(tuple),
    max_size=6,
)


@given(vectors_lists)
def test_first_properties(vectors: list[tuple[Fraction, ...]]) -> None:
    result = first(vectors)
    nonnegative = [i for i, v in enumerate(vectors) if all(x >= 0 for x in v)]
    if result is None:
        # FAIL is only legitimate for one of the two Claim 2.13 reasons:
        # nothing nonnegative, or a distinct-vector tie at the minimal support.
        if nonnegative:
            best = min((support(vectors[i]) for i in nonnegative), key=lex_key)
            tied = {vectors[i] for i in nonnegative if support(vectors[i]) == best}
            assert len(tied) > 1
        return
    winner = vectors[result]
    assert result in nonnegative
    for i in nonnegative:
        # No nonnegative vector has a strictly smaller support, and any one
        # matching the winning support is the winning vector itself.
        assert not lex_less(support(vectors[i]), support(winner))
        if support(vectors[i]) == support(winner):
            assert vectors[i] == winner
    assert result == min(i for i in nonnegative if vectors[i] == winner)
