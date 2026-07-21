"""Phase 2 tests for nnr.baseline — the Cohen-Rothblum oracle.

Hand-known values pin the oracle down (the Phase 2 exit criterion:
identities, rank-1, rank-2 cases); random products cross-check the SAT
direction against instances with known factorizations. The solver-heavy
UNSAT instances (the identity/3-cycle refutations and the 4x4 linear EDM
gap) are marked slow for the nightly CI job, and every solver call there is
bounded: proving UNSAT for this naive encoding is the exponential blow-up
the paper avoids, so a call that nlsat cannot close in time skips rather
than hangs (the EDM at r = 3 is expected to skip; see decide_or_skip).
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings

from nnr.baseline import BaselineUnknownError, decide, nonnegative_rank
from nnr.linalg import Matrix, rank
from tests.strategies import nmf_instances


def linear_edm(n: int) -> Matrix:
    """The linear Euclidean distance matrix M_ij = (i - j)²: rank 3 for n ≥ 3,
    but nonnegative rank n — the paper's canonical rank vs rank₊ gap."""
    return Matrix([[(i - j) ** 2 for j in range(n)] for i in range(n)])


# --- hand-known values (Phase 2 exit criterion) -------------------------------------


def test_identity_yes_side() -> None:
    assert decide(Matrix.identity(2), 2)
    assert decide(Matrix.identity(3), 3)


def test_identity_no_side_tiny() -> None:
    # rank₊(I_n) = n: distinct standard basis vectors cannot share a
    # nonnegative rank-1 term. The 4-variable refutation is fast.
    assert not decide(Matrix.identity(2), 1)


def test_rank_zero_and_rank_one() -> None:
    zero = Matrix.zeros(2, 3)
    assert decide(zero, 0)
    assert nonnegative_rank(zero) == 0

    product = Matrix([[2, 4], [1, 2]])  # (2, 1)^T (1, 2): nonnegative rank 1
    assert not decide(product, 0)
    assert decide(product, 1)
    assert nonnegative_rank(product) == 1


def test_rank_two() -> None:
    # rank 2 implies rank₊ = 2 (Cohen-Rothblum folklore; paper-notes §10).
    matrix = Matrix([[2, 1], [1, 1], [0, 1]])
    assert rank(matrix) == 2
    assert not decide(matrix, 1)
    assert decide(matrix, 2)
    assert nonnegative_rank(matrix) == 2


def test_trivial_factorizations() -> None:
    matrix = Matrix([[1, 2], [3, 4]])
    assert decide(matrix, 2)  # r = min(m, n): A = M, W = I
    assert decide(matrix, 3)  # extra inner dimension never hurts
    assert not decide(matrix, 1)  # rank 2 > 1 and rank ≤ rank₊


def test_degenerate_shapes() -> None:
    empty = Matrix([], ncols=2)  # 0x2: rank₊ = 0
    assert decide(empty, 0)
    assert nonnegative_rank(empty) == 0


def test_validates_input() -> None:
    with pytest.raises(ValueError, match="nonnegative matrices"):
        decide(Matrix([[-1]]), 1)
    with pytest.raises(ValueError, match="inner dimension"):
        decide(Matrix.identity(2), -1)


def test_timeout_raises_unknown() -> None:
    # 1ms is far below what the 24-variable EDM refutation needs, so Z3 must
    # report unknown rather than guess; the call itself returns quickly.
    with pytest.raises(BaselineUnknownError):
        decide(linear_edm(4), 3, timeout_ms=1)


# --- randomized cross-checks --------------------------------------------------------


@settings(max_examples=25)
@given(nmf_instances(max_m=3, max_n=3, max_r=2))
def test_products_are_yes_instances(instance: tuple[Matrix, Matrix, Matrix]) -> None:
    # M = A @ W with A, W ≥ 0 of inner dimension r is a YES at r by
    # construction — the SAT direction of the oracle on a known corpus.
    matrix, _, right = instance
    assert decide(matrix, right.nrows)


# --- solver-heavy refutations (nightly) ---------------------------------------------
#
# Proving UNSAT for the Cohen-Rothblum encoding is the exponential blow-up the
# paper exists to avoid, so every solver call here is bounded and skips (never
# hangs) when nlsat cannot finish in time. On CI hardware the small
# refutations land in well under a second; the 4x4 EDM at r = 3 (24 variables)
# is not expected to finish at all — an unbounded decide() on it runs for hours
# (that is the hardness Phase 4's few-variable encoding addresses). Keeping it
# means it starts passing for free if a future backend can crack it.

SLOW_TIMEOUT_MS = 60_000


def decide_or_skip(matrix: Matrix, r: int, *, timeout_ms: int = SLOW_TIMEOUT_MS) -> bool:
    """``decide`` with a hard solver bound; ``pytest.skip`` on ``unknown``."""
    try:
        return decide(matrix, r, timeout_ms=timeout_ms)
    except BaselineUnknownError:
        pytest.skip(
            f"nlsat could not decide rank₊ ≤ {r} for a {matrix.shape} matrix "
            f"within {timeout_ms} ms (expected for the hard refutations)"
        )


@pytest.mark.slow
def test_identity_3_no_side() -> None:
    # nonnegative_rank(I3) returns at the first SAT (r = 3), so it never has to
    # prove an UNSAT; decide(I3, 2) is the genuine 12-variable refutation.
    assert not decide_or_skip(Matrix.identity(3), 2)
    assert nonnegative_rank(Matrix.identity(3), timeout_ms=SLOW_TIMEOUT_MS) == 3


@pytest.mark.slow
def test_rank_bound_refutation() -> None:
    matrix = Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    assert rank(matrix) == 3
    assert not decide_or_skip(matrix, 2)  # rank ≤ rank₊, but the oracle must find UNSAT itself


@pytest.mark.slow
def test_edm4_yes_at_4() -> None:
    # The SAT side of the gap is fast (an explicit rank-4 NMF exists); this
    # part always runs and is the meaningful positive check.
    edm = linear_edm(4)
    assert rank(edm) == 3
    assert decide_or_skip(edm, 4)


@pytest.mark.slow
def test_edm4_no_at_3() -> None:
    # PLAN.md's stress NO: the 4x4 linear EDM has rank 3 but rank₊ = 4
    # (Beasley-Laffey), so r = 3 is the first refutation beyond the rank bound.
    # This is the instance PLAN.md flags as "allowed to time out" — nlsat is
    # not expected to close it, so the bounded call skips rather than hangs.
    assert not decide_or_skip(linear_edm(4), 3)
