"""Phase 5 recovery tests: every YES path yields certified factors.

Layering (PLAN.md §6): the solver-free YES reasons (zero matrix, trivial
inner dimension, rank <= 2) are recovered and re-verified by direct
multiplication with a backend that fails the test if consulted; the
search-sat rational path runs end-to-end through Z3 once; the irrational
δ-approximation path is pinned with *fabricated* algebraic witnesses (a
known sqrt-2 factorization of [[2]]), because no tiny instance forces nlsat
into an irrational model — fabrication tests exactly the machinery that
would fire if one did. Misuse (NO decisions, mismatched matrices, pointless
witnesses) must fail loudly, never return unverified factors.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from nnr.algebraic import AlgebraicReal
from nnr.backends.base import Result, Witness
from nnr.decide import Decision, SearchWitness, decide, preprocess
from nnr.encoding import System
from nnr.linalg import Matrix, rank
from nnr.recover import DEFAULT_DELTA, RecoveredFactors, recover
from nnr.stability import validate_nmf


class ExplodingBackend:
    """Fails the test if recovery (or its decide call) touches a solver."""

    def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
        raise AssertionError("this recovery path must not consult a backend")


def _rank2_4x5() -> Matrix:
    # Rank-2 with two extreme columns (0 and 1) and three interior ones;
    # min(m, n) = 4 > r = 2, so decide takes the rank-at-most-2 fast path.
    left = Matrix([[1, 0], [0, 1], [1, 1], [2, 1]])
    right = Matrix([[1, 0, 1, 2, 3], [0, 1, 1, 1, 1]])
    matrix = left @ right
    assert rank(matrix) == 2 and preprocess(matrix).matrix == matrix
    return matrix


def _rank3_4x4() -> Matrix:
    # The Phase 4 end-to-end YES instance (same as test_decide).
    left = Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    right = Matrix([[1, 0, 0, 2], [0, 1, 0, 1], [0, 0, 1, 1]])
    return left @ right


# --- exact recovery from the solver-free fast paths -----------------------------------


def test_recover_zero_matrix() -> None:
    matrix = Matrix.zeros(3, 4)
    for r in (0, 2):
        factors = recover(matrix, decide(matrix, r, backend=ExplodingBackend()))
        assert factors.exact and factors.delta is None and factors.residual_norm == 0
        assert factors.left.shape == (3, r) and factors.right.shape == (r, 4)
        assert factors.left @ factors.right == matrix


def test_recover_trivial_inner_dimension_square() -> None:
    matrix = Matrix.identity(3)
    factors = recover(matrix, decide(matrix, 3, backend=ExplodingBackend()))
    assert factors.exact and factors.left @ factors.right == matrix
    assert factors.inner_dimension == 3


def test_recover_trivial_inner_dimension_wide_and_tall() -> None:
    # 2 x 3 with independent rows: r = 2 factors through the row identity;
    # the transpose factors through the column identity. Padding to r = 2
    # applies on the small side in both orientations.
    matrix = Matrix([[1, 2, 0], [0, 1, 3]])
    for candidate in (matrix, matrix.transpose()):
        decision = decide(candidate, 2, backend=ExplodingBackend())
        assert decision.reason == "trivial-inner-dimension"
        factors = recover(candidate, decision)
        assert factors.exact and factors.left @ factors.right == candidate
        assert factors.inner_dimension == 2


def test_recover_rank_at_most_two() -> None:
    matrix = _rank2_4x5()
    decision = decide(matrix, 2, backend=ExplodingBackend())
    assert decision.reason == "rank-at-most-2"
    factors = recover(matrix, decision)
    assert factors.exact and factors.left @ factors.right == matrix
    assert factors.inner_dimension == 2
    # The construction picks actual extreme columns of M as the cone
    # generators: here columns 0 and 1.
    assert factors.left == matrix.submatrix(cols=(0, 1))


def test_recover_rank_at_most_two_pads_to_r() -> None:
    matrix = _rank2_4x5()
    factors = recover(matrix, decide(matrix, 3, backend=ExplodingBackend()))
    assert factors.exact and factors.left @ factors.right == matrix
    assert factors.inner_dimension == 3  # two extreme columns + a zero column


def test_recover_rank_at_most_two_lifts_through_preprocessing() -> None:
    # Dress the instance with a zero row, a scaled duplicate row, and a
    # scaled duplicate column: recovery must factor the *dressed* matrix.
    core = _rank2_4x5()
    zero = Fraction(0)
    rows = [list(core.row(0)), [zero] * 5, *(list(core.row(j)) for j in range(1, 4))]
    rows.append([3 * x for x in core.row(2)])
    dressed = Matrix([[*row, 2 * row[1]] for row in rows])
    decision = decide(dressed, 2, backend=ExplodingBackend())
    assert decision.reason == "rank-at-most-2"
    factors = recover(dressed, decision)
    assert factors.exact and factors.left @ factors.right == dressed
    assert factors.left.shape == (6, 2) and factors.right.shape == (2, 6)


# --- exact recovery from a rational search witness (end-to-end through Z3) ------------


def test_recover_search_sat_end_to_end() -> None:
    # M3 milestone (PLAN.md §9): decide + recover + independent verification
    # on the Phase 4 YES instance. Rational witnesses give exact factors; an
    # (unobserved but legal) irrational witness would give δ-approximants —
    # both outcomes are asserted to their own guarantee.
    matrix = _rank3_4x4()
    decision = decide(matrix, 3, timeout_ms=300_000)
    assert decision.answer and decision.reason == "search-sat"
    factors = recover(matrix, decision)
    assert factors.left.shape == (4, 3) and factors.right.shape == (3, 4)
    if factors.exact:
        assert factors.left @ factors.right == matrix
        assert factors.residual_norm == 0
    else:
        assert factors.delta == DEFAULT_DELTA
        assert factors.residual_norm <= Fraction(1, 10**3)


# --- δ-approximate recovery from fabricated algebraic witnesses -----------------------

_SQRT2 = AlgebraicReal([-2, 0, 1], 1)


def _fabricated_sqrt2_decision(matrix: Matrix) -> Decision:
    """A search-sat decision for a matrix whose reduction is [[2]], with the
    witness point A^U = W_V = [[sqrt 2]] — the true irrational factorization
    2 = sqrt2 * sqrt2 at r = s = t = 1. ``decide`` itself would fast-path
    this instance, so the decision is fabricated to drive the same recovery
    code an irrational nlsat model would."""
    pre = preprocess(matrix)
    assert pre.matrix == Matrix([[2]])
    witness = Witness(
        column_selection=((0,),),
        row_selection=((0,),),
        a_values=None,
        w_values=None,
        a_point=((_SQRT2,),),
        w_point=((_SQRT2,),),
    )
    search = SearchWitness(s=1, t=1, row_set=(0,), col_set=(0,), witness=witness, factors=None)
    return Decision(
        answer=True, reason="search-sat", r=1, preprocessed=pre, records=(), witness=search
    )


def test_recover_irrational_witness_delta_approximation() -> None:
    matrix = Matrix([[2]])
    delta = Fraction(1, 10**6)
    factors = recover(matrix, _fabricated_sqrt2_decision(matrix), delta=delta)
    assert not factors.exact and factors.delta == delta
    a, w = factors.left[0, 0], factors.right[0, 0]
    assert a >= 0 and w >= 0
    # Entrywise δ-guarantee against the true value sqrt2, certified without
    # floats: both entries must lie within delta of an independent tight
    # enclosure of sqrt2.
    tight = _SQRT2.enclosure(delta / 10)
    for entry in (a, w):
        assert tight.lo - delta <= entry <= tight.hi + delta
    # The reported residual is the exact |2 - a*w|, and small: |a*w - 2|
    # <= |a||w - sqrt2| + sqrt2|a - sqrt2| <= (sqrt2 + delta + sqrt2) * delta.
    assert factors.residual_norm == abs(2 - a * w)
    assert factors.residual_norm <= 3 * delta


def test_recover_irrational_witness_lifts_and_scales_delta() -> None:
    # [[2, 4]] reduces to [[2]] with column 1 = 2 x column 0: the lifted
    # right factor gets a doubled entry, so the reduced-level target must
    # have been tightened for the entrywise bound to survive the lift.
    matrix = Matrix([[2, 4]])
    delta = Fraction(1, 10**6)
    factors = recover(matrix, _fabricated_sqrt2_decision(matrix), delta=delta)
    assert factors.left.shape == (1, 1) and factors.right.shape == (1, 2)
    doubled = factors.right[0, 1]
    assert doubled == 2 * factors.right[0, 0]  # the lift is exact scaling
    # True value of the lifted entry is 2*sqrt2; certified delta check:
    tight = _SQRT2.enclosure(delta / 10)
    assert 2 * tight.lo - delta <= doubled <= 2 * tight.hi + delta
    assert factors.residual_norm <= 6 * delta


def test_recover_rational_point_through_approximate_path() -> None:
    # A fabricated witness with a *rational* point but no pre-verified
    # factors exercises the same interval path with width-0 leaves; the
    # candidates come out exact, so the residual is exactly 0.
    matrix = Matrix([[2]])
    pre = preprocess(matrix)
    witness = Witness(
        column_selection=((0,),),
        row_selection=((0,),),
        a_values=None,
        w_values=None,
        a_point=((Fraction(2),),),
        w_point=((Fraction(1),),),
    )
    search = SearchWitness(s=1, t=1, row_set=(0,), col_set=(0,), witness=witness, factors=None)
    decision = Decision(
        answer=True, reason="search-sat", r=1, preprocessed=pre, records=(), witness=search
    )
    factors = recover(matrix, decision)
    assert not factors.exact  # the path does not claim more than it verified
    assert factors.left @ factors.right == matrix
    assert factors.residual_norm == 0


# --- misuse and invariants ------------------------------------------------------------


def test_recover_rejects_no_decisions() -> None:
    matrix = Matrix.identity(3)
    decision = decide(matrix, 2, backend=ExplodingBackend())  # NO: rank exceeds r
    assert not decision.answer
    with pytest.raises(ValueError, match="YES"):
        recover(matrix, decision)


def test_recover_rejects_mismatched_matrix() -> None:
    matrix = _rank2_4x5()
    decision = decide(matrix, 2, backend=ExplodingBackend())
    with pytest.raises(ValueError, match="does not match"):
        recover(Matrix.identity(4), decision)


def test_recover_rejects_nonpositive_delta() -> None:
    matrix = Matrix.zeros(2, 2)
    decision = decide(matrix, 1, backend=ExplodingBackend())
    with pytest.raises(ValueError, match="delta"):
        recover(matrix, decision, delta=Fraction(0))


def test_recover_rejects_witness_without_point() -> None:
    # A witness that carries neither factors nor a model point (the shape
    # synthetic scripted backends produce) supports no recovery.
    matrix = Matrix([[2]])
    pre = preprocess(matrix)
    witness = Witness(column_selection=((0,),), row_selection=((0,),), a_values=None, w_values=None)
    search = SearchWitness(s=1, t=1, row_set=(0,), col_set=(0,), witness=witness, factors=None)
    decision = Decision(
        answer=True, reason="search-sat", r=1, preprocessed=pre, records=(), witness=search
    )
    with pytest.raises(ValueError, match="model point"):
        recover(matrix, decision)


def test_recovered_factors_invariants() -> None:
    eye = Matrix.identity(2)
    with pytest.raises(ValueError, match="nonnegative"):
        RecoveredFactors(
            left=Matrix([[-1, 0], [0, 1]]),
            right=eye,
            exact=True,
            delta=None,
            residual_norm=Fraction(0),
        )
    with pytest.raises(ValueError, match="delta"):
        RecoveredFactors(
            left=eye, right=eye, exact=True, delta=Fraction(1), residual_norm=Fraction(0)
        )
    with pytest.raises(ValueError, match="residual"):
        RecoveredFactors(left=eye, right=eye, exact=True, delta=None, residual_norm=Fraction(1))
    with pytest.raises(ValueError, match="inner dimensions"):
        RecoveredFactors(
            left=Matrix.zeros(2, 3), right=eye, exact=True, delta=None, residual_norm=Fraction(0)
        )


def test_recovered_factors_are_validated_end_to_end() -> None:
    # The exact paths re-run validate_nmf on both the reduced and the lifted
    # factors; spot-check that what recover returns actually passes the same
    # validator the rest of the suite trusts.
    matrix = _rank2_4x5()
    factors = recover(matrix, decide(matrix, 2, backend=ExplodingBackend()))
    validate_nmf(matrix, factors.left, factors.right)
