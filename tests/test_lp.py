"""Phase 1 tests for nnr.lp — the exact admissibility (cone membership) oracle.

The cross-check PLAN.md mandates: brute-force vertex enumeration. By the
conic Caratheodory theorem, b is in cone(columns of A) iff for some linearly
independent column subset S the (then unique) solution of ``A_S x = b``
exists and is nonnegative — these basic solutions are the vertex candidates
of ``{x >= 0 : A x = b}``. The oracle below enumerates them via the
independently-tested nnr.linalg primitives.

Witness validity (``A x = b``, ``x >= 0``, exactly) is checked on every
feasible verdict, so the simplex can never be wrong in the YES direction
without a test failure; the brute-force comparison covers the NO direction.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nnr.linalg import Matrix, Vector, independent_col_subsets, solve, to_vector
from nnr.lp import admissible_witness, is_admissible, nonnegative_solution
from tests.strategies import (
    matrices,
    matrix_with_coefficients,
    matrix_with_rhs,
    nonnegative_rationals,
    rationals,
)


def cone_contains_bruteforce(matrix: Matrix, rhs: Vector) -> bool:
    """Caratheodory brute force: try every linearly independent column subset."""

    def witnessed_by(cols: tuple[int, ...]) -> bool:
        x = solve(matrix.submatrix(cols=cols), rhs)
        return x is not None and all(value >= 0 for value in x)

    return any(
        witnessed_by(cols)
        for k in range(min(matrix.shape) + 1)
        for cols in independent_col_subsets(matrix, k)
    )


def assert_valid_witness(matrix: Matrix, rhs: Vector, witness: Vector) -> None:
    assert len(witness) == matrix.ncols
    assert all(value >= 0 for value in witness)
    assert matrix.matvec(witness) == rhs


# --- the simplex oracle -----------------------------------------------------------


@given(matrix_with_rhs())
def test_witnesses_are_valid(case: tuple[Matrix, Vector]) -> None:
    matrix, rhs = case
    witness = nonnegative_solution(matrix, rhs)
    if witness is not None:
        assert_valid_witness(matrix, rhs, witness)


@given(matrix_with_rhs(max_rows=3, max_cols=4))
def test_agrees_with_caratheodory_bruteforce(case: tuple[Matrix, Vector]) -> None:
    matrix, rhs = case
    assert (nonnegative_solution(matrix, rhs) is not None) == cone_contains_bruteforce(matrix, rhs)


@given(matrix_with_coefficients(coefficient_entries=nonnegative_rationals()))
def test_constructed_members_are_feasible(case: tuple[Matrix, Vector]) -> None:
    matrix, coefficients = case  # coefficients >= 0, so rhs is in the cone
    rhs = matrix.matvec(coefficients)
    witness = nonnegative_solution(matrix, rhs)
    assert witness is not None
    assert_valid_witness(matrix, rhs, witness)


@given(
    matrices(min_rows=1, max_rows=4, max_cols=4, entries=nonnegative_rationals()),
    st.data(),
)
def test_negative_target_outside_nonnegative_cone(matrix: Matrix, data: st.DataObject) -> None:
    # cone(A) lies in the nonnegative orthant when A >= 0, so any rhs with a
    # negative entry is infeasible.
    rhs = [data.draw(rationals(), label=f"rhs[{i}]") for i in range(matrix.nrows)]
    rhs[data.draw(st.integers(0, matrix.nrows - 1), label="negative position")] = Fraction(-1)
    assert nonnegative_solution(matrix, rhs) is None


def test_known_cones() -> None:
    identity = Matrix.identity(2)
    assert nonnegative_solution(identity, (1, 2)) == to_vector((1, 2))
    assert nonnegative_solution(identity, (-1, 0)) is None

    # Generators with negative entries are allowed: cone((1,-1), (0,1)).
    skew = Matrix.from_cols([(1, -1), (0, 1)])
    witness = nonnegative_solution(skew, (1, 0))
    assert witness is not None
    assert_valid_witness(skew, (Fraction(1), Fraction(0)), witness)
    assert nonnegative_solution(skew, (-1, 0)) is None
    assert nonnegative_solution(skew, (3, -3)) == to_vector((3, 0))

    # A zero row constrains nothing or everything.
    flat = Matrix([[1], [0]])
    assert nonnegative_solution(flat, (1, 1)) is None
    assert nonnegative_solution(flat, (1, 0)) == to_vector((1,))


def test_degenerate_shapes() -> None:
    # b = 0 is always in the cone (take x = 0), whatever the signs in A.
    assert nonnegative_solution(Matrix([[1, -1], [-2, 1]]), (0, 0)) == to_vector((0, 0))
    # No columns: only b = 0 is reachable.
    assert nonnegative_solution(Matrix.zeros(2, 0), (0, 0)) == ()
    assert nonnegative_solution(Matrix.zeros(2, 0), (1, 0)) is None
    # No rows: no constraints at all.
    assert nonnegative_solution(Matrix([], ncols=3), ()) == to_vector((0, 0, 0))
    # Duplicate columns make every basis degenerate; Bland's rule must cope.
    assert nonnegative_solution(Matrix([[1, 1], [1, 1]]), (2, 2)) is not None
    with pytest.raises(ValueError):
        nonnegative_solution(Matrix.identity(2), (1, 2, 3))


def test_degenerate_pivoting_terminates_correctly() -> None:
    # Highly degenerate: redundant rows, duplicated and opposite columns,
    # zero rhs entries — lots of zero-ratio pivots for Bland to wade through.
    matrix = Matrix(
        [
            [1, -1, 1, -1, 0],
            [1, -1, 1, -1, 0],
            [0, 0, 1, -1, 1],
        ]
    )
    rhs = (Fraction(0), Fraction(0), Fraction(1))
    witness = nonnegative_solution(matrix, rhs)
    assert witness is not None
    assert_valid_witness(matrix, rhs, witness)

    infeasible = Matrix([[1, 2, 1], [-1, -2, -1]])  # rows force b1 = -b2
    assert nonnegative_solution(infeasible, (1, 0)) is None


def test_multi_pivot_instance() -> None:
    # Big enough to force a chain of pivots, feasible by construction.
    matrix = Matrix(
        [
            [2, 1, 0, -1, 3, 1, 0],
            [1, 0, 1, 2, -1, 0, 1],
            [0, 3, 1, 1, 1, -1, 2],
            [1, 1, -1, 0, 2, 1, 1],
            [3, 0, 2, 1, 0, 2, -1],
        ]
    )
    coefficients = (
        Fraction(1),
        Fraction(0),
        Fraction(2),
        Fraction(1, 3),
        Fraction(0),
        Fraction(5, 2),
        Fraction(1),
    )
    rhs = matrix.matvec(coefficients)
    witness = nonnegative_solution(matrix, rhs)
    assert witness is not None
    assert_valid_witness(matrix, rhs, witness)


# --- Def 2.3 admissibility wrappers -------------------------------------------------


def test_admissibility_def_2_3() -> None:
    # Columns: e1, e2, e1+e2 in R^3 (third coordinate zero).
    matrix = Matrix.from_cols([(1, 0, 0), (0, 1, 0), (1, 1, 0)])
    target = (1, 1, 0)
    assert is_admissible(matrix, (0, 1), target)
    assert is_admissible(matrix, (2,), target)
    assert not is_admissible(matrix, (0,), target)
    assert not is_admissible(matrix, (0, 1), (0, 0, 1))
    assert admissible_witness(matrix, (2,), target) == to_vector((1,))
    assert admissible_witness(matrix, (0, 1), target) == to_vector((1, 1))


def test_empty_set_admissible_iff_zero() -> None:
    # paper-notes §13.7: by the size-first order, {} is the lex-first
    # admissible set exactly for the zero vector (stable W_i = 0).
    matrix = Matrix.from_cols([(1, 0), (0, 1)])
    assert is_admissible(matrix, (), (0, 0))
    assert admissible_witness(matrix, (), (0, 0)) == ()
    assert not is_admissible(matrix, (), (1, 0))
