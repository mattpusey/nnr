"""Phase 1 property tests for nnr.linalg.

sympy — exact and independently implemented — is the oracle for rank,
determinant, and independence checks. The adjugate is validated against its
defining identity ``adj(R) @ R == R @ adj(R) == det(R) * I`` (the property
PLAN.md Phase 1 singles out), which must hold for singular R too.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from typing import Any

import pytest
import sympy
from hypothesis import given
from hypothesis import strategies as st

from nnr.lexorder import lex_key
from nnr.linalg import (
    Matrix,
    adjugate,
    det,
    independent_col_subsets,
    independent_row_subsets,
    rank,
    rref,
    size_k_subsets,
    solve,
)
from tests.strategies import (
    matrices,
    matrix_with_coefficients,
    matrix_with_rhs,
    square_matrices,
    square_matrix_pairs,
)


def to_sympy(matrix: Matrix) -> Any:
    flat = [sympy.Rational(x.numerator, x.denominator) for row in matrix.entries for x in row]
    return sympy.Matrix(matrix.nrows, matrix.ncols, flat)


def augmented(matrix: Matrix, rhs: tuple[Fraction, ...]) -> Matrix:
    return Matrix(
        ((*row, rhs[i]) for i, row in enumerate(matrix.entries)),
        ncols=matrix.ncols + 1,
    )


# --- construction and exactness guards ---------------------------------------


def test_rejects_floats() -> None:
    with pytest.raises(TypeError):
        Matrix([[0.5]])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        Matrix([[Fraction(1), 1.0]])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        Matrix.identity(2).matvec([1.0, 0])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        Matrix.identity(2).scale(0.5)  # type: ignore[arg-type]


def test_string_entries_parse_exactly() -> None:
    assert Matrix([["1/3", "0.25"]]).row(0) == (Fraction(1, 3), Fraction(1, 4))


def test_rejects_ragged_rows() -> None:
    with pytest.raises(ValueError):
        Matrix([[1, 2], [3]])
    with pytest.raises(ValueError):
        Matrix([[1, 2]], ncols=3)


def test_empty_shapes() -> None:
    tall = Matrix([], ncols=3)  # 0x3
    assert tall.shape == (0, 3)
    wide = tall.transpose()  # 3x0
    assert wide.shape == (3, 0)
    assert (tall @ wide).shape == (0, 0)
    assert wide @ tall == Matrix.zeros(3, 3)  # empty inner dimension: zero sums
    assert wide.matvec(()) == (Fraction(0),) * 3
    assert rank(tall) == 0
    assert det(Matrix([], ncols=0)) == 1
    assert solve(tall, ()) == (Fraction(0),) * 3  # 0 equations: anything works


def test_submatrix_follows_paper_conventions() -> None:
    # paper-notes §13.2: superscripts (rows=) restrict rows, subscripts
    # (cols=) restrict columns; a transposition slip here would corrupt
    # every downstream formula.
    m = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert m.submatrix(rows=(0, 2), cols=(1,)) == Matrix([[2], [8]])
    assert m.submatrix(rows=(1,)) == Matrix([[4, 5, 6]])
    assert m.submatrix(cols=(2, 0)) == Matrix([[3, 1], [6, 4], [9, 7]])  # order respected
    assert m.submatrix(rows=(), cols=(0, 1)).shape == (0, 2)
    assert m.col(1) == (Fraction(2), Fraction(5), Fraction(8))
    assert m.row(1) == (Fraction(4), Fraction(5), Fraction(6))
    assert m[2, 0] == 7


def test_dimension_mismatches_raise() -> None:
    m = Matrix([[1, 2]])
    with pytest.raises(ValueError):
        _ = m @ m
    with pytest.raises(ValueError):
        m.matvec((1,))
    with pytest.raises(IndexError):
        _ = m[0, 2]
    with pytest.raises(IndexError):
        m.submatrix(rows=(1,))
    with pytest.raises(ValueError):
        det(m)
    with pytest.raises(ValueError):
        adjugate(m)
    with pytest.raises(ValueError):
        solve(m, (1, 2))


# --- RREF and rank ------------------------------------------------------------


@given(matrices())
def test_rref_invariants(matrix: Matrix) -> None:
    reduced, pivots = rref(matrix)
    assert reduced.shape == matrix.shape
    assert list(pivots) == sorted(set(pivots))  # strictly increasing
    for row_idx, col in enumerate(pivots):
        assert reduced[row_idx, col] == 1
        assert all(reduced[r, col] == 0 for r in range(matrix.nrows) if r != row_idx)
        assert all(reduced[row_idx, j] == 0 for j in range(col))
    for r in range(len(pivots), matrix.nrows):
        assert all(x == 0 for x in reduced.row(r))


@given(matrices())
def test_rref_idempotent_and_rank_preserving(matrix: Matrix) -> None:
    reduced, pivots = rref(matrix)
    assert rref(reduced) == (reduced, pivots)
    assert rank(matrix) == len(pivots)
    # Same row space: stacking adds nothing, and ranks agree.
    stacked = Matrix(matrix.entries + reduced.entries, ncols=matrix.ncols)
    assert rank(stacked) == rank(matrix) == rank(reduced)


@given(matrices())
def test_rank_matches_sympy(matrix: Matrix) -> None:
    assert rank(matrix) == to_sympy(matrix).rank()


@given(matrices())
def test_rank_invariant_under_transpose(matrix: Matrix) -> None:
    assert rank(matrix) == rank(matrix.transpose())


# --- determinant and adjugate ---------------------------------------------------


@given(square_matrices())
def test_det_matches_sympy(matrix: Matrix) -> None:
    ours = det(matrix)
    assert sympy.Rational(ours.numerator, ours.denominator) == to_sympy(matrix).det()


@given(square_matrix_pairs())
def test_det_multiplicative(pair: tuple[Matrix, Matrix]) -> None:
    a, b = pair
    assert det(a @ b) == det(a) * det(b)


@given(square_matrices())
def test_adjugate_identity(matrix: Matrix) -> None:
    # adj(R) @ R == R @ adj(R) == det(R) * I, including singular R.
    n = matrix.nrows
    scaled_identity = Matrix.identity(n).scale(det(matrix))
    adj = adjugate(matrix)
    assert matrix @ adj == scaled_identity
    assert adj @ matrix == scaled_identity


def test_adjugate_small_cases() -> None:
    assert adjugate(Matrix([], ncols=0)) == Matrix([], ncols=0)
    assert adjugate(Matrix([[7]])) == Matrix([[1]])  # 0x0 minor has det 1
    assert adjugate(Matrix([[1, 2], [3, 4]])) == Matrix([[4, -2], [-3, 1]])


# --- exact linear solves --------------------------------------------------------


@given(matrix_with_coefficients())
def test_solve_finds_constructed_solutions(case: tuple[Matrix, tuple[Fraction, ...]]) -> None:
    matrix, coefficients = case
    rhs = matrix.matvec(coefficients)
    solution = solve(matrix, rhs)
    assert solution is not None
    assert matrix.matvec(solution) == rhs  # any exact solution is acceptable


@given(matrix_with_rhs())
def test_solve_characterizes_consistency(case: tuple[Matrix, tuple[Fraction, ...]]) -> None:
    matrix, rhs = case
    solution = solve(matrix, rhs)
    consistent = rank(augmented(matrix, rhs)) == rank(matrix)
    assert (solution is not None) == consistent
    if solution is not None:
        assert matrix.matvec(solution) == rhs


@given(square_matrices(min_n=1), st.data())
def test_solve_unique_for_invertible(matrix: Matrix, data: st.DataObject) -> None:
    if det(matrix) == 0:
        return
    coefficients = tuple(
        data.draw(st.fractions(min_value=-4, max_value=4, max_denominator=3))
        for _ in range(matrix.ncols)
    )
    # Full column rank: solve must return exactly the constructed solution.
    assert solve(matrix, matrix.matvec(coefficients)) == coefficients


# --- subset enumeration ---------------------------------------------------------


@given(st.integers(0, 7), st.integers(0, 8))
def test_size_k_subsets_match_combinations(n: int, k: int) -> None:
    subsets = list(size_k_subsets(n, k))
    assert subsets == list(combinations(range(n), k))
    # Equal-size subsets: combinations order is the paper's Def 2.4 order.
    assert subsets == sorted(subsets, key=lex_key)


@given(matrices(max_rows=4, max_cols=4), st.integers(0, 4))
def test_independent_col_subsets_match_sympy(matrix: Matrix, k: int) -> None:
    expected = [
        cols
        for cols in combinations(range(matrix.ncols), k)
        if to_sympy(matrix.submatrix(cols=cols)).rank() == k
    ]
    assert list(independent_col_subsets(matrix, k)) == expected


@given(matrices(max_rows=4, max_cols=4), st.integers(0, 4))
def test_independent_row_subsets_by_transposition(matrix: Matrix, k: int) -> None:
    assert list(independent_row_subsets(matrix, k)) == list(
        independent_col_subsets(matrix.transpose(), k)
    )


def test_independent_subsets_small_cases() -> None:
    matrix = Matrix([[1, 2, 0], [0, 0, 0]])  # columns: e1, 2*e1, 0
    assert list(independent_col_subsets(matrix, 0)) == [()]  # the empty set is independent
    assert list(independent_col_subsets(matrix, 1)) == [(0,), (1,)]
    assert list(independent_col_subsets(matrix, 2)) == []
    assert list(independent_row_subsets(matrix, 1)) == [(0,)]
