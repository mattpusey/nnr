"""Hypothesis strategies shared by the property tests (Phases 1-2).

Dimensions and entry magnitudes are deliberately tiny: the algorithms are
exact but superpolynomial, and the fast suite runs in CI on every push
(CLAUDE.md). Small denominators still exercise every code path — exactness
bugs are structural, not magnitude-dependent.
"""

from __future__ import annotations

from fractions import Fraction

from hypothesis import strategies as st

from nnr.linalg import Matrix, Vector


def rationals(
    low: int = -6, high: int = 6, max_denominator: int = 4
) -> st.SearchStrategy[Fraction]:
    return st.fractions(min_value=low, max_value=high, max_denominator=max_denominator)


def nonnegative_rationals(high: int = 6, max_denominator: int = 4) -> st.SearchStrategy[Fraction]:
    return st.fractions(min_value=0, max_value=high, max_denominator=max_denominator)


def matrices(
    min_rows: int = 0,
    max_rows: int = 4,
    min_cols: int = 0,
    max_cols: int = 4,
    entries: st.SearchStrategy[Fraction] | None = None,
) -> st.SearchStrategy[Matrix]:
    """Matrices of any shape in the given ranges (degenerate shapes included)."""
    entry = rationals() if entries is None else entries

    def fixed_shape(shape: tuple[int, int]) -> st.SearchStrategy[Matrix]:
        nrows, ncols = shape
        row = st.lists(entry, min_size=ncols, max_size=ncols)
        return st.lists(row, min_size=nrows, max_size=nrows).map(
            lambda rows: Matrix(rows, ncols=ncols)
        )

    shapes = st.tuples(st.integers(min_rows, max_rows), st.integers(min_cols, max_cols))
    return shapes.flatmap(fixed_shape)


def square_matrices(
    min_n: int = 0, max_n: int = 4, entries: st.SearchStrategy[Fraction] | None = None
) -> st.SearchStrategy[Matrix]:
    return st.integers(min_n, max_n).flatmap(lambda n: matrices(n, n, n, n, entries=entries))


def square_matrix_pairs(min_n: int = 0, max_n: int = 3) -> st.SearchStrategy[tuple[Matrix, Matrix]]:
    """Two square matrices of the same (drawn) size, for product identities."""

    def pair(n: int) -> st.SearchStrategy[tuple[Matrix, Matrix]]:
        square = matrices(n, n, n, n)
        return st.tuples(square, square)

    return st.integers(min_n, max_n).flatmap(pair)


def sparse_nonnegative_rationals(
    high: int = 3, max_denominator: int = 2
) -> st.SearchStrategy[Fraction]:
    """Nonnegative rationals with extra probability mass on 0.

    Zeros are what make supports interesting: stability (Def 2.5) and the
    lex order are all about which entries vanish.
    """
    return st.one_of(st.just(Fraction(0)), nonnegative_rationals(high, max_denominator))


@st.composite
def nmf_instances(
    draw: st.DrawFn,
    max_m: int = 3,
    max_n: int = 3,
    max_r: int = 3,
    entries: st.SearchStrategy[Fraction] | None = None,
) -> tuple[Matrix, Matrix, Matrix]:
    """``(M, A, W)`` with ``M = A @ W``, ``A`` (m x r) ≥ 0, ``W`` (r x n) ≥ 0.

    A known-YES instance of "rank₊(M) ≤ r" together with an explicit NMF —
    the raw material for stabilization fixtures (Lemma 2.6) and for the SAT
    direction of the baseline oracle.
    """
    entry = sparse_nonnegative_rationals() if entries is None else entries
    m = draw(st.integers(1, max_m), label="m")
    n = draw(st.integers(1, max_n), label="n")
    r = draw(st.integers(1, max_r), label="r")
    left = draw(matrices(m, m, r, r, entries=entry), label="A")
    right = draw(matrices(r, r, n, n, entries=entry), label="W")
    return left @ right, left, right


@st.composite
def matrix_with_rhs(
    draw: st.DrawFn,
    max_rows: int = 4,
    max_cols: int = 4,
    rhs_entries: st.SearchStrategy[Fraction] | None = None,
) -> tuple[Matrix, Vector]:
    """A matrix with a vector of length nrows (a candidate b for ``A x = b``)."""
    matrix = draw(matrices(max_rows=max_rows, max_cols=max_cols))
    entry = rationals() if rhs_entries is None else rhs_entries
    rhs = draw(st.lists(entry, min_size=matrix.nrows, max_size=matrix.nrows))
    return matrix, tuple(rhs)


@st.composite
def matrix_with_coefficients(
    draw: st.DrawFn,
    max_rows: int = 4,
    max_cols: int = 4,
    coefficient_entries: st.SearchStrategy[Fraction] | None = None,
) -> tuple[Matrix, Vector]:
    """A matrix with a vector of length ncols (an x for forming ``b = A x``)."""
    matrix = draw(matrices(max_rows=max_rows, max_cols=max_cols))
    entry = rationals() if coefficient_entries is None else coefficient_entries
    coefficients = draw(st.lists(entry, min_size=matrix.ncols, max_size=matrix.ncols))
    return matrix, tuple(coefficients)
