"""Exact rational LP feasibility for cone membership (Def 2.3 admissibility).

Decides existence of ``x >= 0`` with ``A x = b`` over the rationals and
returns an exact witness (the original-variable part of a basic feasible
solution) or ``None``. Implementation: phase-1 simplex minimizing the sum of
artificial variables, with Bland's smallest-index pivoting rule for both the
entering and leaving variable — that precludes cycling, so termination is
unconditional (finitely many bases, none repeated). Worst-case cost is
exponential, which is fine at this project's sizes (PLAN.md §2, §7).

Witnesses are rational because basic feasible solutions are; Phase 2's
stabilization (Lemma 2.6) relies on that when it rewrites columns of W and
rows of A.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from nnr.linalg import Matrix, RationalLike, Vector, to_vector

__all__ = ["admissible_witness", "is_admissible", "nonnegative_solution"]


def nonnegative_solution(matrix: Matrix, rhs: Sequence[RationalLike]) -> Vector | None:
    """An exact ``x >= 0`` with ``matrix @ x = rhs``, or ``None`` if none exists."""
    nrows, ncols = matrix.shape
    if len(rhs) != nrows:
        raise ValueError(f"rhs of length {len(rhs)} for {matrix.shape} matrix")
    b = list(to_vector(rhs))

    # Normalize to b >= 0 (negating a row changes nothing about solutions)
    # so the all-artificial basis is feasible for the phase-1 problem.
    rows = [list(row) for row in matrix.entries]
    for i in range(nrows):
        if b[i] < 0:
            rows[i] = [-x for x in rows[i]]
            b[i] = -b[i]

    # Tableau columns: 0..ncols-1 original variables, then nrows artificial
    # variables, then the rhs. Initial basis: the artificials, at value b.
    width = ncols + nrows
    tableau = [
        rows[i] + [Fraction(int(j == i)) for j in range(nrows)] + [b[i]] for i in range(nrows)
    ]
    basis = list(range(ncols, ncols + nrows))
    # Reduced-cost row for "minimize sum of artificials" w.r.t. that basis:
    # cbar_j = c_j - sum_i tableau[i][j] (c_j is 1 on artificials, else 0);
    # the last cell holds minus the current objective value.
    cost = [
        Fraction(int(j >= ncols)) - sum((tableau[i][j] for i in range(nrows)), Fraction(0))
        for j in range(width)
    ]
    cost.append(-sum(b, Fraction(0)))

    while True:
        # Bland entering rule: the lowest-index column with negative reduced cost.
        entering = next((j for j in range(width) if cost[j] < 0), None)
        if entering is None:
            break
        # Ratio test; Bland leaving rule: among the minimizers, the row whose
        # basic variable has the lowest index.
        leaving: int | None = None
        best_ratio: Fraction | None = None
        for i in range(nrows):
            coefficient = tableau[i][entering]
            if coefficient > 0:
                ratio = tableau[i][width] / coefficient
                if (
                    best_ratio is None
                    or ratio < best_ratio
                    or (ratio == best_ratio and leaving is not None and basis[i] < basis[leaving])
                ):
                    best_ratio = ratio
                    leaving = i
        if leaving is None:
            # The phase-1 objective is bounded below by 0, so an improving
            # direction can never be unbounded; reaching this is a bug.
            raise RuntimeError("phase-1 simplex found an unbounded improving direction")
        _pivot(tableau, cost, leaving, entering)
        basis[leaving] = entering

    if cost[width] != 0:  # objective > 0: some artificial is stuck positive
        return None
    x = [Fraction(0)] * ncols
    for i, variable in enumerate(basis):
        # Artificials still in the basis sit at value 0 here (the objective,
        # their sum, is 0), so reading off only the original variables is sound.
        if variable < ncols:
            x[variable] = tableau[i][width]
    return tuple(x)


def _pivot(tableau: list[list[Fraction]], cost: list[Fraction], row: int, col: int) -> None:
    inv = 1 / tableau[row][col]
    tableau[row] = [inv * x for x in tableau[row]]
    lead = tableau[row]
    for i in range(len(tableau)):
        if i != row and tableau[i][col] != 0:
            factor = tableau[i][col]
            tableau[i] = [x - factor * y for x, y in zip(tableau[i], lead, strict=True)]
    if cost[col] != 0:
        factor = cost[col]
        cost[:] = [x - factor * y for x, y in zip(cost, lead, strict=True)]


def admissible_witness(
    matrix: Matrix, cols: Sequence[int], target: Sequence[RationalLike]
) -> Vector | None:
    """Witness ``x >= 0`` (indexed by ``cols``) with ``A_S x = target``, or ``None``.

    Def 2.3: S is admissible for v w.r.t. A iff v is in cone(A_S). The empty
    set is admissible exactly for v = 0 — and by the size-first order it is
    then the lex-first admissible set (paper-notes §13.7).
    """
    return nonnegative_solution(matrix.submatrix(cols=cols), target)


def is_admissible(matrix: Matrix, cols: Sequence[int], target: Sequence[RationalLike]) -> bool:
    """Def 2.3: is ``target`` in ``cone(matrix[:, cols])``?"""
    return admissible_witness(matrix, cols, target) is not None
