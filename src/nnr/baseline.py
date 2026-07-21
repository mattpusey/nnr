"""Cohen-Rothblum baseline oracle: decide ``rank₊(M) ≤ r`` by direct SMT encoding.

The naive ∃R formulation [12]: one real variable per entry of ``A`` (m x r) and
``W`` (r x n), constraints ``A ≥ 0 ∧ W ≥ 0 ∧ A @ W = M``, decided by Z3's
``qfnra-nlsat`` tactic (Jovanović & de Moura, IJCAR 2012) — a *complete*
decision procedure for quantifier-free nonlinear real arithmetic, i.e.
exactly ∃R. The ``mr + nr`` variable count is hopeless asymptotically —
that is the whole point of the paper — but fine for tiny instances, and the
encoding is trivially correct, which makes this the cross-checking oracle
for everything downstream (PLAN.md §6).

Exactness: entries of ``M`` enter the formula as exact rational constants,
never floats (paper-notes §13.6), and SAT/UNSAT answers from a complete
procedure are definitive. ``unknown`` (timeout or resource limit) raises
``BaselineUnknownError`` instead of guessing. On SAT, every constraint is
re-evaluated in the returned model (Z3 evaluates real algebraic numbers
exactly), so a YES is self-certified against encoding mistakes.
"""

from __future__ import annotations

from fractions import Fraction

import z3

from nnr.linalg import Matrix, rank

__all__ = ["BaselineUnknownError", "decide", "nonnegative_rank"]


class BaselineUnknownError(RuntimeError):
    """Z3 gave up (timeout or resource limit) — the instance is undecided."""


def _constant(value: Fraction) -> z3.ArithRef:
    return z3.RealVal(f"{value.numerator}/{value.denominator}")


def decide(matrix: Matrix, r: int, *, timeout_ms: int | None = None) -> bool:
    """Is ``rank₊(matrix) ≤ r``? Decided via the Cohen-Rothblum encoding.

    Raises ``BaselineUnknownError`` if Z3 returns ``unknown``, which only
    happens under a timeout or resource limit — nlsat is complete for
    QF_NRA. Raises ``ValueError`` for negative ``r`` or a matrix with
    negative entries (rank₊ is defined for nonnegative matrices only).
    """
    if r < 0:
        raise ValueError(f"inner dimension must be nonnegative, got {r}")
    if not matrix.is_nonnegative():
        raise ValueError("rank₊ is defined for nonnegative matrices only")
    nrows, ncols = matrix.shape
    left = [[z3.Real(f"a_{i}_{k}") for k in range(r)] for i in range(nrows)]
    right = [[z3.Real(f"w_{k}_{j}") for j in range(ncols)] for k in range(r)]
    constraints = [entry >= 0 for row in left for entry in row]
    constraints += [entry >= 0 for row in right for entry in row]
    for i in range(nrows):
        for j in range(ncols):
            product = _constant(Fraction(0))
            for k in range(r):
                product = product + left[i][k] * right[k][j]
            constraints.append(product == _constant(matrix[i, j]))

    solver = z3.Tactic("qfnra-nlsat").solver()
    if timeout_ms is not None:
        solver.set(timeout=timeout_ms)
    solver.add(*constraints)
    verdict = solver.check()
    if verdict == z3.sat:
        model = solver.model()
        for constraint in constraints:
            if not z3.is_true(model.eval(constraint, model_completion=True)):
                raise RuntimeError("Z3 model does not satisfy its own constraints")
        return True
    if verdict == z3.unsat:
        return False
    raise BaselineUnknownError(f"Z3 returned unknown: {solver.reason_unknown()}")


def nonnegative_rank(matrix: Matrix, *, timeout_ms: int | None = None) -> int:
    """``rank₊(matrix)`` by linear search of ``decide`` over increasing ``r``.

    The search starts at ``rank(matrix)`` because rank ≤ rank₊, and must
    succeed by ``min(m, n)`` because ``M = I_m @ M = M @ I_n`` are NMFs of a
    nonnegative matrix. This is a test convenience; the real rank search (on
    top of the Phase 4 decision procedure) is Phase 5's ``ranksearch``.
    """
    for r in range(rank(matrix), min(matrix.shape) + 1):
        if decide(matrix, r, timeout_ms=timeout_ms):
            return r
    raise RuntimeError("unreachable: rank₊(M) ≤ min(m, n) for nonnegative M")
