"""Stability machinery: Def 2.5, Lemma 2.6 stabilization, Def 2.7 ensembles.

Phase 2 (PLAN.md §5). Three pieces:

* ``is_stable`` — Def 2.5: an NMF ``M = A @ W`` is stable iff every column
  support ``supp(W_i)`` equals the lex-first (Def 2.4, size-first) admissible
  (Def 2.3) subset of columns of ``A`` for ``M_i``, and symmetrically every
  row support ``supp(A^j)`` equals the lex-first admissible subset of rows of
  ``W`` for ``M^j``.
* ``stabilize`` — Lemma 2.6: convert any NMF into a stable one of the same
  inner dimension by alternately rewriting columns of ``W`` and rows of ``A``.
  This is a TEST-FIXTURE GENERATOR, never a runtime component of the decision
  procedure (paper-notes §13.10): the algorithm only needs stable
  factorizations to *exist*.
* ``column_ensemble`` / ``row_ensemble`` — Def 2.7: the zero-padded inverses
  ``B_1..B_p`` / ``C_1..C_q`` through which Lemma 2.8 recovers columns of
  ``W`` / rows of ``A`` from a few entries of ``M``, plus the candidate lists
  themselves (``column_candidates`` / ``row_candidates``).

Everything is exact rational arithmetic on ``linalg.Matrix`` (paper-notes
§13.6). Index conventions are paper-notes §1: ``U ⊆ [m]`` rows, ``V ⊆ [n]``
columns, ``S, T ⊆ [r]`` the inner index.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise
from typing import NamedTuple

from nnr.lexorder import lex_less, support
from nnr.linalg import (
    Matrix,
    RationalLike,
    Vector,
    adjugate,
    det,
    independent_col_subsets,
    independent_row_subsets,
    rank,
    size_k_subsets,
    to_vector,
)
from nnr.lp import admissible_witness

__all__ = [
    "EnsembleMember",
    "column_candidates",
    "column_ensemble",
    "is_stable",
    "lex_first_admissible_columns",
    "lex_first_admissible_rows",
    "row_candidates",
    "row_ensemble",
    "stabilize",
    "validate_nmf",
]


def validate_nmf(matrix: Matrix, left: Matrix, right: Matrix) -> None:
    """Raise unless ``(left, right)`` is an NMF of ``matrix``.

    Checks shapes, entrywise nonnegativity of both factors, and the exact
    product ``left @ right == matrix`` (nonnegativity of ``matrix`` then
    follows). The inner dimension may be anything, including 0.
    """
    if left.nrows != matrix.nrows or right.ncols != matrix.ncols or left.ncols != right.nrows:
        raise ValueError(
            f"shape mismatch: M is {matrix.shape}, A is {left.shape}, W is {right.shape}"
        )
    if not left.is_nonnegative() or not right.is_nonnegative():
        raise ValueError("NMF factors must be entrywise nonnegative")
    if left @ right != matrix:
        raise ValueError("A @ W != M: not a factorization")


def lex_first_admissible_columns(
    matrix: Matrix, target: Sequence[RationalLike]
) -> tuple[tuple[int, ...], Vector] | None:
    """Lex-first (Def 2.4) admissible (Def 2.3) column subset for ``target``.

    Returns ``(S, x)`` where ``S`` is the first set of column indices, in the
    size-first lex order, with ``target ∈ cone(matrix[:, S])``, and ``x ≥ 0``
    an exact witness with ``matrix[:, S] @ x = target``; or ``None`` when no
    subset is admissible (equivalently ``target ∉ cone(matrix)``, since the
    full index set is admissible whenever any subset is). The enumeration is
    by size, then tuple-lex within a size — exactly the Def 2.4 order
    (paper-notes §3) — so the first hit is the answer. For the zero target
    the answer is the empty set (paper-notes §13.7).

    Any witness for the lex-first admissible set is strictly positive: a zero
    entry would make the set minus that index admissible, and smaller sets
    come first in the size-first order. (``stabilize`` checks this.)
    """
    vec = to_vector(target)
    for size in range(matrix.ncols + 1):
        for subset in size_k_subsets(matrix.ncols, size):
            witness = admissible_witness(matrix, subset, vec)
            if witness is not None:
                return subset, witness
    return None


def lex_first_admissible_rows(
    matrix: Matrix, target: Sequence[RationalLike]
) -> tuple[tuple[int, ...], Vector] | None:
    """Row form: lex-first set of row indices of ``matrix`` whose conic hull
    contains the row vector ``target`` (used with ``W`` and rows of ``M``)."""
    return lex_first_admissible_columns(matrix.transpose(), target)


def _lex_first_for_column(left: Matrix, matrix: Matrix, i: int) -> tuple[tuple[int, ...], Vector]:
    found = lex_first_admissible_columns(left, matrix.col(i))
    if found is None:  # impossible for a valid NMF: W_i itself is a witness
        raise RuntimeError(f"column {i} of M lies outside cone(A) despite M = A @ W")
    return found


def _lex_first_for_row(right: Matrix, matrix: Matrix, j: int) -> tuple[tuple[int, ...], Vector]:
    found = lex_first_admissible_rows(right, matrix.row(j))
    if found is None:  # impossible for a valid NMF: A^j itself is a witness
        raise RuntimeError(f"row {j} of M lies outside the cone of rows of W despite M = A @ W")
    return found


def is_stable(matrix: Matrix, left: Matrix, right: Matrix) -> bool:
    """Def 2.5: is the NMF ``matrix = left @ right`` stable?

    Raises ``ValueError`` if ``(left, right)`` is not an NMF of ``matrix`` —
    stability is a property of factorizations, and "not even a factorization"
    must not be conflated with "unstable".
    """
    validate_nmf(matrix, left, right)
    for i in range(matrix.ncols):
        if _lex_first_for_column(left, matrix, i)[0] != support(right.col(i)):
            return False
    for j in range(matrix.nrows):
        if _lex_first_for_row(right, matrix, j)[0] != support(left.row(j)):
            return False
    return True


def stabilize(matrix: Matrix, left: Matrix, right: Matrix) -> tuple[Matrix, Matrix]:
    """Lemma 2.6: convert the NMF ``(left, right)`` of ``matrix`` into a stable one.

    Alternates a W-phase (rewrite each column of ``W`` whose support is not
    the lex-first admissible subset of columns of ``A`` for the matching
    column of ``M``) with the symmetric A-phase on rows, until a full sweep
    changes nothing — which is precisely Def 2.5 stability, because the
    current support is itself admissible, so "lex-first ≠ current" always
    means "lex-first strictly before current".

    The Lemma 2.6 invariants — ``M = A @ W``, nonnegativity, and a strict lex
    decrease of the rewritten support — are checked on every update; a
    violation raises ``RuntimeError``, since it would indicate a bug in the
    LP or the enumeration, not bad input. Each of the ``m + n`` supports can
    strictly lex-decrease at most ``2^r - 1`` times, so the sweep count is
    finite though potentially exponential in ``r`` — which is why this
    function is only a test-fixture generator (paper-notes §13.10).

    Deterministic: sweeps visit columns then rows in index order and the LP
    witness is determined by Bland's rule, so fixtures are reproducible.
    """
    validate_nmf(matrix, left, right)
    nrows, ncols = matrix.shape
    inner = left.ncols
    # Every sweep but the last performs at least one update, and each of the
    # m + n supports moves down a chain of length at most 2^r.
    max_sweeps = (nrows + ncols) * (2**inner - 1) + 1
    for _ in range(max_sweeps):
        changed = False
        # W-phase. The targets S_i depend only on A and M, so one pass
        # settles every column of W with respect to the current A.
        for i in range(ncols):
            subset, witness = _lex_first_for_column(left, matrix, i)
            current = support(right.col(i))
            if subset == current:
                continue
            if not lex_less(subset, current):
                raise RuntimeError("lex-first admissible set is lex-after the current support")
            column = _padded(subset, witness, inner)
            if support(column) != subset:
                raise RuntimeError("witness for a lex-first admissible set has a zero entry")
            if left.matvec(column) != matrix.col(i):
                raise RuntimeError("column update broke M = A @ W")
            right = _replace_column(right, i, column)
            changed = True
        # A-phase, symmetric: rows of A against the cone of rows of W.
        for j in range(nrows):
            subset, witness = _lex_first_for_row(right, matrix, j)
            current = support(left.row(j))
            if subset == current:
                continue
            if not lex_less(subset, current):
                raise RuntimeError("lex-first admissible set is lex-after the current support")
            row = _padded(subset, witness, inner)
            if support(row) != subset:
                raise RuntimeError("witness for a lex-first admissible set has a zero entry")
            if right.transpose().matvec(row) != matrix.row(j):
                raise RuntimeError("row update broke M = A @ W")
            left = _replace_row(left, j, row)
            changed = True
        if not changed:
            return left, right
    raise RuntimeError("stabilization exceeded its termination bound — this is a bug")


def _padded(subset: tuple[int, ...], witness: Vector, length: int) -> Vector:
    """Zero-pad an LP witness indexed by ``subset`` to a length-``length`` vector."""
    out = [Fraction(0)] * length
    for position, index in enumerate(subset):
        out[index] = witness[position]
    return tuple(out)


def _replace_column(matrix: Matrix, index: int, column: Vector) -> Matrix:
    rows = [list(row) for row in matrix.entries]
    for i, value in enumerate(column):
        rows[i][index] = value
    return Matrix(rows, ncols=matrix.ncols)


def _replace_row(matrix: Matrix, index: int, row: Vector) -> Matrix:
    rows = [list(r) for r in matrix.entries]
    rows[index] = list(row)
    return Matrix(rows, ncols=matrix.ncols)


class EnsembleMember(NamedTuple):
    """One Def 2.7 ensemble member.

    ``basis`` is the index set ``S`` (or ``T``) ⊆ [r], strictly increasing;
    ``matrix`` is the zero-padded inverse: the r x s ``B`` that is
    ``(A^U_S)⁻¹`` on rows ``S`` (zero elsewhere), or the t x r ``C`` that is
    ``(W^T_V)⁻¹`` on columns ``T``.
    """

    basis: tuple[int, ...]
    matrix: Matrix


def column_ensemble(left: Matrix, row_set: Sequence[int]) -> tuple[EnsembleMember, ...]:
    """Def 2.7: the ensemble ``B_1..B_p`` of ``A`` at ``U`` (recovers columns of W).

    Requires ``U`` (``row_set``) to be a set of ``s = rank(A)`` linearly
    independent rows of ``A``, as strictly increasing indices. The bases
    ``S_1, …, S_p`` are all size-``s`` linearly independent column subsets of
    ``A^U`` in lex order (equivalently of ``A`` — the rows ``U`` span the row
    space; paper's remark after Def 2.7); ``B_k`` is r x s, equal to
    ``(A^U_{S_k})⁻¹`` on rows ``S_k`` and zero elsewhere. Lemma 2.8: for a
    stable factorization, ``W_i = first({B_k @ M^U_i})``.
    """
    indices = _validated_indices(row_set, left.nrows, "U")
    s = len(indices)
    if rank(left) != s:
        raise ValueError(f"|U| = {s} but rank(A) = {rank(left)}; Def 2.7 needs |U| = rank(A)")
    restricted = left.submatrix(rows=indices)  # A^U, s x r
    if rank(restricted) != s:
        raise ValueError("the rows U of A are linearly dependent")
    members = []
    for basis in independent_col_subsets(restricted, s):
        block = restricted.submatrix(cols=basis)  # A^U_S, invertible s x s
        inverse = adjugate(block).scale(1 / det(block))
        rows = [[Fraction(0)] * s for _ in range(left.ncols)]
        for local, ell in enumerate(basis):
            rows[ell] = list(inverse.row(local))
        members.append(EnsembleMember(basis, Matrix(rows, ncols=s)))
    return tuple(members)


def row_ensemble(right: Matrix, col_set: Sequence[int]) -> tuple[EnsembleMember, ...]:
    """Def 2.7, row form: the ensemble ``C_1..C_q`` of ``W`` at ``V`` (recovers rows of A).

    Requires ``V`` (``col_set``) to be a set of ``t = rank(W)`` linearly
    independent columns of ``W``. The bases ``T_1, …, T_q`` are all size-``t``
    linearly independent row subsets of ``W_V`` in lex order; ``C_k`` is t x r,
    equal to ``(W^{T_k}_V)⁻¹`` on columns ``T_k`` and zero elsewhere.
    Lemma 2.8 (row form): for a stable factorization,
    ``A^j = first({M^j_V @ C_k})``.
    """
    indices = _validated_indices(col_set, right.ncols, "V")
    t = len(indices)
    if rank(right) != t:
        raise ValueError(f"|V| = {t} but rank(W) = {rank(right)}; Def 2.7 needs |V| = rank(W)")
    restricted = right.submatrix(cols=indices)  # W_V, r x t
    if rank(restricted) != t:
        raise ValueError("the columns V of W are linearly dependent")
    members = []
    for basis in independent_row_subsets(restricted, t):
        block = restricted.submatrix(rows=basis)  # W^T_V, invertible t x t
        inverse = adjugate(block).scale(1 / det(block))
        rows = [[Fraction(0)] * right.nrows for _ in range(t)]
        for local, ell in enumerate(basis):
            for k in range(t):
                rows[k][ell] = inverse[k, local]
        members.append(EnsembleMember(basis, Matrix(rows, ncols=right.nrows)))
    return tuple(members)


def _validated_indices(indices: Sequence[int], bound: int, name: str) -> tuple[int, ...]:
    out = tuple(indices)
    if any(b <= a for a, b in pairwise(out)):
        raise ValueError(f"{name} must be strictly increasing, got {out}")
    if out and not (out[0] >= 0 and out[-1] < bound):
        raise ValueError(f"{name} has indices outside range(0, {bound}): {out}")
    return out


def column_candidates(
    matrix: Matrix, row_set: Sequence[int], ensemble: Sequence[EnsembleMember], i: int
) -> tuple[Vector, ...]:
    """The Lemma 2.8 candidate list ``{B_k @ M^U_i}`` for column ``i`` of ``W``.

    ``ensemble`` must be ``column_ensemble(A, U)`` for the same ``U``
    (``row_set``). Candidate ``k`` is the unique solution of
    ``A^U_{S_k} x = M^U_i`` supported on ``S_k``, as a vector in R^r; on a
    stable factorization ``lexorder.first`` picks out ``W_i`` (Lemma 2.8).
    """
    target = tuple(matrix[u, i] for u in row_set)  # M^U_i
    return tuple(member.matrix.matvec(target) for member in ensemble)


def row_candidates(
    matrix: Matrix, col_set: Sequence[int], ensemble: Sequence[EnsembleMember], j: int
) -> tuple[Vector, ...]:
    """The Lemma 2.8 candidate list ``{M^j_V @ C_k}`` for row ``j`` of ``A``.

    ``ensemble`` must be ``row_ensemble(W, V)`` for the same ``V``
    (``col_set``). Row vectors are returned as plain length-r vectors.
    """
    target = tuple(matrix[j, v] for v in col_set)  # M^j_V
    return tuple(member.matrix.transpose().matvec(target) for member in ensemble)
