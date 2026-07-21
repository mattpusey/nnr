"""Factor recovery, δ-approximation, and independent certification.

Phase 5 (PLAN.md §5): the output half of Theorem 1.1 / paper-notes §11.
``recover`` turns a YES ``Decision`` into explicit nonnegative factors of
the *original* input matrix, one construction per way the driver can say
YES:

* **zero-matrix** — zero factors (the reduction dropped everything).
* **trivial-inner-dimension** — the reduced matrix padded against an
  identity block (``r ≥ min(m, n)``; the trivial factorization).
* **rank-at-most-2** — the folklore Cohen-Rothblum construction that makes
  the fast path sound (paper-notes §10): the conic hull of the columns is a
  pointed cone of dimension ≤ 2, so its ≤ 2 extreme rays are actual columns
  and every column is an exact nonnegative combination of them (Phase 1 LP).
* **search-sat** — the Phase 4 witness. A rational model point already
  carries exactly re-verified factors of the reduced matrix; an irrational
  algebraic point goes through certified interval refinement instead
  (``_approximate_factors``): the reconstruction ``Wᵢ = x_{S(i)}(i)``,
  ``Aʲ = y_{T(j)}(j)`` of paper-notes §9 is evaluated in exact rational
  interval arithmetic over ``AlgebraicReal`` enclosures of the model
  coordinates, refined until every factor entry is pinned to width ≤ δ
  (scaled so the guarantee survives lifting).

Certification discipline: exact recoveries are re-validated end-to-end
(``A ≥ 0, W ≥ 0, AW = M`` over the rationals, solver-independent) and report residual
0. δ-approximate recoveries are entrywise within δ of the true factors
defined by the certified model (the enclosure property is the certificate;
soundness of the reconstruction is Lemma 2.15 / paper-notes §9), are
entrywise nonnegative by construction, and report the **exact** residual
``‖M - Ã @ W̃‖_∞`` — computable over the rationals because the approximants are
rational, which is stronger than the interval bound ``ε(δ)`` the plan asked
for. Factors of the reduced matrix are lifted through ``Preprocessed.lift``
(zero and positively-scaled rows/columns restored), so the deliverable
always factors the matrix the caller actually passed in.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import sympy

from nnr.algebraic import Interval, evaluate_interval, simplest_in
from nnr.backends.base import ModelValue, PointGrid, Witness
from nnr.decide import Decision, Preprocessed, preprocess
from nnr.encoding import System, build_system
from nnr.linalg import Matrix, rank
from nnr.lp import admissible_witness
from nnr.stability import validate_nmf

__all__ = ["DEFAULT_DELTA", "RecoveredFactors", "recover"]

# Theorem 1.1 takes δ as an input; this is the library default when the
# caller does not care (CLI: --delta). Only δ-approximate recoveries use it.
DEFAULT_DELTA = Fraction(1, 10**6)

# Interval refinement: leaf enclosure widths shrink by 16x per round, so 64
# rounds cover 2^256 of dynamic range — unreachable unless the witness point
# does not actually satisfy the system (then failing loudly is the point).
_MAX_REFINEMENT_ROUNDS = 64


@dataclass(frozen=True)
class RecoveredFactors:
    """Nonnegative factors of the original matrix, with their certificate.

    ``left @ right`` has the decision's inner dimension ``r``; both factors
    are rational and entrywise nonnegative. ``exact`` means
    ``left @ right == matrix`` exactly (re-verified, solver-independent) and
    ``residual_norm == 0``. Otherwise the factors are δ-approximants: each
    entry is within ``delta`` of the corresponding entry of true (possibly
    irrational) nonnegative factors of the matrix — Theorem 1.1's guarantee,
    certified by interval enclosure — and ``residual_norm`` is the exact
    ``‖matrix - left @ right‖_∞`` over the rationals.
    """

    left: Matrix
    right: Matrix
    exact: bool
    delta: Fraction | None
    residual_norm: Fraction

    def __post_init__(self) -> None:
        if self.left.ncols != self.right.nrows:
            raise ValueError(f"inner dimensions differ: {self.left.shape} @ {self.right.shape}")
        if not self.left.is_nonnegative() or not self.right.is_nonnegative():
            raise ValueError("recovered factors must be entrywise nonnegative")
        if self.exact != (self.delta is None):
            raise ValueError("delta must be present exactly for approximate recoveries")
        if self.exact and self.residual_norm != 0:
            raise ValueError("an exact recovery cannot have a nonzero residual")

    @property
    def inner_dimension(self) -> int:
        return self.left.ncols


def recover(
    matrix: Matrix, decision: Decision, *, delta: Fraction | None = None
) -> RecoveredFactors:
    """Recover certified nonnegative factors for a YES ``decision`` on ``matrix``.

    ``matrix`` must be the matrix the decision was computed for (checked by
    re-running the deterministic preprocessing). ``delta`` is the entrywise
    approximation radius used *only* when the witness point is irrational
    (default ``DEFAULT_DELTA``); exact recoveries ignore it and report
    ``delta=None``. Raises ``ValueError`` for NO decisions, mismatched
    matrices, nonpositive ``delta``, and witnesses that carry no model point
    (synthetic backends); raises ``RuntimeError`` where a failure would mean
    a bug in the pipeline rather than a property of the input.
    """
    if not decision.answer:
        raise ValueError("factors exist only for YES decisions; this decision answered NO")
    if delta is not None and delta <= 0:
        raise ValueError(f"delta must be positive, got {delta}")
    pre = preprocess(matrix)
    if pre != decision.preprocessed:
        raise ValueError("decision does not match this matrix (preprocessing disagrees)")
    reduced, r = pre.matrix, decision.r

    if decision.reason == "zero-matrix":
        reduced_left, reduced_right = Matrix.zeros(reduced.nrows, r), Matrix.zeros(r, reduced.ncols)
    elif decision.reason == "trivial-inner-dimension":
        reduced_left, reduced_right = _trivial_factors(reduced, r)
    elif decision.reason == "rank-at-most-2":
        reduced_left, reduced_right = _extreme_column_factors(reduced, r)
    elif decision.reason == "search-sat":
        witness = decision.witness
        if witness is None:
            raise ValueError("a search-sat decision without a witness cannot be recovered from")
        if witness.factors is not None:
            reduced_left, reduced_right = witness.factors
        elif witness.witness.a_point is not None and witness.witness.w_point is not None:
            return _approximate_factors(
                matrix, pre, decision, delta if delta is not None else DEFAULT_DELTA
            )
        else:
            raise ValueError(
                "the witness carries neither verified factors nor a model point; "
                "factor recovery needs a backend that reports its model (Phase 5 Witness)"
            )
    else:  # a new Reason was added without a recovery rule
        raise RuntimeError(f"no recovery rule for decision reason {decision.reason!r}")

    validate_nmf(reduced, reduced_left, reduced_right)
    left, right = pre.lift(reduced_left, reduced_right)
    validate_nmf(matrix, left, right)
    return RecoveredFactors(
        left=left, right=right, exact=True, delta=None, residual_norm=Fraction(0)
    )


def _trivial_factors(reduced: Matrix, r: int) -> tuple[Matrix, Matrix]:
    """The trivial factorization for ``r ≥ min(m, n)`` (paper-notes §10).

    ``n ≤ r``: ``A = [M | 0]``, ``W = [I; 0]`` — and symmetrically when the
    row count is the small side. Zero-padding to inner dimension exactly
    ``r`` keeps the output shape uniform across recovery paths.
    """
    m, n = reduced.shape
    zero = Fraction(0)
    if n <= r:
        left = Matrix(((*reduced.row(j), *((zero,) * (r - n))) for j in range(m)), ncols=r)
        eye = Matrix.identity(n)
        right = Matrix((*eye.entries, *(((zero,) * n,) * (r - n))), ncols=n)
    elif m <= r:
        eye = Matrix.identity(m)
        left = Matrix(((*eye.row(j), *((zero,) * (r - m))) for j in range(m)), ncols=r)
        right = Matrix((*reduced.entries, *(((zero,) * n,) * (r - m))), ncols=n)
    else:
        raise RuntimeError(f"trivial factorization requires r >= min{reduced.shape}, got r={r}")
    return left, right


def _extreme_column_factors(reduced: Matrix, r: int) -> tuple[Matrix, Matrix]:
    """Exact NMF of a rank ≤ 2 reduced matrix from its extreme columns.

    Justification (paper-notes §10, the fast path's soundness): the columns
    are nonzero, pairwise non-proportional nonnegative vectors spanning a
    space of dimension ≤ 2, so their conic hull is a pointed cone with
    ``rank`` extreme rays, each containing exactly one column. A column is
    extreme iff it lies outside the cone of the others (exact LP, Def 2.3);
    every column is a nonnegative combination of the extreme ones, and those
    LP witnesses are the columns of ``W``.
    """
    m, n = reduced.shape
    extremes = [
        k
        for k in range(n)
        if admissible_witness(reduced, tuple(j for j in range(n) if j != k), reduced.col(k)) is None
    ]
    if len(extremes) != rank(reduced):
        raise RuntimeError(
            f"found {len(extremes)} extreme columns on a rank-{rank(reduced)} reduced matrix — "
            "this contradicts the rank <= 2 cone structure and indicates a bug"
        )
    if len(extremes) > r:
        raise RuntimeError(f"{len(extremes)} extreme columns do not fit inner dimension {r}")
    zero = Fraction(0)
    padding = ((zero,) * m,) * (r - len(extremes))
    left = Matrix.from_cols((*(reduced.col(k) for k in extremes), *padding), nrows=m)
    columns = []
    for i in range(n):
        witness = admissible_witness(reduced, tuple(extremes), reduced.col(i))
        if witness is None:  # impossible: the extreme rays generate the cone
            raise RuntimeError(f"column {i} lies outside the cone of the extreme columns — a bug")
        columns.append((*witness, *((zero,) * (r - len(extremes)))))
    return left, Matrix.from_cols(columns, nrows=r)


def _approximate_factors(
    matrix: Matrix, pre: Preprocessed, decision: Decision, delta: Fraction
) -> RecoveredFactors:
    """δ-approximate factors from an irrational algebraic witness point.

    The reconstruction of paper-notes §9 — ``Wᵢ = x_{S(i)}(i)``,
    ``Aʲ = y_{T(j)}(j)``, candidate entries ``N_{i,S,ell}/D_S`` and
    ``P_{j,T,ell}/E_T`` — evaluated in certified interval arithmetic at the
    model point, refining the ``AlgebraicReal`` enclosures until every
    entry's interval has width ≤ δ (pre-scaled by the largest lift factor,
    so the entrywise guarantee still holds after ``Preprocessed.lift``
    multiplies dropped rows/columns back up). The true entries are
    nonnegative (the certified model satisfies constraints 2-3 of §9), so
    clipping each enclosure to ``[0, ∞)`` keeps it an enclosure and makes
    the reported approximant nonnegative outright; ``simplest_in`` then
    picks the smallest-denominator rational inside.
    """
    search = decision.witness
    assert search is not None  # caller dispatched on it
    witness = search.witness
    system = build_system(
        pre.matrix, decision.r, search.s, search.t, search.row_set, search.col_set
    )
    values = _point_values(system, witness)
    scales = [entry[1] for entry in (*pre.row_lift, *pre.col_lift) if entry is not None]
    target = delta / max(Fraction(1), *scales) if scales else delta

    width = target
    for _ in range(_MAX_REFINEMENT_ROUNDS):
        leaves = {
            symbol: Interval.point(value) if isinstance(value, Fraction) else value.enclosure(width)
            for symbol, value in values.items()
        }
        try:
            rows = [
                _candidate_intervals(
                    system.e_polys[basis],
                    {ell: system.p_polys[j, basis][ell] for ell in basis},
                    system.r,
                    leaves,
                )
                for j, basis in enumerate(witness.row_selection)
            ]
            cols = [
                _candidate_intervals(
                    system.d_polys[basis],
                    {ell: system.n_polys[i, basis][ell] for ell in basis},
                    system.r,
                    leaves,
                )
                for i, basis in enumerate(witness.column_selection)
            ]
        except ZeroDivisionError:  # a D_S/E_T enclosure still straddles 0
            width /= 16
            continue
        if all(iv.width <= target for grid in (rows, cols) for vec in grid for iv in vec):
            break
        width /= 16
    else:
        raise RuntimeError(
            "interval refinement did not converge — the witness point cannot satisfy "
            "its determinant guards, which indicates a backend or witness bug"
        )

    reduced_left = Matrix([[_approximant(iv) for iv in vec] for vec in rows], ncols=system.r)
    reduced_right = Matrix.from_cols(
        ([_approximant(iv) for iv in vec] for vec in cols), nrows=system.r
    )
    left, right = pre.lift(reduced_left, reduced_right)
    product = left @ right
    differences = (
        abs(matrix[j, i] - product[j, i]) for j in range(matrix.nrows) for i in range(matrix.ncols)
    )
    residual = max(differences, default=Fraction(0))
    return RecoveredFactors(
        left=left, right=right, exact=False, delta=delta, residual_norm=residual
    )


def _point_values(system: System, witness: Witness) -> dict[sympy.Symbol, ModelValue]:
    """Map each system variable to its exact model coordinate, shape-checked."""

    def check(grid: PointGrid | None, nrows: int, ncols: int, name: str) -> PointGrid:
        if grid is None or len(grid) != nrows or any(len(row) != ncols for row in grid):
            raise ValueError(f"witness {name} grid does not match the system shape")
        return grid

    a_point = check(witness.a_point, system.s, system.r, "A^U")
    w_point = check(witness.w_point, system.r, system.t, "W_V")
    values: dict[sympy.Symbol, ModelValue] = {}
    for p in range(system.s):
        for ell in range(system.r):
            values[system.a_vars[p][ell]] = a_point[p][ell]
    for ell in range(system.r):
        for q in range(system.t):
            values[system.w_vars[ell][q]] = w_point[ell][q]
    return values


def _candidate_intervals(
    denominator: sympy.Expr,
    numerators: dict[int, sympy.Expr],
    r: int,
    leaves: dict[sympy.Symbol, Interval],
) -> list[Interval]:
    """Enclosures of one candidate vector: ``numerator_ell/denominator`` on the
    basis, exact 0 elsewhere. Raises ``ZeroDivisionError`` when the
    denominator enclosure still contains 0 (caller refines and retries)."""
    d = evaluate_interval(denominator, leaves)
    out = [Interval.point(0)] * r
    for ell, poly in numerators.items():
        out[ell] = evaluate_interval(poly, leaves) / d
    return out


def _approximant(enclosure: Interval) -> Fraction:
    """The reported entry: simplest rational in the enclosure clipped to ≥ 0."""
    if enclosure.hi < 0:
        raise RuntimeError(
            "certified enclosure of a factor entry is entirely negative — the witness "
            "violates candidate nonnegativity, which indicates a backend bug"
        )
    return simplest_in(Interval(max(enclosure.lo, Fraction(0)), enclosure.hi))
