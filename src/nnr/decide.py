"""The full decision procedure: ``rank₊(M) ≤ r``? (PLAN.md §4, paper-notes §10.)

Phase 4 driver. Pipeline:

1. **Preprocessing** (rank₊-preserving, justifications in paper-notes §10):
   drop zero rows/columns; drop rows/columns that are positive scalings of
   an earlier one. ``Preprocessed`` records enough to lift factors of the
   reduced matrix back to the original (used by tests now, Phase 5 later).
2. **Fast paths:** empty reduction (M = 0) → YES; ``r ≥ min(m, n)`` → YES
   (trivial factorization); ``rank(M) > r`` → NO (rank ≤ rank₊);
   ``rank(M) ≤ 2`` → YES (rank₊ = rank there, Cohen-Rothblum folklore).
3. **Search:** enumerate guesses ``s, t ∈ [rank(M), r]``, ``U ∈ C([m], s)``,
   ``V ∈ C([n], t)``; each take-2 system (Phase 3) goes to the ∃R backend
   (Phase 4). One SAT ⇒ YES (soundness holds for *every* guess, §9); NO
   requires exhausting them all, so every verdict is recorded — the audit
   log is the only NO artifact (no succinct certificate exists, §12).

Exactness discipline: a SAT witness with a rational model point is
re-verified *outside the solver* — the point is evaluated exactly (Phase 3
``evaluate``), the selected assignment re-checked, and the reconstructed
factors validated against the reduced matrix — so a YES from the search is
certified end-to-end whenever the model is rational. Irrational algebraic
models are certified inside the backend and carry their exact algebraic
point in the witness; ``recover.py`` (Phase 5) turns that into certified
δ-approximate factors.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from nnr.backends.base import Backend, BackendUnknownError, Verdict, Witness
from nnr.backends.z3_nlsat import Z3NlsatBackend
from nnr.encoding import Subset, build_system, evaluate
from nnr.linalg import Matrix, Vector, rank, size_k_subsets
from nnr.stability import validate_nmf

__all__ = [
    "Decision",
    "GuessRecord",
    "Preprocessed",
    "Reason",
    "SearchWitness",
    "decide",
    "preprocess",
]

logger = logging.getLogger(__name__)

# How the answer was reached. The first four are solver-free fast paths;
# "search-sat" / "search-exhausted" mean the (s, t, U, V) loop ran.
Reason = Literal[
    "zero-matrix",
    "trivial-inner-dimension",
    "rank-exceeds-r",
    "rank-at-most-2",
    "search-sat",
    "search-exhausted",
]

# For each original row/column: None if it was zero, else (position of its
# representative in the reduced matrix, the positive scale alpha relating them).
Lift = tuple[tuple[int, Fraction] | None, ...]


@dataclass(frozen=True)
class Preprocessed:
    """The rank₊-preserving reduction of an input matrix, with lift data.

    ``matrix`` keeps the first representative of every positive-scaling
    class of nonzero columns, then of nonzero rows (one pass each suffices:
    a dropped row is a positive multiple of a kept one, so two columns
    proportional on the kept rows are proportional everywhere, and
    symmetrically — the classes do not change under the other reduction).
    ``row_lift[j] = (p, alpha)`` means original row ``j`` is ``alpha x`` reduced row
    ``p`` (on kept columns); ``None`` means row ``j`` was zero. Same for
    ``col_lift`` with columns.
    """

    matrix: Matrix
    kept_rows: tuple[int, ...]
    kept_cols: tuple[int, ...]
    row_lift: Lift
    col_lift: Lift

    def lift(self, left: Matrix, right: Matrix) -> tuple[Matrix, Matrix]:
        """Factors of the reduced matrix → factors of the original matrix.

        If ``left @ right == self.matrix`` with both nonnegative, the lifted
        pair is an NMF of the original: a dropped row ``j = alpha x`` kept row
        ``p`` gets ``A^j = alpha A^p`` (zero rows get zero), and symmetrically
        for columns of ``W`` — positive scalings preserve nonnegativity and
        the product reproduces every dropped entry.
        """
        if left.nrows != self.matrix.nrows or right.ncols != self.matrix.ncols:
            raise ValueError(
                f"factors {left.shape} @ {right.shape} do not fit reduced {self.matrix.shape}"
            )
        r = left.ncols
        zero_row = (Fraction(0),) * r
        lifted_left = Matrix(
            (
                zero_row if entry is None else tuple(entry[1] * x for x in left.row(entry[0]))
                for entry in self.row_lift
            ),
            ncols=r,
        )
        lifted_right = Matrix.from_cols(
            (
                zero_row if entry is None else tuple(entry[1] * x for x in right.col(entry[0]))
                for entry in self.col_lift
            ),
            nrows=r,
        )
        return lifted_left, lifted_right


@dataclass(frozen=True)
class GuessRecord:
    """One solver call of the search: the guess and its definitive verdict."""

    s: int
    t: int
    row_set: Subset
    col_set: Subset
    verdict: Verdict


@dataclass(frozen=True)
class SearchWitness:
    """The SAT guess that ended a search, with its backend witness.

    ``factors`` is the exactly re-verified NMF of the *reduced* matrix when
    the model point was rational (``Preprocessed.lift`` maps it to the
    original), ``None`` for irrational algebraic models — ``recover.py``
    turns those into certified δ-approximate factors from the witness's
    exact algebraic point.
    """

    s: int
    t: int
    row_set: Subset
    col_set: Subset
    witness: Witness
    factors: tuple[Matrix, Matrix] | None


@dataclass(frozen=True)
class Decision:
    """The verdict plus the full audit trail of how it was reached."""

    answer: bool
    reason: Reason
    r: int
    preprocessed: Preprocessed
    records: tuple[GuessRecord, ...]
    witness: SearchWitness | None


def _proportion(vector: Vector, base: Vector) -> Fraction | None:
    """The alpha > 0 with ``vector == alpha x base``, or ``None`` if there is none."""
    support = {i for i, x in enumerate(vector) if x != 0}
    if support != {i for i, x in enumerate(base) if x != 0} or not support:
        return None
    pivot = min(support)
    alpha = vector[pivot] / base[pivot]
    if alpha <= 0 or any(vector[i] != alpha * base[i] for i in support):
        return None
    return alpha


def _reduce(vectors: Sequence[Vector]) -> tuple[tuple[int, ...], Lift]:
    """First representatives of positive-scaling classes, plus the lift map."""
    kept: list[int] = []
    lift: list[tuple[int, Fraction] | None] = []
    for index, vector in enumerate(vectors):
        if all(x == 0 for x in vector):
            lift.append(None)
            continue
        entry = next(
            (
                (position, alpha)
                for position, kept_index in enumerate(kept)
                if (alpha := _proportion(vector, vectors[kept_index])) is not None
            ),
            None,
        )
        if entry is None:
            entry = (len(kept), Fraction(1))
            kept.append(index)
        lift.append(entry)
    return tuple(kept), tuple(lift)


def preprocess(matrix: Matrix) -> Preprocessed:
    """Drop zero and positively-scaled-duplicate columns, then rows.

    Both reductions preserve rank₊ (paper-notes §10): a dropped column
    needs only ``Wᵢ = alphaW_k`` (or ``Wᵢ = 0``) to be re-added, symmetrically
    for rows. Row classes are computed on the kept columns, which is the
    same as on all columns (see ``Preprocessed``).
    """
    kept_cols, col_lift = _reduce([matrix.col(j) for j in range(matrix.ncols)])
    col_reduced = matrix.submatrix(cols=kept_cols)
    kept_rows, row_lift = _reduce(list(col_reduced.entries))
    return Preprocessed(
        matrix=col_reduced.submatrix(rows=kept_rows),
        kept_rows=kept_rows,
        kept_cols=kept_cols,
        row_lift=row_lift,
        col_lift=col_lift,
    )


def _verified_factors(
    system_matrix: Matrix,
    r: int,
    s: int,
    t: int,
    row_set: Subset,
    col_set: Subset,
    witness: Witness,
) -> tuple[Matrix, Matrix] | None:
    """Exact, solver-independent re-verification of a rational SAT witness.

    Evaluates the witness point through the Phase 3 machinery, re-checks the
    selected assignment against constraints 2-4 of §9, reconstructs the
    factors and validates ``A ≥ 0, W ≥ 0, AW = M``. Any failure is a bug in
    the backend or the encoding — never a property of the instance — so it
    raises instead of returning a verdict.
    """
    if witness.a_values is None or witness.w_values is None:
        return None
    system = build_system(system_matrix, r, s, t, row_set, col_set)
    valuation = evaluate(system, witness.a_values, witness.w_values)
    if not valuation.holds(list(witness.column_selection), list(witness.row_selection)):
        raise RuntimeError(
            "backend model does not satisfy the system exactly — backend or encoding bug"
        )
    left, right = valuation.reconstruct(list(witness.column_selection), list(witness.row_selection))
    validate_nmf(system_matrix, left, right)
    return left, right


def decide(
    matrix: Matrix,
    r: int,
    *,
    backend: Backend | None = None,
    timeout_ms: int | None = None,
) -> Decision:
    """Decide ``rank₊(matrix) ≤ r`` exactly (Theorem 2.16 / paper-notes §10).

    ``backend`` defaults to a fresh ``Z3NlsatBackend``. ``timeout_ms``
    bounds each individual backend call; if any call gives up the whole
    decision is undecided and ``BackendUnknownError`` propagates (annotated
    with the offending guess) — a NO must exhaust every guess with a
    definitive UNSAT, and an early SAT never needs the budget.
    """
    if r < 0:
        raise ValueError(f"inner dimension must be nonnegative, got {r}")
    if not matrix.is_nonnegative():
        raise ValueError("rank₊ is defined for nonnegative matrices only")
    if backend is None:
        backend = Z3NlsatBackend()

    pre = preprocess(matrix)
    m, n = pre.matrix.shape

    def fast(answer: bool, reason: Reason) -> Decision:
        logger.info(
            "decide(%s, r=%d): %s by fast path %r (reduced shape %s)",
            matrix.shape,
            r,
            "YES" if answer else "NO",
            reason,
            pre.matrix.shape,
        )
        return Decision(answer, reason, r, pre, records=(), witness=None)

    if m == 0 or n == 0:  # every entry of the input was zero
        return fast(True, "zero-matrix")
    if r >= min(m, n):  # e.g. n ≤ r: A = M zero-padded, W = [I_n; 0]
        return fast(True, "trivial-inner-dimension")
    rho = rank(pre.matrix)
    if rho > r:  # rank ≤ rank₊
        return fast(False, "rank-exceeds-r")
    if rho <= 2:  # rank₊ = rank for rank ≤ 2 (paper-notes §10)
        return fast(True, "rank-at-most-2")

    # Search. Here 3 ≤ rho ≤ r < min(m, n), so s, t range over [rho, r] —
    # rank(M) ≤ min(rank A, rank W) prunes below, r caps above (≤ m, n too).
    records: list[GuessRecord] = []
    for s in range(rho, r + 1):
        for t in range(rho, r + 1):
            for row_set in size_k_subsets(m, s):
                for col_set in size_k_subsets(n, t):
                    system = build_system(pre.matrix, r, s, t, row_set, col_set)
                    try:
                        result = backend.decide(system, timeout_ms=timeout_ms)
                    except BackendUnknownError as exc:
                        raise BackendUnknownError(
                            f"undecided at guess s={s}, t={t}, U={row_set}, V={col_set} "
                            f"(after {len(records)} definitive calls): {exc}"
                        ) from exc
                    records.append(GuessRecord(s, t, row_set, col_set, result.verdict))
                    logger.debug(
                        "guess s=%d t=%d U=%s V=%s: %s",
                        s,
                        t,
                        row_set,
                        col_set,
                        result.verdict.value,
                    )
                    if result.verdict is Verdict.SAT:
                        assert result.witness is not None
                        factors = _verified_factors(
                            pre.matrix, r, s, t, row_set, col_set, result.witness
                        )
                        logger.info(
                            "decide(%s, r=%d): YES at guess s=%d t=%d U=%s V=%s "
                            "(%d calls, witness %sverified exactly)",
                            matrix.shape,
                            r,
                            s,
                            t,
                            row_set,
                            col_set,
                            len(records),
                            "" if factors is not None else "not ",
                        )
                        return Decision(
                            answer=True,
                            reason="search-sat",
                            r=r,
                            preprocessed=pre,
                            records=tuple(records),
                            witness=SearchWitness(s, t, row_set, col_set, result.witness, factors),
                        )
    logger.info(
        "decide(%s, r=%d): NO — exhausted %d guesses, all UNSAT",
        matrix.shape,
        r,
        len(records),
    )
    return Decision(
        answer=False,
        reason="search-exhausted",
        r=r,
        preprocessed=pre,
        records=tuple(records),
        witness=None,
    )
