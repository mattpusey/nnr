"""Phase 4 driver tests: preprocessing, fast paths, search plumbing, end-to-end.

Layering (PLAN.md §6): the driver's combinatorics — guess enumeration,
early exit, audit records, unknown propagation — are pinned with a scripted
backend so no solver noise is involved; preprocessing and lifting are pure
and property-tested; then a small number of real end-to-end calls hit Z3.
The randomized oracle cross-validation corpus and the stress instances
(EDM, hexagon slack) live in ``test_decide_slow.py``.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from math import comb
from types import SimpleNamespace

import pytest
from hypothesis import given, settings

from nnr.backends import BackendUnknownError, Result, Verdict, Witness
from nnr.decide import decide, preprocess
from nnr.encoding import System
from nnr.linalg import Matrix, rank
from nnr.stability import validate_nmf
from tests.strategies import matrices, sparse_nonnegative_rationals


class ScriptedBackend:
    """A fake backend: records every guess, answers from a script.

    ``script`` maps a call ordinal to a ``Result``; unlisted calls are
    UNSAT. SAT witnesses are irrational-style (selections only, no rational
    point) so the driver's exact re-verification is legitimately skipped —
    a fabricated rational point would (correctly) make the driver raise.
    """

    def __init__(self, script: dict[int, Verdict] | None = None) -> None:
        self.script = script or {}
        self.calls: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = []
        self.timeouts: list[int | None] = []

    def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
        ordinal = len(self.calls)
        self.calls.append((system.s, system.t, system.row_set, system.col_set))
        self.timeouts.append(timeout_ms)
        if self.script.get(ordinal, Verdict.UNSAT) is Verdict.SAT:
            m, n = system.matrix.shape
            witness = Witness(
                column_selection=(system.column_bases[0],) * n,
                row_selection=(system.row_bases[0],) * m,
                a_values=None,
                w_values=None,
            )
            return Result(Verdict.SAT, witness)
        return Result(Verdict.UNSAT)


class ExplodingBackend:
    """Fails the test if the driver consults a solver at all."""

    def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
        raise AssertionError("fast path should have decided without the backend")


# --- preprocessing -------------------------------------------------------------------


def test_preprocess_drops_zeros_and_positive_scalings() -> None:
    matrix = Matrix(
        [
            [1, 2, 2, 0],
            [2, 4, 4, 0],  # 2 x row 0
            [0, 0, 0, 0],
            [1, 0, 0, 0],
        ]
    )
    pre = preprocess(matrix)
    assert pre.kept_cols == (0, 1)  # col 2 = col 1, col 3 = 0
    assert pre.kept_rows == (0, 3)
    assert pre.matrix == Matrix([[1, 2], [1, 0]])
    one = Fraction(1)
    assert pre.col_lift == ((0, one), (1, one), (1, one), None)
    assert pre.row_lift == ((0, one), (0, Fraction(2)), None, (1, one))


def test_preprocess_scaling_must_be_positive_and_exact() -> None:
    # (1, 2) vs (2, 1): same support, not proportional — both kept.
    matrix = Matrix([[1, 2], [2, 1]])
    pre = preprocess(matrix)
    assert pre.matrix == matrix


@settings(max_examples=60)
@given(matrices(0, 4, 0, 4, entries=sparse_nonnegative_rationals()))
def test_preprocess_is_reduced_and_lift_reconstructs(matrix: Matrix) -> None:
    pre = preprocess(matrix)
    reduced = pre.matrix
    # Reduced: no zero rows/columns, no positive-scaling duplicates —
    # rerunning the reduction is the cleanest statement of "fixed point".
    again = preprocess(reduced)
    assert again.matrix == reduced
    assert again.kept_rows == tuple(range(reduced.nrows))
    assert again.kept_cols == tuple(range(reduced.ncols))
    # rank₊-preservation is Phase-4-untestable directly, but rank must agree.
    assert rank(reduced) == rank(matrix)
    # The lift maps must reproduce the original from the trivial
    # factorization M_reduced = I @ M_reduced.
    if reduced.nrows:
        left, right = pre.lift(Matrix.identity(reduced.nrows), reduced)
        assert left @ right == matrix


# --- fast paths (never consult the backend) ------------------------------------------


def test_input_validation() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        decide(Matrix([[-1]]), 1, backend=ExplodingBackend())
    with pytest.raises(ValueError, match="nonnegative"):
        decide(Matrix([[1]]), -1, backend=ExplodingBackend())


def test_fast_path_zero_matrix() -> None:
    for r in (0, 1, 5):
        decision = decide(Matrix.zeros(3, 4), r, backend=ExplodingBackend())
        assert decision.answer and decision.reason == "zero-matrix"
        assert decision.records == () and decision.witness is None


def test_fast_path_trivial_inner_dimension() -> None:
    decision = decide(Matrix.identity(3), 3, backend=ExplodingBackend())
    assert decision.answer and decision.reason == "trivial-inner-dimension"
    # Preprocessing can unlock it: 5 columns, 2 distinct up to scaling.
    matrix = Matrix([[1, 2, 0, 1, 3], [0, 0, 1, 0, 0], [1, 2, 1, 1, 3]])
    decision = decide(matrix, 2, backend=ExplodingBackend())
    assert decision.answer and decision.reason == "trivial-inner-dimension"


def test_fast_path_rank_exceeds_r() -> None:
    decision = decide(Matrix.identity(4), 2, backend=ExplodingBackend())
    assert not decision.answer and decision.reason == "rank-exceeds-r"
    assert decision.records == ()
    # r = 0 with a nonzero matrix lands here too (rank ≥ 1 > 0).
    decision = decide(Matrix([[1, 1], [1, 1], [0, 1]]), 0, backend=ExplodingBackend())
    assert not decision.answer and decision.reason == "rank-exceeds-r"


def test_fast_path_rank_at_most_two() -> None:
    # 4 x 4, rank 2, no proportional rows/columns, r = 2 < min(m, n):
    # rank₊ = rank ≤ 2 (Cohen-Rothblum) — decided without a solver.
    left = Matrix([[1, 0], [0, 1], [1, 1], [1, 2]])
    right = Matrix([[1, 0, 1, 2], [0, 1, 1, 1]])
    decision = decide(left @ right, 2, backend=ExplodingBackend())
    assert decision.answer and decision.reason == "rank-at-most-2"


# --- search plumbing (scripted backend) ----------------------------------------------


def _rank3_4x4() -> Matrix:
    # Rank-3, 4 x 4, irreducible under preprocessing: the search at r = 3 is
    # forced to the simplicial corner s = t = 3 with C(4,3)² = 16 guesses.
    left = Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    right = Matrix([[1, 0, 0, 2], [0, 1, 0, 1], [0, 0, 1, 1]])
    matrix = left @ right
    assert rank(matrix) == 3 and preprocess(matrix).matrix == matrix
    return matrix


def test_search_exhausts_all_guesses_on_no() -> None:
    matrix = _rank3_4x4()
    backend = ScriptedBackend()  # every call UNSAT
    decision = decide(matrix, 3, backend=backend, timeout_ms=1234)
    assert not decision.answer and decision.reason == "search-exhausted"
    expected = [(3, 3, u, v) for u in combinations(range(4), 3) for v in combinations(range(4), 3)]
    assert backend.calls == expected  # full enumeration, in order
    assert len(decision.records) == comb(4, 3) ** 2
    assert all(record.verdict is Verdict.UNSAT for record in decision.records)
    assert set(backend.timeouts) == {1234}  # per-call budget is passed through


def test_search_stops_at_first_sat() -> None:
    matrix = _rank3_4x4()
    backend = ScriptedBackend(script={4: Verdict.SAT})
    decision = decide(matrix, 3, backend=backend)
    assert decision.answer and decision.reason == "search-sat"
    assert len(backend.calls) == 5  # early exit
    assert decision.records[-1].verdict is Verdict.SAT
    witness = decision.witness
    assert witness is not None
    assert (witness.s, witness.t, witness.row_set, witness.col_set) == backend.calls[4]
    assert witness.factors is None  # irrational-style witness: nothing to re-verify


def test_search_ranges_over_s_and_t(monkeypatch: pytest.MonkeyPatch) -> None:
    # rank 3 but r = 4 (and 5 x 6 so the trivial path does not fire):
    # s, t must range over {3, 4} independently. The 525 guesses make this
    # a pure enumeration test — building 525 real sympy systems for a
    # scripted backend would dominate the whole suite, so ``build_system``
    # is stubbed with a shape-only stand-in.
    left = Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 2, 3]])
    right = Matrix([[1, 0, 0, 2, 1, 5], [0, 1, 0, 1, 2, 1], [0, 0, 1, 1, 3, 1]])
    matrix = left @ right
    assert rank(matrix) == 3 and preprocess(matrix).matrix == matrix

    def fake_build_system(
        m: Matrix, r: int, s: int, t: int, row_set: object, col_set: object
    ) -> SimpleNamespace:
        assert m == matrix and r == 4
        return SimpleNamespace(s=s, t=t, row_set=row_set, col_set=col_set, matrix=m)

    monkeypatch.setattr("nnr.decide.build_system", fake_build_system)
    backend = ScriptedBackend()
    decision = decide(matrix, 4, backend=backend)
    assert not decision.answer
    expected_counts = {(s, t): comb(5, s) * comb(6, t) for s in (3, 4) for t in (3, 4)}
    actual_counts: dict[tuple[int, int], int] = {}
    for s, t, _, _ in backend.calls:
        actual_counts[s, t] = actual_counts.get((s, t), 0) + 1
    assert actual_counts == expected_counts
    assert len(decision.records) == sum(expected_counts.values())


def test_unknown_propagates_with_guess_context() -> None:
    class GivesUp:
        def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
            raise BackendUnknownError("synthetic timeout")

    with pytest.raises(BackendUnknownError, match=r"undecided at guess s=3, t=3, U=\(0, 1, 2\)"):
        decide(_rank3_4x4(), 3, backend=GivesUp())


# --- end-to-end through Z3 (small enough for the fast suite) --------------------------


def test_end_to_end_yes_with_certified_factors() -> None:
    # M2 milestone (PLAN.md §9): a nontrivial YES from the 2r²-variable
    # encoding, exact factors recovered from the witness and lifted back.
    # Sub-second normally; the budget only exists so a solver regression
    # fails loudly instead of hanging the suite.
    matrix = _rank3_4x4()
    decision = decide(matrix, 3, timeout_ms=300_000)
    assert decision.answer and decision.reason == "search-sat"
    witness = decision.witness
    assert witness is not None
    if witness.factors is not None:  # rational model: certified end-to-end
        left, right = witness.factors
        validate_nmf(decision.preprocessed.matrix, left, right)
        lifted_left, lifted_right = decision.preprocessed.lift(left, right)
        validate_nmf(matrix, lifted_left, lifted_right)


def test_end_to_end_yes_survives_preprocessing() -> None:
    # Same instance dressed up with zero/duplicate rows and columns: the
    # reduction must strip them and the verdict must not change.
    core = _rank3_4x4()
    zero = Fraction(0)
    rows = [list(core.row(0)), [zero] * 4]
    rows += [list(core.row(j)) for j in range(1, 4)]
    rows.append([2 * x for x in core.row(2)])
    dressed = Matrix([[*row, zero, row[1]] for row in rows])
    decision = decide(dressed, 3, timeout_ms=300_000)
    assert decision.answer and decision.reason == "search-sat"
    assert decision.preprocessed.matrix == core
