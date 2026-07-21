"""Phase 5 rank-search tests: rank₊ by ascending decision probes.

The search's own logic (start at rank(M), stop at the first YES, keep the
audit trail) is pinned with fast paths and a scripted backend — no solver;
one end-to-end run through Z3 establishes the M3 milestone value
rank₊ = 3 on the Phase 4 YES instance and feeds its witness to recovery.
"""

from __future__ import annotations

import pytest

from nnr.backends.base import BackendUnknownError, Result, Verdict
from nnr.decide import preprocess
from nnr.encoding import System
from nnr.linalg import Matrix, rank
from nnr.ranksearch import RankResult, nonnegative_rank
from nnr.recover import recover


class ExplodingBackend:
    """Fails the test if the search consults a solver at all."""

    def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
        raise AssertionError("this rank search must resolve by fast paths alone")


class UnsatBackend:
    """Answers UNSAT to everything, counting calls (forces the search up)."""

    def __init__(self) -> None:
        self.calls = 0

    def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
        self.calls += 1
        return Result(Verdict.UNSAT)


def _rank3_4x4() -> Matrix:
    left = Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    right = Matrix([[1, 0, 0, 2], [0, 1, 0, 1], [0, 0, 1, 1]])
    return left @ right


def test_zero_matrix_has_rank_zero() -> None:
    result = nonnegative_rank(Matrix.zeros(3, 4), backend=ExplodingBackend())
    assert result.value == 0
    assert [d.reason for d in result.decisions] == ["zero-matrix"]


def test_identity_needs_no_solver() -> None:
    # rank(I_3) = 3 = min(m, n): the first probe is already the trivial YES.
    result = nonnegative_rank(Matrix.identity(3), backend=ExplodingBackend())
    assert result.value == 3
    assert [d.reason for d in result.decisions] == ["trivial-inner-dimension"]


def test_rank_one_and_two_fast_paths() -> None:
    rank1 = Matrix([[1, 2], [2, 4], [3, 6]])  # every column a scaling: reduces to 1x1
    result = nonnegative_rank(rank1, backend=ExplodingBackend())
    assert result.value == 1

    left = Matrix([[1, 0], [0, 1], [1, 1], [2, 1]])
    right = Matrix([[1, 0, 1, 2, 3], [0, 1, 1, 1, 1]])
    result = nonnegative_rank(left @ right, backend=ExplodingBackend())
    assert result.value == 2
    assert result.decision.reason == "rank-at-most-2"


def test_search_walks_r_ascending_with_audit_trail() -> None:
    # With a backend that denies everything, the rank-3 4x4 instance is NO
    # at r = 3 (16 exhausted guesses) and terminates at the solver-free
    # trivial YES r = 4 = min(m, n). The value is the scripted backend's
    # fiction, but the plumbing — ascending r, full trail, YES last — is
    # exactly what a real search does.
    matrix = _rank3_4x4()
    assert rank(matrix) == 3 and preprocess(matrix).matrix == matrix
    backend = UnsatBackend()
    result = nonnegative_rank(matrix, backend=backend, timeout_ms=1234)
    assert result.value == 4
    assert [d.r for d in result.decisions] == [3, 4]
    assert [d.answer for d in result.decisions] == [False, True]
    assert result.decisions[0].reason == "search-exhausted"
    assert result.decision.reason == "trivial-inner-dimension"
    assert backend.calls == len(result.decisions[0].records) == 16


def test_unknown_propagates() -> None:
    class GivesUp:
        def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
            raise BackendUnknownError("synthetic timeout")

    with pytest.raises(BackendUnknownError, match="undecided at guess"):
        nonnegative_rank(_rank3_4x4(), backend=GivesUp())


def test_rejects_negative_matrices() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        nonnegative_rank(Matrix([[1, -1]]))


def test_rank_result_invariants() -> None:
    matrix = Matrix.identity(2)
    yes = nonnegative_rank(matrix, backend=ExplodingBackend()).decision
    with pytest.raises(ValueError, match="YES decision"):
        RankResult(value=3, decisions=(yes,))  # value disagrees with the decision's r
    with pytest.raises(ValueError, match="YES decision"):
        RankResult(value=2, decisions=())


def test_end_to_end_rank_three_with_recovery() -> None:
    # M3 milestone (PLAN.md §9): rank₊ computed exactly through the solver,
    # witness handed to recovery, factors independently verified. The r = 3
    # probe is the same sub-second SAT call as the Phase 4 end-to-end test;
    # the budget exists so a solver regression fails instead of hanging.
    matrix = _rank3_4x4()
    result = nonnegative_rank(matrix, timeout_ms=300_000)
    assert result.value == 3
    assert [d.r for d in result.decisions] == [3]
    factors = recover(matrix, result.decision)
    assert factors.inner_dimension == 3
    if factors.exact:
        assert factors.left @ factors.right == matrix
