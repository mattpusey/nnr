"""Exact computation of ``rank₊(M)`` by searching the decision procedure.

Phase 5 (PLAN.md §5). "rank₊(M) ≤ r" is monotone in ``r``, bounded below by
``rank(M)`` and above by ``min(m, n)`` of the *reduced* matrix (preprocessing
preserves rank₊, paper-notes §10, and every nonnegative matrix trivially
factors through its smaller dimension). ``nonnegative_rank`` therefore walks
``r`` upward from ``rank(M)`` and returns at the first YES — which by
monotonicity and the exactness of ``decide`` *is* ``rank₊(M)``, with the NO
decisions below it as the certificate trail.

Ascending rather than binary search: every probe below the answer is a NO,
whose audit log the caller wants anyway (a NO has no succinct certificate,
paper-notes §12), the range is tiny at this project's scale, and NOs are the
expensive calls — a binary search would trade some of the cheap YES probes
for extra expensive NO probes on average, not fewer solver calls where it
hurts. The terminal probe at ``r = min(m, n)`` is a solver-free fast path,
so the loop always terminates without touching the backend at the boundary.

Undecidedness is not absorbed: if any probe's backend gives up within its
budget, ``BackendUnknownError`` propagates and no rank is reported —
``rank₊`` is exact or absent, never a guess.
"""

from __future__ import annotations

from dataclasses import dataclass

from nnr.backends.base import Backend
from nnr.decide import Decision, decide, preprocess
from nnr.linalg import Matrix, rank

__all__ = ["RankResult", "nonnegative_rank"]


@dataclass(frozen=True)
class RankResult:
    """``rank₊`` plus the full audit trail that established it.

    ``decisions`` holds one ``Decision`` per probed ``r`` in ascending
    order: all NO except the last, which is the YES at ``r = value`` (its
    witness feeds ``recover``). The NO prefix is the only certificate a
    lower bound on rank₊ admits (paper-notes §12).
    """

    value: int
    decisions: tuple[Decision, ...]

    def __post_init__(self) -> None:
        if not self.decisions or not self.decisions[-1].answer:
            raise ValueError("a RankResult must end with the YES decision at r = value")
        if self.decisions[-1].r != self.value:
            raise ValueError(f"value {self.value} disagrees with the YES decision")

    @property
    def decision(self) -> Decision:
        """The YES decision at ``r = value`` (input to ``recover``)."""
        return self.decisions[-1]


def nonnegative_rank(
    matrix: Matrix,
    *,
    backend: Backend | None = None,
    timeout_ms: int | None = None,
) -> RankResult:
    """Compute ``rank₊(matrix)`` exactly (Theorem 1.1's other interface).

    ``backend`` and ``timeout_ms`` are passed through to every ``decide``
    probe (``timeout_ms`` bounds each individual solver call, not the whole
    search). Raises ``BackendUnknownError`` if a probe is undecided.
    """
    if not matrix.is_nonnegative():
        raise ValueError("rank₊ is defined for nonnegative matrices only")
    reduced = preprocess(matrix).matrix
    decisions: list[Decision] = []
    for r in range(rank(reduced), min(reduced.shape) + 1):
        decision = decide(matrix, r, backend=backend, timeout_ms=timeout_ms)
        decisions.append(decision)
        if decision.answer:
            return RankResult(value=r, decisions=tuple(decisions))
    raise RuntimeError(  # decide(M, min(reduced shape)) is a trivial YES
        "the search exhausted its range without a YES — this is a bug in decide"
    )
