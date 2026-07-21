"""Backend-neutral ∃R interface: ``decide(system) -> SAT(witness) | UNSAT``.

Phase 4 (PLAN.md §5). A backend decides nonemptiness of the semialgebraic
set described by one take-2 ``System`` (paper-notes §§8-9): real values for
``system.variables`` and Booleans for the selectors satisfying the at-least-
one clauses and guarded implications. Backends must be *complete* decision
procedures for ∃R — a SAT/UNSAT answer is definitive; anything less (a
timeout, a resource limit, an incomplete heuristic giving up) must raise
``BackendUnknownError`` rather than guess, because the driver turns UNSAT
answers into NO verdicts by exhaustion and a single unsound UNSAT would
produce a wrong NO.

The witness format is deliberately minimal: the selected bases (one per
column/row — a model may set several selectors true; any selected one is a
valid choice, paper-notes §9 soundness) plus the exact model point
``(A^U, W_V)`` in two forms: rational ``Matrix`` blocks when every real in
the model is rational (the fast path the driver re-verifies immediately),
and — Phase 5 — coordinate grids mixing ``Fraction`` with exact
``AlgebraicReal`` values that ``recover.py`` turns into certified
δ-approximate factors when the model is irrational. The backend certifies
its own model internally either way.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Protocol, runtime_checkable

from nnr.algebraic import AlgebraicReal
from nnr.encoding import Subset, System
from nnr.linalg import Matrix

__all__ = [
    "Backend",
    "BackendUnknownError",
    "ModelValue",
    "PointGrid",
    "Result",
    "Verdict",
    "Witness",
]

# One exact coordinate of a model point: a rational, or a real algebraic
# number in the backend-neutral representation of ``nnr.algebraic``.
ModelValue = Fraction | AlgebraicReal

# A rectangular grid of exact model coordinates (rows of equal length).
PointGrid = tuple[tuple[ModelValue, ...], ...]


class BackendUnknownError(RuntimeError):
    """The backend gave up (timeout/resource limit) — the system is undecided.

    Never a verdict: callers must treat this as "try again with more budget",
    not as UNSAT. The driver propagates it (a NO requires every call in the
    exhaustive search to be a definitive UNSAT).
    """


class Verdict(Enum):
    SAT = "sat"
    UNSAT = "unsat"


@dataclass(frozen=True)
class Witness:
    """A satisfying assignment, reduced to what soundness (§9) consumes.

    ``column_selection[i]`` / ``row_selection[j]`` is one basis whose selector
    is true in the model for column ``i`` / row ``j`` (constraint 1 guarantees
    at least one exists; when several are true any fixed choice satisfies the
    same implications, so backends pick the lex-first true one for
    determinism). ``a_values``/``w_values`` are the model's ``A^U`` (sxr) and
    ``W_V`` (rxt) as exact rationals, or ``None`` if the model contains an
    irrational algebraic number. ``a_point``/``w_point`` are the same blocks
    as grids of exact coordinates (``Fraction`` or ``AlgebraicReal``),
    populated regardless of rationality — the input to Phase 5's certified
    δ-approximate factor recovery; ``None`` only for witnesses predating the
    field (e.g. synthetic test backends), which then support no recovery.
    """

    column_selection: tuple[Subset, ...]
    row_selection: tuple[Subset, ...]
    a_values: Matrix | None
    w_values: Matrix | None
    a_point: PointGrid | None = None
    w_point: PointGrid | None = None

    @property
    def is_rational(self) -> bool:
        """Whether the model point was extracted exactly (both blocks rational)."""
        return self.a_values is not None and self.w_values is not None


@dataclass(frozen=True)
class Result:
    """A definitive verdict; ``witness`` is present exactly when SAT."""

    verdict: Verdict
    witness: Witness | None = None

    def __post_init__(self) -> None:
        if (self.verdict is Verdict.SAT) != (self.witness is not None):
            raise ValueError(f"witness must accompany SAT and only SAT, got {self}")


@runtime_checkable
class Backend(Protocol):
    """A complete ∃R decision procedure for take-2 systems."""

    def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
        """Decide nonemptiness; raise ``BackendUnknownError`` if undecided."""
        ...
