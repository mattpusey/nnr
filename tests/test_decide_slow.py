"""Phase 4 solver-heavy tests: oracle cross-validation and stress instances.

Everything here is marked ``slow`` (nightly / workflow-dispatch CI job).
The corpus tests are the Phase 4 exit criterion — ``decide`` must agree
with the independently-encoded Cohen-Rothblum oracle on every instance.
The nontrivial-NO milestone is the 4x4 cyclic matrix (rank 3, rank₊ 4 by
the rectangle-cover bound), whose sparse take-2 systems Z3 refutes; the
4x4 linear EDM and the regular-hexagon slack matrix are stress instances
explicitly allowed to time out (PLAN.md §5/§7) — Z3 nlsat degrades on
dense UNSAT systems past ~18 variables, so an unknown skips, never fails.
"""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from nnr import baseline
from nnr.backends import BackendUnknownError
from nnr.baseline import BaselineUnknownError
from nnr.decide import decide
from nnr.linalg import Matrix, rank
from nnr.ranksearch import nonnegative_rank
from nnr.recover import recover

pytestmark = pytest.mark.slow

# Per-solver-call budget: enough for every instance expected to finish, so
# a skip means a real solver regression, not noise.
CALL_TIMEOUT_MS = 120_000


def cyclic4() -> Matrix:
    """``I + P`` for the 4-cycle permutation ``P``: rank 3, rank₊ = 4.

    rank: the circulant eigenvalues are ``1 + i^k``, zero exactly at
    ``k = 2``. rank₊: the support is the cyclic band whose maximal all-ones
    submatrices have 2 entries, so covering the 8 ones needs 4 rectangles —
    boolean rank 4 — and rank₊ is at least the boolean rank (a nonnegative
    rank-1 term has combinatorial-rectangle support inside the support of
    the sum; no cancellation). Pinned against the baseline oracle in the
    corpus test below.
    """
    matrix = Matrix([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]])
    assert rank(matrix) == 3
    return matrix


def edm4() -> Matrix:
    """The 4x4 linear EDM ``M_ij = (i-j)²``: rank 3, rank₊ 4 (pinned by the
    Phase 2 baseline suite). The canonical rank < rank₊ gap at this size —
    and a dense system that today exceeds nlsat's UNSAT reach.
    """
    return Matrix([[(i - j) ** 2 for j in range(4)] for i in range(4)])


def hexagon_slack() -> Matrix:
    """Slack matrix of a regular hexagon: 6x6, rank 3, rank₊ = 5.

    Vertices ``(2, 0), (1, 3), (-1, 3), (-2, 0), (-1, -3), (1, -3)`` — the
    regular hexagon with the y-axis rescaled, which changes slacks only by
    positive per-facet factors, hence not rank₊. Facet ``k`` runs from
    vertex ``k`` to ``k + 1``; entries are the (integer) slacks.
    """
    vertices = [(2, 0), (1, 3), (-1, 3), (-2, 0), (-1, -3), (1, -3)]
    rows = []
    for k in range(6):
        (x1, y1), (x2, y2) = vertices[k], vertices[(k + 1) % 6]
        a, b = y2 - y1, x1 - x2
        c = a * x1 + b * y1
        rows.append([c - (a * x + b * y) for (x, y) in vertices])
    matrix = Matrix(rows)
    assert matrix.is_nonnegative() and rank(matrix) == 3
    return matrix


def _cross_validate(matrix: Matrix, r: int) -> None:
    try:
        expected = baseline.decide(matrix, r, timeout_ms=CALL_TIMEOUT_MS)
    except BaselineUnknownError:  # pragma: no cover - depends on solver mood
        pytest.skip("baseline oracle timed out")
    try:
        decision = decide(matrix, r, timeout_ms=CALL_TIMEOUT_MS)
    except BackendUnknownError:  # pragma: no cover - depends on solver mood
        pytest.skip("take-2 backend timed out")
    assert decision.answer == expected, (
        f"decide disagrees with the Cohen-Rothblum oracle on r={r}, M={matrix!r}: "
        f"decide={decision.answer} ({decision.reason}), oracle={expected}"
    )
    if decision.answer:
        # Phase 5 exit criterion (PLAN.md §5): recovered factors re-verified
        # for every YES in the corpus. Exact recoveries are validated inside
        # recover (A >= 0, W >= 0, AW = M over the rationals); δ-approximate
        # ones (irrational witness points) must meet their residual bound.
        factors = recover(matrix, decision)
        if factors.exact:
            assert factors.left @ factors.right == matrix
        else:  # pragma: no cover - nlsat has only produced rational models so far
            assert factors.residual_norm <= Fraction(1, 10**3)


def _random_rank3_product(rng: random.Random) -> Matrix:
    """A 4x4 product of nonnegative 4x3 by 3x4 factors with rank exactly 3.

    A YES instance at r = 3 that reaches the search whenever preprocessing
    keeps it 4x4; rank misses are simply redrawn.
    """
    while True:
        left = Matrix([[rng.randint(0, 3) for _ in range(3)] for _ in range(4)])
        right = Matrix([[rng.randint(0, 3) for _ in range(4)] for _ in range(3)])
        product = left @ right
        if rank(product) == 3:
            return product


def test_corpus_yes_instances_agree_with_oracle() -> None:
    # Seeded, not hypothesis-driven: each case costs solver calls on both
    # sides, so the corpus is fixed and reproducible (PLAN.md §6 layering).
    rng = random.Random(20260702)
    for _ in range(5):
        _cross_validate(_random_rank3_product(rng), 3)


def test_corpus_no_instances_agree_with_oracle() -> None:
    # rank₊ is invariant under positive diagonal scaling and permutations
    # (transform any NMF by the same operations), so dressed-up cyclic
    # matrices stay rank-3 / rank₊-4: genuine NOs that reach the search.
    base = cyclic4()
    _cross_validate(base, 3)
    scaled = Matrix(
        [[base[i, j] * Fraction(i + 1, 2) * Fraction(3, j + 2) for j in range(4)] for i in range(4)]
    )
    permuted = scaled.submatrix(rows=(2, 0, 3, 1), cols=(1, 3, 0, 2))
    _cross_validate(permuted, 3)


def test_cyclic_no_at_r3_exhausts_simplicial_search() -> None:
    # The PLAN.md Phase 4 exit criterion's nontrivial NO: rho = r = 3 forces
    # s = t = 3, and all C(4,3)² = 16 simplicial systems come back UNSAT.
    decision = decide(cyclic4(), 3, timeout_ms=CALL_TIMEOUT_MS)
    assert not decision.answer
    assert decision.reason == "search-exhausted"
    assert len(decision.records) == 16
    assert {(record.s, record.t) for record in decision.records} == {(3, 3)}


def test_cyclic_yes_at_r4_is_trivial() -> None:
    # r = 4 = min(m, n): the trivial factorization fast path, no solver.
    decision = decide(cyclic4(), 4)
    assert decision.answer and decision.reason == "trivial-inner-dimension"


def test_cyclic_rank_plus_computed_with_certified_factors() -> None:
    # Phase 5 end-to-end on a genuine rank < rank₊ gap: the search proves
    # NO at r = 3 (16 UNSAT calls) and lands on the trivial YES at r = 4,
    # so rank₊(cyclic4) = 4 is *computed*, not assumed; recovery then hands
    # back exact verified factors from the YES decision.
    matrix = cyclic4()
    try:
        result = nonnegative_rank(matrix, timeout_ms=CALL_TIMEOUT_MS)
    except BackendUnknownError as exc:  # pragma: no cover - depends on solver mood
        pytest.skip(f"cyclic rank search timed out: {exc}")
    assert result.value == 4
    assert [decision.r for decision in result.decisions] == [3, 4]
    assert result.decisions[0].reason == "search-exhausted"
    factors = recover(matrix, result.decision)
    assert factors.exact and factors.left @ factors.right == matrix


def test_edm_no_at_r3_stress() -> None:
    # Dense UNSAT stress, allowed to time out (PLAN.md §5): every guess is
    # a genuine UNSAT (rank₊ = 4, pinned by the Phase 2 baseline suite),
    # but nlsat has yet to prove one within budget on current Z3.
    try:
        decision = decide(edm4(), 3, timeout_ms=CALL_TIMEOUT_MS)
    except BackendUnknownError as exc:  # pragma: no cover - expected today
        pytest.skip(f"EDM r=3 beyond current solver limits: {exc}")
    assert not decision.answer  # pragma: no cover - reached only if Z3 gets through
    assert decision.reason == "search-exhausted"  # pragma: no cover


def test_hexagon_slack_no_at_r4_stress() -> None:
    # rank₊(hexagon) = 5 (Fiorini et al.), so r = 4 is a NO — but it needs
    # (C(6,3) + C(6,4))² = 1225 UNSAT calls on systems of up to 32 real
    # variables: documented as allowed to time out (PLAN.md §5/§7).
    try:
        decision = decide(hexagon_slack(), 4, timeout_ms=10_000)
    except BackendUnknownError as exc:  # pragma: no cover - expected today
        pytest.skip(f"hexagon r=4 beyond current solver limits: {exc}")
    assert not decision.answer  # pragma: no cover - reached only if Z3 gets through


def test_hexagon_slack_yes_at_r5_stress() -> None:
    # rank₊(hexagon) = 5: SAT exists somewhere in the r = 5 search; whether
    # nlsat finds it before the budget is version-dependent — skip on
    # unknown, but never accept a NO.
    try:
        decision = decide(hexagon_slack(), 5, timeout_ms=10_000)
    except BackendUnknownError as exc:  # pragma: no cover - expected today
        pytest.skip(f"hexagon r=5 beyond current solver limits: {exc}")
    assert decision.answer  # pragma: no cover - reached only if Z3 gets through
