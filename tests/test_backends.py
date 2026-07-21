"""Phase 4 backend tests: the Z3 nlsat adapter on hand-checkable systems.

The translation layer is the only place a Phase 3 system can be distorted
on its way to a solver, so these tests pin its verdicts to instances whose
SAT/UNSAT status is provable by hand, and pin the witness format (selected
bases, exact rational model points) against the Phase 3 evaluation
machinery — the same cross-check ``decide`` performs on every search YES.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import z3

from nnr.algebraic import AlgebraicReal
from nnr.backends import BackendUnknownError, Result, Verdict, Witness, Z3NlsatBackend
from nnr.encoding import build_system, evaluate
from nnr.linalg import Matrix
from nnr.stability import validate_nmf


def test_result_invariant() -> None:
    with pytest.raises(ValueError, match="witness"):
        Result(Verdict.SAT)
    witness = Witness((), (), None, None)
    with pytest.raises(ValueError, match="witness"):
        Result(Verdict.UNSAT, witness)
    assert Result(Verdict.SAT, witness).witness is witness
    assert Result(Verdict.UNSAT).witness is None


def test_sat_on_scalar_system() -> None:
    # M = [[2]], r = 1: G = 4 - 2aw = 0 with a, w the sole variables; any
    # a·w = 2 with a, w of equal sign and nonneg candidates works.
    system = build_system(Matrix([[2]]), 1, 1, 1, (0,), (0,))
    result = Z3NlsatBackend().decide(system)
    assert result.verdict is Verdict.SAT
    witness = result.witness
    assert witness is not None
    assert witness.column_selection == ((0,),)
    assert witness.row_selection == ((0,),)
    assert witness.is_rational  # a 1-variable-per-side system has rational cells
    assert witness.a_values is not None and witness.w_values is not None
    # The Phase 5 point grids carry the same (rational) model coordinates.
    assert witness.a_point == witness.a_values.entries
    assert witness.w_point == witness.w_values.entries
    valuation = evaluate(system, witness.a_values, witness.w_values)
    assert valuation.holds(list(witness.column_selection), list(witness.row_selection))
    left, right = valuation.reconstruct(list(witness.column_selection), list(witness.row_selection))
    validate_nmf(Matrix([[2]]), left, right)


def test_unsat_on_identity_below_rank() -> None:
    # I_2 at r = 1: rank₊ ≥ rank = 2 > 1, and the system for the only guess
    # (s = t = 1, U = V = (0,)) must be UNSAT — the driver's NO relies on
    # exactly this kind of verdict.
    system = build_system(Matrix.identity(2), 1, 1, 1, (0,), (0,))
    assert Z3NlsatBackend().decide(system).verdict is Verdict.UNSAT


def test_sat_with_zero_column() -> None:
    # M = [[0, 1]]: column 0 forces the zero candidate (N_{0,S,ell} = 0), the
    # pair (i=1, j=0) needs a·w = 1 — satisfiable. Exercises a genuinely
    # zero column through the backend (paper-notes §13.7: no crash).
    matrix = Matrix([[0, 1]])
    system = build_system(matrix, 1, 1, 1, (0,), (1,))
    result = Z3NlsatBackend().decide(system)
    assert result.verdict is Verdict.SAT
    witness = result.witness
    assert witness is not None and witness.is_rational
    assert witness.a_values is not None and witness.w_values is not None
    valuation = evaluate(system, witness.a_values, witness.w_values)
    left, right = valuation.reconstruct(list(witness.column_selection), list(witness.row_selection))
    validate_nmf(matrix, left, right)


def test_simplicial_sat_reconstructs_an_nmf() -> None:
    # The r = s = t = 3 simplicial corner (single basis, forced selectors):
    # a known product must be SAT and the witness must reconstruct an exact
    # NMF — the first end-to-end milestone of PLAN.md §4.
    left = Matrix([[1, 0, 0], [0, 1, 0], [1, 1, 2]])
    right = Matrix([[2, 0, 1], [0, 1, 1], [0, 0, 3]])
    matrix = left @ right
    system = build_system(matrix, 3, 3, 3, (0, 1, 2), (0, 1, 2))
    result = Z3NlsatBackend().decide(system, timeout_ms=300_000)
    assert result.verdict is Verdict.SAT
    witness = result.witness
    assert witness is not None
    basis = (0, 1, 2)
    assert witness.column_selection == (basis,) * 3
    assert witness.row_selection == (basis,) * 3
    if witness.is_rational:  # nlsat may in principle answer with algebraic numbers
        assert witness.a_values is not None and witness.w_values is not None
        valuation = evaluate(system, witness.a_values, witness.w_values)
        reconstructed = valuation.reconstruct(
            list(witness.column_selection), list(witness.row_selection)
        )
        validate_nmf(matrix, *reconstructed)


def test_simplicial_unsat_certifies_a_gap() -> None:
    # M = I_3 with one dense column appended cannot drop to inner dimension
    # 2 on the guess s = t = 2, U = (0, 1), V = (0, 1): the embedded I_2
    # already needs both selected candidates, and column 3 = (1, 1, 1)
    # breaks it. Verified UNSAT by the baseline oracle reasoning (rank = 3
    # > 2 = r means *every* guess is UNSAT); one concrete guess suffices
    # here — the driver-level NO is covered in test_decide.
    matrix = Matrix([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]])
    system = build_system(matrix, 2, 2, 2, (0, 1), (0, 1))
    assert Z3NlsatBackend().decide(system, timeout_ms=300_000).verdict is Verdict.UNSAT


def test_algebraic_extraction_pins_the_root_obj_convention() -> None:
    # The backend translates Z3 root-objs (defining polynomial + 1-based
    # index over ascending real roots) into AlgebraicReal (same polynomial,
    # 0-based). This pins the convention against Z3 itself, on a cubic with
    # three irrational real roots so an off-by-one cannot hide: each bridged
    # value's certified enclosure must contain Z3's own approximation of it
    # (|approx - value| <= 1/10^k per the Z3 API contract).
    x = z3.Real("x")
    for lower, upper in ((-2, -1), (0, 1), (1, 2)):
        solver = z3.Solver()
        solver.add(x * x * x - 3 * x + 1 == 0, x > lower, x < upper)
        assert solver.check() == z3.sat
        value = solver.model()[x]
        assert isinstance(value, z3.AlgebraicNumRef)
        coefficients = [
            Fraction(c.numerator_as_long(), c.denominator_as_long()) for c in value.poly()
        ]
        bridged = AlgebraicReal(coefficients, value.index() - 1)
        assert bridged.coeffs == (1, -3, 0, 1)
        enclosure = bridged.enclosure(Fraction(1, 10**12))
        approx = value.approx(15)
        rational = Fraction(approx.numerator_as_long(), approx.denominator_as_long())
        slack = Fraction(1, 10**15)
        assert enclosure.lo - slack <= rational <= enclosure.hi + slack


def test_timeout_raises_backend_unknown() -> None:
    # A 1-tick budget cannot decide a nontrivial system. If some future Z3
    # solves it within the tick, the answer must still be the correct SAT —
    # tolerated explicitly rather than flaking.
    left = Matrix([[1, 0, 0], [0, 1, 0], [1, 1, 2], [3, 1, 1]])
    right = Matrix([[2, 0, 1, 1], [0, 1, 1, 2], [1, 0, 3, 1]])
    matrix = left @ right
    system = build_system(matrix, 3, 3, 3, (0, 1, 2), (0, 1, 2))
    try:
        result = Z3NlsatBackend().decide(system, timeout_ms=1)
    except BackendUnknownError:
        return
    assert result.verdict is Verdict.SAT
