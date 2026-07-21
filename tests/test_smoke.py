"""Phase 0 smoke tests: the package imports and the solver toolchain is alive.

These exist so CI exercises the exact dependencies later phases rely on:
sympy for exact rational arithmetic and Z3's nlsat tactic as the default
existential-theory-of-the-reals backend (see PLAN.md, Phase 4).
"""

from fractions import Fraction

import sympy
import z3

import nnr


def test_version() -> None:
    assert nnr.__version__


def test_sympy_exact_rationals() -> None:
    a = sympy.Rational(1, 3)
    assert a * 3 == 1
    # sympy rationals and stdlib fractions must agree; both appear in Phase 1.
    assert Fraction(int(a.p), int(a.q)) == Fraction(1, 3)


def test_z3_nlsat_canary() -> None:
    # Z3's nlsat tactic must decide tiny nonlinear real systems (QF_NRA, i.e.
    # the existential theory of the reals). SAT case: x^2 = 2, x > 0.
    x = z3.Real("x")
    sat_solver = z3.Tactic("qfnra-nlsat").solver()
    sat_solver.add(x * x == 2, x > 0)
    assert sat_solver.check() == z3.sat
    model = sat_solver.model()
    assert model[x] is not None  # algebraic-number model extraction works

    # UNSAT case: x^2 = -1 has no real solution.
    unsat_solver = z3.Tactic("qfnra-nlsat").solver()
    y = z3.Real("y")
    unsat_solver.add(y * y == -1)
    assert unsat_solver.check() == z3.unsat
