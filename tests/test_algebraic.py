"""Phase 5 support-layer tests: AlgebraicReal enclosures and interval arithmetic.

The δ-approximation guarantee of ``recover`` rests entirely on two facts
pinned here without any solver: ``AlgebraicReal.enclosure`` returns a
certified interval of the requested width around the *right* root, and
``evaluate_interval`` is an enclosure map (contains the exact value whenever
its inputs do — checked as a hypothesis property against exact rational
evaluation, the same oracle layering the rest of the suite uses).
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy
from hypothesis import given, settings
from hypothesis import strategies as st

from nnr.algebraic import AlgebraicReal, Interval, evaluate_interval, simplest_in
from tests.strategies import rationals

# --- Interval -------------------------------------------------------------------------


def test_interval_basics() -> None:
    iv = Interval(Fraction(1, 3), Fraction(1, 2))
    assert iv.width == Fraction(1, 6)
    assert Fraction(2, 5) in iv and Fraction(1, 3) in iv and Fraction(3, 5) not in iv
    with pytest.raises(ValueError, match="empty interval"):
        Interval(Fraction(1), Fraction(0))
    with pytest.raises(TypeError, match="exact rational"):
        0.4 in iv  # noqa: B015  — the membership check itself is the assertion


def test_interval_division_guards_zero() -> None:
    numerator = Interval.point(1)
    with pytest.raises(ZeroDivisionError):
        numerator / Interval(Fraction(-1), Fraction(1))
    assert numerator / Interval(Fraction(2), Fraction(4)) == Interval(
        Fraction(1, 4), Fraction(1, 2)
    )
    # Negative divisor interval: the quotient flips sign but stays an enclosure.
    assert numerator / Interval(Fraction(-4), Fraction(-2)) == Interval(
        Fraction(-1, 2), Fraction(-1, 4)
    )


@settings(max_examples=200)
@given(
    a=rationals(),
    b=rationals(),
    c=rationals(),
    d=rationals(),
    x=st.fractions(min_value=0, max_value=1, max_denominator=8),
    y=st.fractions(min_value=0, max_value=1, max_denominator=8),
)
def test_interval_operations_enclose(
    a: Fraction, b: Fraction, c: Fraction, d: Fraction, x: Fraction, y: Fraction
) -> None:
    # For any points chosen inside the operand intervals, the operation's
    # exact result lies inside the result interval — the defining property.
    first = Interval(min(a, b), max(a, b))
    second = Interval(min(c, d), max(c, d))
    p = first.lo + x * first.width  # a point of `first`
    q = second.lo + y * second.width
    assert p + q in first + second
    assert p * q in first * second
    if 0 not in second:
        assert p / q in first / second


# --- AlgebraicReal --------------------------------------------------------------------


def test_algebraic_real_normalizes_and_validates() -> None:
    # 2x^2 - 4 and x^2 - 2 (and rational-coefficient multiples) are the same
    # defining data after primitive-integer normalization.
    assert AlgebraicReal([-4, 0, 2], 1) == AlgebraicReal([-2, 0, 1], 1)
    assert AlgebraicReal([Fraction(-1, 2), 0, Fraction(1, 4)], 1) == AlgebraicReal([-2, 0, 1], 1)
    # Negative leading coefficients are flipped; trailing zero coeffs dropped.
    assert AlgebraicReal([2, 0, -1], 0) == AlgebraicReal([-2, 0, 1], 0)
    assert AlgebraicReal([-2, 0, 1, 0], 0) == AlgebraicReal([-2, 0, 1], 0)
    with pytest.raises(ValueError, match="degree at least 1"):
        AlgebraicReal([5], 0)
    with pytest.raises(ValueError, match="out of range"):
        AlgebraicReal([-2, 0, 1], 2)  # x^2 - 2 has only two real roots
    with pytest.raises(ValueError, match="out of range"):
        AlgebraicReal([1, 0, 1], 0)  # x^2 + 1 has none


def test_sqrt2_enclosures_shrink_and_contain() -> None:
    sqrt2 = AlgebraicReal([-2, 0, 1], 1)  # roots -sqrt2 < sqrt2: index 1
    for exponent in (1, 4, 12):
        width = Fraction(1, 10**exponent)
        enclosure = sqrt2.enclosure(width)
        assert enclosure.width <= width
        # Certified containment, checked by squaring (exact, no floats):
        # 0 < lo <= sqrt2 <= hi ⟺ lo² <= 2 <= hi².
        assert enclosure.lo > 0
        assert enclosure.lo**2 <= 2 <= enclosure.hi**2
    minus = AlgebraicReal([-2, 0, 1], 0)
    enclosure = minus.enclosure(Fraction(1, 10**4))
    assert enclosure.hi < 0 and enclosure.lo**2 >= 2 >= enclosure.hi**2


def test_enclosure_orders_roots_ascending() -> None:
    # x^3 - 3x + 1 has three irrational real roots ~ -1.88, 0.35, 1.53;
    # indices must walk them in ascending order (the z3 root-obj convention
    # minus one — see the backend test that pins the bridge).
    width = Fraction(1, 10**4)
    roots = [AlgebraicReal([1, -3, 0, 1], k).enclosure(width) for k in range(3)]
    assert roots[0].hi < roots[1].lo < roots[1].hi < roots[2].lo
    assert roots[0].lo < -1 < 0 < roots[1].hi < 1 < roots[2].hi < 2


def test_rational_root_gives_degenerate_enclosure() -> None:
    # 2x - 1: the "algebraic number" 1/2 encloses to the exact point.
    half = AlgebraicReal([-1, 2], 0)
    enclosure = half.enclosure(Fraction(1, 10**6))
    assert enclosure.lo == enclosure.hi == Fraction(1, 2)


def test_enclosure_rejects_nonpositive_width() -> None:
    with pytest.raises(ValueError, match="positive"):
        AlgebraicReal([-2, 0, 1], 1).enclosure(Fraction(0))


# --- evaluate_interval ----------------------------------------------------------------


def _example_poly() -> tuple[sympy.Expr, tuple[sympy.Symbol, sympy.Symbol]]:
    x, y = sympy.symbols("x y")
    return sympy.expand((x - 2 * y) * (x + y) ** 2 + sympy.Rational(1, 3) * x - 5), (x, y)


@settings(max_examples=150)
@given(px=rationals(), py=rationals(), wx=rationals(0, 2, 4), wy=rationals(0, 2, 4))
def test_evaluate_interval_encloses_exact_value(
    px: Fraction, py: Fraction, wx: Fraction, wy: Fraction
) -> None:
    # Exact rational evaluation (sympy substitution) as the oracle: put the
    # point anywhere inside the assigned boxes and the result box must
    # contain the exact value. Degenerate (point) boxes give point results.
    poly, (x, y) = _example_poly()
    assignment = {x: Interval(px, px + wx), y: Interval(py, py + wy)}
    point = {
        x: sympy.Rational(px.numerator, px.denominator),
        y: sympy.Rational(py.numerator, py.denominator),
    }
    exact = poly.xreplace(point)
    value = Fraction(int(exact.p), int(exact.q))
    box = evaluate_interval(poly, assignment)
    assert value in box
    if wx == wy == 0:
        assert box.width == 0 and box.lo == value


def test_evaluate_interval_handles_powers_through_zero() -> None:
    # Even powers of a mixed-sign interval must clamp at 0, not go negative.
    x = sympy.Symbol("x")
    box = evaluate_interval(x**2, {x: Interval(Fraction(-2), Fraction(1))})
    assert box == Interval(Fraction(0), Fraction(4))
    box = evaluate_interval(x**3, {x: Interval(Fraction(-2), Fraction(1))})
    assert box == Interval(Fraction(-8), Fraction(1))


def test_evaluate_interval_rejects_non_polynomials() -> None:
    x = sympy.Symbol("x")
    with pytest.raises(ValueError, match="non-natural power"):
        evaluate_interval(x ** sympy.Rational(1, 2), {x: Interval.point(1)})
    with pytest.raises(ValueError, match="unsupported expression"):
        evaluate_interval(sympy.sin(x), {x: Interval.point(1)})


# --- simplest_in ----------------------------------------------------------------------


def test_simplest_in_known_cases() -> None:
    assert simplest_in(Interval(Fraction(-1, 3), Fraction(1, 7))) == 0
    assert simplest_in(Interval(Fraction(7, 5), Fraction(3, 2))) == Fraction(3, 2)
    assert simplest_in(Interval(Fraction(5, 2), Fraction(7, 2))) == 3
    assert simplest_in(Interval(Fraction(-3, 2), Fraction(-7, 5))) == Fraction(-3, 2)
    assert simplest_in(Interval.point(Fraction(22, 7))) == Fraction(22, 7)


@settings(max_examples=200)
@given(a=rationals(-8, 8, 64), b=rationals(-8, 8, 64))
def test_simplest_in_is_member_with_minimal_denominator(a: Fraction, b: Fraction) -> None:
    interval = Interval(min(a, b), max(a, b))
    chosen = simplest_in(interval)
    assert chosen in interval
    # Minimality: no rational with a strictly smaller denominator fits. For
    # each smaller d the least multiple of 1/d that is >= lo must overshoot hi.
    for denominator in range(1, chosen.denominator):
        first = -((-interval.lo.numerator * denominator) // interval.lo.denominator)  # ceil
        assert Fraction(first, denominator) > interval.hi
