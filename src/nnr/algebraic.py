"""Exact real algebraic numbers and certified rational interval arithmetic.

Phase 5 support layer (PLAN.md §5). The ∃R backend's models may contain
irrational real algebraic numbers; Theorem 1.1 therefore promises rational
factors within *additive δ* of true (possibly irrational) ones, not exact
factors (paper-notes §11). This module supplies the two exact tools that
turns a model into that guarantee:

* ``AlgebraicReal`` — a backend-neutral exact representation of a real
  algebraic number: an integer defining polynomial plus the index of the
  root among the polynomial's real roots in ascending order (the same data
  as Z3's ``root-obj``, 0-based here). ``enclosure`` produces certified
  rational intervals of arbitrarily small width via sympy's exact real-root
  isolation (``Poly.intervals`` — Collins-Akritas over the rationals, no floats).
* ``Interval`` — closed rational intervals with outward-exact arithmetic
  (endpoint arithmetic over ``Fraction`` is exact, so no rounding step is
  needed), and ``evaluate_interval`` to push a division-free sympy
  polynomial through an interval-valued assignment. If every input interval
  contains the true value of its variable, the output interval contains the
  true value of the polynomial — the certificate ``recover`` relies on.

``simplest_in`` picks the canonical rational representative of an interval
(the unique one with the smallest denominator, ties broken toward the
smaller numerator magnitude), keeping δ-approximants' bit lengths small
instead of inheriting the isolation bounds' denominators.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import gcd

import sympy

from nnr.linalg import RationalLike, to_fraction

__all__ = [
    "AlgebraicReal",
    "Interval",
    "evaluate_interval",
    "simplest_in",
]


@dataclass(frozen=True)
class Interval:
    """A closed rational interval ``[lo, hi]`` with exact endpoint arithmetic.

    Operations are set-valued and exact: the result interval contains
    ``x ∘ y`` for every ``x ∈ self``, ``y ∈ other``, with the tightest
    rational endpoints (no outward rounding is ever needed over the rationals).
    """

    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError(f"empty interval: lo={self.lo} > hi={self.hi}")

    @classmethod
    def point(cls, value: RationalLike) -> Interval:
        exact = to_fraction(value)
        return cls(exact, exact)

    @property
    def width(self) -> Fraction:
        return self.hi - self.lo

    def __contains__(self, value: object) -> bool:
        if not isinstance(value, int | Fraction):
            raise TypeError(f"membership needs an exact rational, got {type(value).__name__}")
        return self.lo <= value <= self.hi

    def __add__(self, other: Interval) -> Interval:
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __mul__(self, other: Interval) -> Interval:
        corners = [x * y for x in (self.lo, self.hi) for y in (other.lo, other.hi)]
        return Interval(min(corners), max(corners))

    def __truediv__(self, other: Interval) -> Interval:
        """Division; the divisor interval must exclude 0 (guard, then divide).

        Callers that cannot rule 0 out a priori catch the ``ZeroDivisionError``
        and refine their inputs — mirroring the encoding's ``D_S ≠ 0`` guards
        (paper-notes §8): division is only ever performed under a proof that
        the denominator is bounded away from zero.
        """
        if 0 in other:
            raise ZeroDivisionError(f"divisor interval {other} contains 0")
        return self * Interval(1 / other.hi, 1 / other.lo)

    def intersect(self, other: Interval) -> Interval:
        """The intersection (raises via the constructor if it is empty)."""
        return Interval(max(self.lo, other.lo), min(self.hi, other.hi))

    def __repr__(self) -> str:
        return f"Interval({self.lo}, {self.hi})"


def _integer_power(base: Interval, exponent: int) -> Interval:
    """``{x^k : x ∈ base}`` exactly (k ≥ 1; even powers of mixed-sign intervals hit 0)."""
    lo, hi = base.lo**exponent, base.hi**exponent
    if exponent % 2 == 0 and 0 in base:
        return Interval(Fraction(0), max(lo, hi))
    return Interval(min(lo, hi), max(lo, hi))


class AlgebraicReal:
    """An exact real algebraic number: integer defining polynomial + root index.

    ``coeffs`` (any exact rationals, low degree first) define
    ``p(x) = Σ coeffs[k]·x^k``; they are normalized to a primitive integer
    vector with positive leading coefficient, which changes no roots.
    ``index`` selects the root among the *distinct real* roots of ``p`` in
    ascending order, 0-based — Z3's ``root-obj`` semantics shifted down by
    one (paper-notes §11; verified against Z3 in the backend tests). The
    polynomial need not be minimal or irreducible, only to have the intended
    number as a real root.

    Instances are immutable value objects; equality is representational
    (same normalized polynomial and index), not numeric — two different
    defining polynomials for the same real number compare unequal, which is
    fine for the pipeline (values flow one way, from a model into
    ``enclosure``).
    """

    __slots__ = ("_coeffs", "_index")

    def __init__(self, coeffs: Iterable[RationalLike], index: int) -> None:
        exact = [to_fraction(c) for c in coeffs]
        while exact and exact[-1] == 0:
            exact.pop()
        if len(exact) < 2:
            raise ValueError("the defining polynomial must have degree at least 1")
        common = 1
        for c in exact:
            common = common * c.denominator // gcd(common, c.denominator)
        integers = [int(c * common) for c in exact]
        content = gcd(*integers)
        sign = 1 if integers[-1] > 0 else -1
        self._coeffs = tuple(sign * c // content for c in integers)
        real_roots = len(self._isolating_intervals(eps=None))
        if not 0 <= index < real_roots:
            raise ValueError(
                f"root index {index} out of range: the polynomial has {real_roots} real root(s)"
            )
        self._index = index

    @property
    def coeffs(self) -> tuple[int, ...]:
        """The normalized defining polynomial, low degree first."""
        return self._coeffs

    @property
    def index(self) -> int:
        """0-based index among the distinct real roots, ascending."""
        return self._index

    def _isolating_intervals(
        self, eps: Fraction | None
    ) -> list[tuple[tuple[sympy.Rational, sympy.Rational], int]]:
        x = sympy.Symbol("x")
        poly = sympy.Poly([*reversed(self._coeffs)], x)
        if eps is None:
            return list(poly.intervals())
        return list(poly.intervals(eps=sympy.Rational(eps.numerator, eps.denominator)))

    def enclosure(self, max_width: Fraction) -> Interval:
        """A certified interval of width ≤ ``max_width`` containing the number.

        Exact real-root isolation (sympy ``Poly.intervals`` with ``eps``):
        the intervals come back in ascending root order with rational
        endpoints, so indexing is the identity map onto ``index``. Rational
        roots yield degenerate (width-0) intervals.
        """
        if max_width <= 0:
            raise ValueError(f"max_width must be positive, got {max_width}")
        (lo, hi), _multiplicity = self._isolating_intervals(eps=max_width)[self._index]
        return Interval(Fraction(int(lo.p), int(lo.q)), Fraction(int(hi.p), int(hi.q)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlgebraicReal):
            return NotImplemented
        return self._coeffs == other._coeffs and self._index == other._index

    def __hash__(self) -> int:
        return hash((self._coeffs, self._index))

    def __repr__(self) -> str:
        return f"AlgebraicReal(coeffs={self._coeffs}, index={self._index})"


def evaluate_interval(poly: sympy.Expr, assignment: Mapping[sympy.Symbol, Interval]) -> Interval:
    """Evaluate a division-free sympy polynomial over interval-valued variables.

    Structurally recursive over the same node set the Z3 translation accepts
    (symbols, rational constants, ``Add``, ``Mul``, natural ``Pow``) — anything
    else means the expression was not one of the encoding's division-free
    polynomials, and is rejected loudly. Enclosure is guaranteed: if
    ``assignment[v]`` contains the true value of ``v`` for every variable,
    the result contains the true value of ``poly`` (interval arithmetic is
    inclusion-monotone; endpoints stay exact rationals throughout).
    """
    if isinstance(poly, sympy.Symbol):
        return assignment[poly]
    if isinstance(poly, sympy.Rational):  # Integer is a subclass
        return Interval.point(Fraction(int(poly.p), int(poly.q)))
    if isinstance(poly, sympy.Add):
        total = Interval.point(0)
        for term in poly.args:
            total = total + evaluate_interval(term, assignment)
        return total
    if isinstance(poly, sympy.Mul):
        product = Interval.point(1)
        for factor in poly.args:
            product = product * evaluate_interval(factor, assignment)
        return product
    if isinstance(poly, sympy.Pow):
        base, exponent = poly.args
        if not (isinstance(exponent, sympy.Integer) and int(exponent) >= 1):
            raise ValueError(f"non-natural power in supposedly division-free polynomial: {poly}")
        return _integer_power(evaluate_interval(base, assignment), int(exponent))
    raise ValueError(f"unsupported expression node {type(poly).__name__} in polynomial: {poly}")


def simplest_in(interval: Interval) -> Fraction:
    """The unique rational in ``interval`` with the smallest denominator.

    (Among those, smallest numerator magnitude; this is the Stern-Brocot /
    continued-fraction "simplest rational" and is exact.) Used to give
    δ-approximants short representations: any member of a certified
    enclosure is a valid approximant, so pick the canonical one.
    """
    return _simplest(interval.lo, interval.hi)


def _simplest(lo: Fraction, hi: Fraction) -> Fraction:
    if lo <= 0 <= hi:
        return Fraction(0)
    if hi < 0:
        return -_simplest_positive(-hi, -lo)
    return _simplest_positive(lo, hi)


def _simplest_positive(lo: Fraction, hi: Fraction) -> Fraction:
    """Simplest rational in ``[lo, hi]`` for ``0 < lo ≤ hi``, by continued fractions."""
    floor = lo.numerator // lo.denominator
    if lo.denominator == 1:  # lo itself is the smallest integer in range
        return lo
    if floor + 1 <= hi:  # the interval contains an integer
        return Fraction(floor + 1)
    # Both endpoints in (floor, floor + 1): recurse on the reciprocal tail.
    return floor + 1 / _simplest_positive(1 / (hi - floor), 1 / (lo - floor))
