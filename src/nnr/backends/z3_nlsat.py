"""Z3 ``qfnra-nlsat`` backend: translate the take-2 IR and decide it.

The default ∃R backend (PLAN.md §3): Z3's nlsat tactic (Jovanović & de
Moura, IJCAR 2012) is a *complete* decision procedure for quantifier-free
nonlinear real arithmetic — exactly ∃R — and returns models whose real
values are algebraic numbers. ``unknown`` therefore only happens when time
runs out, and because nlsat's runtime is heavily bimodal in its variable
order, the budget is spent as a *restart ladder* (``_round_budgets``):
several complete attempts under different orders instead of one long run.
Only when every round comes back unknown is ``BackendUnknownError`` raised.

Translation notes:

* every emitted atom is a sign condition on a division-free polynomial
  (``System`` guarantees this), so Z3's total-division semantics at 0 is
  never in play (paper-notes §13.5);
* polynomial coefficients cross into Z3 as exact rational numerals — never
  floats (paper-notes §13.6); monomials become explicit products so the
  formula stays inside polynomial arithmetic;
* selectors become plain Booleans; nlsat decides the Boolean structure
  together with the arithmetic, no extra encoding needed.

On SAT the model is certified before it is returned: every translated
constraint is re-evaluated under the model (Z3 evaluates real algebraic
numbers exactly), so an encoding slip fails loudly here rather than
surfacing as a silently wrong YES upstream.
"""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from functools import reduce
from typing import Literal

import sympy
import z3

from nnr.algebraic import AlgebraicReal
from nnr.backends.base import BackendUnknownError, ModelValue, Result, Verdict, Witness
from nnr.encoding import Atom, Selector, Subset, System
from nnr.linalg import Matrix

__all__ = ["Z3NlsatBackend"]


def _rational(numerator: int, denominator: int, ctx: z3.Context | None = None) -> z3.ArithRef:
    return z3.RealVal(f"{numerator}/{denominator}", ctx=ctx)


def _poly_to_z3(
    poly: sympy.Expr,
    variables: dict[sympy.Symbol, z3.ArithRef],
    ctx: z3.Context | None = None,
) -> z3.ArithRef:
    """A division-free sympy polynomial as a Z3 term, exactly and *structurally*.

    Recursive over the expression tree (sums, products, natural powers,
    symbols, rational constants), so the term shape survives translation:
    coefficients cross as rational numerals, powers become explicit
    products, and — crucially — deliberately unexpanded products such as
    the candidate anchors' ``D_S·w - N`` keep their factored shape, which
    Z3's nlsat exploits (see ``build_system``; flattening the same
    polynomials to monomial sums empirically puts UNSAT proofs out of
    reach). Anything non-polynomial (floats above all) is rejected.
    """
    if isinstance(poly, sympy.Symbol):
        return variables[poly]
    if isinstance(poly, sympy.Rational):  # Integer is a subclass
        return _rational(int(poly.p), int(poly.q), ctx)
    if isinstance(poly, sympy.Add):
        return reduce(lambda x, y: x + y, (_poly_to_z3(term, variables, ctx) for term in poly.args))
    if isinstance(poly, sympy.Mul):
        return reduce(
            lambda x, y: x * y, (_poly_to_z3(factor, variables, ctx) for factor in poly.args)
        )
    if isinstance(poly, sympy.Pow):
        base, exponent = poly.args
        if not (isinstance(exponent, sympy.Integer) and int(exponent) >= 1):
            raise ValueError(f"non-natural power in supposedly division-free atom: {poly}")
        base_term = _poly_to_z3(base, variables, ctx)
        return reduce(lambda x, y: x * y, [base_term] * int(exponent))
    raise ValueError(f"unsupported expression node {type(poly).__name__} in atom: {poly}")


def _selector_name(selector: Selector) -> str:
    return f"sel_{selector.side}_{selector.index}__" + "_".join(map(str, selector.subset))


def _round_budgets(timeout_ms: int | None) -> Iterator[int]:
    """Per-round budgets of the restart ladder (milliseconds).

    nlsat's runtime on these systems is heavily bimodal in its variable
    order — the same formula flips between sub-second and unbounded across
    orderings — so instead of one long run the backend makes several
    attempts under different orders (``seed``/``shuffle_vars``). A total
    budget is split front-loaded (1/16, 1/16, 1/8, 1/4, remainder; lucky
    orders finish in single-digit seconds, so cheap early rounds pay for
    themselves) with a 2s floor per round; without a budget the rounds
    double forever, which keeps the procedure complete in the limit (every
    round is a complete decision attempt; only *time* is rationed).
    """
    if timeout_ms is None:
        budget = 15_000
        while True:
            yield budget
            budget *= 2
    elif timeout_ms <= 8_000:  # too small to slice usefully
        yield timeout_ms
    else:
        remaining = timeout_ms
        for denominator in (16, 16, 8, 4):
            budget = max(2_000, timeout_ms // denominator)
            if budget >= remaining:
                break
            yield budget
            remaining -= budget
        yield remaining


class Z3NlsatBackend:
    """The default backend: complete for ∃R via the ``qfnra-nlsat`` tactic."""

    def decide(self, system: System, *, timeout_ms: int | None = None) -> Result:
        """Decide the system; raise ``BackendUnknownError`` on timeout.

        Runs the restart ladder of ``_round_budgets``. Every round gets a
        **fresh ``z3.Context``**: nlsat's behavior depends on internal AST
        numbering, so reusing a context makes runtimes depend on whatever
        was solved before it in the process (observed: sub-second systems
        becoming unsolvable after an unrelated earlier call). A pristine
        context per round makes each attempt a deterministic function of
        (formula, seed) alone. The first SAT/UNSAT wins; only an exhausted
        budget raises. SAT results carry a ``Witness`` with the lex-first
        true selector per column/row and, when the model point is rational,
        the exact ``(A^U, W_V)`` values.
        """
        reasons: list[str] = []
        for round_index, budget in enumerate(_round_budgets(timeout_ms)):
            ctx = z3.Context()
            variables = {symbol: z3.Real(str(symbol), ctx=ctx) for symbol in system.variables}
            selectors: dict[Selector, z3.BoolRef] = {}
            for clause in system.at_least_one:
                for selector in clause.selectors:
                    selectors[selector] = z3.Bool(_selector_name(selector), ctx=ctx)

            def atom_to_z3(
                atom: Atom,
                variables: dict[sympy.Symbol, z3.ArithRef] = variables,
                ctx: z3.Context = ctx,
            ) -> z3.BoolRef:
                term = _poly_to_z3(atom.poly, variables, ctx)
                zero = _rational(0, 1, ctx)
                if atom.relation == "zero":
                    return term == zero
                if atom.relation == "nonneg":
                    return term >= zero
                return term != zero  # "nonzero"

            constraints: list[z3.BoolRef] = [atom_to_z3(atom) for atom in system.unconditional]
            constraints += [
                z3.Or(*(selectors[selector] for selector in clause.selectors))
                for clause in system.at_least_one
            ]
            constraints += [
                z3.Implies(
                    z3.And(*(selectors[selector] for selector in implication.antecedents)),
                    z3.And(*(atom_to_z3(atom) for atom in implication.atoms)),
                )
                for implication in (*system.implications, *system.anchors)
            ]

            tactic = z3.With(
                z3.Tactic("qfnra-nlsat", ctx=ctx),
                seed=round_index,
                shuffle_vars=round_index > 0,
            )
            solver = tactic.solver()
            solver.set(timeout=budget)
            solver.add(*constraints)
            verdict = solver.check()
            if verdict == z3.unsat:
                return Result(Verdict.UNSAT)
            if verdict == z3.sat:
                model = solver.model()
                # Certification: the model must satisfy every constraint we
                # built — exact even on algebraic numbers, so a failure here
                # is an encoding bug in this module, never numerical noise.
                for constraint in constraints:
                    if not z3.is_true(model.eval(constraint, model_completion=True)):
                        raise RuntimeError("Z3 model does not satisfy its own constraints")
                return Result(Verdict.SAT, self._witness(system, model, selectors, variables))
            reasons.append(solver.reason_unknown())
        raise BackendUnknownError(
            f"Z3 returned unknown in all {len(reasons)} rounds (budget {timeout_ms} ms): {reasons}"
        )

    def _witness(
        self,
        system: System,
        model: z3.ModelRef,
        selectors: dict[Selector, z3.BoolRef],
        variables: dict[sympy.Symbol, z3.ArithRef],
    ) -> Witness:
        def chosen(side: Literal["W", "A"], index: int, bases: tuple[Subset, ...]) -> Subset:
            for basis in bases:  # bases are in lex order: the choice is deterministic
                literal = selectors[Selector(side, index, basis)]
                if z3.is_true(model.eval(literal, model_completion=True)):
                    return basis
            raise RuntimeError(f"no selector true for {side}[{index}] in a certified model")

        m, n = system.matrix.shape
        column_selection = tuple(chosen("W", i, system.column_bases) for i in range(n))
        row_selection = tuple(chosen("A", j, system.row_bases) for j in range(m))

        def value(symbol: sympy.Symbol) -> ModelValue:
            evaluated = model.eval(variables[symbol], model_completion=True)
            if isinstance(evaluated, z3.RatNumRef):
                return Fraction(evaluated.numerator_as_long(), evaluated.denominator_as_long())
            if isinstance(evaluated, z3.AlgebraicNumRef):
                # Z3's root-obj: defining-polynomial coefficients (low degree
                # first, exact rationals) and a 1-based index over the real
                # roots in ascending order — AlgebraicReal is the same data
                # with a 0-based index (pinned by test_backends).
                coefficients = [
                    Fraction(c.numerator_as_long(), c.denominator_as_long())
                    for c in evaluated.poly()
                ]
                return AlgebraicReal(coefficients, evaluated.index() - 1)
            raise RuntimeError(f"unexpected model value {evaluated!r} for {symbol}")

        a_point = tuple(tuple(value(symbol) for symbol in row) for row in system.a_vars)
        w_point = tuple(tuple(value(symbol) for symbol in row) for row in system.w_vars)
        rational = all(
            isinstance(x, Fraction) for grid in (a_point, w_point) for row in grid for x in row
        )
        return Witness(
            column_selection=column_selection,
            row_selection=row_selection,
            a_values=Matrix(a_point, ncols=system.r) if rational else None,  # type: ignore[arg-type]
            w_values=Matrix(w_point, ncols=system.t) if rational else None,  # type: ignore[arg-type]
            a_point=a_point,
            w_point=w_point,
        )
