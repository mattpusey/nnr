"""Take-2 symbolic constraint generator (§2.4): families F1-F5 + selector IR.

Phase 3 (PLAN.md §5). Given one guess ``(M, r, s, t, U, V)`` of the outer
loop, ``build_system`` produces the backend-neutral IR that the Phase 4 ∃R
backend will translate into a solver query:

* the ``rs + rt ≤ 2r²`` real variables — the entries of ``A^U`` (``a_{p}_{ell}``
  for position ``p`` in ``U`` and inner index ``ell``) and of ``W_V``
  (``w_{ell}_{q}`` for inner index ``ell`` and position ``q`` in ``V``);
* the polynomial families F1-F5 of paper-notes §8, as expanded division-free
  sympy polynomials in those variables, with the entries of ``M`` as exact
  rational constants (never floats — paper-notes §13.6);
* the selector-Boolean skeleton of paper-notes §9: at-least-one clauses over
  the selectors ``sel_W[i, S]`` / ``sel_A[j, T]`` plus guarded implications
  whose consequents are sign conditions (``Atom``) on the polynomials;
* the sound strengthenings of paper-notes §9 (Phase 4): unconditional atoms
  (variable nonnegativity, the anchor product ``A^U W_V = M^U_V``) and the
  selector-guarded candidate anchors — redundant for the mathematics,
  load-bearing for the Z3 backend.

Construction is purely syntactic: ``U`` need not be an independent row set of
any factor — independence of a basis ``S`` is exactly ``D_S ≠ 0``, which is a
condition *inside* the system (paper-notes §8, final note), so no semantic
precondition exists at build time.

``evaluate`` substitutes an exact rational point ``(A^U, W_V)`` into every
family and returns a ``SystemValuation`` — Fraction values plus the selector
semantics (which selectors hold, candidate vectors, factor reconstruction).
This is what the Phase 3 golden tests run on stable Phase 2 fixtures, with no
solver involved; Phase 5 reuses the same candidate formulas on algebraic-
number models.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from typing import Literal

import sympy

from nnr.linalg import Matrix, Vector, size_k_subsets

__all__ = [
    "AtLeastOne",
    "Atom",
    "Implication",
    "Relation",
    "Selector",
    "Subset",
    "System",
    "SystemValuation",
    "build_system",
    "evaluate",
]

# A subset of the inner index set [r], as strictly increasing indices.
Subset = tuple[int, ...]

# Sign conditions the backend must support. All atoms are polynomials in the
# system variables; division never appears (paper-notes §13.5).
Relation = Literal["zero", "nonneg", "nonzero"]


@dataclass(frozen=True)
class Atom:
    """One sign condition ``poly <relation> 0`` on a system polynomial."""

    poly: sympy.Expr
    relation: Relation


@dataclass(frozen=True)
class Selector:
    """A selector Boolean: ``sel_W[i, S]`` (side "W") or ``sel_A[j, T]`` (side "A").

    Side "W" selects basis ``subset`` for column ``index`` of ``W``; side "A"
    selects basis ``subset`` for row ``index`` of ``A`` (paper-notes §9).
    """

    side: Literal["W", "A"]
    index: int
    subset: Subset


@dataclass(frozen=True)
class AtLeastOne:
    """Constraint 1 of paper-notes §9: at least one of ``selectors`` is true."""

    selectors: tuple[Selector, ...]


@dataclass(frozen=True)
class Implication:
    """Constraints 2-4 of paper-notes §9: ``AND(antecedents) ⇒ AND(atoms)``."""

    antecedents: tuple[Selector, ...]
    atoms: tuple[Atom, ...]


@dataclass(frozen=True, eq=False)
class System:
    """The take-2 constraint system for one outer-loop guess ``(r, s, t, U, V)``.

    Polynomial families (paper-notes §8; keys use inner indices, values are
    expanded sympy polynomials in the ``a``/``w`` variables):

    * ``d_polys[S]`` — F1, ``det(A^U_S)``, degree ``s``;
    * ``e_polys[T]`` — F2, ``det(W^T_V)``, degree ``t``;
    * ``n_polys[i, S][ell]`` — F3, ``(adj(A^U_S) @ M^U_i)`` at the position of
      ``ell`` in ``S``, degree ≤ ``s - 1``;
    * ``p_polys[j, T][ell]`` — F4, ``(M^j_V @ adj(W^T_V))`` at the position of
      ``ell`` in ``T``, degree ≤ ``t - 1``;
    * ``g_polys[i, j, S, T]`` — F5, the cleared bilinear check
      ``Σ_{ell∈S∩T} P_{j,T,ell}·N_{i,S,ell} - M^j_i·D_S·E_T``, degree ≤ ``s + t``.

    ``a_vars[p][ell]`` is the variable for entry ``(U[p], ell)`` of ``A``;
    ``w_vars[ell][q]`` is the variable for entry ``(ell, V[q])`` of ``W`` —
    positional in ``U``/``V``, so the symbolic structure depends only on the
    shape ``(m, n, r, s, t)``, not on which ``U, V`` were guessed (the Phase 6
    template-caching hook). ``column_bases``/``row_bases`` list every size-s /
    size-t subset of ``[r]`` in lex order (Def 2.4 = tuple-lex at one size).

    ``at_least_one`` and ``implications`` are the full selector skeleton; a
    model of them (Booleans per ``Selector`` + reals per variable) yields an
    NMF via ``SystemValuation.reconstruct`` — soundness is Lemma 2.15 /
    paper-notes §9 and never needs lex-minimality.

    ``unconditional`` and ``anchors`` *strengthen* the paper's system
    (paper-notes §9, "sound strengthenings"). Soundness cannot be affected —
    adding constraints only shrinks the solution set, and Lemma 2.15 never
    reads them — and completeness survives because the §9 completeness
    assignment (the true stable ``A^U, W_V`` with bases extending the
    supports) satisfies all of them:

    * ``unconditional`` — selector-independent atoms: entrywise ``A^U ≥ 0``
      and ``W_V ≥ 0`` (degree 1; stable factors are nonnegative) and the
      anchor product ``A^U @ W_V = M^U_V`` (degree 2; ``(AW)^U_V = M^U_V``
      exactly);
    * ``anchors`` — extra selector-guarded implications tying the variables
      to their own candidates: for the column ``i = V[q]``,
      ``sel_W[i, S] ⇒ D_S·w_{ell,q} = N_{i,S,ell}`` on ``ell ∈ S`` and
      ``w_{ell,q} = 0`` off ``S`` (and symmetrically for the row ``j = U[p]``
      with ``E_T·a_{p,ell} = P_{j,T,ell}``). For the completeness assignment
      the selected candidate *is* the true column/row (Claim 2.9), whose
      support lies inside the selected basis, so every atom holds.

    Empirically these are what make Z3's nlsat converge — they bound the
    variables and, at the simplicial corner, pin ``W_V`` as a function of
    ``A^U`` (the paper's Renegar backend has no such sensitivity; PLAN.md
    §7).
    """

    matrix: Matrix
    r: int
    s: int
    t: int
    row_set: Subset  # U ⊆ [m]
    col_set: Subset  # V ⊆ [n]
    a_vars: tuple[tuple[sympy.Symbol, ...], ...]  # s x r
    w_vars: tuple[tuple[sympy.Symbol, ...], ...]  # r x t
    column_bases: tuple[Subset, ...]  # all S, C(r, s) of them
    row_bases: tuple[Subset, ...]  # all T, C(r, t) of them
    d_polys: Mapping[Subset, sympy.Expr]
    e_polys: Mapping[Subset, sympy.Expr]
    n_polys: Mapping[tuple[int, Subset], Mapping[int, sympy.Expr]]
    p_polys: Mapping[tuple[int, Subset], Mapping[int, sympy.Expr]]
    g_polys: Mapping[tuple[int, int, Subset, Subset], sympy.Expr]
    at_least_one: tuple[AtLeastOne, ...]
    implications: tuple[Implication, ...]
    unconditional: tuple[Atom, ...]
    anchors: tuple[Implication, ...]

    @property
    def variables(self) -> tuple[sympy.Symbol, ...]:
        """All ``rs + rt`` real variables, row-major ``A^U`` first then ``W_V``."""
        return tuple(x for row in self.a_vars for x in row) + tuple(
            x for row in self.w_vars for x in row
        )


def _constant(value: Fraction) -> sympy.Rational:
    return sympy.Rational(value.numerator, value.denominator)


def _validated_indices(indices: Sequence[int], bound: int, name: str) -> Subset:
    out = tuple(indices)
    if any(b <= a for a, b in pairwise(out)):
        raise ValueError(f"{name} must be strictly increasing, got {out}")
    if out and not (out[0] >= 0 and out[-1] < bound):
        raise ValueError(f"{name} has indices outside range(0, {bound}): {out}")
    return out


def build_system(
    matrix: Matrix, r: int, s: int, t: int, row_set: Sequence[int], col_set: Sequence[int]
) -> System:
    """Build the take-2 system for the guess ``(r, s, t, U, V)`` (PLAN.md §4).

    ``matrix`` is the nonnegative input ``M``; ``row_set`` (``U``) and
    ``col_set`` (``V``) must be strictly increasing index tuples with
    ``|U| = s``, ``|V| = t`` and ``1 ≤ s, t ≤ r``. Determinants and adjugates
    are computed with the division-free Berkowitz method, so every emitted
    polynomial is an honest polynomial in the variables — no division ever
    appears (paper-notes §13.5), and ``C(r, s) = 1`` (``s = r``) needs no
    special case (paper-notes §13.8).
    """
    if not matrix.is_nonnegative():
        raise ValueError("rank₊ is defined for nonnegative matrices only")
    if r < 1:
        raise ValueError(f"inner dimension must be at least 1, got r={r}")
    if not 1 <= s <= r or not 1 <= t <= r:
        raise ValueError(f"need 1 <= s, t <= r, got s={s}, t={t}, r={r}")
    nrows, ncols = matrix.shape
    row_idx = _validated_indices(row_set, nrows, "U")
    col_idx = _validated_indices(col_set, ncols, "V")
    if len(row_idx) != s:
        raise ValueError(f"|U| = {len(row_idx)} but s = {s}")
    if len(col_idx) != t:
        raise ValueError(f"|V| = {len(col_idx)} but t = {t}")

    a_vars = tuple(tuple(sympy.Symbol(f"a_{p}_{ell}") for ell in range(r)) for p in range(s))
    w_vars = tuple(tuple(sympy.Symbol(f"w_{ell}_{q}") for q in range(t)) for ell in range(r))

    # F1 + F3: per column basis S, det and adjugate of the symbolic A^U_S,
    # then N_{i,S,ell} = (adj(A^U_S) @ M^U_i) at ell's position in S.
    column_bases = tuple(size_k_subsets(r, s))
    d_polys: dict[Subset, sympy.Expr] = {}
    n_polys: dict[tuple[int, Subset], dict[int, sympy.Expr]] = {}
    for basis in column_bases:
        block = sympy.Matrix([[a_vars[p][ell] for ell in basis] for p in range(s)])
        d_polys[basis] = sympy.expand(block.det(method="berkowitz"))
        adj = block.adjugate(method="berkowitz")
        for i in range(ncols):
            target = sympy.Matrix([[_constant(matrix[u, i])] for u in row_idx])
            product = adj * target  # s x 1
            n_polys[i, basis] = {
                ell: sympy.expand(product[pos, 0]) for pos, ell in enumerate(basis)
            }

    # F2 + F4, the row side: per row basis T, det/adjugate of W^T_V, then
    # P_{j,T,ell} = (M^j_V @ adj(W^T_V)) at ell's position in T.
    row_bases = tuple(size_k_subsets(r, t))
    e_polys: dict[Subset, sympy.Expr] = {}
    p_polys: dict[tuple[int, Subset], dict[int, sympy.Expr]] = {}
    for basis in row_bases:
        block = sympy.Matrix([[w_vars[ell][q] for q in range(t)] for ell in basis])
        e_polys[basis] = sympy.expand(block.det(method="berkowitz"))
        adj = block.adjugate(method="berkowitz")
        for j in range(nrows):
            target = sympy.Matrix([[_constant(matrix[j, v]) for v in col_idx]])
            product = target * adj  # 1 x t
            p_polys[j, basis] = {
                ell: sympy.expand(product[0, pos]) for pos, ell in enumerate(basis)
            }

    # F5: the cleared bilinear check. The dot product y_T(j) · x_S(i)
    # collapses to ell ∈ S ∩ T because the candidates vanish off S / T.
    g_polys: dict[tuple[int, int, Subset, Subset], sympy.Expr] = {}
    for i in range(ncols):
        for j in range(nrows):
            for s_basis in column_bases:
                for t_basis in row_bases:
                    shared = [ell for ell in s_basis if ell in t_basis]
                    dot = sum(
                        (p_polys[j, t_basis][ell] * n_polys[i, s_basis][ell] for ell in shared),
                        sympy.Integer(0),
                    )
                    g_polys[i, j, s_basis, t_basis] = sympy.expand(
                        dot - _constant(matrix[j, i]) * d_polys[s_basis] * e_polys[t_basis]
                    )

    # Selector skeleton, constraints 1-4 of paper-notes §9. The nonnegativity
    # atoms are the denominator-cleared forms N·D >= 0 / P·E >= 0 (degree
    # 2s-1 / 2t-1), valid under the nonzero guard in the same implication.
    at_least_one = tuple(
        [AtLeastOne(tuple(Selector("W", i, basis) for basis in column_bases)) for i in range(ncols)]
        + [AtLeastOne(tuple(Selector("A", j, basis) for basis in row_bases)) for j in range(nrows)]
    )
    implications: list[Implication] = []
    for i in range(ncols):
        for basis in column_bases:
            atoms = [Atom(d_polys[basis], "nonzero")]
            atoms += [
                Atom(sympy.expand(n_polys[i, basis][ell] * d_polys[basis]), "nonneg")
                for ell in basis
            ]
            implications.append(Implication((Selector("W", i, basis),), tuple(atoms)))
    for j in range(nrows):
        for basis in row_bases:
            atoms = [Atom(e_polys[basis], "nonzero")]
            atoms += [
                Atom(sympy.expand(p_polys[j, basis][ell] * e_polys[basis]), "nonneg")
                for ell in basis
            ]
            implications.append(Implication((Selector("A", j, basis),), tuple(atoms)))
    for i in range(ncols):
        for j in range(nrows):
            for s_basis in column_bases:
                for t_basis in row_bases:
                    implications.append(
                        Implication(
                            (Selector("W", i, s_basis), Selector("A", j, t_basis)),
                            (Atom(g_polys[i, j, s_basis, t_basis], "zero"),),
                        )
                    )

    # Sound strengthenings (see the System docstring / paper-notes §9):
    # variable nonnegativity and the anchor product A^U @ W_V = M^U_V ...
    unconditional: list[Atom] = [
        Atom(variable, "nonneg") for rows in (a_vars, w_vars) for row in rows for variable in row
    ]
    for p in range(s):
        for q in range(t):
            inner = sum(
                (a_vars[p][ell] * w_vars[ell][q] for ell in range(r)),
                sympy.Integer(0),
            )
            unconditional.append(
                Atom(sympy.expand(inner - _constant(matrix[row_idx[p], col_idx[q]])), "zero")
            )

    # ... plus the candidate anchors: a selected candidate for a column of V
    # (row of U) is that very column of W_V (row of A^U). Deliberately NOT
    # expanded: the D_S·w product shape is preserved through the backend's
    # structural translation, and empirically that shape is what lets
    # nlsat exploit the equations — flattened to monomials, the same
    # polynomials put UNSAT proofs out of reach.
    anchors: list[Implication] = []
    for q, i in enumerate(col_idx):
        for basis in column_bases:
            atoms = [
                Atom(d_polys[basis] * w_vars[ell][q] - n_polys[i, basis][ell], "zero")
                if ell in basis
                else Atom(w_vars[ell][q], "zero")
                for ell in range(r)
            ]
            anchors.append(Implication((Selector("W", i, basis),), tuple(atoms)))
    for p, j in enumerate(row_idx):
        for basis in row_bases:
            atoms = [
                Atom(e_polys[basis] * a_vars[p][ell] - p_polys[j, basis][ell], "zero")
                if ell in basis
                else Atom(a_vars[p][ell], "zero")
                for ell in range(r)
            ]
            anchors.append(Implication((Selector("A", j, basis),), tuple(atoms)))

    return System(
        matrix=matrix,
        r=r,
        s=s,
        t=t,
        row_set=row_idx,
        col_set=col_idx,
        a_vars=a_vars,
        w_vars=w_vars,
        column_bases=column_bases,
        row_bases=row_bases,
        d_polys=d_polys,
        e_polys=e_polys,
        n_polys=n_polys,
        p_polys=p_polys,
        g_polys=g_polys,
        at_least_one=at_least_one,
        implications=tuple(implications),
        unconditional=tuple(unconditional),
        anchors=tuple(anchors),
    )


def _to_fraction(value: sympy.Expr) -> Fraction:
    rational = sympy.Rational(value)  # raises if substitution left a symbol behind
    return Fraction(int(rational.p), int(rational.q))


def evaluate(system: System, a_values: Matrix, w_values: Matrix) -> SystemValuation:
    """Evaluate every family at the exact rational point ``(A^U, W_V)``.

    ``a_values`` is the ``s x r`` value of ``A^U`` (row ``p`` = row ``U[p]``
    of ``A``); ``w_values`` the ``r x t`` value of ``W_V``. Substitution and
    all downstream arithmetic are exact.
    """
    if a_values.shape != (system.s, system.r):
        raise ValueError(f"A^U values must be {(system.s, system.r)}, got {a_values.shape}")
    if w_values.shape != (system.r, system.t):
        raise ValueError(f"W_V values must be {(system.r, system.t)}, got {w_values.shape}")
    point: dict[sympy.Symbol, sympy.Rational] = {}
    for p in range(system.s):
        for ell in range(system.r):
            point[system.a_vars[p][ell]] = _constant(a_values[p, ell])
    for ell in range(system.r):
        for q in range(system.t):
            point[system.w_vars[ell][q]] = _constant(w_values[ell, q])

    def value(poly: sympy.Expr) -> Fraction:
        return _to_fraction(poly.xreplace(point))

    return SystemValuation(
        system=system,
        d_values={key: value(poly) for key, poly in system.d_polys.items()},
        e_values={key: value(poly) for key, poly in system.e_polys.items()},
        n_values={
            key: {ell: value(poly) for ell, poly in entry.items()}
            for key, entry in system.n_polys.items()
        },
        p_values={
            key: {ell: value(poly) for ell, poly in entry.items()}
            for key, entry in system.p_polys.items()
        },
        g_values={key: value(poly) for key, poly in system.g_polys.items()},
        unconditional_values=tuple(value(atom.poly) for atom in system.unconditional),
        anchor_values={
            implication.antecedents[0]: tuple(value(atom.poly) for atom in implication.atoms)
            for implication in system.anchors
        },
    )


def _relation_holds(value: Fraction, relation: Relation) -> bool:
    if relation == "zero":
        return value == 0
    if relation == "nonneg":
        return value >= 0
    return value != 0  # "nonzero"


@dataclass(frozen=True, eq=False)
class SystemValuation:
    """All family values at one rational point, plus the selector semantics.

    The ``*_holds`` predicates are the consequents of the §9 implications, so
    "the assignment where exactly the given selectors are true satisfies the
    skeleton" is exactly ``holds`` — what the golden tests check without any
    solver, and what a Phase 4 model must satisfy by construction.
    """

    system: System
    d_values: Mapping[Subset, Fraction]
    e_values: Mapping[Subset, Fraction]
    n_values: Mapping[tuple[int, Subset], Mapping[int, Fraction]]
    p_values: Mapping[tuple[int, Subset], Mapping[int, Fraction]]
    g_values: Mapping[tuple[int, int, Subset, Subset], Fraction]
    unconditional_values: tuple[Fraction, ...]
    anchor_values: Mapping[Selector, tuple[Fraction, ...]]

    def unconditional_holds(self) -> bool:
        """The selector-independent strengthenings: ``A^U, W_V ≥ 0``, anchor product."""
        pairs = zip(self.unconditional_values, self.system.unconditional, strict=True)
        return all(_relation_holds(value, atom.relation) for value, atom in pairs)

    def anchor_holds(self, selector: Selector) -> bool:
        """The candidate anchor guarded by ``selector`` (vacuous off ``U``/``V``).

        All anchor atoms are ``zero`` relations, so this is a plain
        all-zeros test of the evaluated atom polynomials.
        """
        values = self.anchor_values.get(selector)
        return values is None or all(value == 0 for value in values)

    def column_selector_holds(self, i: int, basis: Subset) -> bool:
        """Constraint 2 for ``sel_W[i, S]``: ``D_S ≠ 0`` and ``x_S(i) ≥ 0``."""
        d = self.d_values[basis]
        return d != 0 and all(self.n_values[i, basis][ell] * d >= 0 for ell in basis)

    def row_selector_holds(self, j: int, basis: Subset) -> bool:
        """Constraint 3 for ``sel_A[j, T]``: ``E_T ≠ 0`` and ``y_T(j) ≥ 0``."""
        e = self.e_values[basis]
        return e != 0 and all(self.p_values[j, basis][ell] * e >= 0 for ell in basis)

    def pair_holds(self, i: int, j: int, s_basis: Subset, t_basis: Subset) -> bool:
        """Constraint 4 for the pair: ``G_{i,j,S,T} = 0``."""
        return self.g_values[i, j, s_basis, t_basis] == 0

    def viable_column_selectors(self, i: int) -> tuple[Subset, ...]:
        """All bases ``S`` whose ``sel_W[i, S]`` consequent holds, in lex order."""
        return tuple(
            basis for basis in self.system.column_bases if self.column_selector_holds(i, basis)
        )

    def viable_row_selectors(self, j: int) -> tuple[Subset, ...]:
        """All bases ``T`` whose ``sel_A[j, T]`` consequent holds, in lex order."""
        return tuple(basis for basis in self.system.row_bases if self.row_selector_holds(j, basis))

    def holds(self, column_selection: Sequence[Subset], row_selection: Sequence[Subset]) -> bool:
        """Does selecting ``S(i) = column_selection[i]``, ``T(j) = row_selection[j]`` satisfy §9?

        The selection makes exactly one selector true per column/row, so
        constraint 1 is automatic; this checks constraints 2-4 plus the
        sound strengthenings (unconditional atoms and the anchors guarded
        by the selected selectors). A model with several selectors
        true per index satisfies strictly more implications, so any single
        choice from it also passes here.
        """
        m, n = self.system.matrix.shape
        if len(column_selection) != n or len(row_selection) != m:
            raise ValueError(f"need {n} column and {m} row selections")
        return (
            self.unconditional_holds()
            and all(
                self.column_selector_holds(i, basis) for i, basis in enumerate(column_selection)
            )
            and all(self.row_selector_holds(j, basis) for j, basis in enumerate(row_selection))
            and all(
                self.anchor_holds(Selector("W", i, basis))
                for i, basis in enumerate(column_selection)
            )
            and all(
                self.anchor_holds(Selector("A", j, basis)) for j, basis in enumerate(row_selection)
            )
            and all(
                self.pair_holds(i, j, s_basis, t_basis)
                for i, s_basis in enumerate(column_selection)
                for j, t_basis in enumerate(row_selection)
            )
        )

    def column_candidate(self, i: int, basis: Subset) -> Vector:
        """``x_S(i) ∈ Q^r``: zero off ``S``, ``N_{i,S,ell}/D_S`` on ``S``.

        The unique solution of ``A^U_S x = M^U_i`` supported on ``S``.
        Division happens here, on evaluated Fractions — never in formulas.
        """
        d = self.d_values[basis]
        if d == 0:
            raise ValueError(f"D_{basis} = 0: candidate x_{basis}({i}) is undefined")
        out = [Fraction(0)] * self.system.r
        for ell in basis:
            out[ell] = self.n_values[i, basis][ell] / d
        return tuple(out)

    def row_candidate(self, j: int, basis: Subset) -> Vector:
        """``y_T(j) ∈ Q^r``: zero off ``T``, ``P_{j,T,ell}/E_T`` on ``T``."""
        e = self.e_values[basis]
        if e == 0:
            raise ValueError(f"E_{basis} = 0: candidate y_{basis}({j}) is undefined")
        out = [Fraction(0)] * self.system.r
        for ell in basis:
            out[ell] = self.p_values[j, basis][ell] / e
        return tuple(out)

    def reconstruct(
        self, column_selection: Sequence[Subset], row_selection: Sequence[Subset]
    ) -> tuple[Matrix, Matrix]:
        """The factors ``(A, W)`` a selection defines: ``A^j = y_{T(j)}(j)``, ``W_i = x_{S(i)}(i)``.

        By Lemma 2.15 / paper-notes §9 this is an NMF of ``M`` whenever
        ``holds(column_selection, row_selection)`` — which the caller should
        have established; here only ``D ≠ 0`` / ``E ≠ 0`` is enforced (via
        the candidate constructors).
        """
        m, n = self.system.matrix.shape
        if len(column_selection) != n or len(row_selection) != m:
            raise ValueError(f"need {n} column and {m} row selections")
        left = Matrix(
            (self.row_candidate(j, basis) for j, basis in enumerate(row_selection)),
            ncols=self.system.r,
        )
        right = Matrix.from_cols(
            (self.column_candidate(i, basis) for i, basis in enumerate(column_selection)),
            nrows=self.system.r,
        )
        return left, right
