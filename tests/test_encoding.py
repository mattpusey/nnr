"""Phase 3 golden tests for nnr.encoding — no solver involved.

Strategy (PLAN.md Phase 3): pin every polynomial family to ground truth
*before* any ∃R backend exists. Three layers:

* structure — family counts, degree bounds and the selector-skeleton shape
  match the closed forms of the PLAN.md §4 table;
* semantics — at random rational points, evaluated candidates really solve
  their defining Cramer systems (pins F1/F3 and F2/F4 to the independently
  tested exact linear algebra) and F5 equals its cleared bilinear meaning;
* the two §9 directions, concretely: on Phase 2 stable fixtures the
  paper-predicted selector assignment satisfies constraints 1-4 and
  reconstructs the exact stable factors (completeness), and *every*
  satisfying selection found by evaluation — at stable and at arbitrary
  points — reconstructs to a valid NMF of M (soundness, Lemma 2.15).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from fractions import Fraction
from itertools import combinations, islice, product
from math import comb

import pytest
import sympy
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from nnr.encoding import Selector, Subset, SystemValuation, build_system, evaluate
from nnr.lexorder import support
from nnr.linalg import (
    Matrix,
    det,
    independent_col_subsets,
    independent_row_subsets,
    rank,
)
from nnr.stability import stabilize, validate_nmf
from tests.strategies import matrices, nmf_instances, nonnegative_rationals, rationals

EncodingPoint = tuple[Matrix, int, int, int, Subset, Subset, Matrix, Matrix]


@st.composite
def encoding_points(draw: st.DrawFn) -> EncodingPoint:
    """``(M, r, s, t, U, V, A^U values, W_V values)`` — a system plus a point.

    Construction is syntactic (no independence precondition), so U, V are
    arbitrary index sets and the point values are arbitrary rationals —
    negative entries and singular blocks included, to exercise every sign
    path of the selector semantics.
    """
    r = draw(st.integers(1, 3), label="r")
    s = draw(st.integers(1, r), label="s")
    t = draw(st.integers(1, r), label="t")
    m = draw(st.integers(s, 3), label="m")
    n = draw(st.integers(t, 3), label="n")
    entries = nonnegative_rationals(high=3, max_denominator=2)
    matrix = draw(matrices(m, m, n, n, entries=entries), label="M")
    row_set = draw(st.sampled_from(sorted(combinations(range(m), s))), label="U")
    col_set = draw(st.sampled_from(sorted(combinations(range(n), t))), label="V")
    values = rationals(low=-3, high=3, max_denominator=2)
    a_values = draw(matrices(s, s, r, r, entries=values), label="A^U")
    w_values = draw(matrices(r, r, t, t, entries=values), label="W_V")
    return matrix, r, s, t, row_set, col_set, a_values, w_values


def _total_degree(poly: sympy.Expr) -> int:
    return 0 if poly == 0 else int(sympy.total_degree(poly))


# --- structure: counts, degrees, skeleton shape (PLAN.md §4 table) ------------------


@settings(max_examples=20)
@given(encoding_points())
def test_family_counts_and_degree_bounds(case: EncodingPoint) -> None:
    matrix, r, s, t, row_set, col_set, _, _ = case
    system = build_system(matrix, r, s, t, row_set, col_set)
    m, n = matrix.shape
    p_count, q_count = comb(r, s), comb(r, t)

    assert len(system.variables) == r * s + r * t == len(set(system.variables))
    assert system.column_bases == tuple(sorted(combinations(range(r), s)))
    assert system.row_bases == tuple(sorted(combinations(range(r), t)))

    # F1-F5 counts, exactly the closed forms of the table.
    assert len(system.d_polys) == p_count
    assert len(system.e_polys) == q_count
    assert sum(len(entry) for entry in system.n_polys.values()) == n * p_count * s
    assert sum(len(entry) for entry in system.p_polys.values()) == m * q_count * t
    assert len(system.g_polys) == m * n * p_count * q_count

    # Degrees. D_S/E_T are determinants of blocks of distinct symbols, so
    # their degree is exactly s/t; the rest degenerate when M entries vanish,
    # hence bounds — the sharp ones asserted here beat the paper's 2r²
    # (paper-notes §8).
    for d_poly in system.d_polys.values():
        assert _total_degree(d_poly) == s
    for e_poly in system.e_polys.values():
        assert _total_degree(e_poly) == t
    for n_entry in system.n_polys.values():
        for poly in n_entry.values():
            assert _total_degree(poly) <= s - 1
    for p_entry in system.p_polys.values():
        for poly in p_entry.values():
            assert _total_degree(poly) <= t - 1
    for g_poly in system.g_polys.values():
        assert _total_degree(g_poly) <= s + t <= 2 * r

    # Unconditional strengthenings: one nonneg atom per variable, then one
    # zero atom per anchor-product entry (degree exactly 2: the a·w
    # monomials have unit coefficients and cannot cancel).
    assert len(system.unconditional) == r * s + r * t + s * t
    variable_atoms = system.unconditional[: r * s + r * t]
    product_atoms = system.unconditional[r * s + r * t :]
    assert [atom.poly for atom in variable_atoms] == list(system.variables)
    assert all(atom.relation == "nonneg" for atom in variable_atoms)
    for atom in product_atoms:
        assert atom.relation == "zero"
        assert _total_degree(atom.poly) == 2

    # Anchors: one implication per (column of V, S) and (row of U, T), each
    # with one zero atom per inner index — D_S·w - N (degree ≤ s + 1) on the
    # basis, the bare variable off it.
    assert len(system.anchors) == t * p_count + s * q_count
    for implication in system.anchors:
        assert len(implication.antecedents) == 1
        selector = implication.antecedents[0]
        size = s if selector.side == "W" else t
        assert len(implication.atoms) == r
        assert all(atom.relation == "zero" for atom in implication.atoms)
        assert all(_total_degree(atom.poly) <= size + 1 for atom in implication.atoms)
    anchor_indices = {
        (selector.side, selector.index)
        for implication in system.anchors
        for selector in implication.antecedents
    }
    assert anchor_indices == {("W", i) for i in col_set} | {("A", j) for j in row_set}

    # Selector skeleton: one at-least-one clause per column and row ...
    assert len(system.at_least_one) == n + m
    for clause in system.at_least_one:
        sides = {selector.side for selector in clause.selectors}
        assert len(sides) == 1
        expected = p_count if sides == {"W"} else q_count
        assert len(clause.selectors) == expected
    # ... plus guard implications (constraints 2-3: a nonzero guard and the
    # cleared nonnegativity atoms of degree 2s-1 / 2t-1) and one G-atom
    # implication per (i, j, S, T) pair (constraint 4).
    assert len(system.implications) == n * p_count + m * q_count + m * n * p_count * q_count
    guards = [imp for imp in system.implications if len(imp.antecedents) == 1]
    pair_checks = [imp for imp in system.implications if len(imp.antecedents) == 2]
    assert len(guards) == n * p_count + m * q_count
    assert len(pair_checks) == m * n * p_count * q_count
    for implication in guards:
        selector = implication.antecedents[0]
        size = s if selector.side == "W" else t
        assert len(implication.atoms) == 1 + size
        assert implication.atoms[0].relation == "nonzero"
        for atom in implication.atoms[1:]:
            assert atom.relation == "nonneg"
            assert _total_degree(atom.poly) <= 2 * size - 1
    for implication in pair_checks:
        assert {selector.side for selector in implication.antecedents} == {"W", "A"}
        assert len(implication.atoms) == 1
        assert implication.atoms[0].relation == "zero"


# --- semantics: candidates solve their Cramer systems; F5 means what it says --------


@settings(max_examples=20)
@given(encoding_points())
def test_candidates_solve_their_defining_systems(case: EncodingPoint) -> None:
    matrix, r, s, t, row_set, col_set, a_values, w_values = case
    system = build_system(matrix, r, s, t, row_set, col_set)
    valuation = evaluate(system, a_values, w_values)
    m, n = matrix.shape

    # F1/F3: D_S is det(A^U_S) and, when nonzero, x_S(i) is the solution of
    # A^U_S x = M^U_i supported on S (paper-notes §8) — pinned against the
    # Phase 1 exact linear algebra, independently of any stability theory.
    for s_basis in system.column_bases:
        block = a_values.submatrix(cols=s_basis)
        assert valuation.d_values[s_basis] == det(block)
        if valuation.d_values[s_basis] == 0:
            continue
        for i in range(n):
            candidate = valuation.column_candidate(i, s_basis)
            assert set(support(candidate)) <= set(s_basis)
            restricted = [candidate[ell] for ell in s_basis]
            assert block.matvec(restricted) == tuple(matrix[u, i] for u in row_set)

    # F2/F4, symmetric: y_T(j) @ W^T_V = M^j_V.
    for t_basis in system.row_bases:
        block = w_values.submatrix(rows=t_basis)
        assert valuation.e_values[t_basis] == det(block)
        if valuation.e_values[t_basis] == 0:
            continue
        for j in range(m):
            candidate = valuation.row_candidate(j, t_basis)
            assert set(support(candidate)) <= set(t_basis)
            restricted = [candidate[ell] for ell in t_basis]
            assert block.transpose().matvec(restricted) == tuple(matrix[j, v] for v in col_set)

    # F5: G_{i,j,S,T} = (y_T(j) · x_S(i) - M^j_i) · D_S · E_T wherever the
    # candidates are defined — the denominator-cleared bilinear check.
    for s_basis in system.column_bases:
        d = valuation.d_values[s_basis]
        if d == 0:
            continue
        for t_basis in system.row_bases:
            e = valuation.e_values[t_basis]
            if e == 0:
                continue
            for i in range(n):
                x = valuation.column_candidate(i, s_basis)
                for j in range(m):
                    y = valuation.row_candidate(j, t_basis)
                    dot = sum((y[ell] * x[ell] for ell in range(r)), Fraction(0))
                    expected = (dot - matrix[j, i]) * d * e
                    assert valuation.g_values[i, j, s_basis, t_basis] == expected


# --- hand-computed pins (index/transpose slips are the #1 risk, PLAN.md §7) ---------


def test_hand_computed_system_r1() -> None:
    # M = [[2]], r = s = t = 1: D = a, E = w, N = P = 2, G = 4 - 2aw.
    system = build_system(Matrix([[2]]), 1, 1, 1, (0,), (0,))
    a = system.a_vars[0][0]
    w = system.w_vars[0][0]
    basis = (0,)
    assert system.d_polys[basis] == a
    assert system.e_polys[basis] == w
    assert system.n_polys[0, basis] == {0: sympy.Integer(2)}
    assert system.p_polys[0, basis] == {0: sympy.Integer(2)}
    assert sympy.expand(system.g_polys[0, 0, basis, basis] - (4 - 2 * a * w)) == 0
    assert [(atom.poly, atom.relation) for atom in system.unconditional] == [
        (a, "nonneg"),
        (w, "nonneg"),
        (sympy.expand(a * w - 2), "zero"),
    ]
    # Anchors: D·w - N = aw - 2 for the column, E·a - P = aw - 2 for the row.
    assert [(imp.antecedents, [atom.poly for atom in imp.atoms]) for imp in system.anchors] == [
        ((Selector("W", 0, basis),), [sympy.expand(a * w - 2)]),
        ((Selector("A", 0, basis),), [sympy.expand(a * w - 2)]),
    ]

    good = evaluate(system, Matrix([[1]]), Matrix([[2]]))
    assert good.holds([basis], [basis])
    assert good.reconstruct([basis], [basis]) == (Matrix([[1]]), Matrix([[2]]))
    bad = evaluate(system, Matrix([[1]]), Matrix([[1]]))  # 1 * 1 != 2: G = 2
    assert not bad.holds([basis], [basis])
    assert bad.g_values[0, 0, basis, basis] == 2


def test_hand_computed_adjugate_orientation_r2() -> None:
    # M = I_2, r = s = t = 2, U = V = (0, 1). adj([[a00, a01], [a10, a11]]) =
    # [[a11, -a01], [-a10, a00]], so the N/P entries below pin the adjugate
    # orientation and the row-vs-column sides of F3/F4 simultaneously.
    system = build_system(Matrix.identity(2), 2, 2, 2, (0, 1), (0, 1))
    a = system.a_vars
    w = system.w_vars
    basis = (0, 1)
    assert sympy.expand(system.d_polys[basis] - (a[0][0] * a[1][1] - a[0][1] * a[1][0])) == 0
    assert sympy.expand(system.e_polys[basis] - (w[0][0] * w[1][1] - w[0][1] * w[1][0])) == 0
    # Column side: N(i, S) = adj(A^U_S) @ M^U_i with M^U_0 = (1, 0), M^U_1 = (0, 1).
    assert system.n_polys[0, basis] == {0: a[1][1], 1: -a[1][0]}
    assert system.n_polys[1, basis] == {0: -a[0][1], 1: a[0][0]}
    # Row side: P(j, T) = M^j_V @ adj(W^T_V) with M^0_V = (1, 0), M^1_V = (0, 1).
    assert system.p_polys[0, basis] == {0: w[1][1], 1: -w[0][1]}
    assert system.p_polys[1, basis] == {0: -w[1][0], 1: w[0][0]}


def test_simplicial_corner_worked_example() -> None:
    # The Phase 2 worked example at r = s = t = 3: C(3,3) = 1, single basis,
    # no special-casing (paper-notes §13.8). U = V = everything, so the
    # "variables" are all of A and W and the selection is forced.
    left = Matrix([[1, 0, 0], [0, 1, 0], [1, 1, 2]])
    right = Matrix([[2, 0, 1], [0, 1, 1], [0, 0, 3]])
    matrix = left @ right
    system = build_system(matrix, 3, 3, 3, (0, 1, 2), (0, 1, 2))
    assert len(system.column_bases) == len(system.row_bases) == 1
    valuation = evaluate(system, left, right)
    basis = (0, 1, 2)
    assert valuation.holds([basis] * 3, [basis] * 3)
    assert valuation.reconstruct([basis] * 3, [basis] * 3) == (left, right)


# --- completeness, concretely (paper-notes §9, second half) -------------------------


def _extending_basis(
    bases: tuple[Subset, ...], supp: Subset, dets: Mapping[Subset, Fraction]
) -> Subset:
    """The lex-first basis containing ``supp`` with a nonzero determinant.

    Corollary 2.10 + the matroid property guarantee one exists on a stable
    fixture; failing to find one is a genuine test failure.
    """
    found = next(
        (b for b in bases if set(supp) <= set(b) and dets[b] != 0),
        None,
    )
    assert found is not None, f"no independent basis extends support {supp}"
    return found


@settings(max_examples=15)
@given(nmf_instances())
def test_completeness_on_stable_fixtures(instance: tuple[Matrix, Matrix, Matrix]) -> None:
    matrix, raw_left, raw_right = instance
    left, right = stabilize(matrix, raw_left, raw_right)
    s, t = rank(left), rank(right)
    assume(s >= 1 and t >= 1)  # s = 0 means M = 0; the driver never encodes that
    r = left.ncols
    row_set = next(iter(independent_row_subsets(left, s)))
    col_set = next(iter(independent_col_subsets(right, t)))
    system = build_system(matrix, r, s, t, row_set, col_set)
    valuation = evaluate(system, left.submatrix(rows=row_set), right.submatrix(cols=col_set))

    # The §9 completeness argument, step by step: assign the true A^U, W_V
    # and select, per column/row, a basis extending its (independent,
    # Cor 2.10) support. Claim 2.9's computation then makes every selected
    # candidate equal the true column/row.
    column_selection = [
        _extending_basis(system.column_bases, support(right.col(i)), valuation.d_values)
        for i in range(matrix.ncols)
    ]
    row_selection = [
        _extending_basis(system.row_bases, support(left.row(j)), valuation.e_values)
        for j in range(matrix.nrows)
    ]
    assert valuation.holds(column_selection, row_selection)
    # Stronger than "some NMF": the reconstruction is exactly the stable one.
    assert valuation.reconstruct(column_selection, row_selection) == (left, right)


# --- soundness, concretely (Lemma 2.15: any satisfying selection is an NMF) ---------


def _satisfying_selections(
    valuation: SystemValuation, limit: int
) -> Iterator[tuple[list[Subset], list[Subset]]]:
    """All selector assignments satisfying constraints 1-4, by exhaustion.

    Enumerates the product of per-index viable selectors (constraints 2-3)
    and filters by the pair checks (constraint 4), yielding at most ``limit``
    combinations' worth of work — evaluation-only, no solver.
    """
    m, n = valuation.system.matrix.shape
    column_options = [valuation.viable_column_selectors(i) for i in range(n)]
    row_options = [valuation.viable_row_selectors(j) for j in range(m)]
    if any(not options for options in column_options + row_options):
        return
    for combo in islice(product(*column_options, *row_options), limit):
        column_selection, row_selection = list(combo[:n]), list(combo[n:])
        if all(
            valuation.pair_holds(i, j, s_basis, t_basis)
            for i, s_basis in enumerate(column_selection)
            for j, t_basis in enumerate(row_selection)
        ):
            yield column_selection, row_selection


@settings(max_examples=15)
@given(nmf_instances())
def test_soundness_every_selection_at_a_stable_point(
    instance: tuple[Matrix, Matrix, Matrix],
) -> None:
    # At a stable point at least one satisfying selection exists (the
    # completeness test's), but there may be many others — e.g. different
    # bases extending the same support. Lemma 2.15 says every single one
    # reconstructs to a valid NMF; check them all. (The helper enumerates
    # by constraints 1-4 only — Lemma 2.15's hypotheses — so this remains
    # a test of the *paper's* soundness even though the shipped system is
    # strengthened by anchors; ``holds`` on the full system is exercised by
    # the completeness test above.)
    matrix, raw_left, raw_right = instance
    left, right = stabilize(matrix, raw_left, raw_right)
    s, t = rank(left), rank(right)
    assume(s >= 1 and t >= 1)
    r = left.ncols
    row_set = next(iter(independent_row_subsets(left, s)))
    col_set = next(iter(independent_col_subsets(right, t)))
    system = build_system(matrix, r, s, t, row_set, col_set)
    valuation = evaluate(system, left.submatrix(rows=row_set), right.submatrix(cols=col_set))
    found = 0
    for column_selection, row_selection in _satisfying_selections(valuation, limit=200):
        reconstructed_left, reconstructed_right = valuation.reconstruct(
            column_selection, row_selection
        )
        validate_nmf(matrix, reconstructed_left, reconstructed_right)
        found += 1
    assert found >= 1  # completeness guarantees the canonical selection shows up


@settings(max_examples=20)
@given(encoding_points())
def test_soundness_at_arbitrary_points(case: EncodingPoint) -> None:
    # Soundness needs no stability and no relation between the point and any
    # factorization (paper-notes §9): whenever a selection satisfies the
    # constraints — at ANY variable values, negative entries included — the
    # reconstruction must be an exact NMF of M. Vacuous for most random
    # points (G = 0 is thin); zero/sparse matrices provide steady hits.
    matrix, r, s, t, row_set, col_set, a_values, w_values = case
    system = build_system(matrix, r, s, t, row_set, col_set)
    valuation = evaluate(system, a_values, w_values)
    for column_selection, row_selection in _satisfying_selections(valuation, limit=50):
        reconstructed_left, reconstructed_right = valuation.reconstruct(
            column_selection, row_selection
        )
        validate_nmf(matrix, reconstructed_left, reconstructed_right)


# --- input validation ----------------------------------------------------------------


def test_build_system_validates_input() -> None:
    matrix = Matrix.identity(2)
    with pytest.raises(ValueError, match="nonnegative"):
        build_system(Matrix([[-1]]), 1, 1, 1, (0,), (0,))
    with pytest.raises(ValueError, match="at least 1"):
        build_system(matrix, 0, 1, 1, (0,), (0,))
    with pytest.raises(ValueError, match="1 <= s"):
        build_system(matrix, 1, 2, 1, (0, 1), (0,))
    with pytest.raises(ValueError, match="strictly increasing"):
        build_system(matrix, 2, 2, 1, (1, 0), (0,))
    with pytest.raises(ValueError, match="outside range"):
        build_system(matrix, 2, 2, 1, (0, 2), (0,))
    with pytest.raises(ValueError, match=r"\|U\|"):
        build_system(matrix, 2, 2, 1, (0,), (0,))
    with pytest.raises(ValueError, match=r"\|V\|"):
        build_system(matrix, 2, 1, 2, (0,), (0,))


def test_evaluate_and_valuation_validate_input() -> None:
    system = build_system(Matrix([[1]]), 2, 1, 1, (0,), (0,))
    with pytest.raises(ValueError, match=r"A\^U values"):
        evaluate(system, Matrix([[1]]), Matrix([[1], [0]]))
    with pytest.raises(ValueError, match="W_V values"):
        evaluate(system, Matrix([[0, 1]]), Matrix([[1]]))
    valuation = evaluate(system, Matrix([[0, 1]]), Matrix([[1], [0]]))
    # Singular blocks: candidates are undefined, selectors must not hold.
    assert not valuation.column_selector_holds(0, (0,))  # D_{(0,)} = a_0_0 = 0
    assert not valuation.row_selector_holds(0, (1,))  # E_{(1,)} = w_1_0 = 0
    with pytest.raises(ValueError, match="undefined"):
        valuation.column_candidate(0, (0,))
    with pytest.raises(ValueError, match="undefined"):
        valuation.row_candidate(0, (1,))
    with pytest.raises(ValueError, match="selections"):
        valuation.holds([], [])
    with pytest.raises(ValueError, match="selections"):
        valuation.reconstruct([], [])
