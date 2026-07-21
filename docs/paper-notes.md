# Paper notes — implementation digest

Source: Ankur Moitra, *An Almost Optimal Algorithm for Computing Nonnegative Rank*,
SIAM J. Comput. 45(1):156–173, 2016. Section/definition/lemma numbers
below are the paper's. This document restates everything the implementation needs in
code-friendly notation, records the one deliberate deviation from the paper (§9), and
collects the facts used by the driver's fast paths (§10) with their justifications.

Reviewed against the paper (full text, esp. §§2.1–2.4) on 2026-06-11.

---

## 1. Notation and dimension conventions

All matrices are over exact rationals (`ℚ`). "Nonnegative" always means *entrywise*
nonnegative. Indices in the paper are 1-based; code is 0-based — translate silently.

| Paper | Meaning | Code (numpy-style) | Shape |
|---|---|---|---|
| `M` | input matrix | `M` | `m×n` |
| `Mᵢ` | `i`-th **column** of `M` | `M[:, i]` | `m` |
| `Mʲ` | `j`-th **row** of `M` | `M[j, :]` | `n` |
| `M_U` | columns of `M` indexed by `U` | `M[:, U]` | `m×|U|` |
| `M^V` | rows of `M` indexed by `V` | `M[V, :]` | `|V|×n` |
| `M^U_i` | column `i` restricted to rows `U` | `M[U, i]` | `s` |
| `Mʲ_V` | row `j` restricted to columns `V` | `M[j, V]` | `t` |
| `A` | left factor | `A` | `m×r` |
| `W` | right factor | `W` | `r×n` |
| `A^U` | rows `U` of `A` (**variables** in §8) | `A[U, :]` | `s×r` |
| `A^U_S` | rows `U`, columns `S` of `A` | `A[U][:, S]` | `s×s` |
| `W_V` | columns `V` of `W` (**variables** in §8) | `W[:, V]` | `r×t` |
| `W^T_V` | rows `T` of `W_V` | `W[T][:, V]` | `t×t` |
| `Bᵢ` | ensemble member for `A` (Def 2.7) | — | `r×s` |
| `Cⱼ` | ensemble member for `W` | — | `t×r` |

Index-set conventions (a recurring source of bugs — keep them straight):

* `U ⊆ [m]`, `|U| = s` — row indices of `M`/`A` (`s = rank(A)`).
* `V ⊆ [n]`, `|V| = t` — column indices of `M`/`W` (`t = rank(W)`).
* `S, T ⊆ [r]` — subsets of the **inner** index: `S` indexes columns of `A` (and
  entries of a column `Wᵢ`); `T` indexes rows of `W` (and entries of a row `Aʲ`).

## 2. Problem statement (§1.1, Defs 2.1–2.2)

`rank₊(M)` = least `r` such that `M = AW` with `A ∈ ℚ₊^{m×r}`, `W ∈ ℚ₊^{r×n}`
("NMF of inner dimension `r`"). Equivalent views: sum of `r` nonnegative rank-1
matrices; `r` nonnegative vectors whose conic hull contains all columns of `M`.

`cone(A) = {Σᵢ αᵢAᵢ : αᵢ ≥ 0}` (Def 2.2). Given `A`, a nonnegative `W` with
`M = AW` exists iff every column `Mᵢ ∈ cone(A)`.

Basic bounds: `rank(M) ≤ rank₊(M) ≤ min(m, n)` for nonnegative `M`.

Decision problem: given `M ≥ 0` and `r`, decide `rank₊(M) ≤ r`. NP-hard (Vavasis);
any algorithm needs `(nm)^Ω(r)` under ETH (Arora et al. [2]); this paper achieves
`(nm)^O(r²)`.

## 3. Lex order on supports (Def 2.4) and `first()` (Def 2.12)

`supp(v) = {i : vᵢ ≠ 0}`. For finite sets `S, T ⊆ ℕ` written in increasing order
`S = {s₁ < … < s_k}`, `T = {t₁ < … < t_l}`:

* if `|S| < |T|`, then `S` is lex-before `T` (**size-first** — this differs from the
  standard lexicographic order on sets!);
* if `|S| = |T|`, the paper's rule: `S` before `T` iff ∃`i`: `sⱼ ≤ tⱼ` for all `j < i`
  and `sᵢ < tᵢ`.

**Equivalence (to be property-tested in Phase 1):** for strictly increasing
same-length sequences the paper's rule coincides with ordinary tuple-lex comparison
of `(s₁,…,s_k)` vs `(t₁,…,t_k)`. Proof: if the first differing index is `d` with
`s_d < t_d`, take `i = d` (earlier entries are equal). Conversely, given a witness
`i`, the first differing index `d ≤ i` has `s_d ≤ t_d` (from `j < i` clauses, or
`d = i`) and `s_d ≠ t_d`, hence `s_d < t_d`. So: *implement as size-first, then
tuple-lex*; keep the paper's literal definition as a test oracle.

`first(𝒮)` (Def 2.12; tie condition from Claim 2.13): among a collection of
vectors, return the one with lex-minimal support among the *nonnegative* ones;
`FAIL` if none is nonnegative **or** two nonnegative vectors tie for
lex-minimal support.

**Tie semantics (checked against the paper text, 2026-06-11):** Def 2.12 itself
only FAILs on "no nonnegative vector"; the tie-FAIL is Claim 2.13's ("two or
more nonnegative vectors tied for lexicographically earliest support"). `𝒮` is
a *set* of vectors and Lemma 2.14's proof needs the winner to be "the unique
vector", so equal vectors collapse: a tie means two **distinct** vectors
sharing the lex-min support. This matters — on a stable factorization, every
basis `S_k ⊇ supp(Wᵢ)` yields the *identical* candidate `B_k M^U_i = Wᵢ` (the
solution supported inside an independent set is unique), so vector-level
duplicates are the common case and FAILing on them would falsify Lemma 2.14.
Implemented as `lexorder.first()`, which returns the winner's index (smallest
index on duplicates) or `None` for FAIL.

## 4. Admissibility (Def 2.3)

`S ⊆ [r]` is *admissible* for `v ∈ ℚ^m` (w.r.t. `A`) iff `v ∈ cone(A_S)`, i.e.
∃`x ≥ 0` with `A_S x = v`. This is exact-rational LP feasibility. Phase 1
implements it via a small exact simplex (Bland's rule to preclude cycling); a basic
feasible solution is rational, which the stabilization procedure (§5) relies on.

## 5. Stability (Def 2.5) and stabilization (Lemma 2.6)

Let `M = AW` be an NMF. For each column `i` let `Sᵢ` = lex-first admissible subset
of columns of `A` for `Mᵢ`; for each row `j` let `Tⱼ` = lex-first admissible subset
of rows of `W` for `Mʲ`. The factorization is **stable** iff `supp(Wᵢ) = Sᵢ` and
`supp(Aʲ) = Tⱼ` for all `i, j`.

**Lemma 2.6.** Every NMF of inner dimension `r` can be converted to a stable one
with the same inner dimension. Procedure (alternating phases, preserving the
invariant `M = AW`, `A, W ≥ 0`):

```
W-phase: for each column i:
    Sᵢ ← lex-first admissible subset of columns of A for Mᵢ
    if Sᵢ is strictly lex-before supp(Wᵢ):
        Wᵢ ← any nonnegative solution of A_{Sᵢ} x = Mᵢ, zero-padded to ℝ^r
A-phase: symmetric, updating rows Aʲ using lex-first admissible row subsets of W.
Repeat until a full sweep changes nothing.
```

Termination: every update strictly lex-decreases one support and the order is
well-founded; the paper notes convergence may take exponentially many steps.
*Implementation note:* stabilization is **not** on the decision path — Phase 2
implements it only to manufacture stable fixtures for tests; the decision procedure
merely relies on stable factorizations *existing*.

## 6. Ensembles and recovery (§2.2: Def 2.7, Claims 2.9/2.11, Cor 2.10, Lemma 2.8)

Fix a stable `M = AW`, `s = rank(A)`, and `U ⊆ [m]` a set of `s` linearly
independent rows of `A`. Useful fact (paper, after Def 2.7): a set `S` of columns
of `A` is linearly independent iff the columns of `A^U_S` are.

Let `S₁, …, S_p ⊆ [r]` be **all** sets of `s` linearly independent columns of
`A^U`, in lex order; `p ≤ C(r, s) ≤ 2^r`. The **ensemble of `A` at `U`** is
`B₁, …, B_p` where `Bᵢ` is `r×s`, zero on rows outside `Sᵢ`, and `(A^U_{Sᵢ})⁻¹`
on rows `Sᵢ`. Intuition: if `x` is supported on `Sᵢ` then `x = Bᵢ(Ax)^U` — `Bᵢ`
inverts `A` on vectors supported by `Sᵢ`, reading only rows `U` of the image.

* **Claim 2.9:** `Wᵢ ∈ {B₁M^U_i, …, B_pM^U_i}`. (Stability ⇒ `supp(Wᵢ)` is a
  linearly *independent* column set — else a strictly smaller admissible support
  would exist — and independent sets extend to some basis `S_{i'}` by the matroid
  property; then `B_{i'}M^U_i = Wᵢ`.)
* **Corollary 2.10:** `supp(Wᵢ)` is a linearly independent set of columns of `A`.
* **Claim 2.11:** *every* candidate is column-consistent: `A·(B_{i'}M^U_i) = Mᵢ`
  for all `i'` (rows outside `U` are linear combinations of rows in `U`).
* **Lemma 2.8:** `Wᵢ` is the **unique** lex-min-support vector among the
  *nonnegative* candidates `{B₁M^U_i, …, B_pM^U_i}`.

Symmetrically with `t = rank(W)` and `V ⊆ [n]` a set of `t` linearly independent
columns of `W`: ensemble `C₁, …, C_q` (`q ≤ C(r, t)`), `Cⱼ` is `t×r`, zero on
columns outside `Tⱼ`, `(W^{Tⱼ}_V)⁻¹` on columns `Tⱼ`; `Aʲ` is the unique
lex-min-support nonnegative vector among `{Mʲ_V C₁, …, Mʲ_V C_q}`.

Phase 2 must verify Lemma 2.8 empirically on randomized stable fixtures — it is the
load-bearing structure theorem for everything downstream.

## 7. Take-1 encoding (§2.3) — recorded, not implemented

Variables: all entries of `B₁..B_p, C₁..C_q` (`rsp + rtq` of them). The Boolean
function `P` (Claim 2.13) is an AND over `(i, j)` of `P_{i,j}`: compute the
lex-first nonnegative candidates' indices `i', j'`, then check
`Mʲ_V C_{j'} B_{i'} M^U_i = Mʲᵢ`; `FAIL` on no-nonnegative-candidate or ties.
`P` is a function of the **signs** of three polynomial families: entries of
`B_{i'}M^U_i`, entries of `Mʲ_V C_{j'}`, and `Mʲ_V C_{j'} B_{i'} M^U_i − Mʲᵢ`.

* **Lemma 2.14 (completeness):** `P` passes on the ensembles of a stable
  factorization (uniqueness in Lemma 2.8 prevents spurious `FAIL`).
* **Lemma 2.15 (soundness):** if `P` passes, the `Wᵢ`/`Aʲ` selected by (2.1)/(2.2)
  form an NMF of inner dimension `r`. *Uses no stability/lex property — only
  nonnegativity and the product checks.* This is why §9's relaxation is sound.
* **Theorem 2.16:** ∃ choice of `s, t, U, V, p, q` and variable values making `P`
  pass ⟺ `rank₊(M) ≤ r`.

Why take 1 is not good enough: `p, q` can be `2^Ω(r)` — necessarily so (the
cross-polytope example at the end of §2.3: covering its convex hull by simplices
needs exponentially many), so the variable count `rsp + rtq` is exponential in `r`
and Renegar-style solvers cost `(#polys·deg)^O(#vars)`.

## 8. Take-2 encoding (§2.4) — the system we implement

**Cramer (Lemma 2.17):** `(R⁻¹)ʲᵢ = det(R₋ᵢ₋ⱼ)/det(R)`; in matrix form
`R⁻¹ = adj(R)/det(R)` with `adj` the adjugate (entries: signed `(s−1)`-minors,
hence polynomials of degree `s−1` in the entries of `R`).

Variables: entries of `A^U` (`s·r` of them) and of `W_V` (`r·t`) —
**`k = rs + rt ≤ 2r²` real variables**. Everything else becomes polynomial in
these, with `M`'s entries as rational constants.

Polynomial families emitted by the Phase 3 generator:

| # | Polynomial | Index range | Count | Degree |
|---|---|---|---|---|
| F1 | `D_S = det(A^U_S)` | `S ⊆ [r], |S| = s` | `C(r,s)` | `s` |
| F2 | `E_T = det(W^T_V)` | `T ⊆ [r], |T| = t` | `C(r,t)` | `t` |
| F3 | `N_{i,S,ℓ} = (adj(A^U_S)·M^U_i)_ℓ` | `i ∈ [n]`, `S`, `ℓ ∈ S` | `n·C(r,s)·s` | `s−1` |
| F4 | `P_{j,T,ℓ} = (Mʲ_V·adj(W^T_V))_ℓ` | `j ∈ [m]`, `T`, `ℓ ∈ T` | `m·C(r,t)·t` | `t−1` |
| F5 | `G_{i,j,S,T} = Σ_{ℓ∈S∩T} P_{j,T,ℓ}·N_{i,S,ℓ} − Mʲᵢ·D_S·E_T` | all `(i,j,S,T)` | `mn·C(r,s)·C(r,t)` | `≤ s+t ≤ 2r` |

Candidate vectors (conceptual only — formulas never contain division):

* column candidate `x_S(i) ∈ ℝ^r`: zero off `S`; on `S`, `x_S(i)_ℓ = N_{i,S,ℓ}/D_S`.
  This is the unique solution of `A^U_S x = M^U_i` supported on `S`, i.e.
  `B M^U_i` for the ensemble member with basis `S`.
* row candidate `y_T(j) ∈ ℝ^r`: zero off `T`; on `T`, `y_T(j)_ℓ = P_{j,T,ℓ}/E_T`.

Derived sign encodings (used by the backend, still division-free):

* `x_S(i)_ℓ ≥ 0` ⟺ `N_{i,S,ℓ}·D_S ≥ 0` (degree `2s−1`), valid under guard `D_S ≠ 0`;
* `y_T(j)_ℓ ≥ 0` ⟺ `P_{j,T,ℓ}·E_T ≥ 0` (degree `2t−1`), under `E_T ≠ 0`;
* `y_T(j)·x_S(i) = Mʲᵢ` ⟺ `G_{i,j,S,T} = 0`, under `D_S ≠ 0 ∧ E_T ≠ 0`
  (the dot product collapses to `ℓ ∈ S∩T` since the factors vanish off `S`/`T`).

For reference, the paper states the cleared system as "`rs + rt` variables and
`r(p+q) + (p+q) + mnpq` polynomials of degree at most `2r²`" — same structure with
`p = C(r,s)`, `q = C(r,t)` (their polynomial count is per-template, ours per
instantiated index; the asymptotics agree, and our sharper degree bound `≤ 2r` is
asserted in Phase 3 tests as a sanity check on the generator).

Note: which subsets `S` are "in the ensemble" is itself determined by the variables
(`S` is usable iff `D_S ≠ 0`), so no extra guessing of `p, q` or of the `Sᵢ` lists
remains in take 2 — the sign of `D_S`/`E_T` is part of the system.

## 9. Solver interface: the paper's `P`-oracle vs. our selector encoding

**The one deliberate deviation from the paper — review gate for Phase 4.**

The paper feeds Renegar's algorithm [37] a Boolean *function* `P` of the sign
vector of all polynomials; `P` deterministically picks the lex-first nonnegative
candidate per column/row and `FAIL`s on ties (it must be a function of signs).
SMT solvers take formulas, not sign-oracles, so we encode the choice
*existentially*:

* Boolean selectors `sel_W[i, S]` (`i ∈ [n]`, `|S| = s`) and `sel_A[j, T]`
  (`j ∈ [m]`, `|T| = t`);
* constraints:
  1. `⋁_S sel_W[i, S]` for each `i`; `⋁_T sel_A[j, T]` for each `j`;
  2. `sel_W[i, S] ⇒ D_S ≠ 0 ∧ ⋀_{ℓ∈S} N_{i,S,ℓ}·D_S ≥ 0`;
  3. `sel_A[j, T] ⇒ E_T ≠ 0 ∧ ⋀_{ℓ∈T} P_{j,T,ℓ}·E_T ≥ 0`;
  4. `sel_W[i, S] ∧ sel_A[j, T] ⇒ G_{i,j,S,T} = 0`, for **all** `(i, j)` pairs.

**Soundness** (no stability needed — mirrors Lemma 2.15): from a model, pick for
each `i` any selected `S(i)` and set `Wᵢ := x_{S(i)}(i)`; for each `j` any selected
`T(j)`, `Aʲ := y_{T(j)}(j)`. Constraints 2–3 give well-definedness and
nonnegativity; constraint 4 gives `AʲWᵢ = Mʲᵢ` for every pair, i.e. `M = AW` with
inner dimension `r`. Hence SAT ⇒ `rank₊(M) ≤ r` — *for every* choice of
`(s, t, U, V)`, so stray guesses can produce false negatives only, never false
positives.

**Completeness** (uses the paper's structure theorems): suppose `rank₊(M) ≤ r`.
By Lemma 2.6 a stable `M = AW` exists; let `s = rank(A)`, `t = rank(W)`, pick `U`
(independent rows of `A`) and `V` (independent columns of `W`) — the outer loop
reaches this `(s, t, U, V)`. Assign the variables the true `A^U, W_V`. For each
`i`: by Cor 2.10 + the matroid property, `supp(Wᵢ)` extends to a basis `S*` with
`D_{S*} ≠ 0`, and the Claim 2.9 computation gives `x_{S*}(i) = Wᵢ ≥ 0`; select it.
Symmetrically select `T*` with `y_{T*}(j) = Aʲ`. Then constraint 4 reads
`(AʲWᵢ − Mʲᵢ)·D_{S*}·E_{T*} = 0` ✓. All constraints hold ⇒ SAT.

**Sound strengthenings (Phase 4).** The shipped system adds constraints the
paper does not need but Z3's nlsat does (without them even 4×4 / r = 3
instances are out of reach; Renegar's algorithm has no such sensitivity —
its cost is driven by variable count alone). Adding constraints can never
break soundness — the SAT set only shrinks, and the soundness proof above
reads only constraints 1–4 — so each addition needs exactly one check:
*the completeness assignment (true stable `A^U, W_V`, bases extending the
supports) satisfies it.*

1. **Variable nonnegativity** `A^U ≥ 0`, `W_V ≥ 0` (entrywise, degree 1):
   stable factors are entrywise nonnegative, so their restrictions are. ✓
2. **Anchor product** `A^U · W_V = M^U_V` (`s·t` equations, degree 2):
   `M = AW` restricts to `(AW)^U_V = M^U_V`. ✓
3. **Candidate anchors** (selector-guarded): for the column `i = V[q]`,
   `sel_W[i, S] ⇒ (D_S·w_{ℓ,q} = N_{i,S,ℓ} for ℓ ∈ S) ∧ (w_{ℓ,q} = 0 off S)`,
   and symmetrically for the row `j = U[p]` with `E_T·a_{p,ℓ} = P_{j,T,ℓ}`.
   For the completeness assignment the selected basis `S*` contains
   `supp(Wᵢ)` and is independent, so the Claim 2.9 computation gives
   `x_{S*}(i) = Wᵢ` — i.e. the candidate *is* column `q` of `W_V`, entry for
   entry, zero off `S*` included. ✓ (At `s = t = r` these pin `W_V` as a
   function of `A^U`, which is what makes UNSAT proofs feasible for nlsat.)

None of this touches the selector logic: constraints 1–4 are exactly as
above, and a model's reconstruction argument is unchanged.

Consequences: lex-minimality and tie-`FAIL` are *not encoded* — they are exactly
what guarantees the candidate menu is complete (Lemma 2.8), i.e. they live in the
completeness proof, not in the formula. A paper-faithful "strict mode" (assert the
selected candidate is the lex-min nonnegative one) is an optional differential-
debugging aid, never required for correctness.

Default backend: Z3's `qfnra-nlsat` tactic (Jovanović & de Moura, IJCAR 2012) — a
*complete* decision procedure for quantifier-free nonlinear real arithmetic, i.e.
precisely ∃ℝ, returning models with real algebraic numbers. Renegar [37]/[38] or
Basu–Pollack–Roy [6] remain the asymptotic reference and a stretch backend.

## 10. Outer loop, fast paths, preprocessing — with justifications

```
decide_nnr(M, r):
    validate M ≥ 0, rational
    drop zero rows/columns; dedupe rows/columns equal up to positive scaling
    if M is empty or r ≥ min(m, n): return YES
    ρ = rank(M)                       # exact, over ℚ
    if ρ > r: return NO               # rank ≤ rank₊
    if ρ ≤ 2: return YES              # rank₊ = rank when rank ≤ 2 (see below)
    for s in ρ..min(r, m), t in ρ..min(r, n):
        for U ∈ C([m], s), V ∈ C([n], t):
            if backend.decide(build_system(M, r, s, t, U, V)) == SAT:
                return YES (+ model → Phase 5 factor recovery)
    return NO
```

Justifications (each becomes a tested code comment or lemma in the test suite):

* **Zero rows/columns removable:** deleting a column cannot raise `rank₊`
  (restrict `W`); re-adding a zero column needs only `Wᵢ = 0`. Symmetric for rows.
* **Positive-scaling duplicates removable:** if `Mᵢ = αM_k`, `α > 0`, re-adding
  costs only `Wᵢ = αW_k`. Symmetric for rows.
* **`s, t ≥ rank(M)`:** `M = AW` ⇒ `rank(M) ≤ min(rank(A), rank(W))`.
* **`rank(M) ≤ 2` ⇒ `rank₊ = rank`** (Cohen–Rothblum [12]; folklore): rank 1: a
  nonnegative rank-1 matrix equals `uvᵀ` with `u, v ≥ 0`. Rank 2: the columns span
  a 2-dim subspace; their conic hull is a pointed 2-dim cone (a line through 0 in
  the nonnegative orthant is trivial), hence has exactly two extreme rays, each
  spanned by an actual column; those two columns serve as `A`. From rank 3 on this
  fails badly (`rank 3` vs `rank₊ = Ω(√n)` examples, Fiorini et al. [15]).
* **`s = t = r` corner:** forced when `ρ = r`; then `C(r,s) = C(r,t) = 1`, the
  system is smallest (this is Arora et al.'s "simplicial" case) — first milestone
  target and the cheapest nontrivial NO instances.
* **Completeness of the loop** comes from §9; **soundness of early YES** likewise.
  A NO requires exhausting `Σ_{s,t} C(m,s)·C(n,t)` solver calls — inherent
  (matches the paper's `(nm)^O(r²)`), so log every `(s, t, U, V)` verdict: the
  audit log is the only NO artifact (no succinct certificate exists; see §12).

Block-diagonal additivity (test generator, not a fast path):
`rank₊(M₁ ⊕ M₂) = rank₊(M₁) + rank₊(M₂)`. A nonnegative rank-1 term has support
`supp(a)×supp(w)`, a combinatorial rectangle; nonnegative sums admit no
cancellation, so each term's support sits inside `supp(M₁⊕M₂)`, and a rectangle
meeting block 1's rows and block 2's columns would cover an off-diagonal zero.
Hence every term lives in one block (this is the paper's Claim 3.16 argument).

## 11. Guarantees we are implementing (Theorems 1.1 / 2.18)

* Decision in `poly(n, m, L)·(r·4^{r+1}·mn)^{c·r²}` time (`L` = max bit length of
  entries of `M`, `c` universal).
* Factor recovery: given `δ > 0`, if `rank₊(M) ≤ r`, output `Ã, W̃` entrywise
  within additive `δ` of true nonnegative factors, in extra `poly(log 1/δ)` time;
  entries are rationals of bit length `O(L·(r·4^{r+1}·mn)^{c·r²} + log 1/δ)`.
  (True factors may be irrational — δ-approximation is essential, not sloppiness.
  Phase 5: extract Z3's algebraic-number model, rationalize to precision δ, and
  independently verify, exactly where feasible or via certified interval bounds.)
* BSS model remark (not implemented): `poly(n, m) + (r·4^{r+1}·mn)^{c·r²}`.
* Near-optimality: `(nm)^{o(r)}` would give subexponential 3-SAT [2]; whether
  `(nm)^{o(r²)}` is possible is the paper's Open Question 1.

## 12. §3: fragile instances (optional `fragile.py`, test data only)

* **Theorem 1.2 / 3.17:** for every `r` there is a `3rn×3rn` nonnegative `N` with
  `rank₊(N) ≥ 4r`, yet every submatrix of fewer than `n` rows has `rank₊ ≤ 3r` —
  large submatrices certify nothing about `rank₊` (unlike ordinary rank and its
  `r×r` witnesses).
* Construction: an *intermediate polygon* gadget — `n` equilateral triangles
  inscribed in the unit circle, `S` = the `3n` vertices of their intersection,
  outer polygon `P = conv(⋃ᵢ Tᵢ^{(1−ε)})` (triangles shrunk to the circle of
  radius `1−ε`). No triangle fits between `S` and `P` (Claim 3.12), but dropping
  enough points always frees one of the `Tᵢ^{(1−ε)}` (Lemma 3.13 proves this for
  `|S′| < n/2`; Theorem 3.17 is stated with "< n rows" — **re-derive the exact
  constant before implementing**, the gap is immaterial to the paper's message).
* Bridge to matrices — **Lemma 3.14 (Vavasis):** if `rank(M) = r` and `M = UV`,
  then `rank₊(M) = r` iff ∃ invertible `r×r` `Q` with `UQ⁻¹ ≥ 0` and `QV ≥ 0`.
  Rows of `M` ↔ points, columns ↔ facets; block-diagonal boosting via Claim 3.16.
* Why it matters here: stress data on which submatrix-based heuristics must fail,
  and a concrete reminder that NO answers cannot be certified by a small witness.

## 13. Pitfall checklist (read before touching Phases 1–4)

1. Def 2.4 lex order is **size-first** — `∅` precedes everything; `{3}` precedes
   `{1, 2}`. Getting this wrong silently breaks stability and Lemma 2.8.
2. `M^U_i` is "column `i`, rows `U`" — superscripts restrict to rows, subscripts to
   columns, for every symbol (`A^U_S`, `W^T_V`, `Mʲ_V`).
3. `S, T` index the inner dimension `[r]`; `U, V` index `[m]`, `[n]`. Never mix.
4. `Bᵢ` is `r×s` (zero-padded inverse), `Cⱼ` is `t×r`; candidates `x_S(i)`,
   `y_T(j)` live in `ℝ^r`.
5. All formulas division-free: guard with `D_S ≠ 0` / `E_T ≠ 0`, multiply through
   (`N·D ≥ 0`, `G = 0`). Z3's total division semantics at 0 must never be relied on.
6. Exact arithmetic only — `Fraction`/`sympy.Rational`. A single float poisons
   every sign test.
7. Zero columns: lex-first admissible set is `∅` (size-first!), so stable `Wᵢ = 0`;
   preprocessing drops them anyway, but the core must not crash on them.
8. `s = t = r` ⇒ single ensemble member each (`adj`/`det` of one `r×r` matrix);
   make sure the generator handles `C(r,s) = 1` without special-casing bugs.
9. Renegar consumes `P` as a sign-vector *function* (hence the paper's tie-`FAIL`);
   our SMT encoding replaces it with selectors — do not "fix" one to look like the
   other (see §9 for which properties belong to which side).
10. The stabilization loop (Lemma 2.6) may take exponentially many steps — it is a
    test fixture generator, never a runtime component.
