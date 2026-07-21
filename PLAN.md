# Implementation Plan — Moitra's Nonnegative Rank Algorithm

**Source:** Ankur Moitra, *An Almost Optimal Algorithm for Computing Nonnegative Rank*,
SIAM J. Comput. 45(1):156–173, 2016.

**Goal:** an exact, tested implementation of the paper's decision procedure for
"is `rank₊(M) ≤ r`?" — running in `(nm)^O(r²)` — plus recovery of δ-approximate
nonnegative factors `A, W` (Theorem 1.1), exposed as a Python library and CLI.

---

## 1. What the paper gives us (implementation view)

Input: a nonnegative `m×n` rational matrix `M`, target inner dimension `r`.
`rank₊(M) ≤ r` iff `M = AW` for entrywise-nonnegative `A (m×r)`, `W (r×n)`.

The algorithm is a reduction to the existential theory of the reals (∃ℝ) with
**few variables**, plus an outer brute-force loop:

1. **Stability normal form (§2.1).** Every NMF can be converted (Lemma 2.6) into a
   *stable* one (Def 2.5): each column `Wᵢ` has support equal to the
   lexicographically-first *admissible* subset of columns of `A` for `Mᵢ`
   (admissible = `Mᵢ ∈ cone(A_S)`, Def 2.3), and symmetrically for rows `Aʲ`
   w.r.t. rows of `W`. The lex order on supports (Def 2.4) is **size-first**:
   smaller sets precede larger ones — this differs from the standard lex order.

2. **Few entries determine everything (§2.2).** For a stable factorization with
   `s = rank(A)`, `U ⊆ [m]` a set of `s` linearly independent rows of `A`, and
   `S₁,…,S_p ⊆ [r]` the sets of `s` linearly independent columns of `A^U`
   (`p ≤ C(r,s) ≤ 2^r`), define the *ensemble* `B₁,…,B_p` (Def 2.7):
   `B_i` is `r×s`, zero outside rows `S_i`, and `(A^U_{S_i})⁻¹` on rows `S_i`.
   **Lemma 2.8:** `Wᵢ` is the unique lex-min-support nonnegative vector among
   the candidates `{B₁M^U_i, …, B_pM^U_i}`. Symmetrically, with `t = rank(W)`,
   `V ⊆ [n]` a set of `t` independent columns of `W`, and ensemble `C₁,…,C_q`
   (`C_j` is `t×r`, `(W^{T_j}_V)⁻¹` zero-padded), `Aʲ` is recovered from
   `{Mʲ_V C₁, …, Mʲ_V C_q}`.

3. **Semialgebraic encoding with 2r² variables (§2.4).** Take the entries of
   `A^U` (`s·r` variables) and `W_V` (`r·t` variables) as the only unknowns —
   `rs + rt ≤ 2r²` total. By Cramer's rule every ensemble entry is a ratio of
   determinant polynomials in these variables; clearing denominators turns the
   feasibility test of §2.3 (Claim 2.13 / Theorem 2.16) into a Boolean function
   `P` of the **signs** of low-degree polynomials. The set is nonempty iff
   `rank₊(M) ≤ r` (Lemmas 2.14 + 2.15).

4. **Outer loop + ∃ℝ solver.** Guess `s, t ∈ {1..r}` and the index sets
   `U ∈ C([m],s)`, `V ∈ C([n],t)`; for each guess, decide nonemptiness of the
   semialgebraic set (paper: Renegar [37]; δ-approximate solution recovery:
   Renegar [38]). Any satisfying assignment yields explicit factors; if all
   guesses fail, answer NO.

Section 3 (fragile instances) is a lower-bound construction — `rank₊` is not
certified by large submatrices. Not needed for the algorithm; we use it only as
an optional adversarial test generator.

---

## 2. Scope and honest expectations

* **In scope:** exact decision `rank₊(M) ≤ r`; exact computation of `rank₊(M)`
  by searching over `r`; δ-approximate factor recovery with independent
  verification; a trivially-correct baseline oracle for cross-checking.
* **Out of scope (stretch only):** a from-scratch implementation of Renegar's
  algorithm [37, 38] or Basu–Pollack–Roy [6]. These are research-grade projects
  on their own. We instead define a pluggable ∃ℝ backend and default to Z3's
  `nlsat`, which is a *complete* decision procedure for quantifier-free
  nonlinear real arithmetic — i.e., exactly ∃ℝ — so exactness is preserved.
* **Practical limits:** the runtime is `(nm)^O(r²)` with large constants; ∃ℝ
  solvers degrade quickly past ~20–30 real variables. Realistic end-to-end
  targets: `r ≤ 3–4`, matrices up to roughly `8×8`. The deliverable's value is a
  *correct, certified reference implementation* of an algorithm that (to our
  knowledge) has no public implementation — not a high-performance NMF tool.

---

## 3. Key design decisions

| Decision | Choice | Rationale |
|---|---|---|
| Language | Python 3.11+ | `sympy` exact linear algebra, `z3-solver` bindings, fast iteration. Hot spots can move to Rust later (Phase 6). |
| Arithmetic | Exact rationals everywhere (`fractions.Fraction` / sympy `Rational`) | The algorithm is exact; floating point would invalidate sign tests and determinant logic. |
| ∃ℝ solver | Backend interface; default **Z3 `nlsat`** (QF_NRA) | Complete for ∃ℝ, returns models with real algebraic numbers, mature bindings. Optional adapters: Mathematica `Reduce`, QEPCAD B. Renegar = stretch. |
| Encoding of `P` | **Selector Booleans instead of the lex-first oracle** (see below) | Renegar's framework consumes `P` as a sign-vector oracle; SMT solvers don't. The selector encoding is equivalent and much simpler. |
| Polynomials | Denominator-cleared forms only (no division in formulas) | Matches the paper; avoids Z3's total-division semantics at `det = 0`. |

### The one deliberate deviation from the paper (and why it is sound)

The paper's Boolean function `P` (Claim 2.13) deterministically *computes* the
lex-first nonnegative candidate for every column/row and FAILs on ties. That is
needed because Renegar's algorithm consumes `P` as an oracle on sign vectors.
With an SMT solver we may instead **existentially choose** the candidate sets:

* Boolean selectors `sel_W[i, S]` for each column `i ∈ [n]` and each `S ⊆ [r]`,
  `|S| = s`; and `sel_A[j, T]` for each row `j ∈ [m]`, `|T| = t`.
* Constraints:
  1. each `i` has at least one selected `S`; each `j` at least one `T`;
  2. `sel_W[i,S] ⇒ det(A^U_S) ≠ 0` and the candidate `x_S(i)` is ≥ 0 entrywise;
  3. `sel_A[j,T] ⇒ det(W^T_V) ≠ 0` and the candidate `y_T(j)` is ≥ 0 entrywise;
  4. `sel_W[i,S] ∧ sel_A[j,T] ⇒ G_{i,j,S,T} = 0` (the cleared bilinear check,
     §4 below) for **all** pairs `(i, j)`.

**Soundness** is Lemma 2.15 verbatim and never used lex-minimality: any model
defines `Wᵢ := x_{S_i}(i) ≥ 0`, `Aʲ := y_{T_j}(j) ≥ 0` with `AʲWᵢ = Mʲᵢ` for all
`(i,j)`, i.e. a valid NMF of inner dimension `r`.
**Completeness** is where the paper's machinery earns its keep: by Lemma 2.6 a
stable factorization exists; by Claim 2.9/Corollary 2.10 each `supp(Wᵢ)` is an
independent set extendable to some basis `S` with `x_S(i) = Wᵢ`; ditto rows. So
setting the variables to the true `A^U, W_V` and selecting those sets satisfies
everything. Tie-handling/FAIL becomes unnecessary.

This argument must be written out in `docs/paper-notes.md` (Phase 0) and is a
review gate for Phase 4. A "strict mode" that also asserts lex-minimality is an
optional debugging aid, not a correctness requirement.

---

## 4. The constraint system, made explicit (build target for Phase 3)

Fix `s, t, U (|U|=s), V (|V|=t)`. Variables: `A^U ∈ ℚ^{s×r}` (entries `a_{u,ℓ}`),
`W_V ∈ ℚ^{r×t}` (entries `w_{ℓ,v}`) — `rs + rt ≤ 2r²` real variables.

Polynomial families (all over the variables; `M` entries are rational constants):

| # | Polynomial | Index range | Count | Degree |
|---|---|---|---|---|
| F1 | `D_S = det(A^U_S)` | `S ⊆ [r], |S| = s` | `C(r,s)` | `s` |
| F2 | `E_T = det(W^T_V)` | `T ⊆ [r], |T| = t` | `C(r,t)` | `t` |
| F3 | `N_{i,S,ℓ} = (adj(A^U_S) · M^U_i)_ℓ` | `i ∈ [n], S, ℓ ∈ S` | `n·C(r,s)·s` | `s−1` |
| F4 | `P_{j,T,ℓ} = (Mʲ_V · adj(W^T_V))_ℓ` | `j ∈ [m], T, ℓ ∈ T` | `m·C(r,t)·t` | `t−1` |
| F5 | `G_{i,j,S,T} = Σ_{ℓ∈S∩T} P_{j,T,ℓ}·N_{i,S,ℓ} − Mʲᵢ·D_S·E_T` | all `(i,j,S,T)` | `mn·C(r,s)·C(r,t)` | `≤ s+t ≤ 2r` |

Candidate vectors (never materialized as formulas with division):
`x_S(i) ∈ ℝ^r` is zero off `S` and `x_S(i)_ℓ = N_{i,S,ℓ}/D_S` on `S`;
`y_T(j) ∈ ℝ^r` is zero off `T` and `y_T(j)_ℓ = P_{j,T,ℓ}/E_T` on `T`.
Sign encodings: `x_S(i)_ℓ ≥ 0` becomes `N_{i,S,ℓ}·D_S ≥ 0` (degree `2s−1`),
guarded by `D_S ≠ 0`; similarly for `y`. Equality checks use F5 directly.

These match the paper's "degree at most `2r²`" bound with room to spare; we
assert our sharper bounds (`≤ 2r`) in tests as a sanity check on the generator.

Outer enumeration (Phase 4 driver):

```
decide_nnr(M, r):
    preprocess: drop zero rows/cols; dedupe rows/cols equal up to positive scaling
                (both preserve rank₊); validate M ≥ 0, rational
    if M is empty or r ≥ min(m, n): return YES (trivial factorization)
    ρ = rank(M)              # exact, over ℚ
    if ρ > r:  return NO     # rank ≤ rank₊
    if ρ ≤ 2:  return YES    # rank₊ = rank for rank ≤ 2 (Cohen–Rothblum folklore)
    for s in ρ..min(r, m), t in ρ..min(r, n):      # rank(M) ≤ min(rank A, rank W)
        for U in C([m], s), V in C([n], t):
            φ = build_system(M, r, s, t, U, V)     # §4 families + selectors (§3)
            if backend.decide(φ) == SAT:
                return YES (+ model → factors, Phase 5)
    return NO
```

`s = t = r` (forced when `ρ = r`) degenerates to a single ensemble member
(`p = q = 1`) — the easy "simplicial" case of Arora et al. — and should be the
first end-to-end milestone since the formulas are smallest there.

---

## 5. Phases

### Phase 0 — Scaffolding and paper digest (size: S)

* Python package skeleton (`pyproject.toml`, `src/nnr/`, `tests/`), pinned deps:
  `sympy`, `z3-solver`, `pytest`, `hypothesis`; lint/type: `ruff`, `mypy`.
* CI (GitHub Actions): lint + fast test suite on push; `slow` marker for
  solver-heavy tests, run manually/nightly.
* `docs/paper-notes.md`: every definition/lemma restated in implementation
  notation (esp. Def 2.4 size-first lex order, Def 2.5 stability, Def 2.7
  ensembles, Claim 2.13, Lemmas 2.6/2.8/2.15, Theorem 2.16), the selector-
  encoding equivalence argument from §3 above, and the F1–F5 table from §4.
* **Exit:** CI green on an empty package; notes reviewed against the PDF.

### Phase 1 — Exact linear algebra and combinatorial core (size: M)

* `linalg.py`: rational matrices; exact rank/RREF; `det`, `adj` (adjugate);
  enumeration of size-k subsets and of linearly independent row/column subsets;
  solving `A_S x = b` exactly.
* `lexorder.py`: Def 2.4 support ordering (**size-first**, then entrywise) +
  `first()` of Def 2.12 (returns lex-min-support nonnegative vector, or FAIL on
  none/tie — tie semantics kept for strict mode and tests).
* `lp.py`: exact rational LP feasibility for cone membership
  `v ∈ cone(A_S)` (Def 2.3 admissibility): small exact simplex with Bland's
  rule (no cycling), ~200 lines, or Fourier–Motzkin for tiny dimensions.
* **Tests:** hypothesis property tests (e.g., `adj(R)·R = det(R)·I`; LP
  feasibility agrees with brute-force vertex enumeration on tiny cones; lex
  order is a total order consistent with Def 2.4).
* **Exit:** property suite green; admissibility oracle validated.

### Phase 2 — Stability machinery and ground-truth fixtures (size: M)

* `stability.py`:
  * `is_stable(M, A, W)` (Def 2.5) using Phase 1 admissibility + lex order;
  * `stabilize(M, A, W)` — alternating W-phase/A-phase of Lemma 2.6, with the
    invariant checks (`M = AW`, nonnegativity, supports strictly lex-decreasing
    per update) asserted at each step;
  * `ensemble(A, U)` / `ensemble(W, V)` (Def 2.7) from explicit factors.
* `baseline.py`: **Cohen–Rothblum oracle** — the naive encoding with variables
  `A (m×r), W (r×n)`, constraints `A,W ≥ 0 ∧ AW = M`, shipped to Z3. Hopeless
  asymptotically, fine for tiny instances; this is the cross-checking oracle
  for everything downstream.
* **Tests (this phase is the empirical verification of §2.1–2.2):**
  * generate random rational `A, W` → `M = AW`; stabilize; check `is_stable`;
  * on stable factorizations, verify **Lemma 2.8 end-to-end**: `Wᵢ` equals the
    unique lex-min nonnegative candidate among `{B_k M^U_i}` for every valid
    `U`; symmetrically for rows;
  * verify Corollary 2.10 (supports are independent sets).
* **Exit:** Lemma 2.8 property test green over randomized corpora; baseline
  oracle agrees with hand-known values (`I₃`, rank-1, rank-2 cases).

### Phase 3 — Symbolic constraint generator (take 2, §2.4) (size: M)

* `encoding.py`: given `(M, r, s, t, U, V)`, build families F1–F5 as sympy
  polynomials in the `rs + rt` variables; emit a backend-neutral IR
  (polynomial atoms + the selector-Boolean skeleton of §3).
* Degree/count assertions per the §4 table.
* **Golden tests (no solver needed):** take Phase 2 stable fixtures, substitute
  the true `A^U, W_V` into F1–F5 and confirm: the paper-predicted selector
  assignment satisfies constraints 1–4 (completeness, concretely); and for
  random *satisfying* assignments found by evaluation, reconstructing `A, W`
  yields `M = AW` exactly (soundness, concretely).
* **Exit:** golden tests green; generated system sizes match the closed forms.

### Phase 4 — ∃ℝ backend and full decision procedure (size: L)

* `backends/base.py`: `decide(system) -> SAT(model) | UNSAT`, timeout support.
* `backends/z3_nlsat.py`: translate IR → Z3 (`Real` vars, `Bool` selectors,
  cleared-form atoms); force the `nlsat` tactic for QF_NRA; extract algebraic-
  number models.
* `decide.py`: the driver from §4 — preprocessing, fast paths, `(s,t,U,V)`
  enumeration, early exit, structured logging of the search.
* **Tests:**
  * cross-validation vs the Cohen–Rothblum oracle on a randomized corpus of
    tiny matrices (≤ 4×4, r ≤ 3), both YES and NO instances;
  * known values: `rank₊(I_n) = n` (n ≤ 4); products `M = AW` are YES at `r`;
    `rank(M) > r` instances are NO; block-diagonal additivity spot checks
    (sound for rank₊ — rank-1 nonnegative terms have rectangular support and
    cannot straddle blocks);
  * the simplicial corner `s = t = r` first (smallest formulas);
  * stress (marked `slow`, allowed to time out): 4×4 linear EDM
    `M_{ij} = (i−j)²` (rank 3; decide r = 3), regular-hexagon slack matrix
    (rank 3, rank₊ = 5; decide r = 4 → NO, r = 5 → YES).
* **Review gate:** the selector-encoding equivalence write-up from Phase 0 is
  re-checked against the implemented constraints before declaring this phase
  done.
* **Exit:** oracle agreement 100% on the corpus; at least one nontrivial NO
  (e.g., EDM at r = 3 has ρ = r = 3, hence the cheap simplicial case) and one
  nontrivial YES verified end-to-end.

### Phase 5 — Factor recovery, certification, and rank₊ search (size: M)

* `recover.py`: from a SAT model (`A^U, W_V` as algebraic numbers + selectors):
  * reconstruct `Wᵢ = x_{S_i}(i)`, `Aʲ = y_{T_j}(j)` symbolically;
  * δ-approximation: rational approximants of the algebraic numbers to
    precision δ (Theorem 1.1's output format — factors themselves may be
    irrational, the guarantee is entrywise additive δ);
  * **independent verification:** exact check `A ≥ 0, W ≥ 0, AW = M` at the
    algebraic-number level where feasible; otherwise certified interval
    arithmetic bound `‖M − ÃW̃‖_∞ ≤ ε(δ)` reported alongside the factors.
* `ranksearch.py`: `nnr(M)` = linear/binary search of the decision procedure
  over `r ∈ [rank(M), min(m,n)]` (monotone in `r`).
* `cli.py`: `nnr decide M.csv r`, `nnr rank M.csv`,
  `nnr factor M.csv r --delta 1e-6` (CSV/JSON rational input).
* **Exit:** recovered factors re-verified for all YES instances in the Phase 4
  corpus; CLI documented in README.

### Phase 6 — Hardening, performance, extras (size: M, ongoing)

* Performance: parallelize the `(U,V)` loop (`multiprocessing`); cache
  adjugate/determinant templates across `(U,V)` (the symbolic structure depends
  only on `(s,t)`; substitute `M`-constants per iteration); profile and, if
  warranted, port the polynomial generator to Rust. The full prioritized
  backlog (backend portfolio, CEGAR, seeding, UNSAT prefilters, symmetry
  breaking) with soundness rules lives in `docs/performance-ideas.md`.
* Optional special cases: Gillis's polynomial algorithm for `r = 3` [16] as a
  fast path; numerical-NMF prefilter (heuristic YES detection, always followed
  by exact verification via the baseline encoding — never trusted alone).
* Optional `fragile.py`: the §3 construction (intermediate polygon gadget,
  Lemma 3.13 / Theorem 3.17) as an adversarial test-data generator and demo
  that submatrices do not certify rank₊.
* Alternative backends as adapters (Mathematica `Reduce`, QEPCAD B); document
  the comparison. **Stretch:** Renegar [37, 38] or Basu–Pollack–Roy [6]
  implementation notes.
* Docs: README with theory recap, usage, measured practical limits
  (`r`, `m×n`, wall-clock), and explicit statement of the encoding deviation.

---

## 6. Testing strategy (cross-phase summary)

1. **Oracle layering:** Cohen–Rothblum/Z3 (Phase 2) checks the main algorithm
   (Phase 4); both are checked against hand-known ranks; factor recovery
   (Phase 5) is checked by direct multiplication.
2. **Property tests** (hypothesis): algebraic identities (Phase 1), stability
   invariants and Lemma 2.8 (Phase 2), encode→evaluate→reconstruct round trips
   (Phase 3) — these validate the *theory transcription* before any solver runs.
3. **Canonical instances:** identities, rank ≤ 2 matrices, products `AW`,
   block-diagonal sums, 4×4 EDM, hexagon slack matrix (slow), §3 fragile
   instances (optional).
4. **Determinism & logging:** every NO answer records the exhausted `(s,t,U,V)`
   space and per-call solver verdicts (a NO has no succinct certificate — §3 —
   so the audit log is the artifact).

## 7. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Z3 `nlsat` blow-up beyond ~20–30 variables | hexagon-class tests (r = 5 ⇒ up to 50 vars) may be unreachable | timeouts + `slow` markers; backend pluggability; honest documented limits; symmetry/pruning work in Phase 6 |
| Encoding transcription bugs (index/transpose slips in F1–F5) | silently wrong answers | Phase 3 golden tests pin every family to Phase 2 ground truth before the solver is ever involved; oracle cross-checks in Phase 4 |
| Selector encoding subtly inequivalent to the paper's `P` | wrong NO answers | written equivalence proof (Phase 0) + review gate (Phase 4) + strict lex-first mode for differential testing |
| Exact LP degeneracy/cycling in admissibility oracle | Phase 2 nontermination | Bland's rule; randomized cross-check against vertex enumeration |
| Combinatorial outer loop `Σ C(m,s)C(n,t)` | slow NOs even when each call is fast | preprocessing dedup, `ρ`-based pruning, early exit, parallelism; matches the paper's complexity so this is inherent |
| sympy symbolic determinants for larger `r` | slow system generation | Berkowitz/fraction-free algorithms; template caching; Rust port if needed |

## 8. Proposed repository layout

```
nnr/
├── PLAN.md                  # this file
├── pyproject.toml
├── docs/paper-notes.md      # Phase 0
├── src/nnr/
│   ├── linalg.py            # Phase 1
│   ├── lexorder.py          # Phase 1 (Def 2.4, Def 2.12)
│   ├── lp.py                # Phase 1 (Def 2.3 admissibility)
│   ├── stability.py         # Phase 2 (Def 2.5, Lemma 2.6, Def 2.7)
│   ├── baseline.py          # Phase 2 (Cohen–Rothblum oracle)
│   ├── encoding.py          # Phase 3 (§2.4, families F1–F5)
│   ├── backends/            # Phase 4 (base.py, z3_nlsat.py, …)
│   ├── decide.py            # Phase 4 (driver, Theorem 2.16/2.18)
│   ├── recover.py           # Phase 5 (factors, δ-approx, verification)
│   ├── ranksearch.py        # Phase 5
│   ├── fragile.py           # Phase 6, optional (§3 generator)
│   └── cli.py               # Phase 5
└── tests/
```

## 9. Milestones

* **M1 (end Phase 2):** stability + Lemma 2.8 verified empirically; baseline
  oracle decides tiny instances.
* **M2 (end Phase 4):** `decide_nnr` agrees with the oracle on the corpus;
  first nontrivial exact YES/NO answers from the 2r²-variable encoding.
* **M3 (end Phase 5):** `rank₊` computation + certified δ-approximate factors;
  usable CLI. This fulfills Theorem 1.1's interface.
* **Stretch:** alternative/Renegar backends, Gillis `r = 3`, fragile-instance
  demos, performance ports.

## 10. References (as numbered in the paper)

* [2] Arora, Ge, Kannan, Moitra — *Computing a nonnegative matrix
  factorization—provably*, STOC 2012 (predecessor; simplicial case; ETH lower
  bound `(nm)^o(r)`).
* [6] Basu, Pollack, Roy — quantifier elimination complexity, J. ACM 1996.
* [12] Cohen, Rothblum — naive `mr + nr`-variable formulation (our baseline).
* [16] Gillis — PhD thesis (poly-time `rank₊ ≤ 3`).
* [37, 38] Renegar — ∃ℝ decision / δ-approximate solutions (the paper's solver;
  our backend abstraction's stretch target).
* Z3 `nlsat`: Jovanović & de Moura, *Solving Non-linear Arithmetic*, IJCAR 2012
  (complete QF_NRA procedure used as the default backend).
