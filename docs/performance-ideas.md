# Performance ideas — extending practical reach

Backlog for PLAN.md Phase 6, distilled from design discussion (2026-06-11).
Everything here is about widening the feasible range of `r` (currently estimated
at 3–4) and shortening wall-clock, **without compromising exactness**. Read §4
(soundness rules) before implementing any item.

## 1. Where the time goes

Three multiplicative cost centers:

1. **Per-call ∃ℝ cost** — exponential in the variable count `k = rs + rt ≤ 2r²`:

   | `r` | worst-case `k` (`s = t = r`) | practical verdict (nlsat-class solvers) |
   |---|---|---|
   | 3 | 18 | fine |
   | 4 | 32 | borderline |
   | 5 | 50 | rarely feasible |
   | 6 | 72 | out of reach for every known complete method |

2. **Number of calls** — a NO answer must exhaust `Σ_{s,t} C(m,s)·C(n,t)`
   subproblems (e.g. `C(8,4)² = 4 900` calls just for `(s,t) = (4,4)` on 8×8).
3. **Formula size** — family F5 alone has `mn·C(r,s)·C(r,t)` guarded equalities
   (e.g. 3 600 at `r = 5`, `s = t = 2` on a 6×6).

Asymmetry to exploit: **YES ends at the first SAT anywhere**; NO needs UNSAT
*everywhere*, and UNSAT is the expensive verdict for model-searching solvers.
So: optimize time-to-first-SAT for YES instances, and per-call UNSAT power +
call throughput for NO instances.

## 2. Reality check

No lever below moves the `k = 2r²` wall itself: `r = 6` stays out of reach.
Honest target: make `r = 4` routine and `r = 5` occasionally reachable on small
matrices. Implementing Renegar does not change this — see §5.

## 3. Levers, in rough value-for-effort order

### 3.1 Backend portfolio (small effort, best expected payoff)

Add a cvc5 adapter next to Z3: cvc5's *cylindrical algebraic coverings* solver
(CDCAC; Kremer–Ábrahám–England–Davenport) is frequently stronger than Z3's
nlsat on **UNSAT** QF_NRA — exactly the verdict NO answers are made of. Run
backends as a portfolio (parallel, first verdict wins, per-call timeout). Both
are complete, so any returned verdict is trusted; timeouts merely defer to the
other engine. Optional extra adapters where available: Mathematica `Reduce`,
Yices2, SMT-RAT.

### 3.2 Outer-loop parallelism and ordering (small effort, linear payoff)

`(s, t, U, V)` calls are independent — embarrassingly parallel
(`multiprocessing`, one solver process per call; also isolates solver crashes).
Ordering heuristics (cheap rank/conditioning scores for `U`, `V`; try `s = t`
diagonal first) shorten time-to-YES; for NO they change nothing, so ordering is
always sound. The enumeration must remain exhaustive — pruning a `(U, V)` needs
a proof (see the rejected "rows of `M^U` independent" prune in PLAN.md: rows of
`A^U` can be independent while rows of `M^U` are not).

### 3.3 Lazy F5 constraints — CEGAR loop (medium effort)

Start each call with a subset of the `(i, j)` bilinear checks; on SAT, verify
the model against the full F5 set in exact arithmetic and add violated
constraints; iterate. Sound in both directions: UNSAT of a *subset* implies
UNSAT of the full system; SAT is only reported after a full exact check. Big
win when few constraints are active, which is typical.

### 3.4 Incremental templates per `(s, t)` (small–medium effort)

The symbolic structure of F1–F5 depends only on `(s, t)`; per `(U, V)` only the
rational constants from `M` change. Build adjugate/determinant templates once
per `(s, t)` and substitute constants per call. Combine with solver `push`/`pop`
where the backend rewards incrementality.

### 3.5 Numerical seeding for YES instances (medium effort)

Run a fast numerical NMF (multiplicative updates / ANLS, floats allowed —
*hints only*). Uses, in increasing ambition:

1. order `(s, t, U, V)` by the numerical factorization's apparent ranks/supports;
2. fix or phase-save the selector Booleans from the numerical supports, leaving
   a much smaller real-variable search (fall back to the unrestricted call on
   UNSAT — a restricted UNSAT proves nothing);
3. attempt direct rationalization of the numerical factors and verify `M = AW`
   exactly — instant YES on lucky instances.

### 3.6 Cheap UNSAT prefilters (medium effort, investigate first)

δ-complete solvers (dReal) and interval/ICP methods have a useful one-sided
property: their UNSAT verdicts are genuine UNSAT (the δ-relaxation only weakens
toward SAT). Pipeline: prefilter each call; accept UNSAT, ignore δ-SAT and fall
through to the complete backend. Verify the chosen tool's exact semantics
before trusting it (version-pinned, documented).

### 3.7 SOS / Positivstellensatz certificates for UNSAT (large effort)

For stubborn UNSAT calls: numerically search (SDP) for a Positivstellensatz
infeasibility certificate, round to rationals (Peyrl–Parrilo style), verify the
certificate identity in exact arithmetic. Complete only in the degree limit, so
this is an accelerator, never the decision authority. Potentially large payoff
on NO-heavy workloads; substantial machinery (SDP solver dependency, rounding,
exact verification).

### 3.8 Symmetry breaking on the inner index (medium effort, needs a proof)

Simultaneously permuting columns of `A` and rows of `W` relabels `[r]` and maps
models of the selector encoding to models (the encoding never references the
discarded lex/stability structure, so orbits stay inside the solution set).
Lex-leader constraints on the variable matrices should therefore be sound and
can cut the search by up to `r!`. Write the argument into
`docs/paper-notes.md` §9 and property-test it (orbit of a known model still
satisfiable under the breaking constraints) **before** enabling by default.

### 3.9 Special-case fast paths (small–medium effort)

Already planned: trivial ranks, `ρ ≤ 2`, the simplicial corner `s = t = r`
(single ensemble member — cheapest calls; always try first). Optional: Gillis's
polynomial-time `rank₊ ≤ 3` (requires reading the thesis, see PLAN.md Phase 6).

### 3.10 Low-level hygiene (ongoing)

Scale `M` to integers and gcd-reduce all polynomial coefficients (bit size
drives solver cost); profile the generator; port hot symbolic paths to Rust
only if profiling says so.

## 4. Soundness rules (non-negotiable, for every item above)

1. Floats and incomplete tools are **hints or one-sided filters only**; every
   YES is backed by an exactly verified model or a complete backend's SAT, and
   every NO by complete-backend UNSAT (or a sound UNSAT prefilter) on the
   exhaustive enumeration.
2. Restricted searches (fixed selectors, constraint subsets, seeded orderings)
   may short-circuit YES; their failures never justify NO.
3. Any pruning or symmetry breaking of the search space lands together with a
   written proof (in `docs/paper-notes.md`) and a property test.
4. Optimizations must not change verdicts: keep a slow-marked differential test
   (optimized vs. naive path) over the randomized corpus.

## 5. The Renegar stretch goal, reframed

Implementing Renegar [37, 38] (or Basu–Pollack–Roy) would make Theorem 1.1's
`(nm)^O(r²)` bound concrete in code and give instance-independent, predictable
cost — but it would not extend feasible `r`. Its singly-exponential-in-`k`
advantage over CAD-style worst cases only matters at sizes (`k = 32–50` means
`(p·D)^k` with astronomical values) where *nothing* terminates in practice,
and unlike nlsat it does near-worst-case algebraic work even on easy instances.
Treat it as a fidelity/scholarship goal, never as a performance item.

## 6. Measure first

Before optimizing: a benchmark harness over the canonical corpus (PLAN.md §6)
logging per-call `k`, polynomial counts/degrees, verdicts, and wall-clock, so
every lever above is justified by data. Success metrics:

* `r = 4` decided routinely on matrices up to 8×8 (minutes, not hours);
* `r = 5` occasionally reachable on ≤ 6×6 — aspirational benchmark: the regular
  hexagon slack matrix (`rank₊ = 5`): NO at `r = 4`, YES at `r = 5`.
