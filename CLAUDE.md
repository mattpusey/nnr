# CLAUDE.md

## What this repo is

An exact implementation (in progress) of the algorithm in Moitra,
*An Almost Optimal Algorithm for Computing Nonnegative Rank*, SIAM J. Comput.
45(1):156–173, 2016: decide whether `rank₊(M) ≤ r` in `(nm)^O(r²)` time and
recover δ-approximate nonnegative factors.

## Read these first

- `PLAN.md` — the phased plan: what to build, in what order, with exit criteria.
- `docs/paper-notes.md` — the paper restated in implementation notation; the
  source of truth for the math. **§13 is a pitfall checklist — read it before
  touching core code.** §1 has the notation/dimension table (superscripts = rows,
  subscripts = columns; 1-based in the paper, 0-based in code).

## Status

- Phase 0 (scaffolding, CI, paper digest): done — PR #1.
- Phase 1 (exact rational linear algebra, size-first lex order, exact-LP
  admissibility oracle): done — `linalg.py`, `lexorder.py`, `lp.py` with
  hypothesis property suites (sympy as rank/det oracle; literal Def 2.4 as
  the lex-order oracle; Carathéodory brute force cross-checks the simplex).
- Phase 2 (stability machinery, ground-truth fixtures, Cohen–Rothblum
  baseline oracle): done — `stability.py` (Def 2.5 `is_stable`, Lemma 2.6
  `stabilize` with per-update invariant checks, Def 2.7 ensembles) and
  `baseline.py` (Z3 `qfnra-nlsat`); Lemma 2.8, Claims 2.9/2.11 and Cor 2.10
  verified by property tests over stabilized random corpora, oracle pinned
  to hand-known ranks (identities, rank ≤ 2; 4×4 linear EDM gap in `slow`).
- Phase 3 (symbolic constraint generator, take-2 encoding §2.4): done —
  `encoding.py` builds families F1–F5 as expanded division-free sympy
  polynomials in the `rs + rt` variables plus the selector-Boolean IR of
  paper-notes §9, and evaluates systems exactly at rational points
  (candidate vectors, selector semantics, factor reconstruction); golden
  tests pin counts/degrees to the PLAN §4 table, candidates to Cramer
  ground truth, and both §9 directions concretely on Phase 2 stable
  fixtures — no solver involved.
- Phase 4 (∃ℝ backend and full decision procedure): done — `backends/`
  (`base.py` verdict/witness interface; `z3_nlsat.py` translating the IR
  structurally to Z3's complete `qfnra-nlsat` tactic, models
  self-certified in-solver) and `decide.py` (rank₊-preserving
  preprocessing with factor lifting, fast paths, `(s,t,U,V)` search with
  per-guess audit records, exact re-verification of rational SAT
  witnesses). The take-2 system gained **sound strengthenings**
  (paper-notes §9: `A^U, W_V ≥ 0`, anchor product `A^U W_V = M^U_V`,
  selector-guarded candidate anchors, the latter kept *unexpanded*) —
  without them nlsat decides nothing at 4×4/r=3; with them YES instances
  are sub-second and sparse NOs (cyclic 4×4) complete, while dense UNSAT
  (EDM, hexagon slack) remains skip-on-timeout stress in `slow`.
- Phase 5 (factor recovery, certification, rank₊ search, CLI): done —
  `algebraic.py` (backend-neutral exact algebraic reals: integer defining
  polynomial + 0-based real-root index, certified rational enclosures via
  sympy root isolation, exact interval arithmetic over division-free
  polys), `recover.py` (certified factors for every YES reason:
  zero/trivial paddings, the rank ≤ 2 extreme-column construction, exact
  factors from rational witnesses, and lift-aware entrywise-δ approximants
  by interval refinement from irrational algebraic witness points, with
  the exact residual `‖M − ÃW̃‖_∞` reported), `ranksearch.py`
  (`nonnegative_rank`: ascending decide probes from rank(M), full audit
  trail), `cli.py` (`nnr decide|rank|factor`, exact CSV/JSON input, floats
  rejected, `--json`/`--timeout-ms`). Backend `Witness` now always carries
  the exact model point (`a_point`/`w_point`: `Fraction | AlgebraicReal`);
  the Z3 root-obj bridge (1-based → 0-based root index) is pinned in
  tests. First computed nontrivial rank₊: cyclic 4×4 → 4 with re-verified
  factors (`slow`). CLI documented in `README.md`.
- Next: Phase 6 (hardening, performance, extras) — backlog in
  `docs/performance-ideas.md`.
- Update this section as phases land.

## Hard rules

- Exact rational arithmetic only in core code (`fractions.Fraction` /
  `sympy.Rational`); a single float silently poisons sign tests.
- Polynomial encodings stay division-free; determinant guards (`D_S ≠ 0`)
  required — see paper-notes §8.
- The support order is **size-first** lex (paper-notes §3), not standard lex.
- The selector-Boolean encoding deliberately deviates from the paper's
  sign-oracle `P`; its soundness/completeness argument is paper-notes §9.
  Do not "fix" it to match the paper without reading that section.
- Stabilization (Lemma 2.6) is a test-fixture generator, never a runtime
  component.

## Dev workflow

```bash
uv sync --extra dev
uv run ruff check . && uv run ruff format --check .
uv run mypy                       # strict; sympy/z3 untyped via overrides
uv run pytest -m "not slow"       # fast suite — runs in CI on every push
uv run pytest -m slow             # solver-heavy tests — nightly/dispatch CI job
```

Equivalent without `uv`:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy                    # strict; sympy/z3 untyped via overrides
.venv/bin/pytest -m "not slow"    # fast suite — runs in CI on every push
.venv/bin/pytest -m slow          # solver-heavy tests — nightly/dispatch CI job
```

- Mark solver-heavy tests `@pytest.mark.slow`.
- All four gates above must pass locally before pushing; CI mirrors them.
