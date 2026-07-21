# nnr — exact nonnegative matrix rank

An exact, tested implementation of the algorithm in

> Ankur Moitra, *An Almost Optimal Algorithm for Computing Nonnegative Rank*,
> SIAM J. Comput. 45(1):156–173, 2016.

Given a nonnegative rational matrix `M` and a target `r`, it decides
**exactly** whether `rank₊(M) ≤ r` — i.e. whether `M = AW` for entrywise
nonnegative `A (m×r)`, `W (r×n)` — computes `rank₊(M)` by searching over
`r`, and recovers certified factors (Theorem 1.1's interface). To our
knowledge this is the first public implementation of the paper's algorithm.

## How it works (one paragraph)

Every NMF can be converted to a *stable* one (Lemma 2.6) in which each
column of `W` / row of `A` is determined by a few entries of `M`: it is one
of at most `C(r,s)` Cramer-rule candidates built from an `s×r` block `A^U`
and an `r×t` block `W_V` (`s = rank A`, `t = rank W`). Guessing
`s, t, U, V` and taking the `rs + rt ≤ 2r²` entries of those blocks as the
only real unknowns turns the question into a satisfiability problem for a
system of polynomial sign conditions — a sentence in the existential theory
of the reals — solved here by Z3's complete `qfnra-nlsat` procedure. One
SAT anywhere proves YES (with a factorization); exhausting all guesses with
UNSAT proves NO. With the paper's decision procedure (Renegar) this pipeline
runs in `(nm)^O(r²)` time, nearly optimal under ETH; nlsat returns the same
*answers* (it is complete for ∃ℝ) but carries no matching worst-case bound,
so the complexity claim belongs to the encoding, not to the shipped solver
(`docs/performance-ideas.md` §5). Details in implementation notation:
`docs/paper-notes.md`; the phased build plan: `PLAN.md`.

**One deliberate deviation from the paper:** the paper's sign-vector oracle
`P` (built for Renegar's algorithm) is replaced by existentially chosen
selector Booleans, which is what an SMT solver consumes. The
soundness/completeness argument is `docs/paper-notes.md` §9 — read it
before "fixing" the encoding to match the paper.

## Guarantees

- Exact rational arithmetic end to end; no floats anywhere in core code.
- Every YES from the search is re-verified **outside the solver**: rational
  witnesses are checked exactly (`A ≥ 0, W ≥ 0, AW = M` over `Fraction`);
  irrational algebraic witnesses yield rational δ-approximants certified by
  exact interval arithmetic (sympy real-root isolation — independent of
  Z3), reported with the *exact* residual `‖M − ÃW̃‖_∞`.
- Every NO is an exhaustive audit: the decision records every guess
  `(s, t, U, V)` and its UNSAT verdict (a NO has no succinct certificate —
  paper §3).
- A solver timeout is *never* coerced into a verdict: the decision raises
  and reports the offending guess instead.

## Install

Requires Python 3.11+. Not published to PyPI — install straight from git.

```bash
uv tool install git+https://github.com/mattpusey/nnr        # just the `nnr` CLI, isolated, on your PATH
uvx --from git+https://github.com/mattpusey/nnr nnr decide M.csv 3   # or run it once with no install at all
```

For working in a clone of the repo (library + editable CLI):

```bash
uv sync                     # library + `nnr` CLI (sympy, z3-solver)
uv sync --extra dev         # + pytest, hypothesis, ruff, mypy
uv tool install --editable .   # or install the editable checkout as a `uv tool`
```

Plain `pip` also works if you'd rather not use `uv`:

```bash
pip install -e .            # library + `nnr` CLI (sympy, z3-solver)
pip install -e ".[dev]"     # + pytest, hypothesis, ruff, mypy
```

## CLI

Matrices are CSV files (or `.json` lists of rows) with **exact** rational
entries: `2`, `1/3`, `0.25`, `1e-2` (negative entries are rejected —
`rank₊` is defined for nonnegative matrices). JSON floats are rejected —
write `"0.25"` as a string; a float has already lost the value it claims
to hold.

```bash
$ cat M.csv
1,1,0,0
0,1,1,0
0,0,1,1
1,0,0,1

$ nnr decide M.csv 3 --timeout-ms 120000    # is rank+(M) <= 3? (~5 min)
NO: rank+(M) > 3 (reason: search-exhausted, solver calls: 16)

$ nnr rank M.csv --timeout-ms 120000        # rank(M) = 3, but rank+(M) = 4
4

$ nnr factor M.csv 4
YES: rank+(M) <= 4 (reason: trivial-inner-dimension, solver calls: 0)
A (4x4):
  1  1  0  0
  0  1  1  0
  0  0  1  1
  1  0  0  1
W (4x4):
  1  0  0  0
  0  1  0  0
  0  0  1  0
  0  0  0  1
exact: A @ W == M verified over the rationals (residual 0)
```

- `nnr decide M.csv r` — exit code 0 = YES, 1 = NO, 2 = error/undecided.
- `nnr rank M.csv` — prints `rank₊(M)`.
- `nnr factor M.csv r [--delta 1e-6]` — certified factors; `--delta` is the
  entrywise approximation radius used only when the solver's witness is
  irrational (Theorem 1.1: true factors may be irrational, so a rational
  output can only be δ-close; the default is `1/1000000`).
- Common flags: `--timeout-ms N` (budget per solver call), `--json`
  (machine-readable output; all rationals as exact strings), `-v`/`-vv`
  (search logging).

## Library

```python
from fractions import Fraction
from nnr.linalg import Matrix
from nnr.decide import decide
from nnr.ranksearch import nonnegative_rank
from nnr.recover import recover

M = Matrix([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]])

decision = decide(M, 3)                  # Decision(answer=False, ...)
result = nonnegative_rank(M)             # RankResult(value=4, decisions=(...))
factors = recover(M, result.decision)    # RecoveredFactors(left, right, exact=True, ...)
assert factors.left @ factors.right == M
```

`decide` returns the full audit trail (`records`, `witness`,
`preprocessed`); `recover` re-verifies everything independently and raises
rather than return unchecked factors. Entries must be `int`, `Fraction`,
or exact strings — floats raise `TypeError` at construction.

## Practical limits

This is a *correct, certified reference implementation*, not a performance
NMF tool. nlsat's runtime is heavily bimodal in its (randomized) variable
order — the same call flips between seconds and unbounded across orders and
machines — so wall-clock varies by orders of magnitude and the numbers
below are indicative, not promises. Realistic today (single core):

- YES instances at `4×4`, `r = 3`: seconds under a lucky variable order,
  minutes otherwise. Set `--timeout-ms` so stuck rounds restart under fresh
  orders (the backend ladders the budget across restarts by itself).
- Sparse NO instances at `4×4`, `r = 3` (e.g. the cyclic matrix above, 16
  UNSAT calls): minutes, and only with a generous per-call budget —
  `--timeout-ms 120000` is what the test suite uses; tighter budgets often
  come back *undecided* rather than NO.
- Dense NO instances (`4×4` linear EDM at `r = 3`, hexagon slack matrix at
  `r = 4/5`) currently exceed Z3 nlsat's reach and time out — they are
  tracked as `slow` stress tests, and the decision procedure reports
  *undecided* rather than guessing.

Performance work (parallel guesses, template caching, backend portfolio) is
the Phase 6 backlog: `docs/performance-ideas.md`.

## Development

```bash
uv sync --extra dev
uv run ruff check . && uv run ruff format --check .
uv run mypy                       # strict
uv run pytest -m "not slow"       # fast suite (CI on every push)
uv run pytest -m slow             # solver-heavy suite (nightly CI)
```

Equivalent without `uv`:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy                    # strict
.venv/bin/pytest -m "not slow"    # fast suite (CI on every push)
.venv/bin/pytest -m slow          # solver-heavy suite (nightly CI)
```

Read `CLAUDE.md` for the contributor ground rules (exact arithmetic only,
division-free encodings, the size-first support order) and
`docs/paper-notes.md` §13 for the pitfall checklist before touching core
code.

## License

MIT — see [LICENSE](LICENSE).
