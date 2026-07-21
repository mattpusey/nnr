"""Command line interface: ``nnr decide|rank|factor`` over CSV/JSON matrices.

Phase 5 (PLAN.md §5). Three subcommands wrapping the library entry points:

* ``nnr decide M.csv r`` — is ``rank₊(M) ≤ r``? Prints YES/NO with the
  reason and solver-call count; exit code 0 for YES, 1 for NO.
* ``nnr rank M.csv`` — computes ``rank₊(M)`` exactly; prints the value.
* ``nnr factor M.csv r [--delta D]`` — decides, then recovers certified
  nonnegative factors ``A (m x r)``, ``W (r x n)`` with ``A @ W = M`` (exact,
  the usual case) or entrywise within ``D`` of true factors (irrational
  witnesses), printing the exact residual either way.

Input formats (exactness discipline, paper-notes §13.6): a ``.json`` file
holds a list of rows whose entries are integers or *strings* parsed exactly
by ``Fraction`` (``"1/3"``, ``"0.25"``); everything else is read as CSV with
the same entry syntax. JSON floats are rejected — write ``"0.25"``, not
``0.25`` — because a float has already lost the value it claims to hold.

``--json`` switches stdout to a machine-readable document in which every
rational is a string (exact round-trip). Exit codes: 0 success/YES, 1
decided NO, 2 errors — including an undecided backend, which is reported as
such and never coerced into a verdict.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from nnr.backends import BackendUnknownError
from nnr.decide import Decision, decide
from nnr.linalg import Matrix, to_fraction
from nnr.ranksearch import nonnegative_rank
from nnr.recover import DEFAULT_DELTA, RecoveredFactors, recover

__all__ = ["main"]

logger = logging.getLogger(__name__)


class CliError(Exception):
    """A user-facing input problem (bad file, bad entry, bad argument)."""


def _entry(value: object, where: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise CliError(
            f"{where}: entries must be integers or exact strings like '1/3' or '0.25', "
            f"got {type(value).__name__} {value!r} (floats are inexact and rejected)"
        )
    try:
        return to_fraction(value.strip() if isinstance(value, str) else value)
    except (ValueError, ZeroDivisionError) as exc:
        raise CliError(f"{where}: {value!r} is not an exact rational: {exc}") from exc


def _matrix_from_rows(rows: Sequence[Sequence[object]], source: str) -> Matrix:
    if not rows:
        raise CliError(f"{source}: the matrix has no rows")
    parsed = [
        [_entry(value, f"{source}, row {i + 1}, column {j + 1}") for j, value in enumerate(row)]
        for i, row in enumerate(rows)
    ]
    widths = {len(row) for row in parsed}
    if len(widths) != 1 or widths == {0}:
        lengths = sorted({len(row) for row in parsed})
        raise CliError(f"{source}: rows must be nonempty and of equal length, got {lengths}")
    return Matrix(parsed)


def read_matrix(path: str) -> Matrix:
    """Read an exact rational matrix from a CSV or JSON file."""
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise CliError(f"cannot read {path}: {exc}") from exc
    if file.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CliError(f"{path}: invalid JSON: {exc}") from exc
        if not isinstance(data, list) or not all(isinstance(row, list) for row in data):
            raise CliError(f"{path}: JSON matrix must be a list of rows (lists)")
        return _matrix_from_rows(data, path)
    rows = [row for row in csv.reader(text.splitlines()) if row]
    return _matrix_from_rows(rows, path)


def _parse_delta(text: str) -> Fraction:
    try:
        delta = Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not an exact rational") from exc
    if delta <= 0:
        raise argparse.ArgumentTypeError(f"delta must be positive, got {text}")
    return delta


def _solver_calls(decision: Decision) -> int:
    return len(decision.records)


def _decision_json(decision: Decision) -> dict[str, Any]:
    return {
        "answer": decision.answer,
        "r": decision.r,
        "reason": decision.reason,
        "solver_calls": _solver_calls(decision),
        "reduced_shape": list(decision.preprocessed.matrix.shape),
    }


def _matrix_json(matrix: Matrix) -> list[list[str]]:
    return [[str(x) for x in row] for row in matrix.entries]


def _print_matrix(matrix: Matrix, name: str) -> None:
    print(f"{name} ({matrix.nrows}x{matrix.ncols}):")
    if not matrix.entries:
        print("  (empty)")
        return
    cells = [[str(x) for x in row] for row in matrix.entries]
    widths = [max(len(cells[i][j]) for i in range(matrix.nrows)) for j in range(matrix.ncols)]
    for row in cells:
        print("  " + "  ".join(cell.rjust(width) for cell, width in zip(row, widths, strict=True)))


def _describe(decision: Decision) -> str:
    verdict = "YES" if decision.answer else "NO"
    relation = "<=" if decision.answer else ">"
    return (
        f"{verdict}: rank+(M) {relation} {decision.r}"
        f" (reason: {decision.reason}, solver calls: {_solver_calls(decision)})"
    )


def _cmd_decide(args: argparse.Namespace) -> int:
    matrix = read_matrix(args.matrix)
    decision = decide(matrix, args.r, timeout_ms=args.timeout_ms)
    if args.json:
        print(json.dumps(_decision_json(decision), indent=2))
    else:
        print(_describe(decision))
    return 0 if decision.answer else 1


def _cmd_rank(args: argparse.Namespace) -> int:
    matrix = read_matrix(args.matrix)
    result = nonnegative_rank(matrix, timeout_ms=args.timeout_ms)
    if args.json:
        document = {
            "rank_plus": result.value,
            "probes": [_decision_json(decision) for decision in result.decisions],
        }
        print(json.dumps(document, indent=2))
    else:
        print(result.value)
    return 0


def _factors_json(factors: RecoveredFactors) -> dict[str, Any]:
    return {
        "exact": factors.exact,
        "inner_dimension": factors.inner_dimension,
        "delta": None if factors.delta is None else str(factors.delta),
        "residual_norm": str(factors.residual_norm),
        "left": _matrix_json(factors.left),
        "right": _matrix_json(factors.right),
    }


def _cmd_factor(args: argparse.Namespace) -> int:
    matrix = read_matrix(args.matrix)
    decision = decide(matrix, args.r, timeout_ms=args.timeout_ms)
    if not decision.answer:
        if args.json:
            print(json.dumps({"decision": _decision_json(decision), "factors": None}, indent=2))
        else:
            print(_describe(decision))
        return 1
    factors = recover(matrix, decision, delta=args.delta)
    if args.json:
        document = {"decision": _decision_json(decision), "factors": _factors_json(factors)}
        print(json.dumps(document, indent=2))
        return 0
    print(_describe(decision))
    _print_matrix(factors.left, "A")
    _print_matrix(factors.right, "W")
    if factors.exact:
        print("exact: A @ W == M verified over the rationals (residual 0)")
    else:
        print(
            f"approximate: entries within delta = {factors.delta} of true factors; "
            f"exact residual |M - A @ W|_inf = {factors.residual_norm}"
        )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nnr",
        description=(
            "Exact nonnegative matrix rank via Moitra's (nm)^O(r^2) algorithm. "
            "Matrices are CSV or JSON with exact rational entries ('2', '1/3', '0.25'); "
            "floats are rejected."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="log the search (-v: per-decision info, -vv: per-guess debug)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub: argparse.ArgumentParser, with_r: bool) -> None:
        sub.add_argument("matrix", help="path to the matrix (.csv, or .json list of rows)")
        if with_r:
            sub.add_argument("r", type=int, help="target inner dimension")
        sub.add_argument(
            "--timeout-ms",
            type=int,
            default=None,
            help="budget per solver call in milliseconds (default: unbounded)",
        )
        sub.add_argument("--json", action="store_true", help="machine-readable output")

    sub_decide = subparsers.add_parser("decide", help="decide rank+(M) <= r (exit 0 YES, 1 NO)")
    add_common(sub_decide, with_r=True)
    sub_decide.set_defaults(handler=_cmd_decide)

    sub_rank = subparsers.add_parser("rank", help="compute rank+(M) exactly")
    add_common(sub_rank, with_r=False)
    sub_rank.set_defaults(handler=_cmd_rank)

    sub_factor = subparsers.add_parser(
        "factor", help="recover certified nonnegative factors at inner dimension r"
    )
    add_common(sub_factor, with_r=True)
    sub_factor.add_argument(
        "--delta",
        type=_parse_delta,
        default=DEFAULT_DELTA,
        help=(
            "entrywise approximation radius when the witness is irrational "
            "(exact rational, e.g. 1e-6 or 1/1000000; default 1/1000000)"
        ),
    )
    sub_factor.set_defaults(handler=_cmd_factor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    levels = {0: logging.WARNING, 1: logging.INFO}
    logging.basicConfig(level=levels.get(args.verbose, logging.DEBUG), stream=sys.stderr)
    try:
        handler: Any = args.handler
        result: int = handler(args)
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:  # library-level input rejection (e.g. negative entries)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except BackendUnknownError as exc:
        print(f"undecided: {exc}", file=sys.stderr)
        return 2
    return result


if __name__ == "__main__":
    sys.exit(main())
