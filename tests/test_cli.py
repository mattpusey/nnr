"""Phase 5 CLI tests: parsing, subcommands, exit codes, exactness discipline.

Every instance here resolves through solver-free fast paths — the CLI adds
input handling and presentation on top of the library, and that layer is
what these tests pin (the decision/recovery logic has its own suites).
JSON output is round-tripped back into exact matrices to prove nothing is
lost in presentation.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from nnr.cli import main, read_matrix
from nnr.linalg import Matrix

RANK2_CSV = "1,0,1,2\n0,1,1,1\n1,1,2,3\n2,1,3,5\n"  # rank 2, 4x4, irreducible


def _write(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


# --- input parsing --------------------------------------------------------------------


def test_read_matrix_csv_exact_entries(tmp_path: Path) -> None:
    path = _write(tmp_path, "m.csv", "1/3, 0.25 ,2\n0,1,1e-2\n")
    matrix = read_matrix(path)
    assert matrix == Matrix([[Fraction(1, 3), Fraction(1, 4), 2], [0, 1, Fraction(1, 100)]])


def test_read_matrix_json_exact_entries(tmp_path: Path) -> None:
    path = _write(tmp_path, "m.json", '[[1, "1/3"], ["0.25", 0]]')
    matrix = read_matrix(path)
    assert matrix == Matrix([[1, Fraction(1, 3)], [Fraction(1, 4), 0]])


def test_cli_rejects_json_floats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "m.json", "[[0.5, 1]]")
    assert main(["rank", path]) == 2
    err = capsys.readouterr().err
    assert "float" in err and "row 1, column 1" in err


def test_cli_rejects_ragged_and_junk_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["rank", _write(tmp_path, "ragged.csv", "1,2\n3\n")]) == 2
    assert "equal length" in capsys.readouterr().err
    assert main(["rank", _write(tmp_path, "junk.csv", "1,frog\n")]) == 2
    assert "exact rational" in capsys.readouterr().err
    assert main(["rank", _write(tmp_path, "empty.csv", "")]) == 2
    assert "no rows" in capsys.readouterr().err
    assert main(["rank", str(tmp_path / "missing.csv")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_cli_rejects_negative_entries(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Exactly parsed but semantically invalid: the library's ValueError is
    # reported as a CLI error, not a traceback.
    path = _write(tmp_path, "neg.csv", "1,-1\n")
    assert main(["rank", path]) == 2
    assert "nonnegative" in capsys.readouterr().err


# --- decide ---------------------------------------------------------------------------


def test_decide_yes_and_no_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "m.csv", RANK2_CSV)
    assert main(["decide", path, "2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("YES") and "rank-at-most-2" in out
    assert main(["decide", path, "1"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("NO") and "rank-exceeds-r" in out


def test_decide_json_document(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "m.csv", RANK2_CSV)
    assert main(["decide", path, "2", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document == {
        "answer": True,
        "r": 2,
        "reason": "rank-at-most-2",
        "solver_calls": 0,
        "reduced_shape": [4, 4],
    }


# --- rank -----------------------------------------------------------------------------


def test_rank_prints_the_value(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "m.csv", RANK2_CSV)
    assert main(["rank", path]) == 0
    assert capsys.readouterr().out.strip() == "2"


def test_rank_json_includes_probes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "m.csv", RANK2_CSV)
    assert main(["rank", path, "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["rank_plus"] == 2
    assert [probe["r"] for probe in document["probes"]] == [2]
    assert document["probes"][-1]["answer"] is True


# --- factor ---------------------------------------------------------------------------


def test_factor_json_roundtrips_exact_factors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, "m.csv", RANK2_CSV)
    assert main(["factor", path, "2", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    factors = document["factors"]
    assert factors["exact"] is True and factors["delta"] is None
    assert factors["residual_norm"] == "0"
    left = Matrix([[Fraction(x) for x in row] for row in factors["left"]])
    right = Matrix([[Fraction(x) for x in row] for row in factors["right"]])
    assert left @ right == read_matrix(path)
    assert left.shape == (4, 2) and right.shape == (2, 4)


def test_factor_human_output_reports_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, "m.csv", RANK2_CSV)
    assert main(["factor", path, "2"]) == 0
    out = capsys.readouterr().out
    assert "A (4x2):" in out and "W (2x4):" in out
    assert "exact: A @ W == M verified" in out


def test_factor_no_instance_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "m.csv", RANK2_CSV)
    assert main(["factor", path, "1"]) == 1
    assert capsys.readouterr().out.startswith("NO")
    assert main(["factor", path, "1", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["factors"] is None


def test_factor_delta_must_be_a_positive_rational(tmp_path: Path) -> None:
    path = _write(tmp_path, "m.csv", RANK2_CSV)
    for bad in ("0", "-1/2", "frog"):
        with pytest.raises(SystemExit) as excinfo:
            main(["factor", path, "2", "--delta", bad])
        assert excinfo.value.code == 2
