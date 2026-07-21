"""Exact rational linear algebra over ``fractions.Fraction``.

Phase 1 kernel (PLAN.md §5): immutable rational matrices, exact RREF/rank,
determinant and adjugate, exact linear solves, and enumeration of size-k and
linearly independent index subsets.

Conventions (docs/paper-notes.md §1): indices are 0-based; in paper notation
superscripts restrict rows and subscripts restrict columns, so the paper's
``A^U_S`` is ``A.submatrix(rows=U, cols=S)``.

Everything here is exact. Entries are ``fractions.Fraction`` and floats are
rejected at construction — a single float would silently poison every
downstream sign test (paper-notes §13.6).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from fractions import Fraction
from itertools import combinations

__all__ = [
    "Matrix",
    "RationalLike",
    "Vector",
    "adjugate",
    "det",
    "independent_col_subsets",
    "independent_row_subsets",
    "rank",
    "rref",
    "size_k_subsets",
    "solve",
    "to_fraction",
    "to_vector",
]

# Accepted scalar inputs. Strings such as "1/3" or "0.25" parse exactly via
# Fraction; ints (and bools) are exact. Everything else — floats above all —
# is rejected at runtime by to_fraction.
RationalLike = int | Fraction | str

Vector = tuple[Fraction, ...]


def to_fraction(value: RationalLike) -> Fraction:
    """Coerce an exact scalar to ``Fraction``; reject floats and other inexact types."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int | str):
        return Fraction(value)
    raise TypeError(
        f"exact rational required (int, Fraction, or string), got {type(value).__name__}: {value!r}"
    )


def to_vector(values: Iterable[RationalLike]) -> Vector:
    """Coerce an iterable of exact scalars to a ``Vector``."""
    return tuple(to_fraction(x) for x in values)


class Matrix:
    """An immutable matrix with exact ``Fraction`` entries.

    ``ncols`` only needs to be passed for matrices with zero rows, where the
    width cannot be inferred from the row data (e.g. ``Matrix([], ncols=3)``
    is the 0x3 matrix).
    """

    __slots__ = ("_entries", "_ncols")

    def __init__(self, rows: Iterable[Iterable[RationalLike]], *, ncols: int | None = None) -> None:
        entries = tuple(to_vector(row) for row in rows)
        widths = {len(row) for row in entries}
        if len(widths) > 1:
            raise ValueError(f"rows have unequal lengths: {sorted(widths)}")
        inferred = widths.pop() if widths else None
        if inferred is not None:
            if ncols is not None and ncols != inferred:
                raise ValueError(f"ncols={ncols} contradicts row length {inferred}")
            ncols = inferred
        elif ncols is None:
            ncols = 0
        if ncols < 0:
            raise ValueError("ncols must be nonnegative")
        self._entries = entries
        self._ncols = ncols

    @classmethod
    def zeros(cls, nrows: int, ncols: int) -> Matrix:
        if nrows < 0 or ncols < 0:
            raise ValueError("dimensions must be nonnegative")
        return cls(((0,) * ncols for _ in range(nrows)), ncols=ncols)

    @classmethod
    def identity(cls, n: int) -> Matrix:
        return cls(((int(i == j) for j in range(n)) for i in range(n)), ncols=n)

    @classmethod
    def from_cols(
        cls, cols: Iterable[Iterable[RationalLike]], *, nrows: int | None = None
    ) -> Matrix:
        """Build a matrix from its columns (handy for cone generators)."""
        return cls((tuple(col) for col in cols), ncols=nrows).transpose()

    @property
    def nrows(self) -> int:
        return len(self._entries)

    @property
    def ncols(self) -> int:
        return self._ncols

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._entries), self._ncols)

    @property
    def entries(self) -> tuple[Vector, ...]:
        return self._entries

    def _check_row(self, i: int) -> None:
        if not 0 <= i < len(self._entries):
            raise IndexError(f"row index {i} out of range for {self.shape} matrix")

    def _check_col(self, j: int) -> None:
        if not 0 <= j < self._ncols:
            raise IndexError(f"column index {j} out of range for {self.shape} matrix")

    def __getitem__(self, key: tuple[int, int]) -> Fraction:
        i, j = key
        self._check_row(i)
        self._check_col(j)
        return self._entries[i][j]

    def row(self, i: int) -> Vector:
        self._check_row(i)
        return self._entries[i]

    def col(self, j: int) -> Vector:
        self._check_col(j)
        return tuple(row[j] for row in self._entries)

    def submatrix(
        self, rows: Sequence[int] | None = None, cols: Sequence[int] | None = None
    ) -> Matrix:
        """Restrict to the given row/column indices (``None`` keeps all).

        In paper notation (paper-notes §1): ``A.submatrix(rows=U, cols=S)``
        is ``A^U_S``. Index order is respected and indices may repeat.
        """
        row_idx: Sequence[int] = range(len(self._entries)) if rows is None else rows
        col_idx: Sequence[int] = range(self._ncols) if cols is None else cols
        for i in row_idx:
            self._check_row(i)
        for j in col_idx:
            self._check_col(j)
        return Matrix(
            ((self._entries[i][j] for j in col_idx) for i in row_idx),
            ncols=len(col_idx),
        )

    def transpose(self) -> Matrix:
        return Matrix(
            ((row[j] for row in self._entries) for j in range(self._ncols)),
            ncols=len(self._entries),
        )

    def __matmul__(self, other: Matrix) -> Matrix:
        if not isinstance(other, Matrix):
            raise TypeError(f"cannot multiply Matrix with {type(other).__name__}")
        if self._ncols != other.nrows:
            raise ValueError(f"shape mismatch for product: {self.shape} @ {other.shape}")
        rows = [
            [
                sum((row[k] * other._entries[k][j] for k in range(self._ncols)), Fraction(0))
                for j in range(other._ncols)
            ]
            for row in self._entries
        ]
        return Matrix(rows, ncols=other._ncols)

    def matvec(self, vector: Sequence[RationalLike]) -> Vector:
        if len(vector) != self._ncols:
            raise ValueError(f"vector of length {len(vector)} times {self.shape} matrix")
        vec = to_vector(vector)
        return tuple(
            sum((row[k] * vec[k] for k in range(self._ncols)), Fraction(0)) for row in self._entries
        )

    def scale(self, scalar: RationalLike) -> Matrix:
        c = to_fraction(scalar)
        return Matrix(((c * x for x in row) for row in self._entries), ncols=self._ncols)

    def is_nonnegative(self) -> bool:
        """Entrywise nonnegativity (the paper's only meaning of "nonnegative")."""
        return all(x >= 0 for row in self._entries for x in row)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Matrix):
            return NotImplemented
        return self._ncols == other._ncols and self._entries == other._entries

    def __hash__(self) -> int:
        return hash((self._entries, self._ncols))

    def __repr__(self) -> str:
        if not self._entries:
            return f"Matrix([], ncols={self._ncols})"
        body = ", ".join("[" + ", ".join(str(x) for x in row) + "]" for row in self._entries)
        return f"Matrix([{body}])"


def rref(matrix: Matrix) -> tuple[Matrix, tuple[int, ...]]:
    """Reduced row echelon form via exact Gauss-Jordan elimination.

    Returns ``(R, pivot_cols)`` with ``pivot_cols`` strictly increasing; the
    rank is ``len(pivot_cols)``. Deterministic: the pivot is the first row
    with a nonzero entry in the current column (no numerical pivoting is
    needed — arithmetic is exact).
    """
    work = [list(row) for row in matrix.entries]
    nrows, ncols = matrix.shape
    pivots: list[int] = []
    pivot_row = 0
    for col in range(ncols):
        if pivot_row == nrows:
            break
        found = next((r for r in range(pivot_row, nrows) if work[r][col] != 0), None)
        if found is None:
            continue
        work[pivot_row], work[found] = work[found], work[pivot_row]
        inv = 1 / work[pivot_row][col]
        work[pivot_row] = [inv * x for x in work[pivot_row]]
        lead = work[pivot_row]
        for r in range(nrows):
            if r != pivot_row and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [x - factor * y for x, y in zip(work[r], lead, strict=True)]
        pivots.append(col)
        pivot_row += 1
    return Matrix(work, ncols=ncols), tuple(pivots)


def rank(matrix: Matrix) -> int:
    """Exact rank over the rationals."""
    return len(rref(matrix)[1])


def det(matrix: Matrix) -> Fraction:
    """Exact determinant via fraction Gaussian elimination (empty matrix: 1)."""
    if matrix.nrows != matrix.ncols:
        raise ValueError(f"determinant requires a square matrix, got {matrix.shape}")
    n = matrix.nrows
    work = [list(row) for row in matrix.entries]
    result = Fraction(1)
    for col in range(n):
        found = next((r for r in range(col, n) if work[r][col] != 0), None)
        if found is None:
            return Fraction(0)
        if found != col:
            work[col], work[found] = work[found], work[col]
            result = -result
        pivot = work[col][col]
        result *= pivot
        for r in range(col + 1, n):
            if work[r][col] != 0:
                factor = work[r][col] / pivot
                for c in range(col, n):
                    work[r][c] -= factor * work[col][c]
    return result


def adjugate(matrix: Matrix) -> Matrix:
    """Adjugate: ``adj(R) @ R == R @ adj(R) == det(R) * I``, also for singular R.

    Entries are signed (n-1)-minors (cofactors, transposed) — the same
    polynomials of degree n-1 that make the take-2 encoding division-free
    (paper-notes §8, Lemma 2.17). The 1x1 adjugate is [[1]] and the 0x0
    adjugate is empty, both consistent with the identity above.
    """
    if matrix.nrows != matrix.ncols:
        raise ValueError(f"adjugate requires a square matrix, got {matrix.shape}")
    n = matrix.nrows
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            minor = matrix.submatrix(
                rows=[r for r in range(n) if r != j],
                cols=[c for c in range(n) if c != i],
            )
            cofactor = det(minor)
            row.append(-cofactor if (i + j) % 2 else cofactor)
        rows.append(row)
    return Matrix(rows, ncols=n)


def solve(matrix: Matrix, rhs: Sequence[RationalLike]) -> Vector | None:
    """One exact solution of ``matrix @ x = rhs`` (free variables set to 0).

    Returns ``None`` exactly when the system is inconsistent. If the matrix
    has full column rank the returned solution is the unique one.
    """
    if len(rhs) != matrix.nrows:
        raise ValueError(f"rhs of length {len(rhs)} for {matrix.shape} matrix")
    b = to_vector(rhs)
    augmented = Matrix(
        ((*row, b[i]) for i, row in enumerate(matrix.entries)),
        ncols=matrix.ncols + 1,
    )
    reduced, pivots = rref(augmented)
    if matrix.ncols in pivots:  # pivot in the rhs column: inconsistent
        return None
    x = [Fraction(0)] * matrix.ncols
    for row_idx, col in enumerate(pivots):
        x[col] = reduced[row_idx, matrix.ncols]
    return tuple(x)


def size_k_subsets(n: int, k: int) -> Iterator[tuple[int, ...]]:
    """All k-subsets of ``range(n)`` as sorted tuples, in tuple-lex order.

    On equal-size sets the paper's Def 2.4 order coincides with tuple-lex
    (paper-notes §3), so this enumeration is lex-ordered in the paper's sense
    too — the order Def 2.7 prescribes for the ensemble bases S_1, ..., S_p.
    """
    if n < 0 or k < 0:
        raise ValueError("n and k must be nonnegative")
    return combinations(range(n), k)


def independent_col_subsets(matrix: Matrix, k: int) -> Iterator[tuple[int, ...]]:
    """Size-k column subsets S with ``rank(matrix[:, S]) == k``, in tuple-lex order.

    Brute force over all C(ncols, k) candidates — fine at this project's
    sizes (ncols <= r <= 4-5 in the inner use; PLAN.md §2). For k = 0 the
    empty set is yielded: it is independent by convention.
    """
    for cols in size_k_subsets(matrix.ncols, k):
        if rank(matrix.submatrix(cols=cols)) == k:
            yield cols


def independent_row_subsets(matrix: Matrix, k: int) -> Iterator[tuple[int, ...]]:
    """Size-k row subsets U with ``rank(matrix[U, :]) == k``, in tuple-lex order."""
    for rows in size_k_subsets(matrix.nrows, k):
        if rank(matrix.submatrix(rows=rows)) == k:
            yield rows
