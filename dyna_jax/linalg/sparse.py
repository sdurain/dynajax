"""Sparse matrices on a fixed pattern.

The pattern (which entries exist) is computed once on the host; a computation only produces values.
Two objects carry it:

* `_CSCStructure` (host, NumPy, private): the compressed-column index arrays handed to SciPy. It is static
  data for JAX, compared by identity. A SciPy copy of a matrix is ``SparseMatrix.to_scipy()``.
* `SparsePattern` (JAX pytree): the same entries as int32 arrays ``rows`` and ``cols``, in CSC order.
  They are pytree leaves, so jitted functions receive them as arguments instead of baking large
  constants into the compiled program. A pattern built on the host also carries, as private leaves, the
  order of its entries by rows (``csr``: the compressed-row layout of the product, `SparseMatrix.__matmul__`).

`SparseMatrix` pairs a pattern with a values array [nnz]; the values are what JAX differentiates.

The product ``A @ x`` (decision ``docs/decisions/2026-11-28-sparse-matvec.md``) is a gather of x on the columns and
a scatter-add on the rows (``segment_sum``, `_scattered`: the fastest measured on the CPU for a vector and on the GPU),
but on a pattern built on the host, for x of at least `CSR_COLUMNS` columns on the CPU (XLA's compressed-row kernel,
`_by_rows`, 2 to 20 times faster) and on the GPU when XLA's operations are deterministic (sums over padded rows,
`_padded_rows`, 17 to 23 times faster than the scatter-add made deterministic): one function, the formulation chosen
per platform by ``jax.lax.platform_dependent``, differentiated by JAX (no rule of its own).
"""
from __future__ import annotations

import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.experimental import sparse as jsparse
from jax.tree_util import register_pytree_node_class

#: The fewest columns of x for which ``A @ x`` on the CPU takes XLA's compressed-row kernel (`_by_rows`): measured
#: 2 to 4 times faster than the scatter-add on one thread from 10 columns, 5 to 20 times on a socket of 10 cores,
#: slower at 2 to 4 columns (decision ``docs/decisions/2026-11-28-sparse-matvec.md``).
CSR_COLUMNS = 8


class _CSCStructure:
    """Host-side compressed sparse column structure of a square pattern (static, identity-hashed), private: the
    host callbacks build their SciPy matrices with it (``matrix``); the public copy is `SparseMatrix.to_scipy`."""

    def __init__(self, n: int, indptr: np.ndarray, indices: np.ndarray):
        self.n = int(n)
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int64)
        self.nnz = int(self.indices.shape[0])
        self._derived: dict = {}

    def matrix(self, values: np.ndarray) -> sp.csc_matrix:
        """SciPy CSC matrix with these values (no copy of the index arrays, no sorting)."""
        return sp.csc_matrix((np.asarray(values), self.indices, self.indptr), shape=(self.n, self.n), copy=False)

    def column_of_entries(self) -> np.ndarray:
        """Column index of each stored entry, [nnz]."""
        return np.repeat(np.arange(self.n), np.diff(self.indptr))

    def derived(self, key, build):
        """Cache of structures derived from this one (e.g. bordered patterns), built on first use."""
        if key not in self._derived:
            self._derived[key] = build(self)
        return self._derived[key]


def _row_layout(csc: _CSCStructure):
    """The entries of ``csc`` in compressed-row order (host): ``(by_row, indices, indptr)``, ``by_row`` [nnz] the
    position in CSC order of each entry taken by rows (then by columns in each row), ``indices`` [nnz] their columns
    and ``indptr`` [n + 1] where each row starts; ``indices`` is None for a structurally symmetric pattern (every
    assembled matrix), whose rows are its columns: its CSC ``indices`` (the leaf ``rows``) serve. The transposition of
    SciPy (a counting sort, O(nnz)) of the positions 0..nnz-1, in int32 (nnz < 2^31, as the leaves). The most entries
    of a row (the width of the padded rows of `_padded_rows`) is kept on ``csc`` (``"row width"``). It runs once per
    pattern, eagerly: a leaf cannot be built on first use (inside a trace it would be a constant of the program)."""
    by_rows = sp.csc_matrix((np.arange(csc.nnz, dtype=np.int32), csc.indices, csc.indptr),
                            shape=(csc.n, csc.n)).tocsr()
    by_rows.sort_indices()                                            # already sorted (CSC is): kept as a guard
    symmetric = np.array_equal(by_rows.indptr, csc.indptr) and np.array_equal(by_rows.indices, csc.indices)
    csc.derived("row width", lambda _: int(np.diff(by_rows.indptr).max(initial=0)))
    return by_rows.data, None if symmetric else by_rows.indices, by_rows.indptr


def _row_width(csc: _CSCStructure) -> int:
    """The most entries of a row of ``csc`` (host), when `_row_layout` did not keep it."""
    return int(np.bincount(csc.indices, minlength=csc.n).max(initial=0))


#: The flags of ``XLA_FLAGS`` that make XLA's operations deterministic on the GPU, its scatter-adds among them.
_DETERMINISTIC_FLAGS = ("xla_gpu_deterministic_ops", "xla_gpu_exclude_nondeterministic_ops")


def _deterministic_gpu() -> bool:
    """Whether ``XLA_FLAGS`` asks XLA for deterministic operations on the GPU (`_DETERMINISTIC_FLAGS`, each bare or
    ``=true``, its last occurrence counting), as the GPU mode of the tests does (``--xla_gpu_deterministic_ops=true``):
    XLA then makes its scatter-adds deterministic, 14 to 32 times slower for the product (decision
    ``docs/decisions/2026-11-28-sparse-matvec.md``). Read when the product is traced (a compiled program keeps the
    formulation of its trace), from the environment only (a ``--flagfile`` is not read)."""
    given = {}
    for flag in os.environ.get("XLA_FLAGS", "").split():
        name, _, value = flag.lstrip("-").partition("=")
        if name in _DETERMINISTIC_FLAGS:
            given[name] = value.lower() in ("", "true", "1")
    return any(given.values())


@register_pytree_node_class
class SparsePattern:
    """Fixed sparsity pattern of a square matrix: entry ``p`` sits at ``(rows[p], cols[p])``, in CSC order.

    Build it by `from_coordinates`, or take that of an assembled matrix.

    Parameters
    ----------
    rows, cols : int32 array [nnz]
        The row and the column of each entry, in CSC order.
    csc : _CSCStructure
        The compressed-column structure on the host (static).
    csr : tuple of int32 arrays, optional
        The compressed-row layout of the product, ``(by_row, indptr)``, and ``(by_row, indptr, indices)`` for a pattern
        that is not structurally symmetric: 4 bytes per entry beside the 8 of ``rows`` and ``cols``. Default None, for a
        pattern computed in JAX: its product is a scatter-add.
    """

    def __init__(self, rows, cols, csc: _CSCStructure, csr=None):
        self.rows = rows
        self.cols = cols
        self.csc = csc
        self.csr = csr

    @classmethod
    def _on_host(cls, indices: np.ndarray, columns: np.ndarray, csc: _CSCStructure) -> "SparsePattern":
        """The pattern of ``csc`` from its host arrays (the row and the column of each entry, CSC order), with its
        compressed-row layout ``csr``: the constructor of the patterns built on the host."""
        rows = jnp.asarray(indices, dtype=jnp.int32)
        by_row, row_columns, indptr = _row_layout(csc)
        csr = (jnp.asarray(by_row, dtype=jnp.int32), jnp.asarray(indptr, dtype=jnp.int32))
        if row_columns is not None:
            csr += (jnp.asarray(row_columns, dtype=jnp.int32),)
        return cls(rows, jnp.asarray(columns, dtype=jnp.int32), csc, csr)

    @classmethod
    def from_coordinates(cls, rows: np.ndarray, cols: np.ndarray, n: int) -> tuple[SparsePattern, np.ndarray]:
        """Return the pattern of the coordinates ``(rows, cols)`` of a square matrix, and their slots.

        Parameters
        ----------
        rows, cols : array of int
            Coordinates of the entries (duplicates allowed).
        n : int
            Order of the matrix.

        Returns
        -------
        pattern : SparsePattern
            The distinct coordinates.
        slots : array of int
            Position of each coordinate in the values array; ``segment_sum(contrib, slots, nnz)`` assembles the matrix.
        """
        key = np.asarray(cols, dtype=np.int64) * n + np.asarray(rows, dtype=np.int64)
        unique, slots = np.unique(key, return_inverse=True)       # sorted by column, then row: CSC order
        indices, columns = unique % n, unique // n
        indptr = np.searchsorted(columns, np.arange(n + 1))
        if np.any(np.diff(indptr) == 0):
            raise ValueError("the pattern has an empty column: some unknowns are not connected to any cell")
        return cls._on_host(indices, columns, _CSCStructure(n, indptr, indices)), slots

    @property
    def n(self) -> int:
        """The order of the square matrix."""
        return self.csc.n

    @property
    def nnz(self) -> int:
        """The number of stored entries (the distinct coordinates)."""
        return self.csc.nnz

    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the coordinates and the row layout are the children, the CSC layout is static.

        """
        return (self.rows, self.cols, self.csr), self.csc

    @classmethod
    def tree_unflatten(cls, csc: object, children: tuple) -> SparsePattern:
        """Rebuild the pattern from its static ``csc`` layout and its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        csc : object
            The CSC layout, as `tree_flatten` gave it.
        children : tuple
            The coordinates and the row layout, as `tree_flatten` gave them.
        """
        rows, cols, csr = children
        return cls(rows, cols, csc, csr)


# ---------------------------------------------------------------------------------------------------- the product
def _scattered(values, rows, cols, x):
    """y_i = sum over the entries p of row i of values_p x_cols_p: a gather of x on the columns and a scatter-add on
    the rows (``segment_sum``; the rows are not sorted in CSC order). On the CPU it adds the terms of a row in
    increasing columns, as SciPy's CSC product does: the same result bit for bit. JAX differentiates it: its tangent
    is the same product, its transpose in x a gather on the rows and a scatter-add on the columns."""
    terms = values if x.ndim == 1 else values[:, None]
    return jax.ops.segment_sum(terms * x[cols], rows, num_segments=x.shape[0])


def _scattered_of_all(values, rows, cols, x, *csr):
    """`_scattered` with the arguments of `_by_rows` (the other branch of ``platform_dependent``)."""
    return _scattered(values, rows, cols, x)


def _padded_rows(values, rows, cols, x, by_row, indptr, *columns, width: int):
    """``A @ x`` on rows padded to the longest (``width`` entries, the ELL layout), built in JAX from the leaves
    ``csr``: a gather of the values and of x in row order, then a sum over each row; no scatter, so no atomic
    addition and no sort: the formulation of the GPU when XLA's operations are made deterministic
    (`_deterministic_gpu`), where it runs 17 to 23 times faster than the scatter-add made deterministic, and identical
    from a run to the next. ``columns``: the columns of the entries in row order, ``rows`` on a symmetric pattern. A pad
    multiplies a zero value by a zero of x (both masked before the product: an inf or a NaN of x or of the values
    reaches only the rows that hold its entry, in the product and in its derivatives, as with the scatter-add). Its
    transposes (the reverse mode in x and in the values) are scatter-adds, deterministic in that mode as before."""
    indices = columns[0] if columns else rows
    nnz = values.shape[0]
    position = indptr[:-1, None] + jnp.arange(width, dtype=indptr.dtype)                # [n, width]
    real = position < indptr[1:, None]
    position = jnp.minimum(position, nnz - 1)                                          # a pad: any valid entry
    padded = jnp.where(real, values[by_row[position]], 0.0)
    gathered = x[indices[position]]
    if x.ndim == 1:
        return jnp.sum(padded * jnp.where(real, gathered, 0.0), axis=1)
    return jnp.sum(padded[:, :, None] * jnp.where(real[:, :, None], gathered, 0.0), axis=1)


def _by_rows(values, rows, cols, x, by_row, indptr, *columns):
    """``A @ x`` by XLA's compressed-row kernel on the CPU (``jax.experimental.sparse.BCSR``, a custom call that
    runs on the threads of XLA): the values taken in row order (a gather of nnz by a permutation), the columns of the
    entries in row order (``columns``, else ``rows`` on a symmetric pattern) sorted in each row, ``indptr`` where each
    row starts. JAX's rules of BCSR give the derivatives (its transpose and its ``vmap`` take a generic path: correct,
    not faster)."""
    indices = columns[0] if columns else rows
    by_rows = values.at[by_row].get(unique_indices=True, mode="promise_in_bounds")
    matrix = jsparse.BCSR((by_rows, indices, indptr), shape=(x.shape[0], x.shape[0]), indices_sorted=True,
                          unique_indices=True)
    return matrix @ x


@register_pytree_node_class
class SparseMatrix:
    """Square sparse matrix: an array of values on a `SparsePattern`.

    Matrices on the same pattern combine linearly (``a * M + b * K``) by combining their values.

    Parameters
    ----------
    values : array [nnz]
        The value of each entry of the pattern, real or complex.
    pattern : SparsePattern
        The positions of the entries.
    """

    def __init__(self, values, pattern: SparsePattern):
        self.values = values
        self.pattern = pattern

    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the values and the pattern are the children.

        """
        return (self.values, self.pattern), None

    @classmethod
    def tree_unflatten(cls, _: None, children: tuple) -> SparseMatrix:
        """Rebuild the matrix from its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        _ : None
            The static data: none here.
        children : tuple
            The values and the pattern, as `tree_flatten` gave them.
        """
        return cls(*children)

    @property
    def n(self) -> int:
        """The order of the square matrix."""
        return self.pattern.n

    @property
    def shape(self) -> tuple[int, int]:
        """The shape of the matrix: ``(n, n)``."""
        return (self.pattern.n, self.pattern.n)

    @property
    def nnz(self) -> int:
        """The number of stored entries of the pattern."""
        return self.pattern.nnz

    def with_values(self, values: jax.Array) -> "SparseMatrix":
        """Return the matrix with the same pattern and new stored entries.

        Parameters
        ----------
        values : array [nnz]
            The stored entries, in the order of the pattern.

        Returns
        -------
        SparseMatrix
            A matrix [n, n] on the same pattern object.
        """
        return SparseMatrix(values, self.pattern)

    def __matmul__(self, x):
        """``A @ x`` for x [n] or [n, k], differentiable in the values and in x (to any order), under ``jit`` and
        ``vmap``, on every device; x of another shape raises a ValueError. The scatter-add of `_scattered`, or, on a
        pattern built on the host: for x of at least `CSR_COLUMNS` columns on the CPU, XLA's compressed-row kernel
        (`_by_rows`); on the GPU when ``XLA_FLAGS`` makes XLA deterministic (``--xla_gpu_deterministic_ops=true``,
        `_deterministic_gpu`), the sums over padded rows (`_padded_rows`). The same result to round-off, bit for bit
        on the CPU (decision
        ``docs/decisions/2026-11-28-sparse-matvec.md``).

        Example: ``K @ u`` (the internal forces of a linear structure), ``M @ modes`` ([n, k]),
        ``jax.vmap(lambda s: (s * K) @ u)(scales)``."""
        pattern = self.pattern
        if x.ndim not in (1, 2) or x.shape[0] != self.n:
            raise ValueError(f"A @ x: x must be [{self.n}] or [{self.n}, k], got {tuple(x.shape)}")
        wide = x.ndim == 2 and x.shape[1] >= CSR_COLUMNS and x.dtype == self.values.dtype
        deterministic = _deterministic_gpu()
        if pattern.csr is None or self.values.ndim != 1 or not (wide or deterministic):
            return _scattered(self.values, pattern.rows, pattern.cols, x)
        branches = {"cpu": _by_rows} if wide else {}
        if deterministic:
            branches["cuda"] = partial(_padded_rows, width=pattern.csc.derived("row width", _row_width))
        return jax.lax.platform_dependent(self.values, pattern.rows, pattern.cols, x, *pattern.csr,
                                          default=_scattered_of_all, **branches)

    def _transposed_product(self, x):
        """``A^T @ x`` for x [n] or [n, k] (private: the transposed solves of `linalg.factorization` and the left
        modes of `linalg.eigen_complex`): the scatter-add of `_scattered` with the rows and the columns exchanged,
        never conjugated; differentiable in the values and in x, under ``jit`` and ``vmap``."""
        if x.ndim not in (1, 2) or x.shape[0] != self.n:
            raise ValueError(f"A^T @ x: x must be [{self.n}] or [{self.n}, k], got {tuple(x.shape)}")
        return _scattered(self.values, self.pattern.cols, self.pattern.rows, x)

    def diagonal(self) -> jax.Array:
        """Return the diagonal [n], read from the stored entries (zero where the pattern has none).

        JAX, on the device of the values, differentiable in the values, under ``jit`` and ``vmap``.

        Returns
        -------
        jax.Array [n]
            The diagonal entries.
        """
        rows, cols = self.pattern.rows, self.pattern.cols
        return jax.ops.segment_sum(jnp.where(rows == cols, self.values, 0), rows, num_segments=self.n)

    def todense(self) -> jax.Array:
        """Dense copy [n, n] (small matrices only: tests and debugging).

        Returns
        -------
        jax.Array [n, n]
            The matrix with its zeros: 8 n^2 bytes.
        """
        return jnp.zeros(self.shape, self.values.dtype).at[self.pattern.rows, self.pattern.cols].add(self.values)

    def to_scipy(self) -> sp.csc_matrix:
        """SciPy CSC copy (host, concrete values only).

        Returns
        -------
        scipy.sparse.csc_matrix
            The stored entries, the explicit zeros of the pattern included.
        """
        return self.pattern.csc.matrix(np.asarray(self.values))

    # -- linear combinations on a shared pattern ------------------------------------------------
    def _check_same_pattern(self, other: "SparseMatrix") -> None:
        if other.pattern.csc is not self.pattern.csc:
            raise ValueError("sparse matrices must share the same pattern to be combined")

    def __add__(self, other: "SparseMatrix") -> "SparseMatrix":
        self._check_same_pattern(other)
        return self.with_values(self.values + other.values)

    def __sub__(self, other: "SparseMatrix") -> "SparseMatrix":
        self._check_same_pattern(other)
        return self.with_values(self.values - other.values)

    def __mul__(self, scalar) -> "SparseMatrix":
        return self.with_values(scalar * self.values)

    __rmul__ = __mul__

    def __neg__(self) -> "SparseMatrix":
        return self.with_values(-self.values)


# ------------------------------------------------------------------------------------------- one pattern for several
def _of_scipy(A) -> SparseMatrix:
    """A matrix of ``scipy.sparse`` as a `SparseMatrix` on its own pattern (host): its stored entries (explicit zeros
    kept, duplicates summed), the pattern built by `SparsePattern._on_host` (its compressed-row layout too) out of any
    trace (`jax.ensure_compile_time_eval`: a pattern is static, and its leaves must not be tracers of the trace that
    built it), the values as they are stored (float64 or complex128)."""
    A = sp.csc_matrix(A, copy=True)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"a sparse matrix of scipy is taken square, got shape {A.shape}")
    A.sum_duplicates()
    A.sort_indices()
    csc = _CSCStructure(A.shape[0], A.indptr, A.indices)
    with jax.ensure_compile_time_eval():
        pattern = SparsePattern._on_host(A.indices, csc.column_of_entries(), csc)
    return SparseMatrix(jnp.asarray(A.data), pattern)


def _bordered_structure(csc: _CSCStructure) -> _CSCStructure:
    """CSC structure of [[A, c], [r^T, d]] where A has the pattern ``csc``, c is a dense column and r^T a dense row.

    Column j < n holds the entries of A then the border entry (n, j); column n holds rows 0..n.
    """
    n, nnz = csc.n, csc.nnz
    indptr = np.append(csc.indptr + np.arange(n + 1), nnz + 2 * n + 1)
    indices = np.empty(nnz + 2 * n + 1, dtype=np.int64)
    indices[np.arange(nnz) + csc.column_of_entries()] = csc.indices
    indices[csc.indptr[1:] + np.arange(n)] = n
    indices[nnz + n:] = np.arange(n + 1)
    return _CSCStructure(n + 1, indptr, indices)


def _bordered_layout(pattern: SparsePattern):
    """The pattern of A bordered by a dense row and a dense column (`_bordered_structure`, kept on the host with that of
    A), plus the positions of the entries of A, of the row and of the column [n] in its values; the corner is the last
    of them. The eigenvector tangents (a zero corner: `linalg.eigen`, `linalg.eigen_complex`)."""
    csc, n, nnz = pattern.csc, pattern.n, pattern.nnz
    csc_b = csc.derived("bordered", _bordered_structure)
    a_pos = jnp.arange(nnz, dtype=jnp.int32) + pattern.cols            # entries of A shift by their column
    row_pos = jnp.asarray(csc.indptr[1:] + np.arange(n), dtype=jnp.int32)
    col_pos = nnz + n + jnp.arange(n + 1, dtype=jnp.int32)               # last one is the corner
    border = jnp.arange(n + 1, dtype=jnp.int32)
    rows = jnp.zeros(csc_b.nnz, jnp.int32).at[a_pos].set(pattern.rows).at[row_pos].set(n).at[col_pos].set(border)
    cols = jnp.zeros(csc_b.nnz, jnp.int32).at[a_pos].set(pattern.cols).at[row_pos].set(border[:-1]).at[col_pos].set(n)
    return SparsePattern(rows, cols, csc_b), a_pos, row_pos, col_pos[:-1]


def _union(structures: tuple) -> tuple:
    """``(pattern, places)``: the `SparsePattern` of the union of the entries of the square ``structures``
    (`_CSCStructure`, of one size), built on the host out of any trace, and per structure the positions of its entries
    among those of the union [nnz_i] (NumPy, CSC order)."""
    n = structures[0].n
    keys = [c.column_of_entries().astype(np.int64) * n + c.indices for c in structures]
    unique = np.unique(np.concatenate(keys))                  # sorted by column, then row: the CSC order
    indices, columns = unique % n, unique // n
    csc = _CSCStructure(n, np.searchsorted(columns, np.arange(n + 1)), indices)
    with jax.ensure_compile_time_eval():
        pattern = SparsePattern._on_host(indices, columns, csc)
    return pattern, tuple(np.searchsorted(unique, key) for key in keys)


def _on_one_pattern(*matrices) -> tuple:
    """``matrices`` on one pattern, the union of theirs: the one place of the library that puts sparse matrices of
    different patterns together (task TR3, `model.MatrixModel`, whose step matrix c_a M + c_v C + c_u K needs one
    pattern; `SparseMatrix.__add__` refuses two). Each is a `SparseMatrix` (its values may be traced: they are put at
    their places in the union, differentiable) or a matrix of ``scipy.sparse`` (concrete: `_of_scipy`), None kept
    None; all of one size. Matrices already on one pattern come back as they are. The union of the same patterns is
    built once (kept on the first one, `_CSCStructure.derived`), so that a model built again on the same `SparseMatrix`
    objects compiles nothing again (a pattern is static data, compared by identity); a matrix of ``scipy.sparse`` is
    converted at each call, a new pattern (compiled again: convert once, then reuse the `SparseMatrix`)."""
    out = [m if m is None or isinstance(m, SparseMatrix) else _of_scipy(m) for m in matrices]
    given = [m for m in out if m is not None]
    if len({m.n for m in given}) > 1:
        raise ValueError(f"the matrices to put on one pattern are of one size, got {[m.shape for m in given]}")
    structures = tuple(dict.fromkeys(m.pattern.csc for m in given))          # by identity, in their order
    if len(structures) <= 1:
        return tuple(out)
    pattern, places = structures[0].derived(("union", structures[1:]), lambda _: _union(structures))
    nnz = pattern.nnz
    for i, m in enumerate(out):
        if m is not None:
            place = places[structures.index(m.pattern.csc)]
            values = jnp.zeros(m.values.shape[:-1] + (nnz,), m.values.dtype).at[..., place].set(m.values)
            out[i] = SparseMatrix(values, pattern)
    return tuple(out)
