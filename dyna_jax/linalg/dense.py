"""Differentiable solves with small dense matrices (reduced models), on the same pattern as the sparse ones.

    fac = factorize(A)      LU in JAX (no host callback), A [m, m], float64 or complex128
    x = fac.solve(b)        b [m] or [m, k], real or complex

As for sparse matrices, the solve is a `jax.lax.custom_linear_solve` whose ``matvec`` is ``A @ x``:
derivatives come from the linear equation, not from the LU factorization (taken with ``stop_gradient``).
The transposed solve is that of A^T, never of the conjugate A^H: JAX transposes linear maps without conjugating
(task T02.1, decision ``docs/decisions/2026-12-02-harmonic-analysis.md``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve
from jax.tree_util import register_pytree_node_class

#: The types of the values of a matrix that `linalg.factorize` takes (sparse and dense).
_DTYPES = (jnp.dtype("float64"), jnp.dtype("complex128"))


def _checked_dtype(dtype, what: str):
    """``dtype`` if it is one of `_DTYPES`, else TypeError (``what``: "sparse solves", "dense solves")."""
    if jnp.dtype(dtype) not in _DTYPES:
        raise TypeError(f"{what} need float64 or complex128 values, got {dtype}")
    return dtype


def _typed_solve(solve, dtype, b):
    """``solve(b)`` for a matrix whose values are of ``dtype``, b [n] or [n, k] real or complex, the solution of the
    type ``jnp.result_type(dtype, b)``:

    * a real matrix and a real b, or a complex matrix and a complex b: ``solve(b)`` as it is (the real paths of
      before, bit for bit);
    * a complex matrix and a real b: b as complex;
    * a real matrix and a complex b: its real and imaginary parts solved together, as two columns (or 2k) of one
      real solve, x = x_re + i x_im (a factorization of the host refuses a complex right-hand side on real factors;
      the methods of modal superposition, task T02.2, solve with real factors and complex loads).

    Every case stays one `jax.lax.custom_linear_solve`, its derivatives those of the linear equation."""
    b = jnp.asarray(b)
    complex_b = jnp.issubdtype(b.dtype, jnp.complexfloating)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return solve(b if complex_b else b.astype(dtype))
    if not complex_b:
        return solve(b)
    if b.ndim == 1:
        x = solve(jnp.stack([b.real, b.imag], axis=1))
        return jax.lax.complex(x[:, 0], x[:, 1])
    k = b.shape[1]
    x = solve(jnp.concatenate([b.real, b.imag], axis=1))
    return jax.lax.complex(x[:, :k], x[:, k:])


@register_pytree_node_class
class DenseFactorization:
    """A factorized dense matrix: what `factorize` returns for an array [m, m].

    Parameters
    ----------
    matrix : array [m, m]
        The matrix, float64 or complex128.
    lu : array [m, m]
        Its LU factors.
    pivots : int array [m]
        Their row pivots.
    """

    def __init__(self, matrix, lu, pivots):
        self.matrix, self.lu, self.pivots = matrix, lu, pivots

    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the matrix, its factors and the pivots are the children.

        """
        return (self.matrix, self.lu, self.pivots), None

    @classmethod
    def tree_unflatten(cls, _: None, children: tuple) -> DenseFactorization:
        """Rebuild the factorization from its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        _ : None
            The static data: none here.
        children : tuple
            The matrix, the factors and the pivots, as `tree_flatten` gave them.
        """
        return cls(*children)

    def solve(self, b: jax.Array) -> jax.Array:
        """Solve ``A x = b``.

        Parameters
        ----------
        b : array [m] or [m, k]
            Right-hand side(s), real or complex. A real A solves the real and imaginary parts of a complex b.

        Returns
        -------
        jax.Array
            ``A^-1 b``, of the type of A and b together.
        """
        return _typed_solve(self._solve, self.matrix.dtype, b)

    def _solve_transposed(self, b):
        """``A^-T b`` (A^T, never the conjugate A^H) for b [m] or [m, k], on the same LU factors (private: the left
        modes of `linalg.eigen_complex`): the `jax.lax.custom_linear_solve` of `solve` with the product ``A^T @ x``
        and the two solves exchanged, its derivatives those of the transposed linear equation."""
        factors = (self.lu, self.pivots)

        def solve(b):
            return jax.lax.custom_linear_solve(lambda x: self.matrix.T @ x, b,
                                               lambda _matvec, rhs: lu_solve(factors, rhs, trans=1),
                                               lambda _matvec, rhs: lu_solve(factors, rhs))

        return _typed_solve(solve, self.matrix.dtype, b)

    def _solve(self, b):
        factors = (self.lu, self.pivots)
        return jax.lax.custom_linear_solve(lambda x: self.matrix @ x, b,
                                           lambda _matvec, rhs: lu_solve(factors, rhs),
                                           lambda _matvec, rhs: lu_solve(factors, rhs, trans=1))


def _factorize_dense(A) -> DenseFactorization:
    """The LU factors of a dense A [m, m] of float64 or complex128 values (another type raises TypeError: a complex
    matrix is never cast to real, its imaginary part kept)."""
    A = jnp.asarray(A)
    _checked_dtype(A.dtype, "dense solves")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {A.shape}")
    lu, pivots = lu_factor(jax.lax.stop_gradient(A))
    return DenseFactorization(A, lu, pivots)
