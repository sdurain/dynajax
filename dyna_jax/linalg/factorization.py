"""Differentiable factorization and reusable solves for sparse and dense matrices.

    fac = factorize(A)      one factorization, kept in the store: on the host (PARDISO, the default on the CPU
                            when Intel MKL is installed, or SuperLU), or on the GPU (cuDSS, the default there when
                            it is installed)
                            (a dense array A [m, m], e.g. a reduced matrix, is factorized in JAX instead)
    x = fac.solve(b)        any number of solves on it, b [n] or [n, k]

The values are float64 or complex128 (Z = K - omega^2 M + i omega C of a harmonic analysis: SuperLU factorizes it on
the host, a dense one is factorized in JAX), the right-hand sides real or complex: the solution has the type of both
(`dense._typed_solve`: a real factorization solves the real and imaginary parts of a complex b together). The
transposed solve is that of A^T (``trans="T"``), never of the conjugate A^H: JAX transposes linear maps without
conjugating, so that the derivatives of a complex solve are right (task T02.1).

How the derivatives work: the solve is a `jax.lax.custom_linear_solve` whose ``matvec`` is the JAX
product ``A @ x`` and whose ``solve`` / ``transpose_solve`` are callbacks on the stored factors (host callbacks for
a backend of the host, `jax.experimental.buffer_callback` on the device arrays for a backend of the device: see
`linalg.backends`). The host callback of a solve is, in a program for the CPU, a `jax.experimental.buffer_callback`
that writes the solution into XLA's buffer, and elsewhere (the factors on the host, the program on the GPU) a
``jax.pure_callback``: on the CPU ``pure_callback`` puts its arguments into arrays of JAX and copies its result out,
0.18 ms a call alone and 1.1 to 1.4 ms in a gradient, where the buffers cost 0.01 and 0.16 (3 720 dofs; task P11,
decision ``docs/decisions/2026-11-30-host-callbacks.md``). JAX
then derives everything from the linear equation itself: the backward pass solves with A^T
on the same factors, the gradient with respect to the values of A comes from differentiating ``A @ x``, and
higher orders, ``jvp``, ``vmap`` and ``jit`` follow. Nothing is differentiated through the factorization.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class

from dyna_jax.linalg import _devices
from dyna_jax.linalg.backends import (_BACKENDS, _buffer_callback, _default, _dtypes,
                                      _factorize as _factorize_on_host,  # beside `_factorize` below
                                      _refuse_platform, _where, get_backend)
from dyna_jax.linalg.dense import DenseFactorization, _checked_dtype, _factorize_dense, _typed_solve
from dyna_jax.linalg.factor_cache import STORE
from dyna_jax.linalg.sparse import _CSCStructure, SparseMatrix


# ---------------------------------------------------------------------------------------- host side
def _factorize_host(csc: _CSCStructure, backend, definite: bool, values: np.ndarray) -> np.ndarray:
    """Factorize one matrix per leading index of ``values`` [..., nnz]; return their handles [...]."""
    values = np.asarray(values)
    handles = [STORE.put(_factorize_on_host(backend, csc, v, definite)) for v in values.reshape(-1, csc.nnz)]
    return np.asarray(handles, dtype=np.int64).reshape(values.shape[:-1])


def _solve_host(trans: str, handles: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve for right-hand sides b [..., n] with the factorizations ``handles`` (broadcast to b[..., 0]).

    Right-hand sides that share a factorization are solved together (one multi-column solve). One handle (no
    ``jax.vmap`` over the matrix: a scalar, or the [1] of ``expand_dims``) takes the short way: one read of the store,
    b solved as it is (task P11, remedy R1). The solutions have b's dtype, whatever the backend returns.
    """
    handles, b = np.asarray(handles), np.asarray(b)
    if handles.size == 1:
        factors = STORE.get(int(handles.reshape(-1)[0]))
        if b.ndim == 1:
            return np.asarray(factors.solve(b, trans=trans), dtype=b.dtype)
        x = factors.solve(b.reshape(-1, b.shape[-1]).T, trans=trans).T.reshape(b.shape)
        return np.asarray(x, dtype=b.dtype)
    handles = np.broadcast_to(handles.reshape(handles.shape + (1,) * (b.ndim - 1 - handles.ndim)), b.shape[:-1])
    out = np.empty_like(b)
    for handle in np.unique(handles):
        mask = handles == handle
        out[mask] = STORE.get(int(handle)).solve(b[mask].T, trans=trans).T
    return out


def _solve_into(trans: str, ctx, out, handles, b) -> None:
    """`_solve_host` in a `jax.experimental.buffer_callback` (the CPU): the solution written into XLA's buffer. The
    right-hand side is XLA's own buffer, read again after the solve (a residual, the next step): the backend gets it
    read-only, so that one that would solve in place fails instead of changing it (SuperLU and PARDISO copy it)."""
    del ctx
    b = np.asarray(b)
    b.flags.writeable = False
    np.copyto(np.asarray(out), _solve_host(trans, np.asarray(handles), b))


#: The buffer callbacks of the solves on the CPU, one object per ``trans`` (the same for every trace; `_solve_host`
#: read when it runs).
_INTO = {trans: partial(_solve_into, trans) for trans in ("N", "T")}


def _host_solve(trans: str, handles, rhs):
    """``rhs`` [..., n] solved on the host with the factorizations ``handles``, in JAX: on the CPU by a
    `jax.experimental.buffer_callback` that writes the solution into XLA's buffer (task P11, remedy R2: no copy of the
    arguments into arrays of JAX nor of the result out of the callback), elsewhere (a program lowered for the GPU with
    the factors on the host) by ``jax.pure_callback``; the platform is that where the program is lowered
    (``jax.lax.platform_dependent``: under ``jit`` the arrays are tracers, without device)."""
    shape = jax.ShapeDtypeStruct(rhs.shape, rhs.dtype)

    def on_the_cpu(handles, rhs):
        return _buffer_callback()(_INTO[trans], shape, vmap_method="expand_dims")(handles, rhs)

    def elsewhere(handles, rhs):
        return _devices.callback("a solve on the factors of the host (SuperLU, PARDISO)", partial(_solve_host, trans),
                                 shape, handles, rhs, vmap_method="expand_dims")

    return jax.lax.platform_dependent(handles, rhs, cpu=on_the_cpu, default=elsewhere)


# ----------------------------------------------------------------------------------------- JAX side
@register_pytree_node_class
class Factorization:
    """A factorized sparse matrix: what `factorize` returns and `solve` takes.

    Parameters
    ----------
    matrix : SparseMatrix
        The matrix.
    handle : int array
        The handle of its factors in the store (`STORE`).
    backend : str, default "superlu"
        The name of the backend that made them (static).
    """

    def __init__(self, matrix: SparseMatrix, handle, backend: str = "superlu"):
        self.matrix = matrix
        self.handle = handle
        self.backend = backend

    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the matrix and the handle of the stored factors are the children, the backend is static.

        """
        return (self.matrix, self.handle), self.backend

    @classmethod
    def tree_unflatten(cls, backend: object, children: tuple) -> Factorization:
        """Rebuild the factorization from its static ``backend`` and its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        backend : object
            The static backend, as `tree_flatten` gave it.
        children : tuple
            The matrix and the handle, as `tree_flatten` gave them.
        """
        return cls(*children, backend)

    def solve(self, b: jax.Array) -> jax.Array:
        """Solve ``A x = b`` with the stored factors.

        Parameters
        ----------
        b : array [n] or [n, k]
            Right-hand side(s), real or complex (the k columns go to the backend in one call). A real A solves the real
            and imaginary parts of a complex b.

        Returns
        -------
        jax.Array
            ``A^-1 b``, of the type of A and b together. Differentiable by the linear equation, never through the
            factors.
        """
        return _typed_solve(self._solve_columns, self.matrix.values.dtype, b)

    def _solve_transposed(self, b):
        """``A^-T b`` (A^T, never the conjugate A^H) for b [n] or [n, k], on the same factors (private: the left
        modes of `linalg.eigen_complex`, whose bordered system is solved both ways on one factorization). The same
        `jax.lax.custom_linear_solve` as `solve` with the product ``A^T @ x`` and the two solves exchanged, so that
        its derivatives are those of the transposed linear equation, to any order."""
        return _typed_solve(partial(self._solve_columns, transposed=True), self.matrix.values.dtype, b)

    def _solve_columns(self, b, transposed: bool = False):
        one = self._solve_vector_transposed if transposed else self._solve_vector
        if b.ndim == 2:
            return jax.vmap(one, in_axes=1, out_axes=1)(b)
        return one(b)

    def _solve_vector(self, b):
        # its signature is that of main: bench/host_callbacks.py replaces it by writings of its own (task P11)
        solve = self._solver()
        return jax.lax.custom_linear_solve(lambda x: self.matrix @ x, b, solve("N"), solve("T"))

    def _solve_vector_transposed(self, b):
        solve = self._solver()
        return jax.lax.custom_linear_solve(self.matrix._transposed_product, b, solve("T"), solve("N"))

    def _solver(self):
        """``solve(trans)``: the solve function of `jax.lax.custom_linear_solve` by these factors, ``trans`` "N" or
        "T", on the device of the backend or by a host callback."""
        impl = get_backend(self.backend)
        if _where(impl) == "device":
            def solve(trans):
                return lambda _matvec, rhs: impl.solve_device(self.handle, rhs, trans)
        else:
            def solve(trans):
                return lambda _matvec, rhs: _host_solve(trans, self.handle, rhs)
        return solve


#: Relative asymmetry below which the values of a matrix are those of a symmetric one (`_symmetric`).
SYMMETRY_TOL = 1e-12


def _symmetric(A: SparseMatrix, values):
    """True [...] where ``values`` [..., nnz] on the pattern of A are those of a symmetric matrix up to round-off:
    ``|A z - A^T z|_i <= SYMMETRY_TOL (|A| |z| + |A^T| |z|)_i`` on every row i, for two fixed random vectors z (row
    by row: a block of small rows beside rows 1e13 times larger keeps its own scale), in JAX on the device of the
    values (no constant of the size of the pattern in the program: the pattern's rows and columns are arguments).
    A dense A [..., n, n] (``values`` itself) by the same rule (`model.MatrixModel`, task TR3)."""
    if not isinstance(A, SparseMatrix):
        z = jax.random.normal(jax.random.key(0), (values.shape[-1], 2), values.dtype)
        transposed = jnp.swapaxes(values, -1, -2)
        gap = values @ z - transposed @ z
        scale = jnp.abs(values) @ jnp.abs(z) + jnp.abs(transposed) @ jnp.abs(z)
        return jnp.all(jnp.abs(gap) <= SYMMETRY_TOL * scale, axis=(-2, -1))
    rows, cols, n = A.pattern.rows, A.pattern.cols, A.n
    z = jax.random.normal(jax.random.key(0), (n, 2), values.dtype)

    def one(v):
        v = v[:, None]
        gap = (jax.ops.segment_sum(v * z[cols], rows, num_segments=n)
               - jax.ops.segment_sum(v * z[rows], cols, num_segments=n))
        scale = (jax.ops.segment_sum(jnp.abs(v) * jnp.abs(z[cols]), rows, num_segments=n)
                 + jax.ops.segment_sum(jnp.abs(v) * jnp.abs(z[rows]), cols, num_segments=n))
        return jnp.all(jnp.abs(gap) <= SYMMETRY_TOL * scale)

    return jnp.vectorize(one, signature="(m)->()")(values)


def factorize(A: SparseMatrix, backend: str | None = None) -> Factorization | DenseFactorization:
    """Factorize ``A`` by a sparse direct solver (one factorization per matrix of a ``jax.vmap`` batch).

    Parameters
    ----------
    A : SparseMatrix
        A float64 or complex128 matrix. A dense array is factorized in JAX (``backend`` ignored).
    backend : str, optional
        A name of `backend_names`. Default: on the CPU ``DYNA_JAX_SOLVER`` if set, else PARDISO when Intel MKL is
        installed, SuperLU without it or below `backends.SMALL` rows; on the GPU cuDSS when installed. A complex matrix
        needs ``"superlu"``.

    Returns
    -------
    Factorization or DenseFactorization
        ``.solve(b)`` solves. Derivatives never go through the factorization.

    Notes
    -----
    A backend of the device refuses another platform. Under ``jax.jit`` the default device decides. See
    ``docs/guide/numerics.md#factorize``.

    Examples
    --------
    >>> x = dj.linalg.factorize(K).solve(f)
    """
    return _factorize(A, backend)


def _factorize(A: SparseMatrix, backend: str | None = None, *, definite: bool = False
               ) -> Factorization | DenseFactorization:
    """`factorize`, with the private hint ``definite`` of the library's own calls.

    ``definite=True`` when the calling code builds A symmetric and knows it positive definite: the stiffness of a
    structure held by its imposed displacements (the Hessian of an energy), the step matrix c_a M + c_v C + c_u K of
    generalized-alpha, K - sigma M at a shift sigma <= 0. The backend then factorizes A by its
    ``_factorize_definite`` (SuperLU: its symmetric mode, the same fill, 9 to 13 times faster on gmsh tetrahedra);
    a backend without it, by ``factorize``; a backend of the device takes no hint (cuDSS tries Cholesky first on
    any matrix symmetric by its values, `_symmetric`). The hint is static (a Python bool, the same for a whole
    `jax.vmap` batch) and changes no derivative: the solves are those of `Factorization.solve`.

    The safety net: SuperLU checks the pivots of the symmetric mode (all positive, no row exchanged) and otherwise
    factorizes A again with partial pivoting (one INFO message): an indefinite matrix (a law outside its domain, a
    negative damping) is solved as without the hint; a pivot ratio below `backends.PIVOT_RATIO` gets the probes of
    `backends._check_regular` on these factors, and a singular matrix raises the same `SingularMatrixError`. The
    pivots do not see an unsymmetric matrix: never pass the hint for a matrix that is not symmetric by construction
    (the tangents of friction, the bordered systems, a matrix given by a user). K - sigma M of `linalg.eigen` is
    symmetric by the contract of the symmetric eigenproblem (K and M symmetric, whoever builds them: Lanczos needs
    it too), and takes the hint at a shift sigma <= 0.
    """
    if not isinstance(A, SparseMatrix):
        return _factorize_dense(A)
    impl = None if backend is None else get_backend(backend)
    # the platform where it decides: backend=None, or a backend of the device (a host backend runs anywhere)
    platform = _devices.platform(A) if impl is None or _where(impl) == "device" else None
    given = impl
    impl = _default(platform, A.n) if impl is None else impl
    values = jax.lax.stop_gradient(A.values)
    _checked_dtype(values.dtype, "sparse solves")
    complex_values = jnp.issubdtype(values.dtype, jnp.complexfloating)
    if complex_values and "complex128" not in _dtypes(impl):
        if given is not None:
            hosts = [name for name, b in sorted(_BACKENDS.items()) if "complex128" in _dtypes(b)]
            raise ValueError(f"factorize: backend={impl.name!r} factorizes float64 matrices only, and these values "
                             f"are complex128 (a harmonic analysis: K - omega^2 M + i omega C); take one of {hosts} "
                             "(or backend=None)")
        impl = _BACKENDS["superlu"]                # the default takes real values only (PARDISO, cuDSS)
    definite = bool(definite) and not complex_values   # the hint is that of a real symmetric matrix
    if _where(impl) == "device":                # no hint: the backend reads the symmetry from the values
        if not isinstance(values, jax.core.Tracer):
            # concrete values know their platform; tracers do not (an analysis resolved its backend on the arrays it
            # was given, maybe committed to the GPU under a default device of the CPU): a program that runs on
            # another platform is refused when it runs, by the callback of the backend (`_cudss._pointer`)
            _refuse_platform("factorize", impl, platform)
        handle = impl.factorize_device(A.pattern.csc, values, _symmetric(A, values))
    else:
        handle = _devices.callback(f"the factorization by {impl.name}",
                                   partial(_factorize_host, A.pattern.csc, impl, bool(definite)),
                                   jax.ShapeDtypeStruct(values.shape[:-1], jnp.int64), values,
                                   vmap_method="expand_dims")
    return Factorization(A, handle, impl.name)
