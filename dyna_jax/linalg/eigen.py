"""Lowest modes of K phi = lambda M phi (K, M symmetric, M positive definite), differentiable.

Three forward methods, one derivative rule:

* ``"lanczos"`` (the default of sparse matrices on the CPU): ARPACK (SciPy ``eigsh``, implicitly restarted Lanczos)
  in shift-invert mode on the host. ``K - sigma M`` is factorized once by the same backend as every other solve, and
  each Lanczos step is one solve with that factorization. Settings: ``tol`` (relative accuracy of the
  eigenvalues, 0 = machine precision), ``max_iterations`` (Arnoldi update iterations) and
  ``lanczos_vectors`` (size of the Lanczos basis, ARPACK's ``ncv``), left to ARPACK by default.
* ``"dense"``: LAPACK in JAX (Cholesky of M, then ``eigh`` of L^-1 K L^-T), on whatever device JAX
  uses. Exact and simple, for small models (n <= DENSE_LIMIT) and as a reference; the method of dense matrices
  [n, n] (a reduced model: ``reduction.reduce(basis, K)``), which Lanczos does not take.
* ``"lobpcg"`` (the default of sparse matrices on the GPU, task T01.4): LOBPCG (Knyazev 2001) in JAX with the Jacobi
  preconditioner of ``K - sigma M`` (`linalg._lobpcg`), on the device of the arrays, without a round trip to the
  host but for its messages (eigenvalues and a few numbers, never the modes but at DEBUG); sparse matrices only; the
  lowest modes (no ``sigma``). Settings: ``tol`` (the relative residual |K x - theta M x| / (|theta| |M x|) of each
  pair, in (0, 1); None: `_lobpcg.LOBPCG_TOL`, 1e-10; a pair whose backward error is at round-off passes too) and
  ``max_iterations`` (None: `_lobpcg.LOBPCG_ITERATIONS`, 2000); its block holds the k modes and at least
  `_lobpcg.GUARD_MIN` guard vectors (`_lobpcg.block`), and needs ``3 block < n``. Not converged in ``max_iterations``,
  it raises (when its results are read: a host callback).

Lanczos and the dense method return the ``k`` eigenpairs closest to the shift ``sigma``, LOBPCG the ``k`` lowest, in
ascending order (LOBPCG preconditions with ``K - sigma M`` of the default shift). They agree when K is positive
semi-definite (a structure: the default shift lies below every eigenvalue). On an indefinite K (``K - alpha M``, a
spin past its critical speed) Lanczos and the dense method give the eigenvalues closest to the shift, about zero, and
LOBPCG the most negative ones: take ``method="lanczos"`` with ``sigma`` there; LOBPCG refuses a diagonal of
``K - sigma M`` that is not positive (its Jacobi preconditioner), K or M with values that are not finite, free dofs
without mass, and results that are not finite, each by its own message. The default shift
follows the scale of the problem, ``sigma = -SHIFT_FRACTION * max(diag K / diag M)`` (hytwin's
``automatic_shift`` rule), computed for each matrix of a batch: a fixed shift such as -1 leaves
``K - sigma M`` with a condition number near ``lambda_max`` (1e13 on a fine tet10 mesh) for a free
structure, and the frequencies of a free EX3 specimen then came out wrong by 5e-5 to 3e-3, depending
on round-off. Modes are M-normalised (phi^T M phi = 1) and their sign is fixed: the first component
larger than 1e-6 times the largest one is positive. The scale ``max(diag K / diag M)`` is the field
``spectrum_scale`` of `analysis.ModalResult`.

Derivatives (custom JVP, valid for simple eigenvalues), the same for the three methods:

    dlambda_i = phi_i^T (dK - lambda_i dM) phi_i

    dphi_i solves the bordered system (non-singular when lambda_i is simple)
        [[K - lambda_i M, M phi_i], [phi_i^T M, 0]] [dphi_i; mu] = [-(dK - lambda_i dM - dlambda_i M) phi_i;
                                                                   -phi_i^T dM phi_i / 2]
    whose second row is the derivative of the normalisation; mu comes out as zero.

Each eigenvector derivative costs one factorization of size n + 1 (sparse on the host for
``"lanczos"``, dense LU in JAX for ``"dense"``, on sparse and dense matrices alike), or for ``"lobpcg"`` a conjugate
gradient in JAX on the complement of the modes computed (`_lobpcg.tangents`); JAX eliminates these solves when
only eigenvalues or frequencies contribute to the output. It transposes these linear rules for reverse mode and
differentiates them again for higher orders. The public entry is `modal_analysis`.

Known limits: eigenvector derivatives are undefined for repeated eigenvalues (when a derivative is taken, a
warning is emitted if two computed eigenvalues are closer than 1e-8 in relative terms; a plain call is silent), and
ARPACK may miss copies of exactly repeated eigenvalues (observed in hytwin, decision D94).

Messages (logger ``dyna_jax.linalg.eigen``), written by the host at every execution, under ``jit``
too: INFO, the shift, the times of the factorization and of ``eigsh``, the number of solves and the
frequencies found (one line per case; a batch of several cases gives its cases at DEBUG and one
summary at INFO); DEBUG, the backward error of each mode (`_backward_errors`), computed only when
DEBUG is enabled. The dense method writes the same from a host callback its results pass through
(`_reported`), so its messages are written before the results are ready; LOBPCG too (`_reported_lobpcg`), with its
iterations, its time and the residuals of its pairs, from its eigenvalues and a few numbers.
"""
from __future__ import annotations

import logging
import time
import warnings
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse.linalg as spla
from jax.scipy.linalg import solve_triangular

from dyna_jax.linalg import _devices, _lobpcg
from dyna_jax.linalg.backends import (_BACKENDS, _dtypes, _factorize, _host, _host_advice, _where, backend_names,
                                      get_backend)
from dyna_jax.linalg.factorization import factorize
from dyna_jax.linalg.sparse import _bordered_layout, _CSCStructure, SparseMatrix

_log = logging.getLogger(__name__)

#: Relative gap under which two eigenvalues are treated as repeated (warning only).
REPEATED_GAP = 1e-8
#: Default shift, as a fraction of the largest diagonal ratio diag K / diag M (an upper estimate of
#: the spectrum): K - sigma M stays positive definite for free structures, with a condition number
#: near 1 / SHIFT_FRACTION. hytwin takes 1e-6; on the free EX3 specimen (tet10, 30 711 dofs) that
#: put sigma at 3300 lambda_7 and ARPACK took 14 s, against 5.2 s at 1e-8, both within 6e-11 of
#: hytwin's frequencies.
SHIFT_FRACTION = 1e-8
#: The lowest modes of a semi-definite K (``Options(which="lowest")``, the real modes of `linalg._homotopy`): Lanczos
#: shifts at ``-SHIFT_FRACTION`` times this quantile of diag K / diag M, not its maximum, which a few stiff dofs (the
#: bonds of `analysis.linearize`) raise: case 48 of the pin-disc, max 7.5e18, this quantile 4.1e15; its 24 lowest
#: modes in 76 solves (48 s) against 504 (283 s) at the default shift, the same to 4.7e-11.
LOWEST_QUANTILE = 0.999
#: Eigenvalue methods of `modal_analysis`; ``method=None`` takes ``"lanczos"`` for sparse matrices on the CPU,
#: ``"lobpcg"`` for sparse matrices on the GPU, ``"dense"`` for dense ones (`linalg._devices`).
METHODS = ("lanczos", "dense", "lobpcg")
#: The settings of ARPACK alone, refused with ``"lobpcg"`` (``tol`` and ``max_iterations`` are its own too).
_LANCZOS_ONLY = ("lanczos_vectors", "backend")
#: Methods of the complex modes of `modal_analysis` (C given, or ``symmetric=False``: `linalg.eigen_complex`):
#: ``"arnoldi"`` (ARPACK on the state form, shift-invert, on the host; the default of sparse matrices) and
#: ``"dense"`` (the state form and ``jax.lax.linalg.eig``, on the device of the arrays; the default of dense ones) and
#: ``"homotopy"`` (the projection on the real modes of a symmetric nominal problem and their perturbed modes of the
#: homotopy perturbation method, `linalg._homotopy`: only when asked, an approximation).
COMPLEX_METHODS = ("arnoldi", "dense", "homotopy")
#: Every method a setting may name: whether the problem is real or complex is known by `modal_analysis` (C).
_ANY_METHOD = METHODS + tuple(m for m in COMPLEX_METHODS if m not in METHODS)
#: The settings of ARPACK (``"lanczos"`` and ``"arnoldi"``), refused with ``"dense"``.
_ARPACK_SETTINGS = ("tol", "max_iterations", "lanczos_vectors", "backend")
#: Largest number of free dofs for ``method="dense"`` on sparse matrices, which it makes dense. Its forward pass
#: holds about eight n x n float64 matrices (K, M, L, the triangular solves, A, the eigenvectors: 2.3 GB at 6000);
#: the bordered solves of the eigenvector derivatives run one mode after the other (two (n + 1)^2 matrices at a
#: time). Dense matrices, given as they are, have no limit.
DENSE_LIMIT = 6000


class Options(NamedTuple):
    """Settings of the eigenvalue solve (hashable: static under jit). ``None``: the method's default (for
    ``method``: chosen by the matrices, `_method`). ``sigma`` complex only for complex modes
    (`linalg.eigen_complex`): `analysis.modal_analysis` refuses it for the real problem."""

    method: str | None = None
    sigma: float | complex | None = None
    tol: float | None = None
    max_iterations: int | None = None
    lanczos_vectors: int | None = None
    backend: str | None = None
    #: ``"nearest"``: the eigenpairs closest to the shift (the modes); ``"lowest"``: the lowest of a semi-definite K,
    #: Lanczos at the shift of `_lowest_shift` (the real modes of `linalg._homotopy`); private, no public setting.
    which: str = "nearest"
    #: The order d and the number of real modes of method ``"homotopy"`` (`linalg._homotopy`), None: its defaults.
    homotopy_order: int | None = None
    real_modes: int | None = None


# ---------------------------------------------------------------------------- sparse or dense matrices
def _is_dense(A) -> bool:
    """True for a dense matrix [n, n] (an array), False for a `SparseMatrix`."""
    return not isinstance(A, SparseMatrix)


def _size(A) -> int:
    return A.n if isinstance(A, SparseMatrix) else int(np.shape(A)[0])


def _todense(A):
    return A.todense() if isinstance(A, SparseMatrix) else jnp.asarray(A)


def _diagonal(A):
    return A.diagonal() if isinstance(A, SparseMatrix) else jnp.diagonal(jnp.asarray(A))


def _like(A, dA):
    """The tangent ``dA`` of ``A`` as a matrix that multiplies vectors (``dA @ phi``)."""
    return A.with_values(dA.values) if isinstance(A, SparseMatrix) else dA


# ------------------------------------------------------------------------------------- shared rules
def _fix_signs(phi, xp=np):
    """Sign of each mode such that its first significant component is positive (NumPy or jax.numpy)."""
    significant = xp.abs(phi) > 1e-6 * xp.abs(phi).max(axis=0)
    first = xp.argmax(significant, axis=0)
    return xp.sign(phi[first, xp.arange(phi.shape[1])])


def _warn_repeated(lam) -> None:
    """RuntimeWarning when two consecutive eigenvalues of an ascending set are closer than REPEATED_GAP
    (relative); ``lam`` may carry leading batch axes. Called by the derivative rule only (U-04, MD3): a plain
    call with a repeated eigenvalue is right, its eigenvector derivatives are the only thing undefined."""
    lam = np.asarray(lam)
    gaps = np.diff(lam, axis=-1) / np.maximum(np.abs(lam[..., 1:]), np.finfo(float).tiny)
    if np.any(gaps < REPEATED_GAP):
        warnings.warn("repeated eigenvalues: their eigenvector derivatives are undefined", RuntimeWarning)


@jax.custom_jvp
def _warned(lam):
    """Ones [k] (``lam``'s shape), through a host callback that runs `_warn_repeated` on ``lam``: ONE callback per
    program under ``jax.vmap`` (``vmap_method="expand_dims"``; a ``jax.debug.callback`` is unrolled, one call per case).
    The caller multiplies the tangents of the eigenvalues by them, so that the callback is kept whatever the tangents
    (with K alone varying, a term that did not depend on a tangent was dropped by the transposition, and the callback
    with it); their derivative is zero."""
    def host(values):
        _warn_repeated(values)
        return np.ones(np.shape(values), np.asarray(values).dtype)
    return _devices.callback("the warning of repeated eigenvalues", host, jax.ShapeDtypeStruct(lam.shape, lam.dtype),
                             lam, vmap_method="expand_dims")


@_warned.defjvp
def _warned_jvp(primals, tangents):
    return _warned(*primals), jnp.zeros_like(primals[0])


def _scale(k_diag, m_diag, xp=np):
    """``max(diag K / diag M)`` over the dofs with a positive mass (``ModalResult.spectrum_scale``), NumPy or
    jax.numpy; with NumPy (concrete values), a mass without any positive diagonal entry is refused."""
    if xp is np and not (m_diag > 0).any():
        raise ValueError("the mass matrix has no positive diagonal entry")
    ratio = xp.where(m_diag > 0, k_diag / xp.where(m_diag > 0, m_diag, 1.0), -xp.inf)
    return ratio.max()


def _shift(k_diag, m_diag, xp=np):
    """The default shift of both methods: ``-SHIFT_FRACTION`` times `_scale`."""
    return -SHIFT_FRACTION * _scale(k_diag, m_diag, xp)


def _lowest_shift(k_diag, m_diag):
    """The shift of Lanczos for the lowest modes (``Options(which="lowest")``, NumPy): ``-SHIFT_FRACTION`` times the
    quantile `LOWEST_QUANTILE` of diag K / diag M over the dofs with a positive mass (none: `_shift` refuses)."""
    massive = m_diag > 0
    if not massive.any():
        return _shift(k_diag, m_diag)
    return -SHIFT_FRACTION * float(np.quantile(k_diag[massive] / m_diag[massive], LOWEST_QUANTILE, method="lower"))


def _frequencies(lam, xp=np):
    """Frequencies in Hz of eigenvalues omega^2, round-off negative ones clamped to zero (NumPy or jax.numpy)."""
    return xp.sqrt(xp.maximum(lam, 0.0)) / (2.0 * xp.pi)


# ------------------------------------------------------------------------------------------ messages
def _listed(values, form: str = "%.5g", limit: int = 10) -> str:
    """``values`` formatted and joined by commas; beyond ``limit``, the first ones, "..." and the last two."""
    texts = [form % value for value in np.ravel(values)]
    if len(texts) > limit:
        texts = texts[:limit - 2] + ["..."] + texts[-2:]
    return ", ".join(texts)


def _found(lam, k: int) -> str:
    """The end of a message of one case: its ``k`` frequencies."""
    return f"{k} modes: {_listed(_frequencies(lam))} Hz"


def _range(lam, k: int) -> str:
    """The end of the summary of a batch: the range of its frequencies."""
    frequencies = _frequencies(lam)
    return f"{k} modes each, from {frequencies.min():.5g} to {frequencies.max():.5g} Hz"


def _case(method: str, case: int, n_cases: int) -> str:
    """The head of a message about one case: the method, and the case number in a batch of several."""
    return method if n_cases == 1 else f"{method}, case {case + 1} of {n_cases}"


def _backward_errors(K, M, lam, phi) -> np.ndarray:
    """``|K phi - lam M phi| / ((|K|_1 + |lam| |M|_1) |phi|)`` of each mode, from SciPy (or NumPy dense) K, M and
    NumPy lam [k], phi [n, k]: the relative change of K and M for which the pair is exact, near round-off
    (1e-16 to 1e-12) for a converged pair, rigid-body modes included (``|K phi| / |K phi|`` would be
    round-off over round-off for them). For DEBUG messages only: two products with K and M."""
    residual = np.linalg.norm(K @ phi - (M @ phi) * lam, axis=0)
    norm = (lambda A: np.linalg.norm(A, 1)) if isinstance(K, np.ndarray) else (lambda A: spla.norm(A, 1))
    scale = (norm(K) + np.abs(lam) * norm(M)) * np.linalg.norm(phi, axis=0)
    return residual / np.maximum(scale, np.finfo(float).tiny)


# ----------------------------------------------------------------------------- method "lanczos"
def _eigsh_host(csc: _CSCStructure, k: int, options: Options, backend, k_values, m_values):
    """Solve all leading batch axes in one host callback; K or M may be shared across cases.

    ``options.sigma=None``: the default shift of each matrix of the batch (`_shift`; `_lowest_shift` with
    ``options.which="lowest"``). Writes the messages of the module docstring."""
    k_values, m_values = np.broadcast_arrays(np.asarray(k_values), np.asarray(m_values))
    batch_shape = k_values.shape[:-1]
    n_cases = int(np.prod(batch_shape, dtype=np.int64))
    case_level = logging.INFO if n_cases == 1 else logging.DEBUG
    eigenvalues = np.empty(batch_shape + (k,), dtype=np.float64)
    modes = np.empty(batch_shape + (csc.n, k), dtype=np.float64)
    start = np.random.default_rng(0).standard_normal(csc.n)          # fixed start: reproducible modes
    factorizing = solving = 0.0
    solves = 0
    # ARPACK remains a CPU solve per matrix; the JAX-to-host transfer is shared by the whole batch.
    for case, index in enumerate(np.ndindex(batch_shape)):
        kv, mv = k_values[index], m_values[index]
        K, M = csc.matrix(kv), csc.matrix(mv)
        began = time.perf_counter()
        shift = ((_lowest_shift if options.which == "lowest" else _shift)(K.diagonal(), M.diagonal())
                 if options.sigma is None else options.sigma)
        # a shift <= 0 (the default): K + |sigma| M, positive definite for K semi-definite, the symmetric mode (K
        # and M symmetric by the contract of this module, those of a user too; K indefinite: the net of the backend)
        shifted = _factorize(backend, csc, kv - shift * mv, shift <= 0.0)
        head = f"shift {shift:.6g}, {backend.name} factorization"
        factorized = time.perf_counter()
        lam, phi, case_solves = _arpack(K, M, k, shift, shifted, start, options)
        done = time.perf_counter()
        eigenvalues[index], modes[index] = lam, phi
        factorizing += factorized - began
        solving += done - factorized
        solves += case_solves
        name = _case("lanczos", case, n_cases)
        if _log.isEnabledFor(case_level):
            _log.log(case_level, "%s: %s %.3g s, eigsh %.3g s (%d solves); %s", name, head, factorized - began,
                     done - factorized, case_solves, _found(lam, k))
        if _log.isEnabledFor(logging.DEBUG):
            _log.debug("%s: backward errors %s", name, _listed(_backward_errors(K, M, lam, phi), "%.1e"))
    if n_cases > 1 and _log.isEnabledFor(logging.INFO):
        _log.info("lanczos: %d cases, %s factorizations %.3g s, eigsh %.3g s (%d solves); %s", n_cases, backend.name,
                  factorizing, solving, solves, _range(eigenvalues, k))
    return eigenvalues, modes


def _arpack(K, M, k: int, shift: float, shifted, start: np.ndarray, options: Options) -> tuple:
    """The ``k`` eigenpairs of the SciPy matrices K, M closest to ``shift``, ascending, M-normalised, their signs fixed
    (`_fix_signs`), and the number of solves: ARPACK in shift-invert mode, each Lanczos step one solve with
    ``shifted``, the factorization of K - shift M by a backend (`backends._factorize`), from the start vector
    ``start`` [n] (``options``: ``tol``, ``max_iterations``, ``lanczos_vectors``). The one Lanczos of the library,
    that of `_eigsh_host` (`modal_analysis`)."""
    solves = 0

    def solve(x):
        nonlocal solves
        solves += 1
        return shifted.solve(x)

    op_inv = spla.LinearOperator(K.shape, matvec=solve, dtype=np.float64)
    try:
        lam, phi = spla.eigsh(K, k=k, M=M, v0=start.copy(), tol=0.0 if options.tol is None else options.tol,
                              maxiter=options.max_iterations, ncv=options.lanczos_vectors, sigma=shift, which="LM",
                              OPinv=op_inv)
    except spla.ArpackNoConvergence as error:            # before ArpackError, of which it is a kind
        found = len(error.eigenvalues)
        raise RuntimeError(f"Lanczos (ARPACK) did not converge: {found} of {k} modes "
                           "found; raise max_iterations or lanczos_vectors, or loosen tol") from None
    except spla.ArpackError as error:                    # e.g. -9, a start vector that K or M^-1 K makes zero
        raise RuntimeError(f"Lanczos (ARPACK) failed: {error}; take method='dense'") from None
    order = np.argsort(lam)
    lam, phi = lam[order], phi[:, order]
    phi = phi / np.sqrt(np.einsum("ik,ik->k", phi, M @ phi))
    return lam, phi * _fix_signs(phi), solves


def _lanczos(K: SparseMatrix, M: SparseMatrix, k: int, options: Options):
    """Eigenpairs from the host, without derivative rule."""
    host = partial(_eigsh_host, K.pattern.csc, k, options, _host(options.backend, K.n))
    shapes = (jax.ShapeDtypeStruct((k,), jnp.float64), jax.ShapeDtypeStruct((K.n, k), jnp.float64))
    return _devices.callback("ARPACK (the method 'lanczos' of modal_analysis)", host, shapes,
                             jax.lax.stop_gradient(K.values), jax.lax.stop_gradient(M.values),
                             vmap_method="expand_dims")


# ------------------------------------------------------------------------------- method "dense"
def _dense(K, M, k: int, options: Options):
    """Eigenpairs by Cholesky of M and ``eigh`` of L^-1 K L^-T, in JAX, without derivative rule; K and M sparse or
    dense."""
    Kd, Md = _todense(K), _todense(M)
    L = jnp.linalg.cholesky(Md)
    A = solve_triangular(L, solve_triangular(L, Kd, lower=True).T, lower=True)     # L^-1 K L^-T
    lam, y = jnp.linalg.eigh(0.5 * (A + A.T))
    shift = _shift(jnp.diagonal(Kd), jnp.diagonal(Md), jnp) if options.sigma is None else options.sigma
    chosen = jnp.argsort(jnp.abs(lam - shift))[:k]
    chosen = chosen[jnp.argsort(lam[chosen])]
    phi = solve_triangular(L.T, y[:, chosen], lower=False)                           # M-normalised
    factored = jnp.all(jnp.isfinite(L))                     # False: M not positive definite, NaN everywhere
    lam, phi = _reported(K, M, jnp.asarray(shift, jnp.float64), lam[chosen], phi, factored)
    return lam, phi * _fix_signs(phi, jnp)


def _reported(K, M, shift, lam, phi, factored):
    """``lam`` and ``phi`` unchanged, through a host callback that warns on repeated eigenvalues and writes
    the messages of the dense method (`_report_dense`), at every execution and once per batch. The results
    depend on the callback: it has run before they are ready, and it is kept as long as one is used (a
    ``jax.debug.callback`` gives neither). It refuses a mass whose Cholesky factorization failed (``factored``
    False), which would give NaN results without error under ``jit``, ``vmap`` or ``grad``, where the checks of
    `_check` do not see the values. K and M go along for the backward errors, at DEBUG only: the values of
    sparse matrices, dense matrices as they are."""
    shapes = (jax.ShapeDtypeStruct(lam.shape, lam.dtype), jax.ShapeDtypeStruct(phi.shape, phi.dtype))
    if _is_dense(K):
        host, values = partial(_report_dense, np.asarray, 2), (K, M)
    else:
        host, values = partial(_report_dense, K.pattern.csc.matrix, 1), (K.values, M.values)
    return _devices.callback("the report of the dense modes (their checks and messages)", host, shapes, shift, lam,
                             phi, factored, *values, vmap_method="expand_dims")


def _report_dense(matrix, core: int, shift, lam, phi, factored, k_values, m_values):
    """Host side of `_reported`, for all leading batch axes (K, M, the shift may be shared across cases): ``matrix``
    makes the host matrix of the values of one case, which have ``core`` axes (1 sparse, 2 dense)."""
    lam, phi, shift, factored = np.asarray(lam), np.asarray(phi), np.asarray(shift), np.asarray(factored)
    k_values, m_values = np.asarray(k_values), np.asarray(m_values)
    batch_shape = np.broadcast_shapes(lam.shape[:-1], phi.shape[:-2], shift.shape, factored.shape,
                                      k_values.shape[:-core], m_values.shape[:-core])
    n_cases, k = int(np.prod(batch_shape, dtype=np.int64)), lam.shape[-1]
    failed = int(np.sum(~np.broadcast_to(factored, batch_shape)))
    if failed:
        raise ValueError(f"method='dense': M is not positive definite (its Cholesky factorization failed) in {failed} "
                         f"of {n_cases} cases: a singular or indefinite mass, e.g. the reduced mass of a basis whose "
                         "columns are dependent, or free dofs without mass")
    lam = np.broadcast_to(lam, batch_shape + lam.shape[-1:])
    phi = np.broadcast_to(phi, batch_shape + phi.shape[-2:])
    case_level = logging.INFO if n_cases == 1 else logging.DEBUG
    for case, index in enumerate(np.ndindex(batch_shape)):
        name = _case("dense", case, n_cases)
        if _log.isEnabledFor(case_level):
            _log.log(case_level, "%s: shift %.6g; %s", name, np.broadcast_to(shift, batch_shape)[index],
                     _found(lam[index], k))
        if _log.isEnabledFor(logging.DEBUG):
            K = matrix(np.broadcast_to(k_values, batch_shape + k_values.shape[-core:])[index])
            M = matrix(np.broadcast_to(m_values, batch_shape + m_values.shape[-core:])[index])
            _log.debug("%s: backward errors %s", name, _listed(_backward_errors(K, M, lam[index], phi[index]), "%.1e"))
    if n_cases > 1 and _log.isEnabledFor(logging.INFO):
        _log.info("dense: %d cases; %s", n_cases, _range(lam, k))
    return np.array(lam), np.array(phi)


# ------------------------------------------------------------------------------ method "lobpcg"
def _lobpcg_pairs(K: SparseMatrix, M: SparseMatrix, k: int, options: Options):
    """The k lowest eigenpairs by LOBPCG in JAX (`linalg._lobpcg`), without derivative rule: M-normalised, their signs
    fixed; checked and reported by `_reported_lobpcg`. One compiled program (`_lobpcg_program`), so that a call
    outside ``jax.jit`` compiles once, before its clock starts; whether DEBUG is enabled is read at each call."""
    return _lobpcg_program(K, M, k, options, _log.isEnabledFor(logging.DEBUG))


@partial(jax.jit, static_argnums=(2, 3, 4))
def _lobpcg_program(K: SparseMatrix, M: SparseMatrix, k: int, options: Options, debug: bool):
    """`_lobpcg_pairs`, compiled; ``debug``: the modes and the values of K and M go to the host for the backward errors
    (`_reported_lobpcg`). Its preconditioner takes the default shift (`_shift`)."""
    shift = _shift(K.diagonal(), M.diagonal(), jnp)
    tol = _lobpcg.LOBPCG_TOL if options.tol is None else options.tol
    iterations = _lobpcg.LOBPCG_ITERATIONS if options.max_iterations is None else options.max_iterations
    began, seed = _clock(shift)
    out = _lobpcg.lobpcg(K, M, k, shift, tol, iterations, seed)
    lam, ones = _reported_lobpcg(K, M, shift, began, out, tol, iterations, debug)
    phi = out.phi * ones
    return lam, phi * _fix_signs(phi, jnp)


def _clock(shift):
    """The host time at the start of the iterations of LOBPCG, and the key of their start block (0, the same on every
    device), by a host callback: the iterations take the key, so the callback runs before them, and its time gives
    that of the message of `_reported_lobpcg`. ``shift`` only carries the axes of a ``jax.vmap``."""
    shapes = (jax.ShapeDtypeStruct(jnp.shape(shift), jnp.float64), jax.ShapeDtypeStruct(jnp.shape(shift), jnp.uint32))
    return _devices.callback("the clock of LOBPCG (the time of its message)", _started, shapes, shift,
                             vmap_method="expand_dims")


def _started(shift):
    """Host side of `_clock`."""
    shape = np.shape(shift)
    return np.full(shape, time.perf_counter()), np.zeros(shape, np.uint32)


def _reported_lobpcg(K, M, shift, began, out: _lobpcg.Outcome, tol: float, iterations: int, debug: bool):
    """``out.lam`` unchanged and ones [k], through a host callback (`_report_lobpcg`) that checks the outcome (it
    raises on a fault of `_lobpcg.FAULTS`, each by its message, and when a pair did not converge), warns on repeated
    eigenvalues and writes the messages of LOBPCG, at every execution and once per batch. The eigenvalues pass through
    it and the caller multiplies the modes by its ones: both results depend on it, so it has run before they are
    ready, and it is kept as long as one is used (`_reported`). Only a few numbers cross to the host (the eigenvalues,
    the iterations, the tests, the clock), never the modes but with ``debug`` (DEBUG enabled), with the values of K
    and M for the backward errors."""
    shapes = (jax.ShapeDtypeStruct(out.lam.shape, out.lam.dtype),) * 2
    extra = (out.phi, K.values, M.values) if debug else ()
    host = partial(_report_lobpcg, K.pattern.csc.matrix if debug else None, tol, iterations,
                   _lobpcg.block(out.lam.shape[-1]))
    return _devices.callback("the report of LOBPCG (its checks and messages)", host, shapes, shift, began, out.lam,
                             out.iterations, out.residuals, out.errors, out.converged, out.fault, *extra,
                             vmap_method="expand_dims")


#: The refusals of LOBPCG on the host, by fault (`_lobpcg.FAULTS`); ``{where}``: in how many cases.
_FAULT_MESSAGES = {
    1: "method='lobpcg': K or M holds values that are not finite (NaN or inf){where}: a value of the model (a "
       "material, a thickness) NaN or inf",
    2: "method='lobpcg': M is not positive definite{where}: free dofs without mass (fix them; method='lanczos' takes a "
       "semi-definite M)",
    3: "method='lobpcg': the diagonal of K - shift M, its Jacobi preconditioner, is not positive{where}: K is not "
       "positive semi-definite (a negative stiffness, K - alpha M) or is zero; LOBPCG gives the lowest modes of a "
       "semi-definite K: take method='lanczos' with sigma (the modes closest to it)",
    4: "method='lobpcg': its iterations gave values that are not finite{where}: M not positive definite (a singular "
       "or indefinite mass) or K not positive semi-definite; method='lanczos' (shift-invert) takes any symmetric K and "
       "a semi-definite M",
}


def _report_lobpcg(matrix, tol: float, max_iterations: int, block: int, shift, began, lam, iterations, residuals,
                   errors, converged, fault, *debug):
    """Host side of `_reported_lobpcg`, for all leading batch axes: ``matrix`` makes the host matrix of the values of
    one case (at DEBUG, ``debug`` = the modes and the values of K and M; None and () otherwise)."""
    seconds = time.perf_counter() - np.min(began)
    scalars = [np.asarray(a) for a in (shift, iterations, converged, fault)]             # one per case
    per_pair = [np.asarray(a) for a in (lam, residuals, errors)]                          # [k] per case
    batch_shape = np.broadcast_shapes(*(a.shape for a in scalars), *(a.shape[:-1] for a in per_pair))
    shift, iterations, converged, fault = (np.broadcast_to(a, batch_shape) for a in scalars)
    lam, residuals, errors = (np.broadcast_to(a, batch_shape + a.shape[-1:]) for a in per_pair)
    n_cases, k = int(np.prod(batch_shape, dtype=np.int64)), lam.shape[-1]
    for code, message in _FAULT_MESSAGES.items():                # the first fault of the list that a case has
        failed = int(np.sum(fault == code))
        if failed:
            raise ValueError(message.format(where=f" in {failed} of {n_cases} cases"))
    if not converged.all():
        stuck = ~((residuals <= _lobpcg.MARGIN * tol) | (errors <= _lobpcg.MARGIN * _lobpcg.FLOOR))
        first = next(index for index in np.ndindex(batch_shape) if not converged[index])
        pairs = np.flatnonzero(stuck[first])
        where = "" if n_cases == 1 else f" ({int(np.sum(~converged))} of {n_cases} cases; case {first})"
        raise RuntimeError(f"method='lobpcg' did not converge in max_iterations={max_iterations} iterations{where}: "
                           f"pairs {_listed(pairs + 1, '%d')} at relative residuals "
                           f"{_listed(residuals[first][pairs], '%.1e')} (tol {tol:g}; backward errors "
                           f"{_listed(errors[first][pairs], '%.1e')}); raise max_iterations, loosen tol, or take "
                           "method='lanczos' (ARPACK on the host)")
    case_level = logging.INFO if n_cases == 1 else logging.DEBUG
    for case, index in enumerate(np.ndindex(batch_shape)):
        name = _case("lobpcg", case, n_cases)
        if _log.isEnabledFor(case_level):
            _log.log(case_level, "%s: shift %.6g, %d iterations in %.3g s (block %d, jacobi preconditioner); %d "
                     "modes: %s Hz", name, shift[index], iterations[index], seconds, block, k,
                     _listed(_frequencies(lam[index])))
        if _log.isEnabledFor(logging.DEBUG):
            _log.debug("%s: relative residuals %s, backward errors %s", name, _listed(residuals[index], "%.1e"),
                       _listed(errors[index], "%.1e"))
        if matrix is not None:
            phi, k_values, m_values = (np.asarray(a) for a in debug)
            phi = np.broadcast_to(phi, batch_shape + phi.shape[-2:])
            K = matrix(np.broadcast_to(k_values, batch_shape + k_values.shape[-1:])[index])
            M = matrix(np.broadcast_to(m_values, batch_shape + m_values.shape[-1:])[index])
            _log.debug("%s: backward errors on the host %s", name,
                       _listed(_backward_errors(K, M, lam[index], phi[index]), "%.1e"))
    if n_cases > 1 and _log.isEnabledFor(logging.INFO):
        frequencies = _frequencies(lam)
        _log.info("lobpcg: %d cases, %d to %d iterations in %.3g s (block %d, jacobi preconditioner); %d modes each, "
                  "from %.5g to %.5g Hz", n_cases, iterations.min(), iterations.max(), seconds, block, k,
                  frequencies.min(), frequencies.max())
    return np.array(lam), np.ones_like(lam)


# --------------------------------------------------------------------------------- bordered systems
def _bordered_solve(B, b, backend: str | None = None):
    """``B^-1 b`` for a bordered system B (symmetric: a `SparseMatrix`, or a dense array), B factorized inside the
    solve of a `jax.lax.custom_linear_solve` (`factorize`, ``backend``), not beside it: the factorization belongs to the
    tangent of the modes, so that JAX drops it with the solve when that tangent is not read (a reverse derivative of
    the eigenvalues alone, outside ``jax.jit`` too, where a factorization made beside the solve ran at every
    linearization: three bordered LU of 641 for nothing on a model of 640 dofs, and a `SingularMatrixError` at a
    double eigenvalue whose modes were not asked; review of T07.2, 11/12/2026). Its derivatives are those of the
    linear equation B x = b, as `Factorization.solve`'s; each solve factorizes (a transposed solve and a jvp of the
    modes, two)."""
    return jax.lax.custom_linear_solve(lambda x: B @ x, b, lambda _matvec, r: factorize(B, backend).solve(r),
                                       symmetric=True)


def _eigenvector_tangents(K, M, lam, phi, Mphi, rhs, c, options: Options):
    """Solve the k bordered systems (one per mode) for the eigenvector tangents [n, k]: sparse on the
    host for ``"lanczos"``, dense LU in JAX for ``"dense"`` (each factorized only when its tangent is read,
    `_bordered_solve`), the deflated conjugate gradient of `_lobpcg.tangents` in JAX for ``"lobpcg"`` (preconditioned
    as its eigensolver, by the default shift)."""
    if options.method == "lobpcg":
        shift = _shift(K.diagonal(), M.diagonal(), jnp)
        return _lobpcg.tangents(K, M, lam, phi, Mphi, rhs, c, shift)
    if options.method == "dense":
        Kd, Md = _todense(K), _todense(M)

        def dense_mode(args):                         # one mode at a time: one (n + 1)^2 LU in memory
            lam_i, Mphi_i, rhs_i, c_i = args
            bordered = jnp.block([[Kd - lam_i * Md, Mphi_i[:, None]], [Mphi_i[None, :], jnp.zeros((1, 1))]])
            return _bordered_solve(bordered, jnp.append(rhs_i, c_i))[:-1]

        return jax.lax.map(dense_mode, (lam, Mphi.T, rhs.T, c)).T
    else:
        pattern_b, a_pos, row_pos, col_pos = _bordered_layout(K.pattern)
        host = _host(options.backend, K.n).name          # the backend of Lanczos: the size of K decides

        def one_mode(lam_i, Mphi_i, rhs_i, c_i):
            values = (jnp.zeros(pattern_b.nnz, K.values.dtype).at[a_pos].set(K.values - lam_i * M.values)
                      .at[row_pos].set(Mphi_i).at[col_pos].set(Mphi_i))
            # the backend of ARPACK, on the host (None: not the default of the GPU, cuDSS: modes on the GPU are T01.4's)
            x = _bordered_solve(SparseMatrix(values, pattern_b), jnp.append(rhs_i, c_i), host)
            return x[:-1]

    return jax.vmap(one_mode, in_axes=(0, 1, 1, 0), out_axes=1)(lam, Mphi, rhs, c)


# ------------------------------------------------------------------------------------ custom rules
#: The forward pass of each method, without derivative rule.
_FORWARD = {"lanczos": _lanczos, "dense": _dense, "lobpcg": _lobpcg_pairs}


@partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _eigenpairs(K, M, k, options):
    return _FORWARD[options.method](K, M, k, options)


@_eigenpairs.defjvp
def _eigenpairs_jvp(k, options, primals, tangents):
    K, M = primals
    dK, dM = tangents
    lam, phi = _eigenpairs(K, M, k, options)
    dK_phi = _like(K, dK) @ phi
    dM_phi = _like(M, dM) @ phi
    dlam = jnp.sum(phi * (dK_phi - lam * dM_phi), axis=0)
    dlam = dlam * _warned(lam)         # the warning, only here: the derivative of a repeated eigenvalue is undefined
    M_phi = M @ phi
    rhs = -(dK_phi - lam * dM_phi - dlam * M_phi)
    c = -0.5 * jnp.sum(phi * dM_phi, axis=0)
    dphi = _eigenvector_tangents(K, M, lam, phi, M_phi, rhs, c, options)
    return (lam, phi), (dlam, dphi)


# ------------------------------------------------------------------------------------- entry kernel
def _scalar_kind(value) -> str:
    """The dtype kind of a scalar (a Python, NumPy or JAX number, 0-d arrays included), "" otherwise."""
    if np.ndim(value) != 0:
        return ""
    return np.dtype(value.dtype).kind if hasattr(value, "dtype") else np.asarray(value).dtype.kind


def _integer(name: str, value) -> int:
    if isinstance(value, bool) or not (isinstance(value, int) or _scalar_kind(value) in ("i", "u")):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)                                # a traced value raises JAX's own error here


def _real(name: str, value) -> float:
    if isinstance(value, bool) or _scalar_kind(value) not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    return float(value)


def _shift_value(value) -> float | complex:
    """The shift as a Python float, or a Python complex when its imaginary part is not zero (the shift of complex
    modes, rad/s: ``2j * pi * f`` near the modes of f Hz); a complex of zero imaginary part is the float."""
    if not isinstance(value, bool) and _scalar_kind(value) == "c":
        value = complex(value)
        return value if value.imag != 0.0 else value.real
    if isinstance(value, bool) or _scalar_kind(value) not in ("i", "u", "f"):
        raise ValueError(f"sigma must be a real number (or a complex one, the shift of complex modes), got {value!r}")
    return float(value)


#: The refusal of a method of the real symmetric problem (``"lanczos"``, ``"lobpcg"``) on complex modes (`_options` and
#: `linalg.eigen_complex`).
REAL_ONLY = ("method={method!r} solves the real symmetric problem; complex modes (C given or symmetric=False) take "
             "'arnoldi', 'dense' or 'homotopy'")


def _options(options: Options, symmetric: bool = True) -> Options:
    """The settings checked and normalised (Python int, float or complex), without the number of modes (`_modes`)
    nor the matrices (`_check`). ``analysis.modal_settings`` exposes it, with its ``symmetric``; ``method=None`` is
    left to the matrices (`_method`): with it, the ARPACK settings are accepted, and the default backend is checked
    once ARPACK is chosen. A method of `COMPLEX_METHODS` and a complex shift are accepted here, without the damping:
    `analysis.modal_analysis` refuses them for the real problem (C None and ``symmetric=True``); ``"lanczos"`` is
    refused with ``symmetric=False`` or a complex shift (the problem is then complex), ``"lobpcg"`` with
    ``symmetric=False``, a shift, ``tol=0`` or ARPACK's ``lanczos_vectors`` and ``backend``."""
    if options.method is not None and (not isinstance(options.method, str) or options.method not in _ANY_METHOD):
        raise ValueError(f"method={options.method!r} unknown; choose among {METHODS} (the real symmetric problem), "
                         f"{COMPLEX_METHODS} (complex modes: C given or symmetric=False), or None: by the matrices")
    if not isinstance(symmetric, (bool, np.bool_)):
        raise ValueError(f"symmetric is True (K, C and M symmetric) or False (any K, C and M), got {symmetric!r}")
    if options.method in ("lanczos", "lobpcg") and not symmetric:
        raise ValueError(f"{REAL_ONLY.format(method=options.method)}: symmetric=False")
    if options.method == "lobpcg":
        lanczos_only = [name for name in _LANCZOS_ONLY if getattr(options, name) is not None]
        if lanczos_only:
            raise ValueError(f"{', '.join(lanczos_only)}: settings of method='lanczos'; method='lobpcg' takes none")
        if options.sigma is not None:
            raise ValueError("sigma: method='lobpcg' gives the lowest modes; the modes closest to a shift are those of "
                             "method='lanczos' (shift-invert)")
    if options.method == "dense":
        lanczos_only = [name for name in _ARPACK_SETTINGS if getattr(options, name) is not None]
        if lanczos_only:
            raise ValueError(f"{', '.join(lanczos_only)}: settings of method='lanczos' and 'arnoldi' (ARPACK); "
                             "method='dense' takes none")
    sigma = None if options.sigma is None else _shift_value(options.sigma)
    if sigma is not None and not np.isfinite(sigma):
        raise ValueError(f"sigma must be finite, got {sigma}")
    if isinstance(sigma, complex) and options.method == "lanczos":
        raise ValueError(f"{REAL_ONLY.format(method='lanczos')}: a complex sigma ({sigma!r}) shifts the complex modes")
    tol = None if options.tol is None else _real("tol", options.tol)
    if tol is not None and not 0 <= tol < np.inf:
        raise ValueError(f"tol must be >= 0 and finite (0: machine precision), got {tol}")
    if tol == 0 and options.method == "lobpcg":
        raise ValueError("tol=0 is ARPACK's machine precision; method='lobpcg' needs tol > 0")
    if tol is not None and tol >= 1 and options.method == "lobpcg":
        raise ValueError(f"tol of method='lobpcg' is a relative residual in (0, 1), got {tol}")
    iterations = None if options.max_iterations is None else _integer("max_iterations", options.max_iterations)
    if iterations is not None and iterations < 1:
        raise ValueError(f"max_iterations must be >= 1, got {iterations}")
    vectors = None if options.lanczos_vectors is None else _integer("lanczos_vectors", options.lanczos_vectors)
    if vectors is not None and vectors < 2:
        raise ValueError(f"lanczos_vectors must satisfy n_modes < lanczos_vectors <= n, n_modes >= 1, got {vectors}")
    if options.backend is not None and not isinstance(options.backend, str):
        raise ValueError(f"backend must be a name among {backend_names()}, got {options.backend!r}")
    if options.method in ("lanczos", "arnoldi") or options.backend is not None:
        backend = get_backend(options.backend)       # an unknown name (or DYNA_JAX_SOLVER) lists the others
        if _where(backend) == "device" and options.method != "homotopy":   # there it factorizes K0 - tau M0
            arpack = "Arnoldi" if options.method == "arnoldi" else "Lanczos"
            raise ValueError(f"modal_settings: backend={backend.name!r} factorizes on the GPU, but {arpack} (ARPACK) "
                             f"runs on the host and would solve with it by a round trip at every {arpack} step; take "
                             f"a host backend for {arpack}, {_host_advice()}, or method='dense' (n <= DENSE_LIMIT, on "
                             "the GPU)")
        if (isinstance(sigma, complex) and options.backend is not None and "complex128" not in _dtypes(backend)
                and options.method != "homotopy"):            # the homotopy factorizes K0 - tau M0, real
            takes = [name for name, b in sorted(_BACKENDS.items()) if "complex128" in _dtypes(b)]
            raise ValueError(f"modal_settings: a complex sigma ({sigma!r}) makes K + sigma C + sigma^2 M complex, "
                             f"which backend={backend.name!r} does not factorize (float64 only); take one of {takes}, "
                             "or None")
    order, real = _homotopy_settings(options)
    return Options(options.method, sigma, tol, iterations, vectors, options.backend, options.which, order, real)


def _homotopy_settings(options: Options) -> tuple:
    """``(homotopy_order, real_modes)`` checked (Python int or None): settings of method ``"homotopy"`` alone."""
    given = [name for name in ("homotopy_order", "real_modes") if getattr(options, name) is not None]
    if given and options.method != "homotopy":
        raise ValueError(f"{', '.join(given)}: settings of method='homotopy' (complex modes), not of method="
                         f"{options.method!r}")
    order = None if options.homotopy_order is None else _integer("homotopy_order", options.homotopy_order)
    if order is not None and order < 0:
        raise ValueError(f"homotopy_order must be >= 0 (0: the projection on the real modes alone), got {order}")
    real = None if options.real_modes is None else _integer("real_modes", options.real_modes)
    if real is not None and real < 1:
        raise ValueError(f"real_modes must be >= 1, got {real}")
    return order, real


def _modes(k, options: Options) -> int:
    """The number of modes checked (a Python int >= 1), against the Lanczos basis of the settings."""
    k = _integer("n_modes", k)
    if k < 1:
        raise ValueError(f"n_modes must be >= 1, got {k}")
    if options.lanczos_vectors is not None and not k < options.lanczos_vectors:
        raise ValueError(f"lanczos_vectors must satisfy n_modes = {k} < lanczos_vectors <= n, "
                         f"got {options.lanczos_vectors}")
    return k


def _method(K, M, options: Options, platform: str, n_modes) -> Options:
    """The settings with the method of the matrices, of the device and of the number of modes: ``method=None`` takes
    ``"dense"`` for dense matrices, and for sparse ones the default of ``platform`` (`_devices.DEFAULTS`:
    ``"lanczos"`` on the CPU, ``"lobpcg"`` on the GPU) fitted to the model (`_fitted`), before the settings are
    checked against the method taken (on the GPU the settings of Lanczos are refused, saying why); Lanczos and LOBPCG
    refused on dense matrices. Checked again by `_options`; ``n_modes`` by `_modes`."""
    if _is_dense(K) != _is_dense(M):
        raise ValueError("K and M must both be sparse (SparseMatrix) or both dense [n, n], got "
                         f"{type(K).__name__} and {type(M).__name__}")
    dense = _is_dense(K)
    if options.method in ("lanczos", "lobpcg") and dense:
        raise ValueError(f"method={options.method!r} takes sparse matrices (SparseMatrix); dense matrices [n, n] (a "
                         "reduced model) are solved by method='dense', their default (method=None)")
    if options.method is None and dense:
        lanczos_only = [name for name in ("tol", "max_iterations", "lanczos_vectors", "backend")
                        if getattr(options, name) is not None]
        if lanczos_only:
            raise ValueError(f"{', '.join(lanczos_only)}: settings of method='lanczos', which takes sparse "
                             "matrices; the dense matrices [n, n] take method='dense', and none of them")
        return _options(options._replace(method="dense"))
    if options.method is None:
        default = _devices.resolved("modal_analysis.method", None, platform, entry="modal_analysis").choice
        n, k = _size(K), _modes(n_modes, options)
        method = _fitted(n, k, default)
        try:
            return _options(options._replace(method=method))
        except ValueError as error:
            if method == "lanczos" or default != "lobpcg":
                raise
            why = (f"the default on the {platform}" if method == default else
                   f"method=None on the {platform} takes {method!r} on these {n} dofs, too few for the block of "
                   f"LOBPCG, its default: 3 ({k} + {_lobpcg.block(k) - k}) = {3 * _lobpcg.block(k)} >= n")
            raise ValueError(f"{error} ({why}); give method='lanczos' to run ARPACK on the host") from None
    return _options(options)


def _fitted(n: int, k: int, method: str) -> str:
    """The default ``method`` of sparse matrices (`_method`) fitted to k modes of n dofs: ``"lobpcg"`` on a model too
    small for its block (``3 block >= n``, `_lobpcg.block`: a few dofs, or many modes of a small model) takes
    ``"dense"``, exact and on the device, up to `DENSE_LIMIT` dofs, and ``"lanczos"`` (ARPACK on the host) above."""
    if method == "lobpcg" and not 3 * _lobpcg.block(k) < n:
        return "dense" if n <= DENSE_LIMIT else "lanczos"
    return method


def _massless(M) -> int | None:
    """The number of dofs of M without a positive diagonal entry, None when M is traced (under jit or vmap)."""
    try:
        m_diag = np.asarray(_diagonal(M))
    except jax.errors.TracerArrayConversionError:
        return None
    return int((m_diag <= 0).sum())


def _check(K, M, k: int, options: Options) -> None:
    """What depends on K and M, after `_options`, `_modes` and `_method`."""
    if _is_dense(K):
        shapes = [tuple(np.shape(A)) for A in (K, M)]
        n = shapes[0][0] if shapes[0] else 0
        if any(shape != (n, n) for shape in shapes):
            raise ValueError(f"dense K and M must be square matrices of one size [n, n], got shapes {shapes}")
    elif M.pattern.csc is not K.pattern.csc:
        raise ValueError("K and M must share the same sparse pattern")
    n = _size(K)
    if not k < n:
        raise ValueError(f"need 1 <= n_modes < n = {n}, got {k}")
    if options.method == "dense":
        if not _is_dense(K) and n > DENSE_LIMIT:
            raise ValueError(f"method='dense' builds n x n matrices: n = {n} > DENSE_LIMIT = {DENSE_LIMIT}; "
                             "use method='lanczos'")
        massless = _massless(M)                      # concrete values only (not under jit or vmap)
        if massless:
            raise ValueError(f"method='dense' needs a positive definite M: {massless} free dofs "
                             "have no mass (fix them, or use method='lanczos' on sparse matrices)")
        return
    if options.method == "lobpcg":
        m = _lobpcg.block(k)
        if not 3 * m < n:
            lobpcg_only = options.tol is not None or options.max_iterations is not None
            instead = ("method='lanczos' (ARPACK on the host)" if n > DENSE_LIMIT else
                       "method='dense', without tol nor max_iterations" if lobpcg_only else "method='dense'")
            raise ValueError(f"method='lobpcg' needs 3 (n_modes + guard) = 3 ({k} + {m - k}) = {3 * m} < n = {n}; "
                             f"take {instead}")
        massless = _massless(M)
        if massless:
            raise ValueError(f"method='lobpcg' needs a positive definite M: {massless} free dofs have no mass "
                             "(fix them, or use method='lanczos')")
        return
    if options.lanczos_vectors is not None and not options.lanczos_vectors <= n:
        raise ValueError(f"lanczos_vectors must satisfy n_modes = {k} < lanczos_vectors <= n = {n}, "
                         f"got {options.lanczos_vectors}")


def _eigsh(K, M, k: int, options: Options, announce=None):
    """The ``k`` eigenpairs of ``K phi = lambda M phi`` closest to ``options.sigma``, ascending; ``k`` and
    ``options`` as `_modes` and `_method` return them
    (`analysis.modal_analysis` checks them first, once): K and M sparse (`SparseMatrix`) or dense [n, n].
    ``announce()``, if given, is called after the checks and before the solve (the settings message of
    `analysis.modal_analysis`: a refused call writes none).

    ``sigma`` (in rad^2/s^2) must not be an eigenvalue; the default None takes `_shift`, which suits held
    and free structures alike (it keeps ``K - sigma M`` positive definite and
    well conditioned, whatever the units).

    Returns
    -------
    lam : [k] eigenvalues (omega^2)
    phi : [n, k] M-normalised modes
    """
    _check(K, M, k, options)
    if announce is not None:
        announce()
    return _eigenpairs(K, M, k, options)
