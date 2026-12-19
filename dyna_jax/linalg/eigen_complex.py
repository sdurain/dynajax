"""The complex modes of M u'' + C u' + K u = 0, differentiable: the quadratic eigenproblem

    T(lambda) phi = (lambda^2 M + lambda C + K) phi = 0,        psi^T T(lambda) = 0,

lambda = sigma + i omega (sigma the growth rate in 1/s, unstable when positive; omega / 2 pi the frequency in Hz), phi
the right modes, psi the left ones (private: the entry is `analysis.modal_analysis` with ``C=`` or
``modal_settings(symmetric=False)``; the real symmetric problem K phi = omega^2 M phi stays in `linalg.eigen`, its
paths unchanged).

``symmetric=True`` (K, C and M symmetric, M positive definite: a structure, its Rayleigh damping): psi = phi up to a
scale. ``symmetric=False`` (any K, C and M, M invertible: the tangent of a sliding contact, task T02.4): the left modes
are computed.

Three forward methods, one derivative rule:

* ``"arnoldi"`` (sparse matrices, on the host): ARPACK (SciPy ``eigs``, implicitly restarted Arnoldi) in
  shift-invert mode on the state form z = (x, mu x), mu = lambda / w0:

      A z = mu B z,   A = [[0, I], [-K, -w0 C]],   B = [[I, 0], [0, w0^2 M]],

  whose operator (A - tau B)^-1 B, tau = sigma / w0, takes **one** solve by P(sigma) = K + sigma C + sigma^2 M:

      w1 = -P(sigma)^-1 w0 (w0 M y + (C + sigma M) x),    w2 = x + tau w1,

  its eigenvalues theta = 1 / (mu - tau), so lambda = sigma + w0 / theta. P(sigma) is factorized once by the backend of
  the settings (real for a real sigma; a complex sigma factorizes in complex, by SuperLU). The scale w0 = sqrt(max
  |diag K| / max |diag M|) (an upper estimate of the frequencies) makes the x block of the Ritz vectors the larger
  one for the modes below it, so that phi = x is as accurate as the whole vector. With ``symmetric=False`` a second
  run on the transposed problem (K^T, C^T, M^T: the transposed solves of the same factors) gives psi, its eigenvalues
  paired with those of the right run (`MATCH_GAP`).
* ``"dense"`` (sparse matrices up to `DENSE_LIMIT` // 2 dofs, dense matrices without limit; on the device of the
  arrays): the state form made standard, A~ = [[0, I], [-K~, -C~]] (symmetric: K~ = L^-1 K L^-T / w0^2 and C~ = L^-1 C
  L^-T / w0, L the Cholesky factor of M; unsymmetric: K~ = M^-1 K / w0^2, C~ = M^-1 C / w0 by an LU of M), its
  eigenvalues and right eigenvectors by ``jax.lax.linalg.eig`` (LAPACK on the CPU, cuSOLVER on the GPU), never its
  left ones (they would go to the host): the left modes of the unsymmetric problem come from the rows of V^-1 (a solve
  with V^T of the device), psi = L^-T y2 or M^-T y2, y2 the second block of a row.
* ``"homotopy"`` (sparse or dense matrices, an approximation: only when asked): the projection on the real modes of a
  symmetric nominal problem (K0, M0) (``nominal=``, or the symmetric parts) and on their perturbed modes of the
  homotopy perturbation method up to an order d, the reduced pencil by the dense method (`linalg._homotopy`).

Both return the ``k`` eigenvalues of Im lambda >= 0 (one of each conjugate pair; a real one, |Im lambda| <= `REAL_RATIO`
max(|lambda|, w_t), w_t the typical frequency of the mesh (`_typical`), counted once) closest to the shift sigma, sorted
by Im lambda then Re lambda. The default shift is sigma =
-sqrt(SHIFT_FRACTION * spectrum_scale): P(sigma) ~ K + 1e-8 spectrum_scale M, the conditioning of the real shift. The
kernel `_complex_eigen` normalizes phi by its pivot, the first component within `PIVOT_TIE` of its largest modulus,
made exactly 1, and psi by psi^T T'(lambda) phi = 1, T'(lambda) = 2 lambda M + C; the mass normalization (phi^H M_s phi
= 1, M_s = (M + M^T) / 2, the pivot real positive) is applied after it in JAX (`_complex_modes`), its derivative JAX's.

Derivatives (`jax.custom_jvp`, the same for both methods), for a simple eigenvalue, dT = dK + lambda dC + lambda^2 dM:

    dlambda = -psi^T dT phi

    R [dphi; dlambda'] = [-dT phi; 0],      R = [[T(lambda), T' phi], [e_p^T, 0]]       (dlambda' = dlambda)
    R^T [dpsi; mu] = [-dT^T psi - dlambda T'^T psi; -psi^T (dT' phi + T' dphi)],          (mu = 0)
        dT' = dC + 2 dlambda M + 2 lambda dM,

the first the derivative of T phi = 0 with the pivot held (dphi_p = 0), the second that of psi^T T = 0 with psi^T T'
phi = 1: one factorization of the bordered system R of size n + 1 per mode serves both sides (`Factorization.
_solve_transposed`, the transposed solve on the same factors). R is factorized by `linalg.factorize` (complex: SuperLU
on the host for sparse matrices, the LU of JAX for dense ones), whose solves are differentiable: the rule is
differentiated again for higher orders. A function of the eigenvalues alone makes no bordered factorization (JAX
eliminates the solves whose tangents are not used). Valid for simple eigenvalues: a free body without damping
(lambda = 0 defective) is refused (`_check_modes`); repeated eigenvalues warn when differentiated, as in `linalg.eigen`.

Messages (logger ``dyna_jax.linalg.eigen_complex``), written by the host at every execution: INFO, the shift, the
times of the factorization and of ``eigs`` with the number of solves, the frequencies and the growth rates found (a
batch: its cases at DEBUG, one summary at INFO); DEBUG, the backward error of each mode, right and left (`_backward`).

Known limit (hytwin's measure, ``solver/modal_unsym.py``): a Rayleigh damping beta K puts, for every mode above omega =
2 / beta, a real root near -1 / beta; when |1 / beta| lies in the band of the modes looked for, ARPACK converges slowly
on that cluster (the INFO gives the number of solves): a complex shift near the useful band avoids it.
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
from jax.scipy.linalg import lu_factor, lu_solve, solve_triangular
from scipy.optimize import linear_sum_assignment

from dyna_jax.linalg import _devices
from dyna_jax.linalg.backends import _BACKENDS, _dtypes, _factorize, _host
from dyna_jax.linalg.eigen import (_ARPACK_SETTINGS, DENSE_LIMIT, REAL_ONLY, REPEATED_GAP, SHIFT_FRACTION,
                                   Options, _case, _integer, _is_dense, _like, _listed, _scale, _size,
                                   _todense)
from dyna_jax.linalg.factorization import factorize
from dyna_jax.linalg.sparse import _bordered_layout, _CSCStructure, SparseMatrix

_log = logging.getLogger(__name__)

#: Largest number of free dofs of ``method="dense"`` on sparse matrices: its state form has 2n unknowns.
COMPLEX_DENSE_LIMIT = DENSE_LIMIT // 2
#: An eigenvalue with |Im lambda| <= REAL_RATIO max(|lambda|, w_t) is real (w_t = `_typical`): it is kept once (it has
#: no conjugate twin). The floor w_t, the round-off scale of the eigensolvers on the state form: the multiple real
#: eigenvalues of the rigid motions of a free body damped by alpha M (0 and -alpha, six times each) come out of them
#: with |Im lambda| ~ 1e-10 w_t (measured on a free hex8 box), so that a tolerance relative to |lambda| alone took them
#: for conjugate pairs and dropped half. A pair below the floor is two real roots up to round-off: both are kept.
REAL_RATIO = 1e-8
#: The pivot of a mode: its first component whose modulus is within this of the largest (`_pivots`), as
#: `linalg.eigen._fix_signs` takes the first significant one: an equality of two moduli is not decided by round-off.
PIVOT_TIE = 1e-12
#: |psi^T T' phi| < SIMPLE_RATIO |psi| |T' phi|: the eigenvalue is not simple (`_check_modes`).
SIMPLE_RATIO = 1e-12
#: |psi^T T' phi| < SPLIT_RATIO w_t |psi^T M phi| (w_t = `_typical`): the eigenvalue is a zero of the problem split by
#: round-off (a free body without damping, lambda = 0 double and defective, computed as two roots +-delta, delta ~
#: sqrt(eps) w_t, where psi^T T' phi ~ 2 delta psi^T M phi), refused with the non-simple ones (`_check_modes`). A mode
#: of frequency f has this ratio near 4 pi f / w_t, a rigid motion damped by alpha M near alpha / w_t. Measured
#: (decision 2026-12-03-complex-modes.md), both methods, undamped or damped by beta K: 1.1e-9 to 5.1e-8 w_t for the
#: split rigid roots of free hex8 boxes, also with one dof 1e3 or 1e6 times stiffer (which raises w0 by up to 680
#: times, not the round-off of the rigid motions); damped by alpha M, alpha / w_t (about 2e-6 at alpha = 1 1/s); a
#: genuine mode at omega ~ 1.5e-7 w_t is resolved to about 1e-2 only (task T02.3).
SPLIT_RATIO = 3e-7
#: The right and the left eigenvalues of ``"arnoldi"`` with ``symmetric=False`` agree within this (relative to
#: max(|lambda|, |sigma|, 1e-8 w_t)), or the analysis is refused.
MATCH_GAP = 1e-6


class ComplexOptions(NamedTuple):
    """The settings of the complex modes (hashable: static under jit): those of `linalg.eigen.Options` (``method`` among
    `COMPLEX_METHODS`, ``sigma`` real or complex in rad/s) and ``symmetric`` and ``normalization`` (`_check_modes`
    checks the mass norm only with ``"mass"``)."""

    method: str | None = None
    sigma: float | complex | None = None
    tol: float | None = None
    max_iterations: int | None = None
    lanczos_vectors: int | None = None
    backend: str | None = None
    symmetric: bool = True
    normalization: str = "mass"
    homotopy_order: int | None = None
    real_modes: int | None = None


# --------------------------------------------------------------------------------------------- shared rules
def _transposed(A, x):
    """``A^T @ x`` (never conjugated) for a sparse or a dense A."""
    return A._transposed_product(x) if isinstance(A, SparseMatrix) else jnp.asarray(A).T @ x


def _w0(k_diag, m_diag, xp=np):
    """The scale of the state form, sqrt(max |diag K| / max |diag M|) (rad/s, an upper estimate of the frequencies),
    1 where it is not a positive finite number (NumPy or jax.numpy)."""
    k, m = xp.max(xp.abs(k_diag)), xp.max(xp.abs(m_diag))
    ok = (k > 0) & (m > 0) & xp.isfinite(k) & xp.isfinite(m)
    return xp.where(ok, xp.sqrt(xp.where(ok, k, 1.0) / xp.where(ok, m, 1.0)), 1.0)


def _typical(k_diag, m_diag, xp=np):
    """The typical frequency of the mesh, w_t = sqrt(mean |diag K| / mean |diag M|) (rad/s): the round-off scale of
    the eigensolvers on the state form (`REAL_RATIO`, `SPLIT_RATIO`, `MATCH_GAP`), which one very stiff dof (a penalty
    spring) does not set as it sets the maxima of `_w0`; 1 where it is not a positive finite number (NumPy or
    jax.numpy)."""
    k, m = xp.mean(xp.abs(k_diag)), xp.mean(xp.abs(m_diag))
    ok = (k > 0) & (m > 0) & xp.isfinite(k) & xp.isfinite(m)
    return xp.where(ok, xp.sqrt(xp.where(ok, k, 1.0) / xp.where(ok, m, 1.0)), 1.0)


def _default_shift(k_diag, m_diag, xp=np):
    """-sqrt(SHIFT_FRACTION * spectrum_scale) (rad/s): P(sigma) = K + sigma C + sigma^2 M is then K + 1e-8
    spectrum_scale M up to the damping, the conditioning of the default shift of the real problem."""
    return -xp.sqrt(SHIFT_FRACTION * xp.maximum(_scale(k_diag, m_diag, xp), 0.0))


def _order(lam, shift, k: int, typical, xp=np):
    """``(chosen, found)``: the indices [k] of the eigenvalues of Im lambda >= 0 (a real one, `REAL_RATIO`, counted
    once) closest to ``shift``, sorted by Im lambda (0 for a real one) then Re lambda, and how many of them are such
    eigenvalues (fewer than k: the others are not, an Arnoldi run that found too few)."""
    real = xp.abs(lam.imag) <= REAL_RATIO * xp.maximum(xp.abs(lam), typical)
    kept = real | (lam.imag > 0)
    distance = xp.where(kept, xp.abs(lam - shift), xp.inf)
    nearest = xp.argsort(distance)[:k]
    found = xp.sum(xp.isfinite(distance[nearest]))
    imag = xp.where(real, 0.0, lam.imag)[nearest]
    return nearest[xp.lexsort((lam.real[nearest], imag))], found


def _pivots(phi, xp=np):
    """The pivot of each mode [..., n, k]: its first component whose modulus is within `PIVOT_TIE` of the largest."""
    size = xp.abs(phi)
    return xp.argmax(size >= (1.0 - PIVOT_TIE) * size.max(axis=-2, keepdims=True), axis=-2)


def _normalized(K, M, C, lam, phi, psi, xp=np):
    """``(phi, psi, simple, split, norm)``: phi divided by its pivot (made exactly 1), psi by psi^T T'(lambda) phi; the
    ratios of `_check_modes` (``simple`` = |psi^T T' phi| / (|psi| |T' phi|), ``split`` = |psi^T T' phi| / |psi^T M
    phi|, to compare with `_typical`) and the mass norms Re(phi^H M_s phi) of the normalized phi. K, M and C multiply
    vectors (SciPy or `SparseMatrix` or dense); NumPy or jax.numpy, phi and psi [n, k]."""
    columns = xp.arange(phi.shape[-1])
    pivot = _pivots(phi, xp)
    phi = phi / phi[pivot, columns]
    phi = phi.at[pivot, columns].set(1.0) if xp is jnp else _set(phi, pivot, columns)
    M_phi = M @ phi
    slope = 2.0 * lam * M_phi + C @ phi                                          # T'(lambda) phi
    pairing = xp.sum(psi * slope, axis=0)
    simple = xp.abs(pairing) / xp.maximum(xp.linalg.norm(psi, axis=0) * xp.linalg.norm(slope, axis=0),
                                          np.finfo(np.float64).tiny)
    split = xp.abs(pairing) / xp.maximum(xp.abs(xp.sum(psi * M_phi, axis=0)), np.finfo(np.float64).tiny)
    transposed = (M.T @ phi) if xp is np else _transposed(M, phi)
    norm = xp.real(xp.sum(xp.conj(phi) * 0.5 * (M_phi + transposed), axis=0))
    return phi, psi / xp.where(pairing == 0, 1.0, pairing), simple, split, norm


def _set(phi, rows, columns):
    phi = np.array(phi)
    phi[rows, columns] = 1.0
    return phi


def _check_modes(name: str, lam, simple, split, typical, norm, options: ComplexOptions, disagreement=None) -> None:
    """The refusals of the forward pass of one case (NumPy): a non-simple eigenvalue (`SIMPLE_RATIO`, `SPLIT_RATIO`),
    then ``disagreement`` (the message of right and left spectra of Arnoldi that disagree: a defective eigenvalue
    splits differently in its two runs, so the cause is named first), a mass norm that is not positive with
    ``normalization="mass"``."""
    bad = np.flatnonzero((simple < SIMPLE_RATIO) | (split < SPLIT_RATIO * typical))
    if bad.size:
        j = int(bad[0])
        raise ValueError(f"{name}: mode {j + 1} (lambda = {complex(lam[j]):.6g}): psi^T T'(lambda) phi = 0: the "
                         "eigenvalue is not simple (a free body without damping, or one damped too weakly: its rate "
                         f"below {SPLIT_RATIO:g} times the scale of the spectrum); hold the structure or damp its "
                         "rigid motion, or shift away from it (sigma=)")
    if disagreement is not None:
        raise ValueError(disagreement)
    if options.normalization == "mass" and not np.all(norm > 0):
        j = int(np.flatnonzero(~(norm > 0))[0])
        raise ValueError(f"{name}: mode {j + 1}: phi^H M_s phi = {norm[j]:.3g} <= 0 (M_s = (M + M^T) / 2 is not "
                         "positive definite): the mass normalization does not exist; take normalization='max'")


@jax.custom_jvp
def _warned(lam, typical):
    """Ones [k] (``lam``'s shape), through ONE host callback per program (also under ``jax.vmap``,
    ``vmap_method="expand_dims"``) that runs `_warn_repeated`; the caller multiplies the tangents of the eigenvalues
    by them, so that the callback is kept whatever the tangents (see `linalg.eigen._warned`); their derivative is
    zero."""
    def host(values, scale):
        _warn_repeated(values, scale)
        return np.ones(np.shape(values), np.asarray(values).dtype)
    return _devices.callback("the warning of repeated eigenvalues", host, jax.ShapeDtypeStruct(lam.shape, lam.dtype),
                             lam, typical, vmap_method="expand_dims")


@_warned.defjvp
def _warned_jvp(primals, tangents):
    return _warned(*primals), jnp.zeros_like(primals[0])


def _warn_repeated(lam, typical) -> None:
    """RuntimeWarning when two eigenvalues are closer than REPEATED_GAP (relative to the larger of the two and to the
    typical frequency `_typical`); ``lam`` may carry leading batch axes. Called by the derivative rule only (U-04,
    MD3): a plain call with a repeated eigenvalue is right, its eigenvector derivatives are what is undefined."""
    lam = np.asarray(lam)
    typical = np.broadcast_to(np.asarray(typical, dtype=float), lam.shape[:-1]).reshape(-1)
    lam = lam.reshape(-1, lam.shape[-1])
    for one, scale_of in zip(lam, typical):
        gaps = np.abs(one[:, None] - one[None, :]) + np.diag(np.full(one.size, np.inf))
        scale = np.maximum(np.maximum(np.abs(one)[:, None], np.abs(one)[None, :]), scale_of)
        if np.any(gaps < REPEATED_GAP * scale):
            warnings.warn("repeated eigenvalues: their eigenvector derivatives are undefined", RuntimeWarning)
            return


def _backward(K, M, C, lam, phi) -> np.ndarray:
    """|T(lambda) phi| / ((|K|_1 + |lambda| |C|_1 + |lambda|^2 |M|_1) |phi|) of each mode (SciPy or NumPy matrices; the
    transposed matrices for the left modes): the relative change of K, C and M for which the pair is exact. For DEBUG
    messages only."""
    norm = (lambda A: np.linalg.norm(A, 1)) if isinstance(K, np.ndarray) else (lambda A: spla.norm(A, 1))
    residual = np.linalg.norm(K @ phi + (C @ phi) * lam + (M @ phi) * lam ** 2, axis=0)
    size = np.abs(lam)
    scale = (norm(K) + size * norm(C) + size ** 2 * norm(M)) * np.linalg.norm(phi, axis=0)
    return residual / np.maximum(scale, np.finfo(float).tiny)


def _report(name: str, level: int, shift, lam, head: str = "") -> None:
    """The message of one case: the shift, the frequencies and the growth rates."""
    if _log.isEnabledFor(level):
        _log.log(level, "%s: shift %s%s; %d modes: %s Hz, growth rates %s 1/s", name, _number(shift), head, lam.size,
                 _listed(lam.imag / (2.0 * np.pi)), _listed(lam.real, "%.4g"))


def _number(value) -> str:
    value = complex(value)
    return f"{value.real:.6g}" if value.imag == 0.0 else f"{value:.6g}"


def _summary(method: str, n_cases: int, k: int, lam, head: str = "") -> None:
    if n_cases > 1 and _log.isEnabledFor(logging.INFO):
        _log.info("%s: %d cases%s; %d modes each, from %.5g to %.5g Hz, largest growth rate %.4g 1/s", method, n_cases,
                  head, k, lam.imag.min() / (2.0 * np.pi), lam.imag.max() / (2.0 * np.pi), lam.real.max())


# ----------------------------------------------------------------------------------- method "arnoldi"
def _arnoldi_vectors(k: int, n: int) -> int:
    """The eigenvalues asked of ARPACK on the state form (2n): 2 k + 4 (both members of a conjugate pair, and a
    margin), at most 2n - 2 (``eigs`` takes fewer than 2n - 1)."""
    return min(2 * k + 4, 2 * n - 2)


def _eigs_host(csc: _CSCStructure, k: int, options: ComplexOptions, backend, k_values, m_values, c_values):
    """Solve all leading batch axes in one host callback (K, M or C may be shared across cases): ``(lam [..., k], phi
    [..., n, k], psi [..., n, k])``, complex, phi by its pivot and psi by psi^T T' phi = 1. Writes the messages of the
    module docstring."""
    k_values, m_values, c_values = np.broadcast_arrays(np.asarray(k_values), np.asarray(m_values),
                                                       np.asarray(c_values))
    batch_shape = k_values.shape[:-1]
    n, n_cases = csc.n, int(np.prod(batch_shape, dtype=np.int64))
    case_level = logging.INFO if n_cases == 1 else logging.DEBUG
    eigenvalues = np.empty(batch_shape + (k,), dtype=np.complex128)
    right = np.empty(batch_shape + (n, k), dtype=np.complex128)
    left = np.empty(batch_shape + (n, k), dtype=np.complex128)
    start = np.random.default_rng(0).standard_normal(2 * n)          # fixed start: reproducible modes
    asked = _arnoldi_vectors(k, n)
    factorizing = solving = 0.0
    solves = 0
    for case, index in enumerate(np.ndindex(batch_shape)):
        kv, mv, cv = k_values[index], m_values[index], c_values[index]
        K, M, C = csc.matrix(kv), csc.matrix(mv), csc.matrix(cv)
        k_diag, m_diag = K.diagonal(), M.diagonal()
        shift = float(_default_shift(k_diag, m_diag)) if options.sigma is None else options.sigma
        w0, typical = float(_w0(k_diag, m_diag)), float(_typical(k_diag, m_diag))
        name = _case("arnoldi", case, n_cases)
        began = time.perf_counter()
        # the default shift on a symmetric problem: K + sigma^2 M - |sigma| C, symmetric, |sigma| C small beside K:
        # taken as positive definite (the net of the backend refactorizes it if it is not after all); a shift of the
        # user with a strong damping may make it indefinite: the general path, never a failed factorization first
        definite = options.symmetric and options.sigma is None
        shifted = _factorize(backend, csc, kv + shift * cv + shift ** 2 * mv, definite)
        factorized = time.perf_counter()
        lam, x, count = _arpack(K, M, C, shift, w0, shifted, "N", start, asked, options)
        chosen, found = _order(lam, shift, k, typical)
        if found < k:
            raise ValueError(f"{name}: Arnoldi found {int(found)} eigenvalues of Im lambda >= 0 near the shift "
                             f"{_number(shift)}, fewer than n_modes = {k}: raise n_modes or move sigma")
        lam, phi = lam[chosen], x[:, chosen]
        disagreement = None
        if options.symmetric:
            psi = phi
        else:
            lam_left, y, count_left = _arpack(K.T, M.T, C.T, shift, w0, shifted, "T", start, asked, options)
            count += count_left
            _, paired = linear_sum_assignment(np.abs(lam[:, None] - lam_left[None, :]))
            gap = np.abs(lam - lam_left[paired]) / np.maximum(np.maximum(np.abs(lam), abs(shift)), 1e-8 * typical)
            if gap.max() > MATCH_GAP:
                disagreement = (f"{name}: the right and left spectra of Arnoldi disagree (relative gap "
                                f"{gap.max():.2g} > {MATCH_GAP:g}): raise lanczos_vectors or tighten tol")
            psi = y[:, paired]
        phi, psi, simple, split, norm = _normalized(K, M, C, lam, phi, psi)
        done = time.perf_counter()
        _check_modes(name, lam, simple, split, typical, norm, options, disagreement)
        eigenvalues[index], right[index], left[index] = lam, phi, psi
        factorizing += factorized - began
        solving += done - factorized
        solves += count
        _report(name, case_level, shift, lam, f", {backend.name} factorization {factorized - began:.3g} s, eigs "
                                              f"{done - factorized:.3g} s ({count} solves)")
        if _log.isEnabledFor(logging.DEBUG):
            _log.debug("%s: backward errors %s (right), %s (left)", name, _listed(_backward(K, M, C, lam, phi), "%.1e"),
                       _listed(_backward(K.T, M.T, C.T, lam, psi), "%.1e"))
    _summary("arnoldi", n_cases, k, eigenvalues, f", {backend.name} factorizations {factorizing:.3g} s, eigs "
                                                 f"{solving:.3g} s ({solves} solves)")
    return eigenvalues, right, left


def _arpack(K, M, C, shift, w0: float, shifted, trans: str, start: np.ndarray, asked: int, options) -> tuple:
    """``(lam [asked], x [n, asked], solves)``: the ``asked`` eigenvalues of T(lambda) = lambda^2 M + lambda C + K
    closest to ``shift`` and the x block of their state vectors, by ARPACK in shift-invert mode on the state form scaled
    by ``w0`` (module docstring), each step one solve with ``shifted``, the factorization of P(shift) (``trans="T"``:
    the transposed problem, K, M and C given transposed)."""
    n = K.shape[0]
    tau = shift / w0
    dtype = np.complex128 if isinstance(shift, complex) else np.float64
    solves = 0

    def operator(z):
        nonlocal solves
        solves += 1
        x, y = z[:n], z[n:]
        w1 = -shifted.solve(w0 * (w0 * (M @ y) + C @ x + shift * (M @ x)), trans=trans)
        return np.concatenate([w1, x + tau * w1])

    op = spla.LinearOperator((2 * n, 2 * n), matvec=operator, dtype=dtype)
    try:
        theta, z = spla.eigs(op, k=asked, which="LM", v0=start.astype(dtype),
                             tol=0.0 if options.tol is None else options.tol, maxiter=options.max_iterations,
                             ncv=options.lanczos_vectors)
    except spla.ArpackNoConvergence as error:
        raise RuntimeError(f"Arnoldi (ARPACK) did not converge: {len(error.eigenvalues)} of {asked} eigenvalues "
                           "found; raise max_iterations or lanczos_vectors, or loosen tol") from None
    return shift + w0 / theta, z[:n], solves


def _shift_backend(options: ComplexOptions, n: int):
    """The backend of P(sigma): that of the settings (None: the default of the host for n rows), SuperLU for a complex
    shift when it takes real values only (a backend given was refused then by `linalg.eigen._options`)."""
    backend = _host(options.backend, n)
    if isinstance(options.sigma, complex) and "complex128" not in _dtypes(backend):
        backend = _BACKENDS["superlu"]
    return backend


def _arnoldi(K: SparseMatrix, M: SparseMatrix, C: SparseMatrix, k: int, options: ComplexOptions):
    """The complex modes from the host, without derivative rule."""
    host = partial(_eigs_host, K.pattern.csc, k, options, _shift_backend(options, K.n))
    shapes = (jax.ShapeDtypeStruct((k,), jnp.complex128), jax.ShapeDtypeStruct((K.n, k), jnp.complex128),
              jax.ShapeDtypeStruct((K.n, k), jnp.complex128))
    return _devices.callback("ARPACK (the method 'arnoldi' of modal_analysis)", host, shapes,
                             jax.lax.stop_gradient(K.values), jax.lax.stop_gradient(M.values),
                             jax.lax.stop_gradient(C.values), vmap_method="expand_dims")


# ------------------------------------------------------------------------------------- method "dense"
def _dense_complex(K, M, C, k: int, options: ComplexOptions):
    """The complex modes by the dense state form and ``jax.lax.linalg.eig`` (module docstring), in JAX, without
    derivative rule; K, M and C sparse or dense."""
    Kd, Md, Cd = _todense(K), _todense(M), _todense(C)
    n = Kd.shape[0]
    k_diag, m_diag = jnp.diagonal(Kd), jnp.diagonal(Md)
    w0, typical = _w0(k_diag, m_diag, jnp), _typical(k_diag, m_diag, jnp)
    shift = _default_shift(k_diag, m_diag, jnp) if options.sigma is None else options.sigma
    if options.symmetric:
        L = jnp.linalg.cholesky(Md)

        def congruent(A):                                     # L^-1 A L^-T of a symmetric A
            return solve_triangular(L, solve_triangular(L, A, lower=True).T, lower=True)

        stiffness, damping = congruent(Kd) / w0 ** 2, congruent(Cd) / w0
        factored = jnp.all(jnp.isfinite(L))
    else:
        lu = lu_factor(Md)
        stiffness, damping = lu_solve(lu, Kd) / w0 ** 2, lu_solve(lu, Cd) / w0
        factored = jnp.all(jnp.isfinite(lu[0])) & jnp.all(jnp.diagonal(lu[0]) != 0)
    state = jnp.block([[jnp.zeros((n, n)), jnp.eye(n)], [-stiffness, -damping]])
    mu, V = jax.lax.linalg.eig(state, compute_left_eigenvectors=False)
    everything = w0 * mu
    chosen, found = _order(everything, shift, k, typical, jnp)
    lam, x = everything[chosen], V[:n, chosen]
    if options.symmetric:
        phi = solve_triangular(L.T, x, lower=False)            # L^-T x
        psi = phi
    else:
        phi = x
        rows = jnp.linalg.solve(V.T, jnp.zeros((2 * n, k), V.dtype).at[chosen, jnp.arange(k)].set(1.0))   # rows of V^-1
        psi = lu_solve(lu, rows[n:], trans=1)                   # M^-T y2
    phi, psi, simple, split, norm = _normalized(K, M, C, lam, phi, psi, jnp)
    return _reported(K, M, C, options, jnp.asarray(shift), typical, lam, phi, psi, factored, found, simple, split,
                     norm)


def _reported(K, M, C, options, shift, typical, lam, phi, psi, factored, found, simple, split, norm):
    """``(lam, phi, psi)`` unchanged, through a host callback that refuses what `_check_modes` refuses and an M that
    failed its factorization (NaN results otherwise, without error under ``jit``), warns and writes the messages of the
    dense method at every execution (as `linalg.eigen._reported`); K, M and C go along for the backward errors at
    DEBUG."""
    shapes = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in (lam, phi, psi))
    if _is_dense(K):
        host, values = partial(_report_dense, options, np.asarray, 2), (K, M, C)
    else:
        host, values = partial(_report_dense, options, K.pattern.csc.matrix, 1), (K.values, M.values, C.values)
    return _devices.callback("the report of the dense complex modes (their checks and messages)", host, shapes,
                             shift, typical, lam, phi, psi, factored, found, simple, split, norm, *values,
                             vmap_method="expand_dims")


def _report_dense(options, matrix, core: int, shift, typical, lam, phi, psi, factored, found, simple, split, norm,
                  k_values, m_values, c_values):
    """Host side of `_reported`, for all leading batch axes: ``matrix`` makes the host matrix of the values of one
    case, which have ``core`` axes (1 sparse, 2 dense)."""
    arrays = [np.asarray(a) for a in (shift, typical, lam, phi, psi, factored, found, simple, split, norm)]
    shift, typical, lam, phi, psi, factored, found, simple, split, norm = arrays
    values = [np.asarray(v) for v in (k_values, m_values, c_values)]
    batch_shape = np.broadcast_shapes(shift.shape, typical.shape, lam.shape[:-1], phi.shape[:-2], psi.shape[:-2],
                                      factored.shape, found.shape, simple.shape[:-1], split.shape[:-1],
                                      norm.shape[:-1], *(v.shape[:-core] for v in values))
    n_cases, k = int(np.prod(batch_shape, dtype=np.int64)), lam.shape[-1]
    failed = int(np.sum(~np.broadcast_to(factored, batch_shape)))
    if failed:
        what = ("not positive definite (its Cholesky factorization failed)" if options.symmetric else
                "singular (its LU factorization has a zero pivot)")
        raise ValueError(f"method='dense': M is {what} in {failed} of {n_cases} cases: free dofs without mass, or "
                         "dependent columns of a reduced basis")
    case_level = logging.INFO if n_cases == 1 else logging.DEBUG
    broadcast = [np.broadcast_to(a, batch_shape + a.shape[len(a.shape) - extra:])
                 for a, extra in ((shift, 0), (typical, 0), (lam, 1), (phi, 2), (psi, 2), (found, 0), (simple, 1),
                                  (split, 1), (norm, 1))]
    shift, typical, lam_b, phi_b, psi_b, found, simple, split, norm = broadcast
    for case, index in enumerate(np.ndindex(batch_shape)):
        name = _case("dense", case, n_cases)
        if found[index] < k:
            raise ValueError(f"{name}: {int(found[index])} eigenvalues of Im lambda >= 0, fewer than n_modes = {k}")
        _check_modes(name, lam_b[index], simple[index], split[index], float(typical[index]), norm[index], options)
        _report(name, case_level, shift[index], lam_b[index])
        if _log.isEnabledFor(logging.DEBUG):
            K, M, C = (matrix(np.broadcast_to(v, batch_shape + v.shape[-core:])[index]) for v in values)
            _log.debug("%s: backward errors %s (right), %s (left)", name,
                       _listed(_backward(K, M, C, lam_b[index], phi_b[index]), "%.1e"),
                       _listed(_backward(K.T, M.T, C.T, lam_b[index], psi_b[index]), "%.1e"))
    _summary("dense", n_cases, k, lam_b)
    return np.array(lam_b), np.array(phi_b), np.array(psi_b)


# --------------------------------------------------------------------------------------------- custom rule
def _complex_backend(options: ComplexOptions) -> str | None:
    """The backend of the complex bordered systems: that of the settings when it takes complex values, else None (the
    default of complex matrices: SuperLU on the host)."""
    if options.backend is not None and "complex128" in _dtypes(_BACKENDS.get(options.backend)):
        return options.backend
    return None


def _vector_tangents(K, M, C, lam, pivot, slope, slope_left, right, left, border, options: ComplexOptions):
    """The tangents [n, k] of the right and left modes: per mode one factorization of the bordered system R (module
    docstring), solved for the right side, then transposed for the left one. Sparse on the host for ``"arnoldi"`` (and
    ``"homotopy"`` of sparse matrices), the dense LU of JAX for ``"dense"`` and dense matrices (one mode at a time: one
    (n + 1)^2 LU in memory)."""
    n = _size(K)
    if options.method == "dense" or _is_dense(K):
        Kd, Md, Cd = _todense(K), _todense(M), _todense(C)

        def dense_mode(args):
            lam_i, p_i, a_i, b_i, r_i, l_i, c_i = args
            row = jnp.zeros(n, a_i.dtype).at[p_i].set(1.0)
            bordered = jnp.block([[Kd + lam_i * Cd + lam_i ** 2 * Md, a_i[:, None]],
                                  [row[None, :], jnp.zeros((1, 1), a_i.dtype)]])
            return _both_sides(factorize(bordered), r_i, l_i, b_i, c_i)

        dphi, dpsi = jax.lax.map(dense_mode, (lam, pivot, slope.T, slope_left.T, right.T, left.T, border))
        return dphi.T, dpsi.T
    pattern_b, a_pos, row_pos, col_pos = _bordered_layout(K.pattern)
    backend = _complex_backend(options)

    def one_mode(lam_i, p_i, a_i, b_i, r_i, l_i, c_i):
        values = (jnp.zeros(pattern_b.nnz, a_i.dtype).at[a_pos].set(K.values + lam_i * C.values + lam_i ** 2 * M.values)
                  .at[row_pos].set(jnp.zeros(n, a_i.dtype).at[p_i].set(1.0)).at[col_pos].set(a_i))
        return _both_sides(factorize(SparseMatrix(values, pattern_b), backend), r_i, l_i, b_i, c_i)

    return jax.vmap(one_mode, in_axes=(0, 0, 1, 1, 1, 1, 0), out_axes=1)(lam, pivot, slope, slope_left, right, left,
                                                                         border)


def _both_sides(factors, right, left, slope_left, border):
    """dphi from R [dphi; .] = [right; 0], then dpsi from R^T [dpsi; .] = [left; border - (T'^T psi)^T dphi]."""
    dphi = factors.solve(jnp.append(right, 0.0))[:-1]
    dpsi = factors._solve_transposed(jnp.append(left, border - slope_left @ dphi))[:-1]
    return dphi, dpsi


@partial(jax.custom_jvp, nondiff_argnums=(4, 5))
def _complex_eigen(K, M, C, nominal, k, options):
    """``(lam, phi, psi)`` of the method of ``options``; ``nominal`` (K0, M0) or None, that of ``"homotopy"`` alone,
    enters no derivative: the eigenpairs of (K, M, C) do not depend on it."""
    if options.method == "homotopy":
        from dyna_jax.linalg._homotopy import _homotopy_modes       # it imports this module: imported when called
        return _homotopy_modes(K, M, C, nominal, k, options)
    return (_dense_complex if options.method == "dense" else _arnoldi)(K, M, C, k, options)


@_complex_eigen.defjvp
def _complex_eigen_jvp(k, options, primals, tangents):
    K, M, C, nominal = primals
    dK, dM, dC = (_like(A, dA) for A, dA in zip(primals[:3], tangents[:3]))
    lam, phi, psi = _complex_eigen(K, M, C, nominal, k, options)
    typical = _typical(*(A.diagonal() if isinstance(A, SparseMatrix) else jnp.diagonal(A) for A in (K, M)), jnp)
    dM_phi, dC_phi = dM @ phi, dC @ phi
    dT_phi = dK @ phi + lam * dC_phi + lam ** 2 * dM_phi                       # dT phi
    dlam = -jnp.sum(psi * dT_phi, axis=0) * _warned(lam, typical)     # the warning, only here: see `_warn_repeated`
    M_phi = M @ phi
    slope = 2.0 * lam * M_phi + C @ phi                                          # T' phi
    slope_left = 2.0 * lam * _transposed(M, psi) + _transposed(C, psi)           # T'^T psi
    dT_psi = _transposed(dK, psi) + lam * _transposed(dC, psi) + lam ** 2 * _transposed(dM, psi)
    border = -jnp.sum(psi * (dC_phi + 2.0 * dlam * M_phi + 2.0 * lam * dM_phi), axis=0)     # -psi^T dT' phi
    pivot = jnp.argmin(jnp.abs(phi - 1.0), axis=0)                               # the component made exactly 1
    dphi, dpsi = _vector_tangents(K, M, C, lam, pivot, slope, slope_left, -dT_phi, -dT_psi - dlam * slope_left,
                                  border, options)
    return (lam, phi, psi), (dlam, dphi, dpsi)


# ------------------------------------------------------------------------------------------ entry kernel
def _complex_method(K, M, C, options: Options, symmetric: bool, normalization: str) -> ComplexOptions:
    """The settings of the complex modes on these matrices: ``method=None`` stays None on sparse matrices (the device
    decides: `analysis.modal_analysis`) and is ``"dense"`` on dense ones; refused: ``"lanczos"`` and ``"lobpcg"``,
    ``"arnoldi"`` on dense matrices, the ARPACK settings on dense matrices, K, M and C not of one kind."""
    kinds = {_is_dense(A) for A in (K, M, C) if A is not None}
    if len(kinds) > 1:
        raise ValueError("K, M and C must all be sparse (SparseMatrix) or all dense [n, n], got "
                         f"{type(K).__name__}, {type(M).__name__} and {type(C).__name__}")
    dense = _is_dense(K)
    if options.method in ("lanczos", "lobpcg"):
        raise ValueError(REAL_ONLY.format(method=options.method))
    if options.method == "arnoldi" and dense:
        raise ValueError("method='arnoldi' takes sparse matrices (SparseMatrix); dense matrices [n, n] (a reduced "
                         "model) are solved by method='dense', their default (method=None)")
    method = "dense" if dense and options.method != "homotopy" else options.method
    if dense:
        given = [name for name in _ARPACK_SETTINGS if getattr(options, name) is not None]
        if given:
            raise ValueError(f"{', '.join(given)}: settings of method='arnoldi', which takes sparse matrices; the "
                             "dense matrices [n, n] take method='dense', and none of them")
    return ComplexOptions(method, options.sigma, options.tol, options.max_iterations, options.lanczos_vectors,
                          options.backend, bool(symmetric), normalization, options.homotopy_order, options.real_modes)


def _complex_check(K, M, C, k: int, options: ComplexOptions, nominal=None) -> None:
    """What depends on K, M and C (and ``nominal``, of ``"homotopy"``), the method resolved (`_complex_method`, then
    the device; the defaults of ``"homotopy"`` too, `linalg._homotopy._defaults`)."""
    if _is_dense(K):
        shapes = [tuple(np.shape(A)) for A in (K, M, C) if A is not None]
        n = shapes[0][0] if shapes[0] else 0
        if any(shape != (n, n) for shape in shapes):
            raise ValueError(f"dense K, M and C must be square matrices of one size [n, n], got shapes {shapes}")
    else:
        if M.pattern.csc is not K.pattern.csc:
            raise ValueError("K and M must share the same sparse pattern")
        if C is not None and C.pattern.csc is not K.pattern.csc:
            raise ValueError("C must be on the sparse pattern of K (as structure.damping() is): K, M and C share it")
    n = _size(K)
    k = _integer("n_modes", k)
    if nominal is not None and options.method != "homotopy":
        raise ValueError(f"nominal= is the starting problem of method='homotopy'; method={options.method!r} solves "
                         "(K, M, C) as they are: give no nominal")
    if options.method == "homotopy":
        from dyna_jax.linalg._homotopy import _check
        if k < 1:
            raise ValueError(f"n_modes must be >= 1, got {k}")
        _check(K, M, C, nominal, k, options)
        return
    if options.method == "dense":                   # the whole spectrum: n modes of Im lambda >= 0 when none is real
        if not 1 <= k <= n:
            raise ValueError(f"need 1 <= n_modes <= n = {n} for method='dense', got {k}")
    elif not 1 <= k < n:
        raise ValueError(f"need 1 <= n_modes < n = {n} for method='arnoldi' (ARPACK takes fewer than 2n - 1 of the 2n "
                         f"eigenvalues of the state form; method='dense' gives n), got {k}")
    if options.method == "dense":
        if not _is_dense(K) and n > COMPLEX_DENSE_LIMIT:
            raise ValueError(f"method='dense' of complex modes builds the state form of 2n unknowns: n = {n} > "
                             f"DENSE_LIMIT // 2 = {COMPLEX_DENSE_LIMIT}; use method='arnoldi'")
        if options.symmetric:
            try:                                           # concrete values only (not under jit or vmap)
                m_diag = np.asarray(jnp.diagonal(_todense(M)) if _is_dense(M) else M.diagonal())
            except jax.errors.TracerArrayConversionError:
                m_diag = None
            if m_diag is not None and not (m_diag > 0).all():
                raise ValueError(f"method='dense' needs a positive definite M: {int((m_diag <= 0).sum())} free dofs "
                                 "have no mass (fix them, or use method='arnoldi' on sparse matrices)")
        return
    asked = _arnoldi_vectors(k, n)
    if options.lanczos_vectors is not None and not asked + 2 <= options.lanczos_vectors <= 2 * n:
        raise ValueError(f"lanczos_vectors must satisfy {asked + 2} <= lanczos_vectors <= 2n = {2 * n} for "
                         f"method='arnoldi' (its state form has 2n unknowns, and it asks ARPACK for {asked} "
                         f"eigenvalues: min(2 n_modes + 4, 2n - 2)), got {options.lanczos_vectors}")


def _complex_modes(K, M, C, k: int, options: ComplexOptions, announce=None, nominal=None):
    """``(lam [k], phi [n, k], psi [n, k])``: the ``k`` complex modes closest to ``options.sigma`` (module
    docstring), normalized as ``options.normalization`` asks: ``"mass"``, phi^H M_s phi = 1 with its pivot real
    positive; ``"max"``, its pivot equal to 1; in both, psi^T T'(lambda) phi = 1. C None: no damping (a zero matrix).
    ``announce()``, if given, is called after the checks and before the solve. ``nominal``: (K0, M0) of
    ``"homotopy"`` (None: the symmetric parts of K and M)."""
    if options.method == "homotopy":
        from dyna_jax.linalg._homotopy import _defaults
        options = _defaults(options, _integer("n_modes", k), _size(K))
    _complex_check(K, M, C, k, options, nominal)
    if announce is not None:
        announce()
    if C is None:
        C = jnp.zeros_like(jnp.asarray(K)) if _is_dense(K) else K.with_values(jnp.zeros_like(K.values))
    lam, phi, psi = _complex_eigen(K, M, C, nominal, int(k), options)
    if options.normalization == "mass":
        M_phi = M @ phi
        if not options.symmetric:
            M_phi = 0.5 * (M_phi + _transposed(M, phi))
        scale = jnp.sqrt(jnp.real(jnp.sum(jnp.conj(phi) * M_phi, axis=0)))
        phi, psi = phi / scale, psi * scale
    return lam, phi, psi
