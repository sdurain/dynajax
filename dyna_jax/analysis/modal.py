"""Modal analysis: lowest eigenpairs of K phi = omega^2 M phi, on sparse matrices (a structure) or dense ones (a
reduced model); with a damping C or unsymmetric matrices, the complex modes of (lambda^2 M + lambda C + K) phi = 0.

    modes = modal_analysis(K, M, 6)                                   # the default settings
    settings = modal_settings(method="dense", normalization="max")   # checked, before any matrix
    modes = modal_analysis(K, M, 6, settings=settings)
    modes.frequencies, modes.eigenvalues, modes.modes, modes.spectrum_scale
    damped = modal_analysis(K, M, 6, C=structure.damping())          # complex: lambda = sigma + i omega
    damped.eigenvalues.real, damped.frequencies, damped.left_modes
    homotopy = modal_settings(method="homotopy", symmetric=False, homotopy_order=3, real_modes=40)
    cea = modal_analysis(K_T, M_T, 20, C=C_T, nominal=(K0, M0), settings=homotopy)   # a CEA by few real modes
    modes = modal_analysis(K, M, 50, cache="results/modes.npz")      # read again while K and M are the same

`modal_analysis` writes its settings at INFO level to the logger ``dyna_jax.analysis.modal`` when it runs
in Python (once per trace under ``jit``), the device last (the default method of sparse matrices follows it:
`linalg._devices`), and on the GPU a WARNING when the complex modes of sparse matrices fall back to the host (ARPACK);
the solve itself writes at every execution (``dyna_jax.linalg.eigen``; ``dyna_jax.linalg.eigen_complex`` for the
complex modes, ``dyna_jax.linalg._homotopy`` for those of the homotopy).
"""
from __future__ import annotations

import logging
import time
import warnings
from dataclasses import asdict, astuple, dataclass
import os
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.linalg import _devices, _lobpcg
from dyna_jax.linalg.backends import _host, _label
from dyna_jax.linalg.eigen import (_ARPACK_SETTINGS, DENSE_LIMIT, Options, _diagonal, _eigsh, _frequencies,
                                   _is_dense, _method, _modes, _options, _scale, _size)
from dyna_jax.linalg.eigen_complex import (COMPLEX_DENSE_LIMIT, ComplexOptions, _complex_method, _complex_modes,
                                           _shift_backend)
from dyna_jax.linalg._homotopy import _defaults as _homotopy_defaults
from dyna_jax.reduction import _cache

if TYPE_CHECKING:
    from dyna_jax.linalg.sparse import SparseMatrix


_log = logging.getLogger(__name__)

#: Normalisations of the modes: ``"mass"`` (phi^T M phi = 1), ``"max"`` (largest |component| = 1).
NORMALIZATIONS = ("mass", "max")
#: Relative closeness under which two |components| of a mode count as the same maximum (``"max"``).
TIE = 1e-12
#: The source files whose code computes the modes from K, M and C (the key of ``cache=``, `reduction._cache`): the
#: eigensolvers and their factorizations, and this module.
CODE = ("linalg", "analysis/modal.py", "reduction/_cache.py")


def _divide_by_max(phi):
    return phi / jnp.max(jnp.abs(phi), axis=0)


def _warn_ties(phi) -> None:
    """RuntimeWarning when the largest |component| of a mode is reached at several dofs."""
    size = np.abs(np.asarray(phi))
    if np.any((size >= (1.0 - TIE) * size.max(axis=-2, keepdims=True)).sum(axis=-2) > 1):
        warnings.warn("normalization='max': the largest |component| of a mode is reached at several dofs "
                      "(symmetric structure); its derivative is not defined there, differentiate "
                      "mass-normalised modes", RuntimeWarning)


@jax.custom_jvp
def _scale_to_max(phi):
    """Modes divided by their largest |component|; differentiating warns at a tie (no derivative there)."""
    return _divide_by_max(phi)


@_scale_to_max.defjvp
def _scale_to_max_jvp(primals, tangents):
    _devices.host("the check of the ties of the modes normalized by their largest component")
    jax.debug.callback(_warn_ties, primals[0])
    return jax.jvp(_divide_by_max, primals, tangents)


class ModalResult(NamedTuple):
    """Eigenvalues omega^2 [k] (rad^2/s^2), modes [n, k] (normalised as asked), frequencies [k] (Hz) and the scale
    of the spectrum ``spectrum_scale``, ``max(diag K / diag M)`` over the dofs with a positive mass (rad^2/s^2).

    The scale is at most the largest eigenvalue (each ratio is the Rayleigh quotient of one dof), and of its order on
    finite-element matrices: the default shift is ``-linalg.eigen.SHIFT_FRACTION`` times it. Compare the eigenvalues
    to it rather than to an absolute value, which depends on the units: an eigenvalue many decades below it is zero
    up to round-off (a rigid-body mode). A scalar (one per case under ``jax.vmap``), computed in JAX with the modes;
    None in a ``ModalResult`` built by hand.

    **Complex modes** (`modal_analysis` with ``C=`` or ``modal_settings(symmetric=False)``): ``eigenvalues`` [k]
    complex128, lambda = sigma + i omega in rad/s, ``Re lambda`` the growth rate (1/s; unstable when positive, the
    squeal of a brake) and ``-Re lambda / |lambda|`` the damping ratio; ``modes`` [n, k] complex128, the right modes
    phi; ``frequencies`` [k] real, ``max(Im lambda, 0) / 2 pi`` (Hz; 0 for an overdamped, real, root);
    ``left_modes`` [n, k] complex128, the left modes psi (psi^T T(lambda) = 0), normalized by
    psi^T (2 lambda M + C) phi = 1, also when K, C and M are symmetric (psi = phi / (phi^T T' phi) then).
    ``left_modes`` is None for the real problem. Example::

        damped = modal_analysis(K, M, 6, C=structure.damping())
        unstable = damped.eigenvalues.real > 0                 # one bool per mode
    """

    eigenvalues: jax.Array
    modes: jax.Array
    frequencies: jax.Array
    spectrum_scale: jax.Array | None = None
    left_modes: jax.Array | None = None


@dataclass(frozen=True)
class ModalSettings:
    """The settings of `modal_analysis`, checked and normalised: what `modal_settings` returns, and what
    ``modal_analysis(..., settings=)`` takes. Build them by `modal_settings` (`modal_analysis` checks them again).

    Fields (``dataclasses.asdict(settings)`` gives them by name): ``method``, ``sigma``, ``normalization``, ``tol``,
    ``max_iterations``, ``lanczos_vectors``, ``backend``, ``symmetric``, ``homotopy_order``, ``real_modes``, as Python
    values (``float`` sigma and tol, ``complex`` a complex sigma, ``int`` max_iterations, lanczos_vectors,
    homotopy_order and real_modes, ``bool`` symmetric), None where the default applies (``method=None``: for sparse
    matrices Lanczos on the CPU and LOBPCG on the GPU, dense for dense ones; for complex modes Arnoldi for sparse
    matrices on the CPU). Frozen and compared by value."""

    method: str | None
    sigma: float | complex | None
    normalization: str
    tol: float | None
    max_iterations: int | None
    lanczos_vectors: int | None
    backend: str | None
    symmetric: bool = True
    homotopy_order: int | None = None
    real_modes: int | None = None

    @property
    def _options(self) -> Options:
        """The eigenvalue settings of `linalg.eigen` (without the normalization)."""
        return Options(self.method, self.sigma, self.tol, self.max_iterations, self.lanczos_vectors, self.backend,
                       homotopy_order=self.homotopy_order, real_modes=self.real_modes)


def modal_settings(*, method: str | None = None, sigma: float | complex | None = None, normalization: str = "mass",
                   tol: float | None = None, max_iterations: int | None = None, lanczos_vectors: int | None = None,
                   backend: str | None = None, symmetric: bool = True, homotopy_order: int | None = None,
                   real_modes: int | None = None) -> ModalSettings:
    """Check and gather the settings of `modal_analysis`.

    Parameters
    ----------
    method : str, optional
        Real modes: ``"lanczos"`` (ARPACK, CPU default), ``"lobpcg"`` (JAX, GPU default), ``"dense"``. Complex modes:
        ``"arnoldi"`` (CPU default), ``"dense"``, or ``"homotopy"`` (a projection on few real modes and their perturbed
        modes, an approximation). Default None: by device and matrices.
    sigma : float or complex, optional
        Shift (rad2/s2; for complex modes rad/s): the modes closest to it. Default: a small negative shift that gives
        the lowest modes.
    normalization : {"mass", "max"}, default "mass"
        ``phi^T M phi = 1``, or the largest component equal to 1.
    tol : float, optional
        Relative accuracy. LOBPCG: in (0, 1), default 1e-10. ARPACK: default machine precision.
    max_iterations : int, optional
        ARPACK update iterations, or LOBPCG iterations (default 2000).
    lanczos_vectors : int, optional
        Size of the Lanczos (or Arnoldi) basis, ``n_modes < lanczos_vectors <= n``.
    backend : str, optional
        Sparse solver of the shift-invert (`linalg.backend_names`, host only).
    symmetric : bool, default True
        K, C and M symmetric with M positive definite. False: any matrices (a sliding contact); the problem is complex.
    homotopy_order : int, optional
        ``"homotopy"``: the order d of the perturbed modes, 0 for the real modes alone. Default 3.
    real_modes : int, optional
        ``"homotopy"``: the real modes of the nominal problem in the basis, n_modes to n - 1. Default twice n_modes.

    Returns
    -------
    ModalSettings
        Raises ``ValueError`` on a wrong or incompatible choice (ARPACK settings with ``"dense"``, ``sigma`` with
        LOBPCG).

    Notes
    -----
    What each method accepts and the choice of the shift: ``docs/guide/spectral-analyses.md#modal_settings``.

    Examples
    --------
    >>> settings = dj.analysis.modal_settings(sigma=2j * jnp.pi * 3000.0, symmetric=False)
    """
    return _settings(method, sigma, normalization, tol, max_iterations, lanczos_vectors, backend, symmetric,
                     homotopy_order, real_modes)


def _settings(method, sigma, normalization, tol, max_iterations, lanczos_vectors, backend,
              symmetric=True, homotopy_order=None, real_modes=None) -> ModalSettings:
    """The one check of the settings: the normalization here (it is applied here), the eigenvalue settings and
    ``symmetric`` by `linalg.eigen._options`."""
    if not isinstance(normalization, str) or normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization={normalization!r} unknown; choose among {NORMALIZATIONS}")
    o = _options(Options(method, sigma, tol, max_iterations, lanczos_vectors, backend,
                         homotopy_order=homotopy_order, real_modes=real_modes), symmetric)
    return ModalSettings(o.method, o.sigma, normalization, o.tol, o.max_iterations, o.lanczos_vectors, o.backend,
                         bool(symmetric), o.homotopy_order, o.real_modes)


def modal_analysis(K: SparseMatrix | jax.Array, M: SparseMatrix | jax.Array, n_modes: int, *,
                   C: SparseMatrix | jax.Array | None = None, settings: ModalSettings | None = None,
                   cache: str | os.PathLike | None = None,
                   nominal: tuple[SparseMatrix | jax.Array, SparseMatrix | jax.Array] | None = None) -> ModalResult:
    """Compute the ``n_modes`` eigenpairs of ``K`` and ``M`` closest to the shift, in ascending order.

    With a damping ``C`` or ``modal_settings(symmetric=False)``, the modes are complex.

    Parameters
    ----------
    K, M : SparseMatrix or array [n, n]
        Stiffness and mass: both sparse on one pattern (a structure on its free dofs), or both dense.
    n_modes : int
        Number of modes, ``1 <= n_modes < n``.
    C : SparseMatrix or array [n, n], optional
        Damping: the quadratic problem ``(lambda^2 M + lambda C + K) phi = 0``, complex modes. Default None: the real
        problem. An undamped structure takes ``C=K * 0.0`` for complex modes.
    settings : ModalSettings, optional
        From `modal_settings`. Default: Lanczos on the CPU, LOBPCG on the GPU, dense for dense matrices.
    cache : str or Path, optional
        A file read back when it holds these matrices and settings, written otherwise. Outside ``jit``, ``vmap``,
        ``grad``.
    nominal : (SparseMatrix, SparseMatrix) or (array, array), optional
        ``"homotopy"``: the symmetric nominal problem (K0, M0) on the pattern of K, ``linearize(..., friction=False)``
        for a sliding contact. Default: (K + K^T) / 2 and (M + M^T) / 2.

    Returns
    -------
    ModalResult
        ``eigenvalues``, ``modes``, ``frequencies`` (Hz), ``spectrum_scale``, and ``left_modes`` for complex modes
        (growth rate ``Re lambda``). Differentiable in K, M and C.

    Notes
    -----
    Independent cases: ``jax.vmap`` on one sparse pattern. See ``docs/guide/spectral-analyses.md#modal_analysis``.

    Examples
    --------
    >>> modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 5)
    >>> shapes = structure.dofmap.expand(modes.modes.T)
    """
    if settings is None:
        settings = modal_settings()
    elif not isinstance(settings, ModalSettings):
        raise TypeError(f"settings= takes what dj.analysis.modal_settings(...) returns, got {type(settings).__name__}")
    settings = _settings(*astuple(settings))                    # the one check, again: a hand-made one too
    if C is not None or not settings.symmetric:
        if cache is not None:
            return _cached(K, M, n_modes, C, settings, cache, settings.method, nominal)
        return _complex_analysis(K, M, C, n_modes, settings, nominal)
    if settings.method in ("arnoldi", "homotopy"):
        raise ValueError(f"modal_analysis: method={settings.method!r} is a method of complex modes: give C= (a "
                         "damping) or modal_settings(symmetric=False); the real symmetric problem takes 'lanczos', "
                         "'lobpcg' or 'dense'")
    if nominal is not None:
        raise ValueError("modal_analysis: nominal= is the starting problem of method='homotopy', a method of complex "
                         "modes (C= or modal_settings(symmetric=False)); the real problem takes none")
    if isinstance(settings.sigma, complex):
        raise ValueError(f"modal_analysis: a complex sigma ({settings.sigma!r}) shifts complex modes: give C= (a "
                         "damping) or modal_settings(symmetric=False); the real problem K phi = omega^2 M phi takes a "
                         "real shift of omega^2")
    platform = _devices.platform((K, M))
    # dense matrices take the dense method alone; on sparse ones the default (None) follows the device: Lanczos on the
    # CPU, LOBPCG on the GPU (both have a path there), fitted to the model: on too few dofs for the block of LOBPCG,
    # dense up to DENSE_LIMIT, Lanczos on the host above (the one fallback to the host, with its WARNING)
    options = _method(K, M, settings._options, platform, n_modes)   # first: the Lanczos settings of dense matrices
    if cache is not None:                                       # the key holds the method taken and its solver
        return _cached(K, M, n_modes, C, settings, cache, options.method)
    k = _modes(n_modes, options)
    normalization = settings.normalization
    path = _devices.resolved("modal_analysis.method", options.method, platform, entry="modal_analysis")
    default = _devices.resolved("modal_analysis.method", None, platform, entry="modal_analysis")
    if settings.method is None and default.where == "device" and path.where == "host":
        path = path._replace(fallback=True)

    def announce():                                             # after the checks: a refused call writes nothing
        if path.fallback:
            _log.warning(_devices.fallback_message(
                "modal_analysis", f"{k} modes of {_size(K)} dofs (too many for the block of LOBPCG, 3 ({k} + "
                f"{_lobpcg.block(k) - k}) >= n, and above DENSE_LIMIT = {DENSE_LIMIT} for the dense method)",
                "ARPACK and the factorization of K - sigma M run on the host (K and M go to the host, the modes come "
                "back)", f"keep it, ask fewer modes, or run on the CPU ({_TO_THE_CPU})"))
        if _log.isEnabledFor(logging.INFO):
            _log.info("modal analysis: %s%s", _described(_size(K), k, normalization, options),
                      _devices.suffix(platform, path))

    lam, phi = _eigsh(K, M, k, options, announce)
    if normalization == "max":
        phi = _scale_to_max(phi)
    return ModalResult(lam, phi, _frequencies(lam, jnp), _scale(_diagonal(K), _diagonal(M), jnp))


def _cached(K, M, n_modes, C, settings: ModalSettings, cache, method: str | None, nominal=None) -> ModalResult:
    """`modal_analysis` with ``cache=``: the result read from the file when its key is that of these matrices and
    settings, else computed and written (`reduction._cache`). ``method``: the one taken (`linalg.eigen._method`, the
    real problem), or that of the settings (complex modes, None: Arnoldi on the CPU)."""
    began = time.perf_counter()
    _cache.concrete((K, M, C, nominal), "modal_analysis")
    path = _cache.path_of(cache, "modal_analysis")
    # what the defaults resolve to: the device (the method of method=None follows it) and the solver of ARPACK, for
    # the methods of ARPACK only (an invalid DYNA_JAX_SOLVER does not matter to LOBPCG nor to the dense method)
    solver = None if _is_dense(K) or method in ("dense", "lobpcg") else _host(settings.backend, _size(K)).name
    inputs = {"the stiffness K": K, "the mass M": M, "the damping C": C}
    if nominal is not None:                                     # the key of the other methods unchanged
        inputs.update({"the nominal stiffness K0": nominal[0], "the nominal mass M0": nominal[1]})
    key = _cache.key(_cache.code(CODE), inputs,
                     {"n_modes": n_modes, "the settings": asdict(settings), "the device": _devices.platform((K, M)),
                      "the solver": solver})
    try:
        manifest, arrays = _cache.read(path, "modal", key)
        result = ModalResult(*(jnp.asarray(arrays[name]) if name in arrays else None for name in ModalResult._fields))
    except _cache.Mismatch as why:
        _log.info("modal analysis: %s: the modes are computed, then written there", why)
    else:
        _log.info("modal analysis: read from %s (%.3g MB; computed in %.3g s, %s) in %.3g s: %d modes", path,
                  path.stat().st_size / 1e6, manifest.get("seconds", float("nan")), manifest.get("date"),
                  time.perf_counter() - began, result.eigenvalues.shape[0])
        return result
    result = modal_analysis(K, M, n_modes, C=C, settings=settings, nominal=nominal)
    seconds = time.perf_counter() - began
    began = time.perf_counter()
    arrays = {name: np.asarray(value) for name, value in result._asdict().items() if value is not None}
    try:
        size = _cache.write(path, "modal", key, arrays, {"seconds": seconds})
    except OSError as err:
        _log.warning("modal analysis: the modes could not be written to %s (%s): returned, not kept", path, err)
    else:
        _log.info("modal analysis: written to %s (%.3g MB) in %.3g s", path, size / 1e6, time.perf_counter() - began)
    return result


#: How to run a computation on the CPU, in the WARNING of a fallback to the host.
_TO_THE_CPU = "jax.default_device(jax.devices('cpu')[0])"


def _complex_analysis(K, M, C, n_modes, settings: ModalSettings, nominal=None) -> ModalResult:
    """The complex modes of `modal_analysis` (C given, or ``symmetric=False``): the method of the matrices and of the
    device (`linalg._devices`, its line ``"modal_analysis.complex_method"``), the kernel of `linalg.eigen_complex`."""
    options = _complex_method(K, M, C, settings._options, settings.symmetric, settings.normalization)
    dense = _is_dense(K)
    n = _size(K)
    platform = _devices.platform((K, M, C))
    path = _devices.resolved("modal_analysis.complex_method", options.method, platform, entry="modal_analysis")
    if not dense and options.method is None and path.choice == "dense":        # "auto" on the GPU
        if n > COMPLEX_DENSE_LIMIT:
            path = _devices.Resolved("arnoldi", "host", True)
        else:
            given = [name for name in _ARPACK_SETTINGS if getattr(options, name) is not None]
            if given:
                raise ValueError(f"modal_analysis: {', '.join(given)}: settings of method='arnoldi', but the "
                                 f"computation runs on {platform}, where method=None takes 'dense' for complex modes "
                                 f"({n} dofs <= DENSE_LIMIT // 2 = {COMPLEX_DENSE_LIMIT}); give method='arnoldi', or "
                                 "none of them")
    options = options._replace(method=path.choice)
    k = n_modes
    if options.method == "homotopy" and isinstance(k, int) and k >= 1:     # its defaults, for the message
        options = _homotopy_defaults(options, k, n)

    def announce():                                             # after the checks: a refused call writes nothing
        if path.fallback:
            _log.warning(_devices.fallback_message(
                "modal_analysis", f"the complex modes of {n} dofs (above DENSE_LIMIT // 2 = {COMPLEX_DENSE_LIMIT}, the "
                "dense state form of the GPU)", "ARPACK and the factorization of K + sigma C + sigma^2 M run on the "
                "host (K, M and C go to the host, the modes come back)", f"keep it, or run on the CPU ({_TO_THE_CPU})"))
        if _log.isEnabledFor(logging.INFO):
            _log.info("modal analysis: %s%s", _described_complex(n, k, C is not None, options),
                      _devices.suffix(platform, path))

    lam, phi, psi = _complex_modes(K, M, C, k, options, announce, nominal)
    # a real root kept with a round-off Im lambda below zero: the frequency 0 (the real path clamps omega^2 so)
    return ModalResult(lam, phi, jnp.maximum(lam.imag, 0.0) / (2.0 * jnp.pi), _scale(_diagonal(K), _diagonal(M), jnp),
                       psi)


def _described_complex(n: int, k: int, damped: bool, options: ComplexOptions) -> str:
    """The settings of one analysis of complex modes in a few words, for its INFO message."""
    method = options.method
    if method == "arnoldi":
        method = f"arnoldi ({_label(_shift_backend(options, n).name, options.backend)})"
    elif method == "homotopy":
        method = f"homotopy (order {options.homotopy_order}, {options.real_modes} real modes)"
    given = [f"{name} {value:g}" if name == "tol" else f"{name} {value}"
             for name in ("tol", "max_iterations", "lanczos_vectors")
             if (value := getattr(options, name)) is not None]
    shift = "auto" if options.sigma is None else f"{options.sigma:.6g}"
    return ", ".join([f"{k} complex modes", f"{n} dofs", "damped" if damped else "undamped",
                      "symmetric" if options.symmetric else "unsymmetric", method, f"shift {shift}",
                      f"{options.normalization} normalization", *given])


def _described(n: int, k: int, normalization: str, options: Options) -> str:
    """The settings of one analysis in a few words, for its INFO message: the backend by its name (the
    default resolved), LOBPCG's preconditioner and block, the shift and the Lanczos settings when given."""
    method = options.method
    if method == "lanczos":
        method = f"lanczos ({_label(_host(options.backend, n).name, options.backend)})"
    elif method == "lobpcg":
        method = f"lobpcg (jacobi preconditioner, block {_lobpcg.block(k)})"
    given = [f"{name} {value:g}" if name == "tol" else f"{name} {value}"     # the integers exactly
             for name in ("tol", "max_iterations", "lanczos_vectors")
             if (value := getattr(options, name)) is not None]
    shift = "auto" if options.sigma is None else f"{options.sigma:.6g}"
    return ", ".join([f"{k} modes", f"{n} dofs", method, f"shift {shift}", f"{normalization} normalization",
                      *given])
