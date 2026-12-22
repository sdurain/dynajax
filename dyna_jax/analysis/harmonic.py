"""Harmonic analysis of a `Structure`: its steady response to its declared loads at given frequencies, each load
A cos(omega t + phase), by the direct solve of Z(omega) u = f(omega) at each frequency, or by the superposition of
the modes of the structure (``harmonic_settings(method="modal", modes=n)``, task T02.2).

    f = jnp.linspace(10.0, 2000.0, 400)                                    # Hz
    frf = harmonic_analysis(structure, None, {"frequency": f})
    frf.displacement            [400, n_nodes, d] complex: amplitude and phase of every dof (and velocity,
                                acceleration, reactions)
    frf = harmonic_analysis(structure, None, {"frequency": f}, inputs=("shaker", "side"))
    frf.displacement            [400, 2, n_nodes, d]: the response to each load declaration alone, the matrix of
                                the transfer functions, one factorization per frequency for both
    tip = harmonic_analysis(structure, None, {"frequency": f},
                            observe={"tip": dj.doe.Select("displacement", nodes="TIP", structure=structure)})
    tip.observed["tip"]         [400, n_tip, d]: evaluated at each frequency, the fields never stored
    settings = harmonic_settings(solver="dense", chunk=8)                  # checked, JSON-ready
    fast = harmonic_settings(method="modal", modes=40)                     # on the 40 lowest modes

with d = ``structure.dofmap.dofs_per_node``. Convention e^{+i omega t}, omega = 2 pi f: on the free dofs

    Z(omega) = K - omega^2 M + i omega C,      Z_ff u_f = f_f(omega) - Z_fp u_p(omega),
    R_p = Z_pf u_f + Z_pp u_p - f_p(omega)     (the reactions of the supports)

f(omega) the sum of the declared loads in complex amplitude A e^{i phase} (`Setup.force` and its ``phase=``), u_p the
imposed displacements in complex amplitude (an excitation by the base), C the damping of ``Setup.damping`` (Rayleigh's,
by region). The dynamic lifting Z_fp u_p carries the inertia and the damping of the imposed motion, not only its
stiffness (the -K_fp u_p of `Structure.load`). With linear relations (``Setup.constraint``, a support driven by a
force: decision ``docs/decisions/2026-12-03-linear-constraints.md``) the free dofs are the independent ones q, u = T q +
u_0: Z is T^T Z T on them, the right-hand side T^T (f - Z u_0), u_0 the imposed displacements and the second members of
the relations (in phase), and the reactions carry the forces of the slaves of the relations (r_P + B_S^T r_S).
Decision ``docs/decisions/2026-12-02-harmonic-analysis.md`` (task T02.1); the textbooks: Geradin and Rixen,
*Mechanical Vibrations* (harmonic response, base excitation), Ewins, *Modal Testing* (receptance, mobility,
accelerance: ``displacement``, ``velocity``, ``acceleration`` per unit load).

**On the modes** (``method="modal"``, decision ``docs/decisions/2026-12-11-harmonic-modal.md``; the modes and the static
correction are those of the transient on the modes, `analysis._modal_basis`): Phi the n lowest modes of K and M on the
free dofs (Phi^T M Phi = I, Lambda = diag(omega_j^2)), C_r = Phi^T C Phi + diag(2 zeta omega_j) (the Rayleigh damping of
``Setup.damping`` and of the materials projected, plus the modal damping ratio ``"<damping>.ratio"``),

    (Lambda - omega^2 I + i omega C_r) q(omega) = Phi^T g(omega),      u_f = Phi q + [K^-1 - Phi Lambda^-1 Phi^T] g

the second term (``residual=True``, the default) the quasi-static response of the modes left out, which makes the
response exact where the truncation misses it. Without imposed displacements g = f_f(omega). With an excitation by the
base (u_p not zero) the motion is split into the quasi-static response u_qs = -K_ff^-1 K_fp u_p and the relative one w:
u_f = u_qs + w, w the modal response to g = f_f + omega^2 [M (u_qs + u_p)]_f - i omega [C (u_qs + u_p)]_f (the standard
relative-motion form, exact with every mode: [K (u_qs + u_p)]_f = 0); it needs K invertible, so a structure that its
displacements hold (the static correction too). C_r diagonal (one Rayleigh damping on every cell, or none: detected on
the declaration, not on the values) is a division per mode; with regions a dense complex solve of n unknowns per
frequency. Nothing of the frequency loop goes back to the host: it is dense JAX, in batches of ``chunk`` frequencies,
the way of the GPU; K is factorized once per analysis (the host, or the dense LU of the device up to `DENSE_LIMIT`).
The reactions and velocities are those of the reconstructed fields (the truncation in them). The derivatives are in
every value: those of E and rho through the eigenvalues and eigenvectors (`linalg.eigen`: one bordered factorization
per mode and per reverse pass for the vectors, none for an output that reads the eigenvalues alone, as the
observation of a modal coordinate in zeta), in zeta, Rayleigh's coefficients, the loads, their phases and the
frequencies; ``jax.vmap`` equals the loop. **Take modes up to 1.5 to 2 times the highest frequency of the path**: above
the last mode kept the modal response is wrong; the INFO message gives the last one. Memory of a batch:
chunk x 16 x (n^2 + 8 n_free n_inputs) bytes at most 2^30 by default.

`harmonic_analysis` writes its settings at INFO level to the logger ``dyna_jax.analysis.harmonic`` when it runs in
Python (once per trace under ``jit``), the device last; on the GPU, a WARNING when ``"auto"`` takes the factorization
of the host (more than `DENSE_LIMIT` free dofs: `linalg._devices`).
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.analysis import _modal_basis
from dyna_jax.analysis.modal import ModalSettings
from dyna_jax.reduction.reduced import ReducedModel
from dyna_jax.analysis.static import _TO_THE_CPU
from dyna_jax.analysis.transient import MASSES, _observations
from dyna_jax.linalg import _devices
from dyna_jax.linalg.backends import _BACKENDS, _default, _dtypes, _label, _where, backend_names, get_backend
from dyna_jax.linalg.dense import _factorize_dense
from dyna_jax.linalg.eigen import DENSE_LIMIT
from dyna_jax.linalg.factor_cache import STORE
from dyna_jax.linalg.factorization import _factorize
from dyna_jax.linalg.sparse import SparseMatrix
from dyna_jax.model._regions import close_names
from dyna_jax.model.matrices import MatrixModel
from dyna_jax.model.structure import _LOADS, Structure

_log = logging.getLogger(__name__)

#: The methods of `harmonic_settings`: the direct solve of Z(omega) at each frequency, and the modal superposition
#: (task T02.2: the modes, then a small dense system per frequency).
HARMONIC_METHODS = ("direct", "modal")
#: The solvers of `harmonic_settings`: ``"factorization"`` (a sparse complex factorization on the host), ``"dense"``
#: (a dense complex LU in JAX, on the device of the arrays), ``"auto"`` (the best of the device: `linalg._devices`).
HARMONIC_SOLVERS = ("auto", "factorization", "dense")
#: The bytes of the dense matrices of a batch of frequencies (``chunk=None`` with the dense solver): chunk 16 n^2 at
#: most this (at least one frequency).
DENSE_BYTES = 2**30


# ------------------------------------------------------------------------------------------------ the settings
@dataclass(frozen=True)
class HarmonicSettings:
    """The settings of `harmonic_analysis`, checked: what `harmonic_settings` returns and ``settings=`` takes.

    Frozen and compared by value. ``dataclasses.asdict(settings)`` gives the fields by name, JSON-ready:
    ``harmonic_settings(**mapping)`` builds them again.

    Attributes
    ----------
    method, solver : str
        As given to `harmonic_settings`, which describes each keyword.
    backend, mass : str or None
        None: the default applies.
    chunk, modes : int or None
        None: the default applies.
    residual : bool or None
        A bool with ``method="modal"``, None otherwise.
    modal : ModalSettings or None
        The settings of the modes with ``method="modal"``; ``asdict`` unfolds them into the dict of their fields.
    """

    method: str
    solver: str
    backend: str | None
    mass: str | None
    chunk: int | None
    modes: int | None = None
    residual: bool | None = None
    modal: ModalSettings | None = None


def harmonic_settings(*, method: str = "direct", solver: str = "auto", backend: str | None = None,
                      mass: str | None = None, chunk: int | None = None, modes: int | None = None,
                      residual: bool | None = None, modal: dict | ModalSettings | None = None) -> HarmonicSettings:
    """Check and gather the settings of `harmonic_analysis`.

    Parameters
    ----------
    method : {"direct", "modal"}, default "direct"
        Solve Z(omega) u = f at each frequency, or superpose the lowest ``modes`` and add a static correction.
    solver : {"auto", "factorization", "dense"}, default "auto"
        How Z is solved. ``"auto"``: the factorization on the CPU; on the GPU the dense LU up to `DENSE_LIMIT` free
        dofs.
    backend : str, optional
        Sparse solver of the factorization, among those that factorize complex matrices (``"superlu"``).
    mass : {"consistent", "lumped"}, optional
        Mass of M and of the mass damping. Default: consistent.
    chunk : int, optional
        Most frequencies computed together. Default: chosen from the memory.
    modes : int, optional
        Number of modes of ``method="modal"`` (required there). Reach 1.5 to 2 times the highest frequency.
    residual : bool, optional
        Static correction of the modes left out (``"modal"`` only; default True).
    modal : ModalSettings or dict, optional
        Settings of the modes (`modal_settings`; ``"modal"`` only).

    Returns
    -------
    HarmonicSettings
        Raises ``ValueError`` on a wrong choice; ``modes``, ``residual`` and ``modal`` are refused with ``"direct"``.

    Notes
    -----
    Details of each setting: ``docs/guide/spectral-analyses.md#harmonic_settings``.

    Examples
    --------
    >>> fast = dj.analysis.harmonic_settings(method="modal", modes=40)
    """
    return _settings(method, solver, backend, mass, chunk, modes, residual, modal)


def _settings(method, solver, backend, mass, chunk, modes=None, residual=None, modal=None) -> HarmonicSettings:
    """The one check of the settings."""
    if not isinstance(method, str) or method not in HARMONIC_METHODS:
        raise ValueError(f"harmonic_settings: method={method!r} unknown; choose among {HARMONIC_METHODS}")
    if method == "direct":
        given = [name for name, value in (("modes", modes), ("residual", residual), ("modal", modal))
                 if value is not None]
        if given:
            raise ValueError(f"harmonic_settings: {', '.join(given)} are settings of method='modal': give "
                             "method='modal', or leave them None")
        modes = residual = modal = None
    else:
        modes, residual, modal = _modal_part(solver, backend, modes, residual, modal)
    if not isinstance(solver, str) or solver not in HARMONIC_SOLVERS:
        raise ValueError(f"harmonic_settings: solver={solver!r} unknown; choose among {HARMONIC_SOLVERS}")
    if backend is not None:
        if not isinstance(backend, str):
            raise TypeError(f"harmonic_settings: backend is the name of a sparse solver or None, got {backend!r}")
        if solver == "dense":
            raise ValueError("harmonic_settings: backend is the solver of the factorization: it has no use with "
                             "solver='dense'")
        impl = get_backend(backend)                                   # an unknown name raises here
        if method == "direct" and "complex128" not in _dtypes(impl):
            raise ValueError(f"harmonic_settings: backend={backend!r} factorizes float64 matrices only, and Z(omega) "
                             f"= K - omega^2 M + i omega C is complex; take one of {_complex_backends()} (or None)")
    if mass is not None and (not isinstance(mass, str) or mass not in MASSES):
        raise ValueError(f"harmonic_settings: mass={mass!r} unknown; choose among {MASSES} or None")
    if chunk is not None and (isinstance(chunk, (bool, np.bool_)) or not isinstance(chunk, (int, np.integer))
                              or chunk < 1):
        raise ValueError(f"harmonic_settings: chunk must be an integer >= 1 or None, got {chunk!r}")
    return HarmonicSettings(method, solver, backend, mass, None if chunk is None else int(chunk), modes, residual,
                            modal)


def _modal_part(solver, backend, modes, residual, modal) -> tuple:
    """``(modes, residual, modal)`` of ``method="modal"`` checked and normalized: an int, a bool and the
    `ModalSettings` of the modes (`_modal_basis._modal_of`)."""
    if modes is None or isinstance(modes, (bool, np.bool_)) or not isinstance(modes, (int, np.integer)) or modes < 1:
        raise ValueError(f"harmonic_settings: method='modal' superposes modes={modes!r}: give an integer >= 1 (the "
                         "lowest modes, below the free dofs of the structure)")
    if residual is None:
        residual = True
    if not isinstance(residual, (bool, np.bool_)):
        raise TypeError(f"harmonic_settings: residual is True, False or None, got {residual!r}")
    if not residual and (solver != "auto" or backend is not None):
        raise ValueError("harmonic_settings: solver and backend are those of the factorization of K of the static "
                         "correction (residual=True): residual=False factorizes nothing, except for an excitation by "
                         "the base, which takes the defaults (leave solver='auto' and "
                         "backend=None)")
    return int(modes), bool(residual), _modal_basis._modal_of("harmonic_settings", "method='modal'", modal)


def _complex_backends() -> list:
    """The names of the registered backends that factorize complex matrices."""
    return [name for name in backend_names() if "complex128" in _dtypes(_BACKENDS[name])]


# ------------------------------------------------------------------------------------------------ the result
class _Names(tuple):
    """The names of the inputs of a `HarmonicResult`: a tuple, and for JAX a pytree without leaves (its names in the
    auxiliary data), so that the whole result goes out of ``jax.vmap`` and ``jax.jit``, where a string cannot."""


jax.tree_util.register_pytree_node(_Names, lambda names: ((), tuple(names)), lambda names, _: _Names(names))


class HarmonicResult(NamedTuple):
    """The steady response of a structure at the frequencies of a path: what `harmonic_analysis` returns.

    The fields are complex amplitudes: the motion of a dof is Re(u e^{i omega t}) = |u| cos(omega t + angle(u)). Under
    ``jax.vmap`` every array has a leading axis of cases.

    Attributes
    ----------
    frequency : array [n_f]
        The frequencies, ``path["frequency"]`` (Hz).
    displacement : complex array [n_f, (n_in,) n_nodes, d] or None
        u: the free dofs solved, the held ones their imposed value (amplitude and phase). None with ``observe``.
    velocity : complex array, the shape of ``displacement``, or None
        i omega u. None with ``observe``.
    acceleration : complex array, the shape of ``displacement``, or None
        -omega^2 u. None with ``observe``.
    reactions : complex array, the shape of ``displacement``, or None
        The forces of the supports on the prescribed dofs, [Z(omega) u]_p - f_p, and on the nodes held in a frame
        (``Setup.frame``), in global components; zero elsewhere. None with ``observe``.
    observed : dict or None
        ``{name: array [n_f, (n_in,) ...]}``, the choices of ``observe`` at each frequency (and input). None without.
    inputs : tuple of str
        The names of the inputs given (``inputs=``), () without: the axis n_in of the fields exists only with them, in
        their order. Static under ``jax.vmap`` and ``jax.jit``.
    values : dict
        The named values given (checked, float64), {} when none.
    path : dict
        The path given (checked, float64), ``"frequency"`` included.
    """

    frequency: jax.Array
    displacement: jax.Array | None
    velocity: jax.Array | None
    acceleration: jax.Array | None
    reactions: jax.Array | None
    observed: dict | None
    inputs: tuple
    values: dict
    path: dict


# ------------------------------------------------------------------------------------------------- the entry
def harmonic_analysis(structure: Structure, values: dict | None, path: dict, *, inputs: tuple[str, ...] | None = None,
                      settings: HarmonicSettings | None = None, observe: dict | None = None) -> HarmonicResult:
    """Compute the steady harmonic response of ``structure`` at the frequencies of ``path``.

    The declared loads are each ``A cos(omega t + phase)``. Solves ``Z(omega) u = f(omega)`` on the free dofs.

    Parameters
    ----------
    structure : Structure
        A built model without contact. Its materials need ``rho``; a structure that no displacement holds is singular at
        f = 0.
    values : dict or None
        Named values ``{"<declaration>.<keyword>": value}`` (partial; None: the declared ones), the same at every
        frequency.
    path : dict
        ``{"frequency": [n_f]}`` in Hz (>= 0). Other keys: named load values with a leading axis [n_f, ...].
    inputs : tuple of str, optional
        Names of load declarations: the response to each one alone (transfer functions, an axis after the frequencies).
        Default None: all loads together.
    settings : HarmonicSettings, optional
        From `harmonic_settings`. Default: the direct solve.
    observe : dict, optional
        ``{name: function}`` of the result of one frequency (or a ``doe.Select``): the outputs kept in place of the
        fields.

    Returns
    -------
    HarmonicResult
        ``frequency``, ``displacement``, ``velocity``, ``acceleration``, ``reactions`` (complex), with the ``values``
        and ``path`` given. Differentiable in the values, the frequencies and the coordinates.

    Notes
    -----
    Many cases: ``jax.vmap``. Memory and the store of factors: ``docs/guide/spectral-analyses.md#harmonic_analysis``.

    Examples
    --------
    >>> f = jnp.linspace(10.0, 2000.0, 400)
    >>> frf = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}, inputs=("shaker",))
    """
    if isinstance(structure, ReducedModel):
        raise TypeError("harmonic_analysis: a reduced model (reduction.reduce) is not taken: its contact makes "
                        "it nonlinear; give the model.Structure (its modal superposition is "
                        "harmonic_settings(method='modal', modes=n))")
    if isinstance(structure, MatrixModel):
        raise TypeError("harmonic_analysis: a model.MatrixModel is not taken (its response reads the loads with their "
                        "phases, the inputs and the reactions of a structure: task TR3); its steady response at omega "
                        "is Z u = f, Z = K - omega^2 M + i omega C: dj.linalg.factorize(Z).solve(model.load()) "
                        "(sparse: Z = K.with_values(K.values - omega**2 * M.values + 1j * omega * C.values), its "
                        "matrices on one pattern; jax.vmap over omega), or its modes, dj.analysis.modal_analysis("
                        "model.stiffness(), model.mass(), n, C=model.damping())")
    if not isinstance(structure, Structure):
        raise TypeError(f"harmonic_analysis: structure is a model.Structure (Setup.build()), got "
                        f"{type(structure).__name__}")
    settings = _checked_settings(settings)
    structure._unspun("harmonic_analysis", "its forced response in that frame (the Coriolis forces G in the "
                      "impedance, the centrifugal load steady) is not in dyna_jax: take the response of "
                      "transient_analysis, or the complex modes of modal_analysis(K, M, n, C=C + G, "
                      "settings=modal_settings(symmetric=False)), K = structure.stiffness(), "
                      "G = structure.gyroscopic()")
    if structure.topology.contacts:
        raise ValueError("harmonic_analysis is linear: a structure with contact is refused; the forced response "
                         "about a prestressed contact state is not in dyna_jax (the contacts "
                         f"{list(structure.contacts)})")
    params, given = structure._merged(values, "harmonic_analysis", path=path, analysis="harmonic")
    if settings.method == "direct":
        params = structure._unmodal(params, "harmonic_analysis", "take harmonic_settings(method='modal', modes=n), "
                                    "or a Rayleigh damping (mass=, stiffness=)")
    missing = [m for m in structure.topology.materials if f"{m}.rho" not in params]
    if missing:
        raise ValueError(f"harmonic_analysis: the materials {missing} have no rho (setup.material(name, ..., "
                         "rho=...)): a harmonic analysis needs the mass of every cell")
    frequency, steps = _frequencies(structure, path, given)
    names = _inputs(structure, inputs)
    for name in names:                  # an input alone moves one face of a bond: the other one, prescribed, with it
        alone = {key: value if key.rpartition(".")[0] == name else np.zeros(1 if key in steps else ())
                 for key, value in {**params, **steps}.items()}
        structure._agreed(alone, alone, f"harmonic_analysis: the input {name!r} alone",
                          stepped=steps, phased=True)
    choices = _observations(observe, "harmonic_analysis", "a frequency", "HarmonicResult")
    n_free = structure.dofmap.n_free
    platform = _devices.platform((structure, params, frequency, steps))
    if settings.method == "modal":
        result = _modal_harmonic(structure, params, frequency, steps, choices, names, settings, platform)
        return result._replace(values=given, path={"frequency": frequency, **steps})
    kind, backend, solve = _solver(settings, n_free, platform)
    chunk = _chunk(settings, kind, n_free, frequency.shape[0])
    lumped = settings.mass == "lumped"
    if _log.isEnabledFor(logging.INFO):
        label = None if backend is None else _label(backend, settings.backend)  # "superlu, default"
        _log.info("harmonic analysis: %s%s", _described(structure, frequency, kind, label, lumped, chunk, names,
                                                        choices), _devices.suffix(platform, solve))
    result = _harmonic(structure, params, frequency, steps, choices, names, kind, backend, lumped, chunk)
    return result._replace(values=given, path={"frequency": frequency, **steps})


def _checked_settings(settings) -> HarmonicSettings:
    if settings is None:
        return harmonic_settings()
    if not isinstance(settings, HarmonicSettings):
        raise TypeError(f"harmonic_analysis: settings= takes what dj.analysis.harmonic_settings(...) returns, got "
                        f"{type(settings).__name__}")
    return _settings(*(getattr(settings, field.name) for field in fields(settings)))       # again: a hand-made one


def _frequencies(structure: Structure, path, given) -> tuple:
    """``(frequency [n_f], the other values of the path, checked)``."""
    if not isinstance(path, Mapping) or "frequency" not in path:
        raise TypeError(f"harmonic_analysis: path is a dict with the frequencies (Hz) under 'frequency' "
                        f"({{'frequency': f, '<load>.<keyword>': values per frequency}}), got "
                        f"{type(path).__name__ if not isinstance(path, Mapping) else sorted(path)}")
    frequency = jnp.asarray(path["frequency"], dtype=jnp.float64)
    if frequency.ndim != 1 or frequency.shape[0] < 1:
        raise ValueError(f"harmonic_analysis: path['frequency'] holds the frequencies [n_f], n_f >= 1, got shape "
                         f"{list(frequency.shape)}")
    if not isinstance(frequency, jax.core.Tracer):
        host = np.asarray(frequency)
        if not np.all(np.isfinite(host)) or not np.all(host >= 0.0):
            raise ValueError(f"harmonic_analysis: path['frequency'] must be finite and >= 0 (Hz), got "
                             f"{host[~(np.isfinite(host) & (host >= 0.0))][:5].tolist()}")
    others = {key: value for key, value in path.items() if key != "frequency"}
    steps = structure._path(others, given, "harmonic_analysis", analysis="harmonic")
    lengths = {key: value.shape[0] for key, value in steps.items() if value.shape[0] != frequency.shape[0]}
    if lengths:
        raise ValueError(f"harmonic_analysis: the values of the path have one entry per frequency of "
                         f"path['frequency'] ({frequency.shape[0]}), got {lengths}")
    return frequency, steps


def _inputs(structure: Structure, inputs) -> tuple:
    """The names of the inputs, checked (`_Names`): () without."""
    if inputs is None:
        return _Names()
    if isinstance(inputs, str) or not isinstance(inputs, (tuple, list)) or not inputs:
        raise TypeError(f"harmonic_analysis: inputs is None or a non-empty tuple of names of load declarations "
                        f"(force, pressure, gravity, displacement, constraint), got {inputs!r}")
    loads = [d.name for d in (structure.topology.declarations or {}).values() if d.kind in _LOADS]
    for name in inputs:
        if not isinstance(name, str) or name not in loads:
            raise ValueError(f"harmonic_analysis: the input {name!r} is no load declaration of this structure"
                             f"{close_names(str(name), loads, f'its loads are {loads}')}")
    if len(set(inputs)) != len(inputs):
        raise ValueError(f"harmonic_analysis: the inputs are distinct, got {list(inputs)}")
    return _Names(inputs)


def _solver(settings: HarmonicSettings, n_free: int, platform: str, *, modal: bool = False) -> tuple:
    """``(kind, backend, resolved)``: the solver taken on ``platform`` (`linalg._devices`, its line
    ``"harmonic_analysis.solver"``), ``"factorization"`` or ``"dense"``, the name of the backend of the
    factorization (None with the dense LU), and its `_devices.Resolved` for the INFO message. ``"auto"`` on the GPU
    above `DENSE_LIMIT` free dofs takes the factorization of the host, with a WARNING; ``"dense"`` given above it,
    and a backend given where ``"auto"`` takes the dense LU, are refused. ``modal``: the factorization is that of the
    real K of the static correction of the modes (any backend, real matrices), not of Z(omega)."""
    entry = "harmonic_analysis"
    matrix = "K" if modal else "Z(omega)"
    solve = _devices.resolved("harmonic_analysis.solver", settings.solver, platform, entry=entry)
    if solve.choice == "dense" and n_free > DENSE_LIMIT:
        if settings.solver == "dense":
            raise ValueError(f"harmonic_analysis: solver='dense' builds n x n {'real' if modal else 'complex'} "
                             f"matrices: n = {n_free} free dofs > DENSE_LIMIT = {DENSE_LIMIT}; take "
                             "solver='factorization' (or 'auto')")
        solve = _devices.Resolved("factorization", "host", platform == "gpu")        # "auto" above the limit
    if solve.choice == "dense":
        if settings.backend is not None:          # "auto" took it: the settings refuse a backend with "dense"
            raise ValueError(f"harmonic_analysis: backend={settings.backend!r} is the solver of the factorization, "
                             f"but the computation runs on {platform}, where solver='auto' takes the dense LU "
                             f"({n_free} free dofs <= DENSE_LIMIT); give solver='factorization', or no backend")
        return "dense", None, solve
    impl = get_backend(settings.backend) if settings.backend is not None else _default(platform, n_free)
    if not modal and "complex128" not in _dtypes(impl):     # the defaults of real matrices (PARDISO, cuDSS): SuperLU
        impl = _BACKENDS["superlu"]
    solve = solve._replace(where=_where(impl))
    if solve.fallback:
        _log.warning(_devices.fallback_message(
            entry, f"the factorization of {matrix} of {n_free} free dofs (above DENSE_LIMIT = {DENSE_LIMIT}, the "
                   "dense LU of the GPU)",
            (f"K is factorized by {impl.name} on the host once (K goes to the host, the corrections of the "
             "frequencies come back)" if modal else f"Z(omega) is factorized by {impl.name} on the host at every "
             "frequency (its values and the loads go to the host, the responses come back)"),
            f"keep it, or run on the CPU ({_TO_THE_CPU})"))
    return "factorization", impl.name, solve


def _chunk(settings: HarmonicSettings, kind: str, n_free: int, n_f: int) -> int:
    """The frequencies computed together, in batches as equal as can be (`_batched`): at most ``settings.chunk``,
    else at most 1 with the factorization and with the dense LU the most whose matrices hold `DENSE_BYTES` (at least
    1); ``ceil(n_f / ceil(n_f / most))``, so that the last batch, completed by the last frequency again, repeats it
    fewer times than there are batches. With the factorization, ``settings.chunk`` at most ``STORE.max_count``."""
    if settings.chunk is not None:
        if kind == "factorization" and settings.chunk > STORE.max_count:
            raise ValueError(f"harmonic_analysis: chunk={settings.chunk} factorizations at once, beyond "
                             f"linalg.STORE.max_count = {STORE.max_count} (the store would evict the first ones "
                             "before their solves): a smaller chunk, or dj.linalg.STORE.configure(max_count=...)")
        most = settings.chunk
    elif kind == "factorization":
        most = 1
    else:
        most = max(1, DENSE_BYTES // (16 * max(n_free, 1) ** 2))
    return _equal(most, n_f)


def _equal(most: int, n_f: int) -> int:
    """``ceil(n_f / ceil(n_f / most))``: the size of the batches of ``n_f`` frequencies, at most ``most``, as equal as
    can be."""
    batches = -(-n_f // min(most, n_f))
    return -(-n_f // batches)


def _described(structure: Structure, frequency, kind, backend, lumped, chunk, names, choices) -> str:
    """The settings of one analysis in a few words, for its INFO message."""
    held = int(np.count_nonzero(structure.topology.prescribed))
    n_f = frequency.shape[0]
    span = ""
    if not isinstance(frequency, jax.core.Tracer):
        span = f" from {float(jnp.min(frequency)):g} to {float(jnp.max(frequency)):g} Hz"
    solve = f"factorization ({backend})" if kind == "factorization" else "dense LU"
    parts = [f"{structure.dofmap.n_free} free dofs, {held} prescribed", f"{n_f} frequencies{span}",
             "damping" if structure.topology.damping is not None else "no damping",
             f"{'lumped' if lumped else 'consistent'} mass",
             f"Z by {solve}, {chunk} frequenc{'y' if chunk == 1 else 'ies'} at a time"]
    if names:
        parts.append(f"inputs {list(names)}")
    if choices is not None:
        parts.append(f"observe {[name for name, _ in choices]}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------------------------- the computation
@eqx.filter_jit
def _harmonic(structure: Structure, params, frequency, steps, choices, names, kind, backend, lumped, chunk
              ) -> HarmonicResult:
    """`harmonic_analysis` once its inputs are checked: K, M and C once, then the frequencies by ``jax.lax.map``, each
    under ``jax.checkpoint``. Compiled once per structure, keys and shapes, observations, inputs and settings
    (``eqx.filter_jit``: the arrays traced, the rest static)."""
    stiffness = structure._element_stiffness(params)
    K = structure.assembler.assemble(stiffness)
    M = structure._lumped_mass(params) if lumped else structure.assembler.assemble(structure._element_mass(params))
    C = structure._damping(params, lumped=lumped, stiffness=stiffness)
    one = jax.checkpoint(partial(_response, choices=choices, names=names, kind=kind, backend=backend, lumped=lumped))
    out = _batched(lambda x: one(structure, params, K, M, C, *x), (frequency, steps), chunk)
    if choices is not None:
        return HarmonicResult(frequency, None, None, None, None, out, names, {}, {})
    return HarmonicResult(frequency, *out, None, names, {}, {})


def _batched(body, xs, chunk: int):
    """``jax.lax.map(body, xs, batch_size=chunk)`` (xs a pytree with a leading axis of the frequencies; ``chunk``, from
    `_chunk`, at most their number), every batch inside its loop: an incomplete last batch is completed by the last
    frequency again, its results dropped. ``jax.lax.map`` would compute those frequencies apart from its loop, and XLA
    may run them before it, or rematerialize them beside it in the reverse pass: their factorizations were then
    evicted from ``linalg.STORE`` by those of the batches before their solves (``chunk=64`` on 400 frequencies:
    `linalg.FactorizationEvictedError`). In one loop the batches run one after the other, in the forward and in the
    reverse pass: at most ``chunk`` factorizations of a call are alive at once (times the cases of a ``jax.vmap``)."""
    n = jax.tree.leaves(xs)[0].shape[0]
    pad = -n % chunk
    if pad:
        xs = jax.tree.map(lambda x: jnp.concatenate([x, jnp.repeat(x[-1:], pad, axis=0)]), xs)
    out = jax.lax.map(body, xs, batch_size=chunk)
    return jax.tree.map(lambda y: y[:n], out) if pad else out


def _loads(structure: Structure, params, step, names) -> tuple:
    """``(external, lifted)`` at one frequency: the complex amplitudes of the loads [n_in, n_nodes, d] on every dof
    (the declared ones, with their phases; ``names``: one input each, else all together) and of the imposed
    displacements u_p of the same shape, None without any."""
    here = {**params, **step}
    cases = [structure._phased(here, name) for name in names] if names else [structure._phased(here)]

    external = jnp.stack([_complex(structure._external(cos), structure._external(sin)) for cos, sin in cases])
    lifted = None
    if structure.topology.lifted:       # the imposed displacements (and the relations)
        lifted = jnp.stack([_complex(structure._lifting(cos), structure._lifting(sin)) for cos, sin in cases])
    return external, lifted


def _response(structure: Structure, params, K: SparseMatrix, M: SparseMatrix, C, frequency, step, *, choices,
              names, kind, backend, lumped):
    """The response at one frequency: the fields (displacement, velocity, acceleration, reactions), [(n_in,)
    n_nodes, d] each, or the observations of ``choices``."""
    dofmap = structure.dofmap
    omega = 2.0 * math.pi * frequency
    external, lifted = _loads(structure, params, step, names)
    product = partial(_dynamic, structure, params, omega, lumped, C is not None)
    rhs = external
    if lifted is not None:              # -Z_fp u_p on the free rows
        rhs = external - product(lifted)
    rhs = jax.vmap(dofmap._project)(rhs)                    # [n_in, n_free]: T^T, the restriction without relations
    values = K.values - omega**2 * M.values
    values = values + 1j * omega * C.values if C is not None else values.astype(jnp.complex128)
    Z = SparseMatrix(values, K.pattern)
    solver = _factorize(Z, backend) if kind == "factorization" else _factorize_dense(Z.todense())
    free = solver.solve(rhs.T).T                                                 # one solve, every input
    u = jax.vmap(dofmap.expand)(free)
    if lifted is not None:
        u = u + lifted
    return _fields(structure, product, frequency, omega, u, external, names, choices)


def _fields(structure: Structure, product, frequency, omega, u, external, names, choices):
    """The fields of one frequency from its displacement ``u`` [n_in, n_nodes, d] (``product``: Z(omega) on every dof,
    `_dynamic`): the velocity, the acceleration, the reactions [Z u]_p - f_p, then the fields (the input axis only with
    ``names``) or the observations of ``choices``."""
    reactions = jax.vmap(structure._reactions)(product(u) - external)                       # r_P + B_S^T r_S
    fields = (u, 1j * omega * u, -(omega**2) * u, reactions)
    if choices is None:
        return fields if names else tuple(x[0] for x in fields)

    def observed(u, v, a, r):
        # the result of the frequency (`harmonic_analysis`, ``observe``)
        f = HarmonicResult(frequency, u, v, a, r, None, (), {}, {})
        return {name: choice(f) for name, choice in choices}

    return jax.vmap(observed)(*fields) if names else observed(*(x[0] for x in fields))


def _complex(real, imaginary):
    return jax.lax.complex(real, imaginary)


def _dynamic(structure: Structure, params, omega, lumped: bool, damped: bool, u, stiffness: bool = True):
    """Z(omega) u = K u - omega^2 M u + i omega C u on every dof [..., n_nodes, d] for complex fields u [..., n_nodes,
    d] of every dof, without a matrix: the internal forces, the inertia and the damping force of the structure
    (real-linear: applied to the real and imaginary parts, as one batch). ``stiffness=False``: without K u, the
    dynamic part -omega^2 M u + i omega C u alone."""
    shape = u.shape
    parts = jnp.concatenate([u.real.reshape((-1,) + shape[-2:]), u.imag.reshape((-1,) + shape[-2:])])

    def apply(v):
        z = -omega**2 * structure._inertia(params, v, lumped=lumped)
        if stiffness:
            z = z + structure._internal_force(params, v)
        return (z, structure._damping_force(params, v, lumped=lumped)) if damped else (z, None)

    real, damping = jax.vmap(apply)(parts)
    half = parts.shape[0] // 2
    out = _complex(real[:half], real[half:])
    if damped:
        out = out + 1j * omega * _complex(damping[:half], damping[half:])
    return out.reshape(shape)


# ------------------------------------------------------------------------------------------- the modal superposition
def _modal_harmonic(structure: Structure, params, frequency, steps, choices, names, settings, platform
                    ) -> HarmonicResult:
    """`harmonic_analysis` with ``method="modal"`` (see its docstring, "On the modes"): the refusals, the modes (one
    jit, so that the last one is known to the INFO message), the solver of the factorization of K, the batches, then
    `_modal_jit`."""
    n, topology, dofmap = settings.modes, structure.topology, structure.dofmap
    n_free = dofmap.n_free
    if n >= n_free:
        raise ValueError(f"harmonic_analysis: modes={n} superposes fewer modes than the {n_free} free dofs of the "
                         "structure (modal_analysis: n < n_free); take fewer modes, or method='direct'")
    lumped = settings.mass == "lumped"
    based = bool(topology.lifted)                   # an excitation by the base: its quasi-static part needs K^-1
    kind = backend = solve = None
    if settings.residual or based:
        unheld = _modal_basis._unheld(structure)
        if unheld is not None:
            what = "residual=True" if settings.residual else "an excitation by the base (imposed displacements)"
            raise ValueError(f"harmonic_analysis: {what} needs K invertible: the structure is not held; take "
                             f"residual=False without imposed displacements (its displacements leave rigid-body "
                             f"modes free, of zero frequency: they are superposed, their static correction does not "
                             f"exist): {unheld}")
        kind, backend, solve = _solver(settings, n_free, platform, modal=True)
    n_in = max(len(names), 1)
    chunk = _modal_chunk(settings, n, n_free, n_in, frequency.shape[0])
    basis = _modal_basis_jit(structure, params, n, settings.modal, lumped)
    diagonal = topology.damping is None or topology.damping_cells is None      # alpha I + beta Lambda, or none
    reach = _reach(frequency, basis)
    if reach is not None and reach[1] > reach[0]:
        _log.warning("harmonic_analysis: the path reaches %g Hz, above the last mode kept (modes=%d, %g Hz): above it "
                     "the modal response is wrong; take modes up to 1.5 to 2 times %g Hz (or fewer frequencies)",
                     reach[1], n, reach[0], reach[1])
    if _log.isEnabledFor(logging.INFO):
        _log.info("harmonic analysis on the modes: %s%s", _modal_described(
            structure, frequency, basis, settings, kind, backend, lumped, chunk, names, choices, diagonal),
            _devices.suffix(platform, solve))
    return _modal_jit(structure, params, basis, frequency, steps, choices, names, kind, backend, lumped, chunk,
                      settings.residual, diagonal)


@eqx.filter_jit
def _modal_basis_jit(structure: Structure, params, n: int, modal, lumped: bool):
    """The modes of ``structure`` at ``params`` (`_modal_basis._modal_basis`), compiled once per structure."""
    return _modal_basis._modal_basis(structure, params, n, modal, lumped=lumped)


def _modal_chunk(settings: HarmonicSettings, n: int, n_free: int, n_in: int, n_f: int) -> int:
    """The frequencies of a batch of the modal response (`_batched`): ``settings.chunk``, else the most whose
    dense modal systems and fields hold `DENSE_BYTES`: chunk x 16 x (n^2 + 8 n_free n_in) <= 2^30 bytes (n the
    modes; the 8 fields of complex numbers of every free dof alive in a batch), at least 1: an order of magnitude
    (the reactions, the copy of the LU of the dense K and the cases of an outer ``jax.vmap`` are not counted)."""
    most = settings.chunk or max(1, DENSE_BYTES // (16 * (n * n + 8 * n_free * n_in)))
    return _equal(most, n_f)


def _reach(frequency, basis):
    """``(last, top)``: the frequency of the last mode kept and the highest of the path (Hz), None when either is
    traced (under ``jax.jit`` or ``jax.vmap`` of the caller: no message there)."""
    if isinstance(frequency, jax.core.Tracer) or isinstance(basis.eigenvalues, jax.core.Tracer):
        return None
    last = float(np.sqrt(max(float(basis.eigenvalues[-1]), 0.0)) / (2.0 * math.pi))
    return last, float(jnp.max(frequency))


def _modal_described(structure: Structure, frequency, basis, settings, kind, backend, lumped, chunk, names, choices,
                     diagonal) -> str:
    """The settings of one modal analysis in a few words, for its INFO message; the last mode kept is compared with
    the highest frequency of the path when both are known (a path above it is a WARNING of `_modal_harmonic`)."""
    n = settings.modes
    held = int(np.count_nonzero(structure.topology.prescribed))
    parts = [f"{n} modes of {structure.dofmap.n_free} free dofs ({held} prescribed)", f"{frequency.shape[0]} "
             f"frequencies", "damping" if structure.topology.damping is not None else "no damping",
             f"{'lumped' if lumped else 'consistent'} mass",
             f"{'diagonal' if diagonal else 'full'} modal damping",
             f"{chunk} frequenc{'y' if chunk == 1 else 'ies'} at a time"]
    reach = _reach(frequency, basis)
    if reach is not None:
        parts.append(f"the last mode kept at {reach[0]:g} Hz, the path to {reach[1]:g} Hz")
    if settings.residual:
        solve = f"factorization ({_label(backend, settings.backend)})" if kind == "factorization" else "dense LU"
        parts.append(f"the static correction by {solve} of K")
    else:
        parts.append("no static correction")
    if names:
        parts.append(f"inputs {list(names)}")
    if choices is not None:
        parts.append(f"observe {[name for name, _ in choices]}")
    return ", ".join(parts)


@eqx.filter_jit
def _modal_jit(structure: Structure, params, basis, frequency, steps, choices, names, kind, backend, lumped, chunk,
               residual, diagonal) -> HarmonicResult:
    """The modal response once its inputs are checked: K factorized once (``kind``: None, nothing to solve), then
    the frequencies by ``jax.lax.map`` of batches, each under ``jax.checkpoint``. Compiled once per structure, keys
    and shapes, observations, inputs and settings."""
    solver = None
    if kind == "factorization":
        solver = _factorize(basis.stiffness, backend, definite=True)
    elif kind == "dense":
        solver = _factorize_dense(basis.stiffness.todense())
    one = jax.checkpoint(partial(_modal_response, choices=choices, names=names, lumped=lumped, residual=residual,
                                 diagonal=diagonal))
    fixed = None
    if not steps and structure.topology.lifted:       # u_p does not change with the frequency: u_qs made once
        fixed = _quasi_static(structure, params, solver, lumped, {}, names)
    out = _batched(lambda x: one(structure, params, basis, solver, fixed, *x), (frequency, steps), chunk)
    if choices is not None:
        return HarmonicResult(frequency, None, None, None, None, out, names, {}, {})
    return HarmonicResult(frequency, *out, None, names, {}, {})


def _solved(solve, rhs):
    """``solve`` (a map of real columns [n, k]) applied to the complex rows ``rhs`` [m, n] (real and imaginary parts
    as 2 m columns): the complex rows [m, n]."""
    m = rhs.shape[0]
    out = solve(jnp.concatenate([rhs.real, rhs.imag]).T).T
    return _complex(out[:m], out[m:])


def _quasi_static(structure: Structure, params, solver, lumped: bool, step, names) -> tuple:
    """``(lifted, quasi)``: the imposed displacements u_p [n_in, n_nodes, d] (complex) and their quasi-static response
    u_qs = -K_ff^-1 K_fp u_p on the free dofs [n_in, n_free] (the real and imaginary parts solved together), at the
    values of ``step``."""
    _, lifted = _loads(structure, params, step, names)
    static = _dynamic(structure, params, 0.0, lumped, False, lifted)                    # K u_p
    return lifted, -_solved(solver.solve, jax.vmap(structure.dofmap._project)(static))


def _modal_response(structure: Structure, params, basis, solver, fixed, frequency, step, *, choices, names, lumped,
                    residual, diagonal):
    """The response at one frequency on the modes: u_f = u_qs + Phi q + [K^-1 - Phi Lambda^-1 Phi^T] g with
    (Lambda - omega^2 I + i omega C_r) q = Phi^T g, g = f_f - [Z (u_qs + u_p)]_f without K (u_qs the quasi-static
    response K_ff^-1 (-K_fp u_p) to the imposed displacements u_p, absent without them, made once in ``fixed`` when
    u_p does not change with the frequency; the static correction only with ``residual``). The modal damping ratio
    damps the modes only: not u_qs, nor the reactions. The fields of every dof as `_response`, or the observations
    of ``choices``."""
    dofmap = structure.dofmap
    omega = 2.0 * math.pi * frequency
    external, lifted = _loads(structure, params, step, names)
    damped = structure.topology.damping is not None
    product = partial(_dynamic, structure, params, omega, lumped, damped)
    modes, eigenvalues = basis.modes, basis.eigenvalues
    project = jax.vmap(dofmap._project)
    if lifted is None:
        g = project(external)                                                          # [n_in, n_free]
    else:                                                    # relative motion: u = u_qs + u_p + w, K (u_qs + u_p) = 0
        lifted, quasi = fixed if fixed is not None else _quasi_static(structure, params, solver, lumped, step, names)
        carried = jax.vmap(dofmap.expand)(quasi) + lifted
        g = project(external - _dynamic(structure, params, omega, lumped, damped, carried, stiffness=False))
    b = g @ modes                                                                      # Phi^T g [n_in, n]
    if diagonal:
        rate = 0.0 if basis.damping is None else jnp.diagonal(basis.damping)
        q = b / (eigenvalues - omega**2 + 1j * omega * rate)
    else:
        system = jnp.diag(eigenvalues - omega**2) + 1j * omega * basis.damping
        q = jnp.linalg.solve(system, b.T).T
    free = q @ modes.T
    if residual:
        free = free + _solved(lambda f: _modal_basis._static_residual(solver, modes, eigenvalues, f), g)
    if lifted is not None:
        free = free + quasi
    u = jax.vmap(dofmap.expand)(free)
    if lifted is not None:
        u = u + lifted
    return _fields(structure, product, frequency, omega, u, external, names, choices)
