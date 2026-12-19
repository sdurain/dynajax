"""The modes of a structure at its values and the static correction of the modes left out: what the transient on the
modes takes (``transient_analysis`` with ``transient_settings(modes=n)``, task T02.7, decision
``docs/decisions/2026-12-11-modal-transient.md``), and what the harmonic analysis on the modes takes
(``harmonic_settings(method="modal")``, task T02.2, decision ``docs/decisions/2026-12-11-harmonic-modal.md``).

    basis = _modal_basis(structure, params, n, settings, lumped=False)
    basis.eigenvalues, basis.modes, basis.damping        # Lambda [n], Phi [n_free, n], C_r [n, n] or None
    r = _static_residual(factorization, basis.modes, basis.eigenvalues, f)     # [K^-1 - Phi Lambda^-1 Phi^T] f
    system = _system(structure, params, steps, time, basis, settings)           # the transient on the modes

**The basis** (`_modal_basis`): the n lowest modes of K phi = omega^2 M phi on the free dofs of the structure,
computed by `analysis.modal_analysis` (its settings: by default Lanczos on the host on the CPU and LOBPCG in JAX on
the GPU, the dense method in JAX on the device of the arrays up to ``DENSE_LIMIT`` free dofs) at the values of the
analysis, inside it: differentiable in every value of K and M by the rule of `linalg.eigen` (the derivatives of the
vectors cost one bordered factorization of n_free + 1 unknowns per mode and per pass, a deflated conjugate gradient
with LOBPCG; an output that reads the eigenvalues alone makes none, JAX eliminates them).
Normalized by the mass: Phi^T M Phi = I, Phi^T K Phi = Lambda = diag(omega_j^2). The damping on the modes C_r = Phi^T C
Phi + diag(2 zeta omega_j): C Rayleigh's damping of the structure and of the materials (`model.Structure._damping`,
projected by `reduction.reduce`, the one projection of the library), zeta the modal damping ratio of the damping of the
structure (``Setup.damping(..., ratio=)``, `model.Structure._modal_ratio`); diagonal with one Rayleigh's damping of
every cell (alpha I + beta Lambda), full with materials damped otherwise, None without a damping declared. Repeated
modes (a symmetric structure) span the right subspace: the superposition stays right, only the derivatives of their
vectors do not exist (the WARNING of `linalg.eigen`).

**The static correction** (`_static_residual`; the mode-acceleration method: Geradin and Rixen, *Mechanical
Vibrations*, the modal superposition; Craig and Kurdila, *Fundamentals of Structural Dynamics*, the static
correction): u_f = Phi q + [K^-1 - Phi Lambda^-1 Phi^T] f, the quasi-static response of the modes left out, which makes
the response to a slow load exact where the truncation misses it; K factorized once (`linalg.factorize`), the loads of
many instants solved together (f [n_free, k]).

**The transient on the modes** (`_system`, `_initial`): the system of a matrix model
(`analysis._matrices._MatrixModelSystem`, the system of task TR3: no other system class) on the n coordinates q, K =
Lambda, M = I, C = C_r, its load Phi^T f(t) (`_Loads`), f(t) = f_f the load of the structure on its free dofs at the
values of t (`model.Structure._load`: the external forces minus K_fp u_p of the imposed displacements, which do not move
along the path). The loads are linear in their values (`model.Structure._external`: a force, a pressure, a gravity
times its value), so that Phi^T f(t) = Phi^T f(0) + sum_k (Phi^T A_k) s_k(t), s_k the values of the path at t and A_k
the load of a unit value: the columns Phi^T A_k [n, size of s_k] made once by ``jax.vjp`` (n pullbacks), each step a
product of n rows, whatever the size of the structure. The static correction the same way (`_Residual`): R f(0) and the
columns R A_k when the values of the path have fewer entries than the instants, else R f at each instant (one
multi-column solve of n_t columns; its memory min(the entries of the values of an instant, n_t) x n_free, below
that of the path itself when it is the larger). Its state saved at an instant is the nodal one (`_Nodal`, through
`_MatrixModelSystem.saved`): u = T (Phi q + r(t)) + u_0, v = T Phi q', a = T Phi q'', the forces F = K u + C v +
M T Phi (2 zeta omega q') - f(t) of every dof, the reactions M a + F on the prescribed dofs; its history the applied
forces of every dof, the energy of the modes and ``"modes"`` {"q", "v", "a", "forces", "applied"} (the modal state)
with {"eigenvalues", "sums"} (Lambda and the sums of the columns of Phi [n]: the signature of the basis). A restart
from it takes the modal state as it is when its signature is that of the basis of the analysis, bit for bit (the
same structure, values and settings: Lanczos starts from a fixed vector), else projects its nodal fields
(`_initial`: chosen when it runs, under ``jax.jit`` and ``jax.vmap`` too).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.flatten_util import ravel_pytree
from jax.tree_util import Partial

from dyna_jax.analysis import _matrices
from dyna_jax.analysis._matrices import _DenseInverse, _MatrixModelSystem
from dyna_jax.analysis._transient_system import _no_load, _path
from dyna_jax.analysis.modal import ModalSettings, modal_analysis, modal_settings
from dyna_jax.integrators._system import _MatrixSystem, SecondOrderState
from dyna_jax.linalg.factorization import _factorize
from dyna_jax.model import contact as _contact
from dyna_jax.model.structure import Structure
from dyna_jax.reduction.projection import reduce


class _Basis(NamedTuple):
    """The modes of a structure at its values (`_modal_basis`): ``eigenvalues`` Lambda = omega^2 [n], ``modes`` Phi
    [n_free, n] (Phi^T M Phi = I), ``damping`` C_r [n, n] (None without damping), ``stiffness`` K and ``mass`` M on the
    free dofs (`linalg.SparseMatrix`: the static correction factorizes K, a start projects u0 by Phi^T M)."""

    eigenvalues: Any
    modes: Any
    damping: Any
    stiffness: Any
    mass: Any


def _modal_basis(structure: Structure, params, n: int, settings, *, lumped: bool = False) -> _Basis:
    """The ``n`` lowest modes of ``structure`` at the merged values ``params``, with ``settings`` (a
    `analysis.ModalSettings` normalized by the mass), the mass consistent or ``lumped``, and the damping on them (see
    the module)."""
    stiffness = structure._element_stiffness(params)
    K = structure.assembler.assemble(stiffness)
    M = structure._lumped_mass(params) if lumped else structure.assembler.assemble(structure._element_mass(params))
    modal = modal_analysis(K, M, n, settings=settings)
    C = structure._damping(params, lumped=lumped, stiffness=stiffness)
    damping = None if C is None else reduce(modal.modes, C)
    rates = _rates(structure, params, modal.eigenvalues)
    if rates is not None:
        damping = jnp.diag(rates) if damping is None else damping + jnp.diag(rates)
    return _Basis(modal.eigenvalues, modal.modes, damping, K, M)


def _modal_of(entry: str, what: str, modal) -> ModalSettings:
    """``modal`` (None, the dict of the fields of a `ModalSettings`, or a `ModalSettings`) as the checked
    `ModalSettings` of the modes of an analysis on its modes (``entry``: the settings function, ``what``: the setting
    that asks for them, ``"modes=n"``): normalized by the mass and real, as the modal equations need."""
    if modal is None:
        modal = modal_settings()
    elif isinstance(modal, Mapping):                      # the fields of dataclasses.asdict(settings)
        modal = modal_settings(**modal)
    elif isinstance(modal, ModalSettings):
        modal = modal_settings(**{f.name: getattr(modal, f.name) for f in fields(modal)})   # checked again
    else:
        raise TypeError(f"{entry}: modal takes what dj.analysis.modal_settings(...) returns (or the dict of its "
                        f"fields), got {type(modal).__name__}")
    if modal.normalization != "mass":
        raise ValueError(f"{entry}: the modes of {what} are normalized by the mass (Phi^T M Phi = I: the modal "
                         f"equations q'' + C_r q' + Lambda q = Phi^T f): modal normalization="
                         f"{modal.normalization!r} refused (leave 'mass')")
    if not modal.symmetric:
        raise ValueError(f"{entry}: the modes of {what} are the real modes of K and M: modal symmetric=False "
                         "(complex modes) refused")
    return modal


def _rates(structure: Structure, params, eigenvalues):
    """2 zeta omega_j [n] of the modal damping ratio zeta (`model.Structure._modal_ratio`) on the modes of
    ``eigenvalues`` omega_j^2 [n]; None without the damping of the structure. A rigid mode (omega 0, a
    structure left free by its supports) gets 0, without a NaN in its derivative."""
    zeta = structure._modal_ratio(params)
    if zeta is None:
        return None
    positive = eigenvalues > 0.0
    omega = jnp.where(positive, jnp.sqrt(jnp.where(positive, eigenvalues, 1.0)), 0.0)
    return 2.0 * jnp.asarray(zeta, omega.dtype) * omega


def _unheld(structure: Structure) -> str | None:
    """The message of the first body that the displacements of ``structure`` do not hold (K singular on its free
    dofs: the static correction does not exist), None when they hold every body: `model.contact._unheld` on the dofs
    eliminated by the supports (``DofMap.fixed``), with linear relations their eliminated form as the equations, u_S
    - T_S u_f - B_S u_P = V_S v (`assembly.dofs._Dependent`: the same constraints as C u = v, solved for the slaves),
    so that a body that they hold is held whatever the sparse solver (a singular pivot is not an error for all). The
    beams (and shells, the cells that turn their nodes) are bodies as the solid cells; the reference node of a
    connection has its own rotations."""
    dofmap, topology = structure.dofmap, structure.topology
    dim, width = dofmap.dimension, dofmap.dofs_per_node
    relations, r = None, dofmap._relations
    if r is not None:
        s = r.size
        rows = np.concatenate([np.arange(s), r.rows, r.held_rows])
        cols = np.concatenate([r.slaves, dofmap.free[r.cols], r.held_cols])
        vals = np.concatenate([np.ones(s), -np.asarray(r.vals, np.float64), -np.asarray(r.held_vals, np.float64)])
        relations = sp.csr_matrix((vals, (rows, cols)), shape=(s, dofmap.n_dofs))
    axisymmetric = "axisymmetric" if "axisymmetric" in topology.hypotheses else None
    turning = [b.formulation in ("beam", "shell") for b in topology.discrete]
    bodies = [*topology.connectivities, *(b.connectivity for b, turns in zip(topology.discrete, turning) if turns)]
    if not bodies:                                          # springs, masses and trusses alone: the factorization says
        return None
    fixed = dofmap.fixed.reshape(-1, width)
    beams = others = None
    if width > dim:                     # the nodes of the beams, and those that only a connection turns
        beams, springs = np.zeros(fixed.shape[0], dtype=bool), np.zeros(fixed.shape[0], dtype=bool)
        for b, turns in zip(topology.discrete, turning):
            (beams if turns else springs)[b.connectivity.ravel()] |= structure._width(b) == width
        turned = ~fixed[:, dim:] | topology.prescribed.reshape(-1, width)[:, dim:]
        others = turned.any(axis=1) & ~beams & ~springs
    return _contact._unheld(np.asarray(structure.mesh.nodes)[:, :dim], bodies, fixed, axisymmetric, relations, beams,
                            others)


def _static_residual(factorization, modes, eigenvalues, f):
    """[K^-1 - Phi Lambda^-1 Phi^T] f for f [n_free] or [n_free, k] (the k columns solved together):
    ``factorization`` that of K (`linalg.factorize`), ``modes`` Phi [n_free, n] normalized by the mass,
    ``eigenvalues`` Lambda [n] (all > 0: K invertible). Differentiable in K (the linear equation of the solve), Phi,
    Lambda and f."""
    f = jnp.asarray(f)
    projected = modes.T @ f
    scaled = projected / (eigenvalues if f.ndim == 1 else eigenvalues[:, None])
    return factorization.solve(f) - modes @ scaled


# ------------------------------------------------------------------------------------------ the loads on the modes
class _Loads(eqx.Module):
    """Phi^T f at the values of an instant (the ``model`` of the `_matrices._MatrixModelSystem` of the modes: its
    ``n_dofs`` and ``_load``): ``constant`` Phi^T f_f with the values of the path zero [n], ``columns`` {key: Phi^T
    A_key [n, *shape of the value]} for each value of the path (empty without)."""

    constant: Any
    columns: dict

    @property
    def n_dofs(self) -> int:
        return self.constant.shape[0]

    def _load(self, values):
        return _affine(self.constant, self.columns, values)


class _Residual(eqx.Module):
    """r(t) = [K^-1 - Phi Lambda^-1 Phi^T] f_f(t) (`_static_residual`) at a saved instant t: ``constant`` + ``columns``
    (as `_Loads`, [n_free] and {key: [n_free, *shape]}) at the values of t; or ``table`` [n_t, n_free], r at each
    instant of the path ``time`` (the saves fall on them: the nearest one)."""

    constant: Any = None
    columns: dict | None = None
    table: Any = None
    time: Any = None

    def __call__(self, t, values):
        if self.table is not None:
            return self.table[jnp.argmin(jnp.abs(self.time - t))]
        return _affine(self.constant, self.columns, values)


def _affine(constant, columns: dict, values):
    """constant + sum over the keys of columns[key] times the value of the key in ``values``, flattened."""
    out = constant
    for key, column in columns.items():
        out = out + column.reshape(column.shape[0], -1) @ jnp.ravel(values[key])
    return out


def _loads(structure: Structure, params, steps: dict, time, basis: _Basis, residual: bool, backend) -> tuple:
    """``(_Loads, _Residual or None)`` of the loads of ``structure`` at the values ``params`` and of the path
    ``steps`` ({key: [n_t, ...]}: the values of its loads alone, the moving supports refused before) on the modes
    ``basis`` (see the module); ``residual``: with the static correction, K factorized by ``backend``."""
    zeros = {key: jnp.zeros_like(value[0]) for key, value in steps.items()}

    def load(path_values):                  # f_f [n_free], linear in the values of the loads
        return structure._load({**params, **path_values})

    phi = basis.modes
    if steps:
        f0, pullback = jax.vjp(load, zeros)
        columns, = jax.vmap(pullback)(phi.T)                       # {key: [n, *shape]}: Phi^T A_key
    else:
        f0, columns = load({}), {}
    loads = _Loads(phi.T @ f0, columns)
    if not residual:
        return loads, None
    factorization = _factorize(basis.stiffness, backend, definite=True)

    def corrected(f):
        return _static_residual(factorization, phi, basis.eigenvalues, f)

    if not steps:
        return loads, _Residual(corrected(f0), {})
    flat, unravel = ravel_pytree(zeros)
    if flat.size < time.shape[0]:           # the columns R A_k: fewer than the instants
        units = jnp.eye(flat.size, dtype=flat.dtype)
        A = jax.vmap(lambda e: jax.jvp(load, (zeros,), (unravel(e),))[1])(units)            # [J, n_free]
        r = corrected(jnp.concatenate([f0[:, None], A.T], axis=1))                          # [n_free, 1 + J]
        return loads, _Residual(r[:, 0], jax.vmap(unravel)(r[:, 1:]))
    F = jax.vmap(load)(steps)                                                               # [n_t, n_free]
    return loads, _Residual(table=corrected(F.T).T, time=time)


# -------------------------------------------------------------------------------------- the fields of every dof
class _Nodal(eqx.Module):
    """The nodal state of the modal state y at t (`state`, see the module) and its reactions (`reactions`):
    ``structure`` and ``params`` those of the analysis, ``modes`` Phi [n_free, n], ``lifted`` u_0 [n_nodes, d] (the
    imposed displacements, constant), ``rates`` 2 zeta omega [n] (None without a modal damping ratio), ``residual``
    the `_Residual` (None: ``residual=False``), ``supported`` the bool mask [n_nodes, d] of the dofs whose applied
    forces hold M a + F (the held dofs and those of the linear relations, as
    `_transient_system._StructureSystem._applied`; None: none), ``lumped`` the mass, ``signature`` that of the basis
    (`_signature`: saved with the modal state, for an exact restart)."""

    structure: Any
    params: dict
    modes: Any
    signature: Any
    lifted: Any
    rates: Any
    residual: Any
    supported: Any
    lumped: bool = eqx.field(static=True)

    def _inertia(self, a):
        return self.structure._inertia(self.params, a, lumped=self.lumped)

    def state(self, t, y, system):
        """The nodal `integrators.SecondOrderState` of the modal state y at t (``system`` the system of the modes: the
        values of t)."""
        structure, phi = self.structure, self.modes
        dofmap = structure.dofmap
        values = system._at(t)
        u_f = phi @ y.u
        if self.residual is not None:
            u_f = u_f + self.residual(t, values)
        u = dofmap.expand(u_f) + self.lifted
        v, a = dofmap.expand(phi @ y.v), dofmap.expand(phi @ y.a)
        external = structure._external(values)
        forces = structure._internal_force(self.params, u) - external + \
            structure._damping_force(self.params, v, lumped=self.lumped)
        if self.rates is not None:          # M T Phi (2 zeta omega q'): the damping of the ratio on every dof
            forces = forces + self._inertia(dofmap.expand(phi @ (self.rates * y.v)))
        applied = external
        if self.supported is not None:
            applied = applied + jnp.where(self.supported, self._inertia(a) + forces, 0.0)
        modal = {"q": y.u, "v": y.v, "a": y.a, "forces": y.forces, "applied": y.history["applied"],
                 **self.signature}
        history = {"applied": applied, "energy": y.history["energy"], "modes": modal}
        return SecondOrderState(u, v, a, forces, history, y.counts)

    def reactions(self, y):
        """M a + F on the prescribed dofs of the nodal state y (`model.Structure._reactions`, the supports in a frame
        included), zero elsewhere: those of the full analysis on the fields of the modes."""
        return self.structure._reactions(self._inertia(y.a) + y.forces)


# ---------------------------------------------------------------------------------------- the transient on the modes
def _system(structure: Structure, params, steps: dict, time, basis: _Basis, settings, functions=None
            ) -> _MatrixModelSystem:
    """The system of the transient of ``structure`` on the modes ``basis`` (see the module) at the values ``params``,
    the values of the path ``steps`` on the instants ``time`` (``functions``: those given as functions of time) and
    the `analysis.TransientSettings` ``settings`` (``residual``, ``backend``, ``mass``)."""
    dofmap = structure.dofmap
    n = basis.eigenvalues.shape[0]
    loads, residual = _loads(structure, params, steps, time, basis, settings.residual, settings.backend)
    eye = jnp.eye(n, dtype=basis.modes.dtype)
    free = _MatrixSystem(K=jnp.diag(basis.eigenvalues), M=eye, C=basis.damping, mass=_DenseInverse(eye),
                         load=Partial(_no_load, n), definite=True)
    shape = (dofmap.n_nodes, dofmap.dofs_per_node)
    supported = dofmap.fixed.reshape(shape)
    if dofmap._relations is not None:
        supported = supported | dofmap._related.reshape(shape)
    nodal = _Nodal(structure=structure, params=params, modes=basis.modes, signature=_signature(basis),
                   lifted=structure._lifting(params),
                   rates=_rates(structure, params, basis.eigenvalues), residual=residual,
                   supported=supported if supported.any() else None, lumped=settings.mass == "lumped")
    return _MatrixModelSystem(model=loads, params=params, path=_path(time, steps, functions), free=free,
                              correction=None, damped=basis.damping is not None,
                              loads=None if steps else loads.constant, nodal=nodal)


def _signature(basis: _Basis) -> dict:
    """{"eigenvalues": Lambda [n], "sums": the sums of the columns of Phi [n]}: what tells two bases apart (another
    value, mass, method or sign of a mode changes it), saved with the modal state (`_Nodal.state`)."""
    return {"eigenvalues": basis.eigenvalues, "sums": jnp.sum(basis.modes, axis=0)}


def _exact(start, n: int) -> bool:
    """Whether the `analysis.TransientState` ``start`` holds the modal state of n modes and the signature of its
    basis (``history["modes"]``, `_signature`): a restart that `_initial` takes as it is when that basis is the one of
    the analysis."""
    history = start.history
    if not isinstance(history, Mapping) or not isinstance(history.get("modes"), Mapping):
        return False
    modal = history["modes"]
    return all(np.shape(modal.get(key)) == (n,) for key in ("q", "eigenvalues", "sums"))


def _initial(system: _MatrixModelSystem, basis: _Basis, time, form: str, payload) -> SecondOrderState:
    """The modal state of the start (`analysis.transient._start`'s forms): q0 = Phi^T M u0_f and q0' = Phi^T M v0_f
    (exact for the part of the fields on the modes; the static correction gives the rest of a static start), u0 zero
    at rest, v0 the declared initial velocities at rest and from a static, then the start of a matrix model
    (`_matrices._initial`: a0 from the equation, the applied forces, the energy of the start); a `TransientState`
    that holds a modal state (`_exact`): that state as it is when the signature of its basis is that of ``basis``
    (the same modes bit for bit: an exact restart), else its fields projected, chosen when it runs."""
    nodal = system.nodal
    structure = nodal.structure
    n = basis.eigenvalues.shape[0]
    if form == "state":
        u, v = payload.displacement, payload.velocity
    else:
        u = None if form == "rest" else payload[0]
        v = structure._velocity(nodal.params) if form in ("rest", "static") else payload[1]

    def projected(x, imposed=0.0):
        return basis.modes.T @ (basis.mass @ structure._free(x, imposed))

    if u is None and structure.topology.tangents is None:
        q0 = jnp.zeros(n, basis.modes.dtype)
    else:                                   # at rest with a support in a frame: the node moved along its direction
        q0 = projected(jnp.zeros_like(nodal.lifted) if u is None else u, nodal.lifted)
    start = _matrices._initial(system, time, "data", (q0, projected(v)))
    if form != "state" or not _exact(payload, n):
        return start
    modal = payload.history["modes"]
    history = {"applied": modal["applied"], "energy": payload.history["energy"]}
    restart = SecondOrderState(modal["q"], modal["v"], modal["a"], modal["forces"], history, payload.counts)
    same = jnp.array(True)
    for key, value in _signature(basis).items():
        same = same & jnp.all(modal[key] == value)
    return jax.tree.map(lambda kept, made: jnp.where(same, kept, made), restart, start)
