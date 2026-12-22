"""The reduced model of a structure on a basis: ``reduction.reduce(basis, structure, values=None, *, keep=None)``
(task RB1, decision ``docs/decisions/2026-12-03-reduction-basis.md``)::

    basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)
    reduced = dj.reduction.reduce(basis, structure, keep="TOP")
    result = dj.analysis.static_analysis(reduced, {"touch.friction": 0.4})   # the same entry as a Structure
    result.displacement                     [n_kept, d]: at the kept nodes, reduced.nodes
    result.displacement[reduced.rows("TOP")]          # by region: its rows among them (a node not kept refused)
    motion = dj.analysis.transient_analysis(reduced, None, {"time": t}, result)

**The model**: u = sum_j v_j L_j + B q, B [n_free, m] the basis on the free dofs (`reduction.concatenate_basis`, or any
basis), the imposed displacements by their liftings L outside it (on the prescribed dofs alone) and their load -K_fp L
in the reduced load. What the analyses take is kept, B never: the stiffness K_r = B^T K B, the mass M_r = B^T M B, the
damping C_r = B^T C B (every region of ``Setup.damping`` at the values of the build), the rows of the pairs G B, the
loads B^T F (one column per load value, B^T K L in those of the imposed displacements), the couplings of the
accelerations and velocities of the prescribed dofs B^T M L and B^T C L and the blocks of the liftings L^T K L,
L^T M L and L^T C L (the transient: the motion of the supports and the energy of u = L v + B q), the projections B^T
M V of the initial velocities (one per value of ``Setup.initial_velocity``, a number), and the rows of B at the kept
nodes: the support of the contacts, the nodes of the forces, of the pressures and of the supports driven by a force,
and ``keep=`` (``"all"``: every node). The products by K, M and C go by blocks of columns,
on threads (`reduction._structure.products`).

**K_r** is that of the basis: the identity when it is orthonormal in K (``concatenate_basis(..., orthonormal=K)``: K_r
within `IDENTITY` of I is taken as I, the static then solves q = B^T f plus the contact by Woodbury on the rows of the
pairs), any symmetric positive semi-definite matrix otherwise (orthonormal in M, not orthonormalized, the constraint
modes of a support driven by a force: rigid motions of no stiffness), kept dense; the static then solves the shifted
equation (`analysis._reduced._shifted`), invertible as long as one pair holds what K_r does not.

**The named values**: live and differentiable in the analyses of the reduced model, the loads and the imposed
displacements (numbers: one column each), the friction, the gap, the penalty and the drive of the contacts, the values
of the rigid bodies, the initial velocities (numbers: one projection each); frozen at the reduction, those of the
materials, of the elements declarations, of the damping and of the frames (the axes of a material, task T03.4: K, M
and C, `FROZEN`): an analysis refuses them, reduce
again at those values (the same basis, or one built there). Everything here is on the host, without derivative.

The contacts of a reduced model are those whose relative motion is constant rows of the displacements (small sliding,
linear facets: `model.contact._Pairs.rows`), of method ``"penalty"`` or ``"augmented"``; the others are refused.

Messages (logger ``dyna_jax.reduction.reduced``): INFO, the sizes and the times of the reduction.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class

from dyna_jax.model._regions import _is_region, _node_numbers, regions_of
from dyna_jax.model.structure import Structure
from dyna_jax.reduction import _structure as _on
from collections.abc import Sequence

_log = logging.getLogger(__name__)

#: The declarations whose values enter K, M or C: frozen in a reduced model (an analysis refuses them: reduce again).
FROZEN = ("material", "elements", "damping", "frame")
#: K_r = B^T K B is taken as the identity when it differs from it by at most this (max norm): a basis orthonormalized
#: by K (`reduction.concatenate_basis`), measured within 5.0e-13 on the two blocks of the tests and 4.1e-10 on the
#: pin-disc of case 736 (1379 columns, 03/12: the round-off grows with the conditioning of the Gram matrix of the
#: static modes). Above it K_r is kept dense: the same results (to 5.0e-12 in the tests), a dense K_r of m x m.
IDENTITY = 1e-9


class _Host:
    """The static part of a `ReducedModel`, compared by identity (``jit`` hashes none of its arrays): ``loads`` (the
    keys of the load values, in the columns of ``ReducedModel._loads``), ``lifts`` (those of the imposed
    displacements among them, in the columns of the coupling), ``velocities`` (the keys of the values of the initial
    velocities, in the columns of ``ReducedModel._momenta``), ``nodes`` [n_kept] (the kept nodes, sorted),
    ``kept_dofs`` [n_kept free dofs] (the free indices of the rows of ``ReducedModel._kept``), ``kept_slots`` (their
    positions in the flat [n_kept * d] field of the kept nodes), ``times`` {step: seconds}."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


@register_pytree_node_class
class ReducedModel:
    """The reduced model of a structure on a basis, u = sum_j v_j L_j + B q. Built by `reduce`.

    A JAX pytree: its reduced operators are arrays, its host data static (compared by identity). Pass it as an argument
    of a jitted function: ``jax.vmap(static_analysis, in_axes=(None, 0))(reduced, values)``.

    Attributes
    ----------
    structure : Structure
        The structure it reduces: its contacts, its named values, its dof numbering.
    values : dict
        The named values given to `reduce` (checked, float64), over the declared ones: those of the reduction. An
        analysis of the reduced model takes them, the live ones changed by its own ``values``.
    nodes : int array [n_kept]
        The kept nodes, sorted: the fields of the results of its analyses are given there. `rows` gives the rows of a
        region among them; ``doe.Select(..., structure=reduced)`` reads a field by region.
    n_dofs : int
        The size m of the basis (its columns).
    """

    def __init__(self, structure: Structure, values: dict, mass, damping, stiffness, rows, loads, inertia, damped,
                 kept, momenta, lifted, starts, host: _Host):
        self.structure = structure
        self.values = values
        self._mass, self._damping, self._stiffness, self._rows = mass, damping, stiffness, rows
        self._loads, self._inertia, self._damped, self._kept = loads, inertia, damped, kept
        self._momenta, self._lifted, self._starts = momenta, lifted, starts
        self._host = host

    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the structure, the values and the reduced matrices are the children, the host is static.

        """
        return (self.structure, self.values, self._mass, self._damping, self._stiffness, self._rows, self._loads,
                self._inertia, self._damped, self._kept, self._momenta, self._lifted, self._starts), self._host

    @classmethod
    def tree_unflatten(cls, host: object, children: tuple) -> ReducedModel:
        """Rebuild the reduced model from its static ``host`` and its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        host : object
            The static part, as `tree_flatten` gave it.
        children : tuple
            The arrays, as `tree_flatten` gave them.
        """
        return cls(*children, host)

    @property
    def nodes(self) -> np.ndarray:
        """The nodes of the host model (the coordinates of the mesh)."""
        return self._host.nodes

    @property
    def n_dofs(self) -> int:
        """The number of reduced coordinates: the columns of the basis."""
        return int(self._mass.shape[-1])

    def __repr__(self) -> str:
        stiffness = "I" if self._stiffness is None else "dense"
        return (f"ReducedModel({self.n_dofs} dofs, K_r {stiffness}: {self._rows.shape[0]} rows of pairs, "
                f"{len(self._host.loads)} load values; {self.nodes.size} kept nodes)")

    # -- the rows of the fields of its analyses -------------------------------------------------------------------
    def rows(self, region: str | int | Sequence) -> np.ndarray:
        """Return the rows of the nodes of ``region`` in the fields of the analyses of this model.

        Those fields are at the kept nodes [..., n_kept, d], not in the numbering of the mesh: ``nodes[rows]`` are the
        nodes of ``region``.

        Parameters
        ----------
        region : str, int or list
            A region by the rule of `Setup` (a part path, a node set, a facet set, ``(kind, name)``, a list), its nodes
            sorted; or node numbers of the mesh, in their order. A node the model does not keep raises ``ValueError``;
            keep it with ``reduce(basis, structure, keep=region)``.

        Returns
        -------
        np.ndarray
            int64 [n], static under ``jax.jit``.

        Notes
        -----
        See ``docs/guide/reduction.md#reducedmodelrows``.

        Examples
        --------
        >>> pad = reduced.rows("CONTACTNODE")
        >>> normal_force = result.contact.force[pad, 2].sum()
        """
        return self._rows_of(region, "ReducedModel.rows")

    def _rows_of(self, region, what: str) -> np.ndarray:
        """`rows` with the messages started by ``what``."""
        regions = regions_of(self.structure.mesh, self.structure.tree)
        named = _is_region(region)
        if named:
            nodes = regions.nodes(region, what)
        else:
            nodes = _node_numbers(region, what)            # in their order
            regions.nodes(nodes, what)                     # nodes of the mesh
        kept = self._host.nodes
        rows = np.minimum(np.searchsorted(kept, nodes), max(kept.size - 1, 0))
        found = kept[rows] == nodes if kept.size else np.zeros(nodes.shape, dtype=bool)
        if not found.all():
            missing = nodes[~found]
            label = repr(region) if named else f"node numbers {_listed(nodes)}"
            remedy = repr(region) if named else "<these node numbers>"
            raise ValueError(f"{what}: {missing.size} of the {nodes.size} nodes of {label} are not kept by the reduced "
                             f"model (nodes {_listed(missing)}): its fields are given at its {kept.size} kept nodes "
                             "(reduced.nodes: the support of the contacts, the nodes of the forces and of the "
                             "pressures, and keep=); reduce with dj.reduction.reduce(basis, structure, ..., "
                             f"keep={remedy}) (a list of regions keeps them all)")
        rows = rows.astype(np.int64)
        rows.setflags(write=False)
        return rows

    # -- the values of an analysis --------------------------------------------------------------------------------
    def _merged(self, values, what: str, *, path=None) -> tuple:
        """``(merged, given)``: the declared values, those of the reduction in place, then the given ones (checked by
        the structure), and the given ones; the frozen ones refused (`FROZEN`: reduce again), a load value that is not
        a number refused (one column each). ``path``: `model.Structure._merged`."""
        structure = self.structure
        if isinstance(values, Mapping):
            _refuse_frozen(structure, values, what)
        merged, given = structure._merged(values, what, path=path)
        merged = {**merged, **{key: value for key, value in self.values.items() if key not in given}}
        _numbers(self._host.loads, given, what)
        return merged, given

    def _path(self, path, given, what: str, *, analysis: str = "static") -> dict:
        """The values of a ``path`` (`model.Structure._path`), the frozen ones refused (reduce again), the load values
        a number at each increment."""
        if isinstance(path, Mapping):
            _refuse_frozen(self.structure, path, what)
        steps = self.structure._path(path, given, what, analysis=analysis)
        _numbers(self._host.loads, steps, what, leading=1)
        return steps

    def _load(self, params):
        """B^T f [m] at the values ``params`` (merged): the reduced load of the forces, pressures and gravities and
        of the imposed displacements (B^T K L), linear in their values."""
        if not self._host.loads:
            return jnp.zeros(self.n_dofs)
        return self._loads @ jnp.stack([jnp.asarray(params[key], jnp.float64) for key in self._host.loads])

    def _field(self, q, lifted):
        """The displacements of the kept nodes [n_kept, d] of the reduced coordinates ``q`` [m] and the lifting
        ``lifted`` [n_nodes, d] (the imposed values on the prescribed dofs and, with linear relations, the imposed part
        of their slaves: `model.Structure._lifting`)."""
        host, d = self._host, self.structure.dofmap.dofs_per_node
        flat = jnp.reshape(lifted[host.nodes], (-1,))
        if self.structure.dofmap._relations is not None:     # a slave: its lifting plus T_S B q
            return flat.at[host.kept_slots].add(self._kept @ q).reshape(host.nodes.size, d)
        return flat.at[host.kept_slots].set(self._kept @ q).reshape(host.nodes.size, d)


def _reduced(basis, structure: Structure, values=None, keep=None) -> ReducedModel:
    """`reduction.reduce` of a structure (see the module and `reduction.reduce`)."""
    began = time.perf_counter()
    what = "reduce"
    _on.concrete((basis, values), "reduce: the reduced model of a structure is built on the host from a concrete "
                 "basis and concrete values: call it outside jax.jit, jax.vmap and jax.grad (its analyses are "
                 "differentiable in the live values)")
    _on.check_contacts(structure, what)
    _on.held(structure, what)
    B = np.asarray(basis, dtype=np.float64)
    dofmap = structure.dofmap
    if B.ndim != 2 or B.shape[0] != dofmap.n_free:
        raise ValueError(f"reduce: the basis of a structure is [n_free, m], one column per vector on its "
                         f"{dofmap.n_free} free dofs (those of structure.stiffness()), got {list(B.shape)}")
    params, given = structure._merged(values, what)
    structure._unmodal(params, what, "take a Rayleigh damping (mass=, stiffness=), which the reduced model "
                       "projects (C_r = B^T C B)")
    missing = [m for m in structure.topology.materials if f"{m}.rho" not in params]
    if missing:
        raise ValueError(f"reduce: the materials {missing} have no rho (setup.material(name, ..., rho=...)): the "
                         "reduced model needs the mass of every cell (M_r)")
    loads, lifts = _on.load_keys(structure, params, what)
    velocities = _on.velocity_keys(structure, params)
    nodes, kept_dofs, kept_slots, mixing = _on.kept(structure, keep, what)
    K = structure.stiffness(params).to_scipy().tocsr()
    M = structure.mass(params).to_scipy().tocsr()
    C = structure._damping(params)
    C = None if C is None else C.to_scipy().tocsr()
    F = _on.load_columns(structure, params, loads)
    inertia, damped = _on.couplings(structure, params, lifts, C is not None)
    momenta = _on.momenta(structure, params, velocities)
    lifted = _on.lifted(structure, params, lifts, C is not None)
    starts = _on.starts(structure, params, lifts)
    G = _on.rows(structure).tocsr()
    assembled = time.perf_counter()
    m = B.shape[1]
    stiffness = _on.products(K, B)
    mass = _on.products(M, B)
    damping = None if C is None else _on.products(C, B)
    identity = bool(np.abs(stiffness - np.eye(m)).max(initial=0.0) <= IDENTITY)

    def projected(A):
        return None if A is None else jnp.asarray(B.T @ A)

    kept = B[kept_dofs]
    kept = kept if mixing is None else mixing @ kept
    host = _Host(loads=loads, lifts=lifts, velocities=velocities, nodes=nodes, kept_dofs=kept_dofs,
                 kept_slots=kept_slots)
    reduced = ReducedModel(structure, given, jnp.asarray(mass), None if damping is None else jnp.asarray(damping),
                           None if identity else jnp.asarray(stiffness), jnp.asarray(G @ B), projected(F),
                           projected(inertia), projected(damped), jnp.asarray(kept), projected(momenta),
                           None if lifted is None else tuple(None if a is None else jnp.asarray(a) for a in lifted),
                           projected(starts), host)
    host.times = {"operators": assembled - began, "products": time.perf_counter() - assembled}
    if _log.isEnabledFor(logging.INFO):
        _log.info("reduce: %d dofs on %d free dofs, K_r %s; %d rows of pairs, %d load values, %d kept nodes; the "
                  "operators in %.3g s, the products in %.3g s", m, dofmap.n_free,
                  f"I (within {IDENTITY:g})" if identity else "dense (the basis is not orthonormal in K)",
                  G.shape[0], len(loads), nodes.size, host.times["operators"], host.times["products"])
    return reduced


# ------------------------------------------------------------------------------------------------- the checks
def _refuse_frozen(structure: Structure, given: Mapping, what: str) -> None:
    """Refuse the values of ``given`` that enter K, M or C (`FROZEN`): the reduced model was built with them."""
    declarations = structure.topology.declarations or {}
    for key in given:
        for d in declarations.values():
            if d.kind in FROZEN and any(key == f"{d.name}.{keyword}" for keyword in d.values):
                raise ValueError(f"{what}: {key!r} is a value of the {d.kind} {d.name!r}, which enters K, M or C: "
                                 "frozen in the reduced model, reduced with it; reduce again at that value, "
                                 "dj.reduction.reduce(basis, structure, values) (the same basis, or one built there)")


def _numbers(loads: tuple, given: Mapping, what: str, leading: int = 0) -> None:
    """Refuse a load value of ``given`` that is not a number (``leading`` axes of increments before it)."""
    for key in loads:
        if key in given and jnp.ndim(given[key]) != leading:
            raise ValueError(f"{what}: the load value {key!r} of a reduced model is a number"
                             f"{' at each increment' if leading else ''} (it holds one column of B^T F per load "
                             f"value), got shape {list(jnp.shape(given[key]))}")


def _listed(nodes: np.ndarray, shown: int = 8) -> str:
    """Node numbers for a message: the first ``shown`` of them, and how many more."""
    head = ", ".join(str(int(n)) for n in nodes[:shown])
    return f"[{head}{f', ... {nodes.size - shown} more' if nodes.size > shown else ''}]"
