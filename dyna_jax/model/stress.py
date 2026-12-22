"""Stresses and strains of a displacement field: at the quadrature points, then at the nodes (`StressState`).

    state = structure.stress_state(u)                  # u [n_nodes, d], prescribed dofs included
    state.stress, state.strain                         # [n_nodes, 3, 3], averaged at the nodes
    state.point_stress[0]                              # [n_cells, n_points, 3, 3], first block of cells
    von_mises = elements.materials.von_mises(state.stress)

One rule for every hypothesis (decision ``docs/decisions/2026-11-20-stress-recovery.md``): at each point the
strain is completed to 3x3 and sigma = d psi / d eps, with the law, the parameters, the hypothesis and the mean
dilatation (``integration="bbar"``) that assemble K (`elements.solid.strain_and_stress`). Each cell takes its point
values to its nodes (`elements.ReferenceElement.extrapolation`); the value of a node is the mean over the cells that
touch it. Every tensor of the state is exactly symmetric (`_symmetric`).

The cells of an assignment with a frame (``Setup.assign(material, cells, frame=)``, task T03.4) read their law in its
axes, R per cell or per point (`Structure._frames`): sigma = R sigma_m(R^T eps R) R^T, in the global axes as every
other block. ``Structure.stress_state(u, frame="material")`` gives every tensor in the axes of the material of its
cell instead, R^T eps R and R^T sigma R at the points (the identity for a cell without a frame), then their mean at
the nodes::

    fibres = structure.stress_state(u, frame="material").point_stress[0][..., 0, 0]   # sigma_11 along the fibres

A block of shells (``formulation="shell"``, tasks T04.4 and T04.5) has three layers at each point, bottom, middle and
top along the normal of the cell (`elements.shell.strain_and_stress`): its bending is in the bottom and the top, and the
nodes take the middle one::

    top = elements.materials.von_mises(state.point_stress[b][:, :, 2])        # [n_cells, n_points], block b of shells
"""
from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.elements import beam, shell, solid


class StressState(NamedTuple):
    """The stresses and strains of a displacement field: `Structure.stress_state`.

    Global axes, or those of the material of each cell with ``frame="material"``. In a planar model the index 2 is z, or
    the hoop direction in axisymmetry (where x, y are r, z).

    Attributes
    ----------
    stress : array [n_nodes, 3, 3]
        The Cauchy stress at the nodes: the mean over the cells that touch the node, across parts and materials. A shell
        gives its middle layer.
    strain : array [n_nodes, 3, 3]
        The tensor strain (eps_xy = gamma_xy / 2) at the nodes, by the same mean.
    point_stress : tuple of arrays [n_cells, n_points, 3, 3]
        The stress at the quadrature points, one array per block of cells. A block of shells has an axis of three
        layers, [n_cells, n_points, 3, 3, 3]: bottom, middle and top.
    point_strain : tuple of arrays
        The strain at the quadrature points, in the same shapes.
    resultants : tuple of arrays or None
        The section forces, one entry per block: springs [n_cells, d], trusses [n_cells, 1] (N), beams [n_cells, 2, 6]
        (N, V2, V3, T, M2, M3 at both ends), shells [n_cells, n_points, 8] (N11, N22, N12, M11, M22, M12, Q1, Q2 per
        unit length). None for a block of solids or masses.

    Notes
    -----
    The order of the blocks, the local axes and the signs: ``docs/guide/model.md#stressstate``.
    """

    stress: jax.Array
    strain: jax.Array
    point_stress: tuple
    point_strain: tuple
    resultants: tuple = ()


#: The normal forces of a block of trusses and the section forces of a block of beams, compiled once per shape (as
#: `_points`; task T04.6).
_axial_forces = jax.jit(jax.vmap(beam.axial_force))
_section_forces = jax.jit(jax.vmap(beam.section_forces))


@jax.jit
def _shell_resultants(x, u_e, E, nu, thickness):
    """The stress resultants of a block of shells, [n_cells, n_points, 8] (`elements.shell.resultants`)."""
    return jax.vmap(lambda x, u_e, E, nu, t: shell.resultants(x, u_e, *shell.tangents(E, nu), t))(
        x, u_e, E, nu, thickness)


@jax.jit
def _shell_layers(x, u_e, E, nu, thickness):
    """Strain and stress of the layers of a block of shells, [n_cells, n_points, 3, 3, 3] each
    (`elements.shell.strain_and_stress`)."""
    eps, sigma = jax.vmap(lambda x, u_e, E, nu, t: shell.strain_and_stress(x, u_e, E, nu, thickness=t))(
        x, u_e, E, nu, thickness)
    return _symmetric(eps), _symmetric(sigma)


#: The upper triangle of a 3x3 tensor, its diagonal included (`_symmetric`).
_UPPER = np.triu(np.ones((3, 3), dtype=bool))


def _symmetric(tensors):
    """``tensors`` [..., 3, 3] made exactly symmetric: the lower triangle a copy of the upper one. A strain and a
    stress are symmetric by their formulas, but on the GPU XLA does not compute t_ij and t_ji by the same operations:
    the multiply-adds of the gradient of psi(sym(G)) put sigma_xy and sigma_yx 1 ulp apart, the extrapolation to the
    nodes up to 1.3e-14 relative (task T01.8), and a scene written then read back (`view.write_scene` writes the
    symmetric part) differed from its result."""
    return jnp.where(_UPPER, tensors, jnp.swapaxes(tensors, -1, -2))


def _state(structure, params, u, material=False) -> StressState:
    """`StressState` of the nodal displacements ``u`` [n_nodes, d] (checked by the caller), with the parameters
    ``params`` (the merged named values: `Structure._params`); ``material`` True: the tensors of the continuous cells in
    the axes of their material (R^T t R, `Structure._frames`).

    The work of each block is compiled (`_points`, `_to_nodes`), keyed by the shapes, the law and the hypothesis
    only: called directly, the kernel under ``vmap`` would otherwise compile each of its operations at every new
    block size (seconds for a small model). A new structure of the same shapes reuses the programs, and the
    caches hold neither a structure nor its values. Inside a caller's ``jit``, ``vmap`` or ``grad``, they are traced
    inline as any function."""
    topology = structure.topology
    frames = structure._frames(params)
    blocks = zip(topology.connectivities, structure.geometry, structure._law_values(params), structure._hoops(),
                 structure._means(), topology.laws, topology.hypotheses, frames)
    moved = u[:, :topology.dofmap.dimension]            # the continuous cells: the translations (not the rotations)
    points = [_points(dN_dx, moved[conn], parameters, hoop, mean, law, hypothesis, frame)
              for conn, (dN_dx, _), parameters, hoop, mean, law, hypothesis, frame in blocks]
    if material:
        frames = [frame if frame is None or frame.ndim == 4 else frame[:, None] for frame in frames]   # per point
        points = [(eps, sigma) if frame is None else (_symmetric(solid._turned(eps, frame)),
                                                      _symmetric(solid._turned(sigma, frame)))
                  for (eps, sigma), frame in zip(points, frames)]
    n = len(points)
    points += [_shell_layers(x, u[b.connectivity].reshape(b.cells.shape[0], -1),
                             *structure._line_values(params, b, "E", "nu", "thickness"))
               for b, x in zip(topology.discrete, structure.discrete_nodes) if b.formulation == "shell"]
    strain = tuple(eps for eps, _ in points)
    stress = tuple(sigma for _, sigma in points)
    nodal = _nodal(topology)
    middle = lambda values: values[:n] + tuple(v[:, :, 1] for v in values[n:])           # the shells: the middle layer
    return StressState(nodal(middle(stress)), nodal(middle(strain)), stress, strain, _resultants(structure, params, u))


def _resultants(structure, params, u) -> tuple:
    """`StressState.resultants` of the displacements ``u``: None for each continuous block, then for each discrete block
    None (a point mass), the force of its springs on their first node [n_cells, d], minus the first d rows of K_e u_e
    (the internal force, the force of the node on the spring), the normal force of its trusses [n_cells, 1] or the
    section forces of its beams [n_cells, 2, 6] (`elements.beam`), the resultants of its shells [n_cells, n_points, 8]
    (`elements.shell`)."""
    topology = structure.topology
    if not topology.discrete:
        return ()
    out = [None] * len(structure.geometry)
    for b, K_e, x in zip(topology.discrete, structure._discrete_stiffness(params), structure.discrete_nodes):
        if b.formulation == "truss":
            E, A = structure._line_values(params, b, "E", "area")
            d = topology.dofmap.dimension
            out.append(_axial_forces(x, u[b.connectivity][..., :d], E, A)[:, None])
            continue
        if b.formulation == "beam":
            local, R = structure._beam_local(params, b, x)
            u_e = u[b.connectivity].reshape(b.cells.shape[0], -1)
            out.append(_section_forces(local, R, u_e))
            continue
        if b.formulation == "shell":
            values = structure._line_values(params, b, "E", "nu", "thickness")
            out.append(_shell_resultants(x, u[b.connectivity].reshape(b.cells.shape[0], -1), *values))
            continue
        if b.formulation != "spring":
            out.append(None)
            continue
        w = structure._width(b)
        u_e = u[b.connectivity][..., :w].reshape(b.cells.shape[0], -1)
        out.append(-jnp.einsum("cij,cj->ci", K_e, u_e)[:, :w])
    return tuple(out)


def _nodal(topology):
    """The function of the point values of the blocks, then of the shells (one [n_cells, n_points, ...] each), to their
    mean at the nodes (`_to_nodes`): the extrapolation of each, the weight of each node (1 / its number of cells)."""
    n_nodes = topology.dofmap.n_nodes
    shells = [b for b in topology.discrete if b.formulation == "shell"]
    connectivities = (*topology.connectivities, *(b.connectivity for b in shells))
    if not connectivities:                                             # springs, point masses, trusses, beams only
        return lambda values: jnp.zeros((n_nodes, 3, 3))
    count = np.bincount(np.concatenate([conn.ravel() for conn in connectivities]), minlength=n_nodes)
    weight = jnp.asarray(1.0 / np.maximum(count, 1))
    extrapolations = (*(ref.extrapolation for ref in topology.references),
                      *(shell.REFERENCES[b.cell_type].extrapolation for b in shells))
    return lambda values: _to_nodes(extrapolations, connectivities, values, weight)


@partial(jax.jit, static_argnums=(5, 6))
def _points(dN_dx, u_e, parameters, hoop, mean, law, hypothesis, frame=None):
    """Strain and stress [n_cells, n_points, 3, 3] of a block of cells: `solid.strain_and_stress` of each, with
    ``u_e`` [n_cells, n_nodes, d], ``parameters`` the tuple of those of the law, [n_cells] each (E and nu, or the
    nine of an orthotropic material), ``hoop`` [n_cells, n_points, n_nodes] or None, ``mean`` [n_cells, n_nodes, 3]
    (the mean dilatation) or None, ``frame`` [n_cells, 3, 3] the axes of the material of each cell, [n_cells,
    n_points, 3, 3] of each point, or None (`Structure._frames`, task T03.4)."""
    def kernel(dN_dx, u_e, parameters, hoop, mean, frame):
        return solid.strain_and_stress(dN_dx, u_e, *parameters, density=law, hoop=hoop, hypothesis=hypothesis,
                                       mean=mean, frame=frame)
    eps, sigma = jax.vmap(kernel)(dN_dx, u_e, parameters, hoop, mean, frame)
    return _symmetric(eps), _symmetric(sigma)


@jax.jit
def _to_nodes(extrapolations, connectivities, values, weight):
    """Mean at the nodes of point values (one [n_cells, n_points, 3, 3] per block, symmetric): each cell extrapolates
    them to its nodes, ``segment_sum`` gathers them, ``weight`` [n_nodes] is 1 / (number of cells of the node), 1 at a
    node of no cell (whose sum is zero); the mean made symmetric again (`_symmetric`)."""
    n_nodes = weight.shape[0]
    total = sum(jax.ops.segment_sum(jnp.einsum("aq,cqij->caij", e, v).reshape(-1, 3, 3), conn.ravel(),
                                    num_segments=n_nodes)
                for e, conn, v in zip(extrapolations, connectivities, values))
    return _symmetric(total * weight[:, None, None])
