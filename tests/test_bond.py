"""Surfaces meshed apart and tied (`model.Setup.bond`, task T05.3): the pairing and its equations (`model._bond`), the
assemblies of several bonds, supports and relations at the same nodes, and the analyses on them.

The oracles are independent of the bonds: the same geometry meshed in one piece (shared nodes, no relation), where the
two meshes match; where they do not, `saddle`: the stiffness of the free bodies and the equations written by hand
(tensor products of hat functions on the grid of a face) solved together by Lagrange multipliers (dense least squares,
redundant equations included), which knows neither slaves nor masters; closed forms (a bar, a rigid motion); finite
differences. `saddle` says that the equations are solved, not that they are the right ones (it imposes the same): where
an offset or several masters could lock an interface, the oracle is the one mesh.
"""
import dataclasses
import json
import logging
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

import dyna_jax as dj
from box import box, rectangle, ring, tube
from devices import gpu_equals_cpu
from disc import combine
from dyna_jax.model import _bond
from helpers import STEEL, reduction

BOND, SETUP = "dyna_jax.model._bond", "dyna_jax.model.setup"
CLAMP = dict(x=0.0, y=0.0, z=0.0)


def relative(a, b) -> float:
    """max |a - b| / max |b|."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def matched(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """For each point of ``src``, the index of the point of ``dst`` at the same place (to 1e-9)."""
    index = np.array([int(np.argmin(np.linalg.norm(dst - p, axis=1))) for p in src])
    assert np.abs(dst[index] - src).max() < 1e-9
    return index


def steel(mesh, formulation=None, material=STEEL) -> dj.model.Setup:
    """A setup of ``mesh`` in one material (``formulation``: that of its planar cells)."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", **material)
    if formulation is not None:
        setup.elements("plane", formulation=formulation)
    return setup


def static(setup, values=None):
    return dj.analysis.static_analysis(setup.build() if isinstance(setup, dj.model.Setup) else setup, values)


def frequencies(structure, n: int):
    return dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), n).frequencies


def two_blocks(cells_a=(2, 2, 2), cells_b=(3, 3, 3), *, degree=1, gap=0.0, size=(1.0, 1.0, 1.0), material=STEEL,
               components=None, cell_type="hex8") -> dj.model.Setup:
    """Two blocks end to end along x ("a" from x = 0, "b" after it, ``gap`` apart), the face "b.x0" bonded ("glue") to
    "a.x1"; nothing else declared but the material."""
    a = box(*cells_a, *size, cell_type=cell_type).with_degree(degree)
    b = box(*cells_b, *size, origin=(size[0] + gap, 0.0, 0.0), cell_type=cell_type).with_degree(degree)
    setup = steel(combine({"a": a, "b": b}), material=material)
    setup.bond("glue", slave="b.x0", master="a.x1", components=components)
    return setup


# --------------------------------------------------------------------------- the oracle: bodies, equations, multipliers
def hats(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The hat functions [len(x), len(grid)] of the 1D ``grid`` at the points ``x``."""
    return np.stack([np.interp(x, grid, np.eye(grid.size)[k]) for k in range(grid.size)], axis=1)


def joined(mesh, slave, master, components="xyz") -> np.ndarray:
    """The equations u_s - sum_a N_a u_a = 0 [m, n_dofs] of the nodes ``slave`` on a face of a box, the nodes
    ``master`` of a tensor grid in a plane: N the products of the hat functions of its two axes."""
    nodes, d = mesh.nodes[:, :len("xyz")], 3
    axes = np.flatnonzero(np.ptp(nodes[master], axis=0) > 0.0)
    grids = [np.unique(np.round(nodes[master][:, c], 12)) for c in axes]
    weights = [hats(nodes[slave][:, c], grid) for c, grid in zip(axes, grids)]
    place = [np.argmin(np.abs(nodes[master][:, c][:, None] - grid), axis=1) for c, grid in zip(axes, grids)]
    N = np.prod([w[:, k] for w, k in zip(weights, place)], axis=0)                            # [slave, master]
    rows = []
    for c in map("xyz".index, components):
        C = np.zeros((len(slave), d * nodes.shape[0]))
        C[np.arange(len(slave)), d * np.asarray(slave) + c] = 1.0
        C[:, d * np.asarray(master) + c] -= N
        rows.append(C)
    return np.concatenate(rows)


def saddle(mesh, equations: list, supports: list, force: np.ndarray) -> np.ndarray:
    """The displacement [n_nodes, 3] of the free bodies of ``mesh`` under ``force`` [n_nodes, 3], the ``equations`` (a
    list of C or (C, g): C u = g) and the ``supports`` [(nodes, "xyz", value)] imposed by multipliers."""
    n = mesh.nodes.size
    K = steel(mesh).build().stiffness().to_scipy().toarray()
    rows = [e if isinstance(e, tuple) else (e, np.zeros(e.shape[0])) for e in equations]
    for nodes, components, value in supports:
        dofs = (3 * np.asarray(nodes)[:, None] + ["xyz".index(c) for c in components]).ravel()
        rows.append((np.eye(n)[dofs], np.full(dofs.size, value)))
    C, g = np.concatenate([c for c, _ in rows]), np.concatenate([v for _, v in rows])
    k = np.abs(K).max()
    A = np.block([[K / k, C.T], [C, np.zeros((C.shape[0],) * 2)]])
    u, *_ = scipy.linalg.lstsq(A, np.concatenate([force.ravel() / k, g]), cond=1e-13)
    residual = A @ u - np.concatenate([force.ravel() / k, g])
    assert np.abs(residual).max() < 1e-10 * max(np.abs(g).max(initial=0.0), np.abs(force).max() / k)
    return u[:n].reshape(-1, 3)


def on(mesh, nodes, **components) -> np.ndarray:
    """A force on each of the ``nodes`` [n_nodes, 3]."""
    out = np.zeros(mesh.nodes.shape)
    for c, value in components.items():
        out[mesh.node_sets[nodes], "xyz".index(c)] = value
    return out


# ------------------------------------------------------------------------------------------- matching meshes
@pytest.mark.parametrize("kind", ["hex8", "hex20", "tet4", "tet10", "quad4", "quad8", "axisymmetric"])
def test_matching_meshes_equal_the_mesh_of_shared_nodes(kind):
    """Two blocks whose interface nodes coincide, bonded, against one block of shared nodes, clamped, pulled and bent:
    displacements (measured 1e-13 at most, hex20 and quad8), reactions (8e-14) and five frequencies (3e-15) to 1e-12
    relative."""
    degree = 2 if kind in ("hex20", "tet10", "quad8") else 1
    if kind in ("quad4", "quad8", "axisymmetric"):
        bodies = [rectangle(2, 2, origin=(1.0, 0.0)), rectangle(2, 2, origin=(2.0, 0.0))]
        one, clamp = rectangle(4, 2, 2.0, 1.0, origin=(1.0, 0.0)), dict(x=0.0, y=0.0)
        formulation = "axisymmetric" if kind == "axisymmetric" else "plane_strain"
    else:
        cells = "tet4" if kind.startswith("tet") else "hex8"
        bodies = [box(2, 2, 2, cell_type=cells), box(2, 2, 2, origin=(1.0, 0.0, 0.0), cell_type=cells)]
        one, formulation, clamp = box(4, 2, 2, 2.0, cell_type=cells), None, CLAMP
    mesh = combine(dict(zip("ab", (b.with_degree(degree) for b in bodies))))
    bonded, conformal = steel(mesh, formulation), steel(one.with_degree(degree), formulation)
    bonded.bond("glue", slave="b.x0", master="a.x1")
    for setup, start, end in ((bonded, "a.x0", "b.x1"), (conformal, "x0", "x1")):
        setup.displacement("clamp", nodes=start, **clamp)
        setup.force("pull", nodes=end, x=1000.0, y=-400.0)
    bonded, conformal = bonded.build(), conformal.build()
    index = matched(mesh.nodes, conformal.mesh.nodes)
    assert bonded.dofmap.n_free == conformal.dofmap.n_free
    ours, theirs = static(bonded), static(conformal)
    assert relative(ours.displacement, np.asarray(theirs.displacement)[index]) < 1e-12
    assert relative(ours.reactions, np.asarray(theirs.reactions)[index]) < 1e-12
    assert relative(frequencies(bonded, 5), frequencies(conformal, 5)) < 1e-12


# ------------------------------------------------------------------------------------------- rigid motions, offsets
def rigid_motions(nodes: np.ndarray) -> np.ndarray:
    """The six rigid motions [n_nodes, 3, 6] at the first order in the rotations."""
    e = np.eye(3)
    return np.stack([np.broadcast_to(v, nodes.shape) for v in e] + [np.cross(v, nodes) for v in e], axis=-1)


def curved_shells():
    """Two quarters of concentric thick tubes, the outer surface of "in" (6 cells along the arc, quad4 facets, the
    master) facing the inner surface of "out" (8 cells): the facets of one are up to 0.01 off the nodes of the other."""
    inner, outer = tube(1, 6, 2, 0.8, 1.0, 1.0), tube(1, 8, 3, 1.0, 1.2, 1.0)
    setup = steel(combine({"in": inner, "out": outer}))
    setup.bond("glue", slave="out.inner", master="in.outer")
    return setup


@pytest.mark.parametrize("case", ["flat", "apart", "hex20 apart", "curved"])
def test_the_bonded_bodies_have_six_rigid_motions(case):
    """Two blocks whose meshes do not match, bonded, without support (their faces in contact, or 0.1 apart: a fifth of a
    cell; or two curved surfaces meshed apart, up to 0.009 apart): T^T K T has six zero eigenvalues (below 1e-12 of its
    largest entry, measured 1.1e-15) and no seventh (above 1e-3, measured 3.6e-3); the six rigid motions satisfy the
    equations (1e-12, measured 2e-16) and have no force (1e-12, measured 2e-15). Without the rotation term of the
    offset (theta x e), "curved" has three zeros alone, then 2e-7 to 3e-6."""
    setup = {"flat": lambda: two_blocks(), "apart": lambda: two_blocks(gap=0.1),
             "hex20 apart": lambda: two_blocks((1, 1, 1), (2, 2, 1), degree=2, gap=0.1),
             "curved": curved_shells}[case]()
    structure = setup.build()
    K = structure.stiffness().to_scipy().toarray()
    values = np.linalg.eigvalsh(K) / np.abs(K).max()
    assert np.abs(values[:6]).max() < 1e-12
    assert values[6] > 1e-3
    motions = rigid_motions(structure.mesh.nodes)
    free = structure.dofmap.free
    followed = np.stack([np.asarray(structure.dofmap.expand(motions[..., k].ravel()[free])) for k in range(6)], -1)
    assert relative(followed, motions) < 1e-12
    assert np.abs(K @ motions.reshape(-1, 6)[free]).max() < 1e-12 * np.abs(K).max()


def test_the_forces_and_the_moments_cross_an_offset():
    """A block 0.1 apart from the one that holds it, loaded by a force and a torque on its far face: the reactions of
    the clamp balance the forces and the moments to 1e-10 of the sum of the loads (measured 3e-13; the relations
    without the rotation of the offset would lose the moment F x e, 0.1 of F)."""
    setup = two_blocks(gap=0.1)
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    mesh = setup.mesh
    twist = 1000.0 * np.cross([1.0, 0.0, 0.0], mesh.nodes - [0.0, 0.5, 0.5])
    setup.force("push", nodes="b.x1", y=700.0, z=-300.0)
    setup.force("twist", nodes="b.x1", y=twist[:, 1], z=twist[:, 2])
    applied = on(mesh, "b.x1", y=700.0, z=-300.0)
    applied[mesh.node_sets["b.x1"]] += twist[mesh.node_sets["b.x1"]]
    total = applied + np.asarray(static(setup).reactions)
    assert np.abs(total.sum(axis=0)).max() < 1e-10 * np.abs(applied).sum()
    assert np.abs(np.cross(mesh.nodes, total).sum(axis=0)).max() < 1e-10 * np.abs(applied).sum()


def slab(gap: float):
    """``(setup, its end)``: two blocks of 2 x 2 x 4 cells (1 x 1 x 4) side by side along x, ``gap`` apart, bonded on
    x = 1, both clamped on z = 0 (a support that crosses the bond) and pushed along x at z = 4."""
    sides = [box(2, 2, 4, 1.0, 1.0, 4.0, origin=(x, 0.0, 0.0)) for x in (0.0, 1.0 + gap)]
    setup = steel(combine(dict(zip("ab", sides))))
    setup.bond("glue", slave="b.x0", master="a.x1")
    setup.displacement("clamp", nodes=["a.z0", "b.z0"], **CLAMP)
    setup.force("tip", nodes=["a.z1", "b.z1"], x=-1000.0, total=True)
    return setup, "a.z1"


def ring_of_four(gap: float):
    """``(setup, its end)``: `four_blocks`, ``gap`` apart along x and y, the cycle of bonds on their common edge."""
    origins = {"a": (0.0, 0.0), "b": (1.0 + gap, 0.0), "c": (0.0, 1.0 + gap), "d": (1.0 + gap, 1.0 + gap)}
    setup = steel(combine({name: box(2, 2, 2, origin=(*o, 0.0)) for name, o in origins.items()}))
    for k, (slave, master) in enumerate([("b.x0", "a.x1"), ("d.x0", "c.x1"), ("c.y0", "a.y1"), ("d.y0", "b.y1")]):
        setup.bond(f"glue{k}", slave=slave, master=master)
    setup.displacement("clamp", nodes=["a.x0", "c.x0"], **CLAMP)
    setup.force("pull", nodes="b.x1", x=1000.0, z=300.0)
    return setup, "b.x1"


@pytest.mark.parametrize("model, errors", [(slab, (4e-3, 2e-2)), (ring_of_four, (3e-3, 2e-2))])
def test_an_offset_does_not_lock_an_interface_held_twice(model, errors):
    """The interface of a model clamped across its bond, and the edge of four blocks whose bonds close a cycle, the
    surfaces 2e-3 and 1e-2 apart (4e-3 and 2e-2 of a cell): the mean displacement of the end, against the same without
    offset (one mesh of shared nodes: `test_bonds_around_an_edge_equal_the_mesh_of_shared_nodes`), is off in proportion
    to the offset (the bending stiffness of the parted halves): measured 2.2e-3 and 1.1e-2 (slab), 1.8e-3 and 8.9e-3
    (cycle), required below ``errors``; the number of unknowns is the same. When the equations that the supports and
    the cycle imply at zero offset were imposed with their rotation, the slab was 18 % and 19 % too stiff. And the
    assembly without support keeps six motions without energy: below 1e-12 of the largest entry (measured 9e-16), the
    seventh above 1e-4 (measured 4.3e-3 and 1.3e-2)."""
    setup, end = model(0.0)
    flat = setup.build()
    reference = np.asarray(static(flat).displacement)[setup.mesh.node_sets[end]].mean(axis=0)
    for gap, error in zip((2e-3, 1e-2), errors):
        setup, _ = model(gap)
        structure = setup.build()
        assert structure.dofmap.n_free == flat.dofmap.n_free
        u = np.asarray(static(structure).displacement)[setup.mesh.node_sets[end]].mean(axis=0)
        assert relative(u, reference) < error
    free = steel(setup.mesh)
    for d in setup._declarations.values():
        if d.kind == "bond":
            free.bond(d.name, **d.given)
    K = free.build().stiffness().to_scipy().toarray()
    values = np.linalg.eigvalsh(K) / np.abs(K).max()
    assert np.abs(values[:6]).max() < 1e-12 < 1e-4 < values[6]


def half_tubes(cells, one=False):
    """The mean deflection of the end of a half tube (radii 0.8 and 1.2, length 2) clamped on z = 0, under an inner
    pressure and a force, in two concentric halves of ``cells`` along the arc bonded on r = 1 (the clamp crosses the
    bond), or in one mesh."""
    if one:
        mesh, parts = tube(4, cells[1], 4, 0.8, 1.2, 2.0, np.pi), ("",)
    else:
        mesh = combine({"in": tube(2, cells[0], 4, 0.8, 1.0, 2.0, np.pi), "out": tube(2, cells[1], 4, 1.0, 1.2, 2.0,
                                                                                      np.pi)})
        parts = ("in.", "out.")
    setup = steel(mesh)
    if not one:
        setup.bond("glue", slave="out.inner", master="in.outer")
    setup.displacement("clamp", nodes=[p + "z0" for p in parts], **CLAMP)
    setup.displacement("plane", nodes=[p + e for p in parts for e in ("start", "end")], y=0.0)
    setup.pressure("inside", facets=parts[0] + "inner", p=1e6)
    setup.force("tip", nodes=parts[-1] + "z1", x=-1e5, total=True)
    return np.asarray(static(setup).displacement)[mesh.node_sets[parts[-1] + "z1"], 0].mean()


def test_a_curved_interface_clamped_across_the_bond():
    """Half tubes of 6 and 8 cells along the arc, whose nodes are up to 0.077 of a facet off the other surface: the
    deflection against one mesh of 8 cells, 2.2e-2 too small (measured; 1.0e-2 with nodes that do not turn with the
    facet, but then the rigid motions have an energy), required below 3e-2. It was 14.7 % too small when the clamped
    slave nodes held the slope of the first row of facets of the master."""
    assert relative(half_tubes((6, 8)), half_tubes((6, 8), one=True)) < 3e-2


def twisted_rings(cells, radial, one=False):
    """The rotation of the outer circle of a ring (radii 0.2 and 1, height 0.4) clamped on z = 0 and twisted at its top,
    in two halves of ``cells`` along the circle bonded on z = 0.2, or in one mesh: ``(displacement, structure)``."""
    if one:
        setup, low, high = steel(ring(radial[1], cells[1], 4, 0.2, 1.0, 0.4)), "z0", "z1"
    else:
        mesh = combine({name: ring(radial[k], cells[k], 2, 0.2, 1.0, 0.2) for k, name in enumerate("ab")})
        nodes = np.array(mesh.nodes)
        nodes[mesh.node_sets["b"], 2] += 0.2
        setup, low, high = steel(dj.model.Mesh(nodes, mesh.cells, mesh.node_sets)), "a.z0", "b.z1"
        setup.bond("glue", slave="b.z0", master="a.z1")
    setup.displacement("clamp", nodes=low, **CLAMP)
    nodes, top = setup.mesh.nodes, setup.mesh.node_sets[high]
    along = np.cross([0.0, 0.0, 1.0], nodes)
    setup.force("twist", nodes=high, x=100.0 * along[:, 0], y=100.0 * along[:, 1])
    structure = setup.build()
    outer = top[np.linalg.norm(nodes[top, :2], axis=1) > 0.99]
    return np.sum(np.asarray(static(structure).displacement)[outer] * along[outer], axis=1).mean(), structure


@pytest.mark.parametrize("cells, radial, error", [((24, 32), (4, 5), 2e-2), ((48, 64), (8, 10), 5e-3)])
def test_the_edge_of_a_circle_meshed_twice_is_tied(cells, radial, error, caplog):
    """Two rings of the same radii whose circles have other numbers of cells: most nodes of the outer circle of one are
    outside the polygon of the other (by 8.6e-3 and 2.1e-3, 3 % and 2 % of the facets), and tied to its edge. The
    twist against one mesh: 1.2e-2 and 3e-3 (measured), required below ``error``; no node is free, nothing is said at
    WARNING level. They were left free: 1.7e-1 and 3.6e-2."""
    with caplog.at_level(logging.INFO, BOND):
        ours, structure = twisted_rings(cells, radial)
    bond = structure.topology.bonds[0]
    assert bond.beyond.size == 0 and (bond.over > 0.0).sum() == 3 * cells[0] // 3
    assert [r.levelname for r in caplog.records] == ["INFO"]
    assert f"{cells[0]} of them beyond its edges by" in caplog.text
    assert relative(ours, twisted_rings(cells, radial, one=True)[0]) < error


# ------------------------------------------------------------------------------------------- meshes that do not match
def bar(cells_a, cells_b, degree=1):
    """The bar of two blocks of section 1 x 1 (nu = 0) held on x = 0 and pulled by 1 kN on x = 2, a uniform traction."""
    setup = two_blocks(cells_a, cells_b, degree=degree, material={**STEEL, "nu": 0.0})
    setup.displacement("hold", nodes="a.x0", x=0.0)
    corner = matched(np.asarray([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), setup.mesh.nodes)
    setup.displacement("pin", nodes=corner[:1], y=0.0, z=0.0)
    setup.displacement("turn", nodes=corner[1:], z=0.0)
    setup.pressure("pull", facets="b.x1", p=-1000.0)
    return setup


@pytest.mark.parametrize("degree", [1, 2])
def test_a_traction_across_meshes_that_do_not_match(degree):
    """A bar of two blocks (2 x 2 cells against 3 x 3 on the interface; nu = 0) pulled uniformly: the mean displacement
    of its end against F L / (E A), off by the transfer of the forces node to surface (the stress is not uniform at the
    interface): measured 3.8e-3 (hex8) and 2.0e-3 (hex20), required below twice that; with the cells halved 1.4e-3 and
    6.5e-4 (below half). With matching meshes 1e-11 (measured 2e-16 and 1.6e-12). The finer mesh on the master side
    gives 2.5e-2 (hex8): six times more."""
    exact = 1000.0 * 2.0 / STEEL["E"]

    def error(cells_a, cells_b):
        setup = bar(cells_a, cells_b, degree)
        u = np.asarray(static(setup).displacement)[setup.mesh.node_sets["b.x1"], 0]
        return abs(u.mean() / exact - 1.0)

    assert error((2, 2, 2), (2, 2, 2)) < 1e-11
    coarse = error((2, 2, 2), (3, 3, 3))
    assert coarse < {1: 7.6e-3, 2: 4e-3}[degree]
    assert error((2, 4, 4), (3, 6, 6)) < coarse / 2.0
    if degree == 1:
        assert error((3, 3, 3), (2, 2, 2)) > 4.0 * coarse


def cantilever():
    """``(bonded, fine)``: a cantilever 4 x 1 x 1 of two halves, 4 x 2 x 2 hex20 (held) and 6 x 3 x 3 (the slave),
    bonded at mid length; the same in one mesh of 12 x 3 x 3. "tip" 1 kN along -z."""
    half = two_blocks((4, 2, 2), (6, 3, 3), degree=2, size=(2.0, 1.0, 1.0))
    half.displacement("clamp", nodes="a.x0", **CLAMP)
    half.force("tip", nodes="b.x1", z=-1000.0, total=True)
    fine = steel(box(12, 3, 3, 4.0).with_degree(2))
    fine.displacement("clamp", nodes="x0", **CLAMP)
    fine.force("tip", nodes="x1", z=-1000.0, total=True)
    return half, fine


def test_a_bonded_cantilever_equals_the_one_piece_one():
    """The deflection of the tip (measured 4.0e-3 relative) and the first frequency (2.9e-3) of a cantilever of two
    halves meshed apart against one fine mesh: below 1e-2 (the coarser half at the clamp included)."""
    bonded, fine = (s.build() for s in cantilever())
    tips = [np.asarray(static(s).displacement)[s.mesh.node_sets[end], 2].mean()
            for s, end in ((bonded, "b.x1"), (fine, "x1"))]
    assert relative(*tips) < 1e-2
    assert relative(frequencies(bonded, 1), frequencies(fine, 1)) < 1e-2


def test_the_weights_are_those_of_the_shape_functions():
    """The bonded blocks of 2 x 2 and 3 x 3 cells against the equations written by hand and imposed by multipliers
    (`saddle`): displacements to 1e-9 (measured 1e-13)."""
    setup = two_blocks()
    mesh, sets = setup.mesh, setup.mesh.node_sets
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    setup.force("pull", nodes="b.x1", x=1000.0, y=-400.0)
    u = saddle(mesh, [joined(mesh, sets["b.x0"], sets["a.x1"])], [(sets["a.x0"], "xyz", 0.0)],
               on(mesh, "b.x1", x=1000.0, y=-400.0))
    assert relative(static(setup).displacement, u) < 1e-9


def pressed_tube(bonded: bool, n: int):
    """A quarter of a thick tube (radii 0.8 and 1.2, plane strain) under an inner pressure of 1 MPa, held by its two
    planes of symmetry: two concentric halves meshed apart (6 n cells along the arc against 8 n) and bonded on r = 1,
    or one mesh of 8 n cells. ``(setup, the radial displacements, those of Lame)``."""
    if bonded:
        mesh = combine({"in": tube(n, 6 * n, 1, 0.8, 1.0, 0.2), "out": tube(n, 8 * n, 2, 1.0, 1.2, 0.2)})
        parts = ("in.", "out.")
    else:
        mesh, parts = tube(2 * n, 8 * n, 1, 0.8, 1.2, 0.2), ("",)
    setup = steel(mesh)
    if bonded:
        setup.bond("glue", slave="out.inner", master="in.outer")
    for name, ends, component in (("y", ("start",), "y"), ("x", ("end",), "x"), ("z", ("z0", "z1"), "z")):
        setup.displacement(name, nodes=[p + end for p in parts for end in ends], **{component: 0.0})
    setup.pressure("inside", facets=parts[0] + "inner", p=1e6)
    r = np.linalg.norm(mesh.nodes[:, :2], axis=1)
    u = np.asarray(static(setup).displacement)
    E, nu = STEEL["E"], STEEL["nu"]
    lame = (1 + nu) / E * 1e6 * 0.8**2 / (1.2**2 - 0.8**2) * ((1 - 2 * nu) * r + 1.2**2 / r)
    return np.sum(u[:, :2] * mesh.nodes[:, :2], axis=1) / r, lame


def test_a_curved_interface_meshed_twice_and_planes_of_symmetry():
    """A thick tube of two halves whose curved interface is meshed apart (the nodes of one up to 2e-3 off the facets of
    the other), its planes of symmetry across the bond (slave nodes prescribed with their masters): the radial
    displacements against Lame's, 4.7e-3 of the largest (one mesh of the same cells: 3.4e-3), required below 6e-3, and
    3.5 times less than with cells twice as large (1.7e-2)."""
    coarse, fine, one = (relative(*pressed_tube(*case)) for case in ((True, 1), (True, 2), (False, 2)))
    assert fine < 6e-3 and fine < 1.5 * one
    assert fine < coarse / 3.0


def test_one_component_slides_along_the_others():
    """``components="z"``: a block on another (along z) tied along z alone, pushed along x and z: against the equations
    of z alone by `saddle` (1e-9, measured 4e-15); u_z is continuous at the interface (1e-12 of the largest
    displacement) and u_x is not."""
    a, b = box(2, 2, 1), box(3, 3, 2, origin=(0.0, 0.0, 1.0))
    mesh = combine({"a": a, "b": b})
    sets = mesh.node_sets
    setup = steel(mesh)
    setup.bond("slide", slave="b.z0", master="a.z1", components="z")
    setup.displacement("clamp", nodes="a.z0", **CLAMP)
    setup.displacement("guide", nodes="b.x0", x=0.0)
    setup.displacement("wall", nodes="b.y0", y=0.0)
    setup.force("push", nodes="b.z1", x=1000.0, z=-500.0)
    u = np.asarray(static(setup).displacement)
    C = joined(mesh, sets["b.z0"], sets["a.z1"], "z")
    expected = saddle(mesh, [C], [(sets["a.z0"], "xyz", 0.0), (sets["b.x0"], "x", 0.0), (sets["b.y0"], "y", 0.0)],
                      on(mesh, "b.z1", x=1000.0, z=-500.0))
    assert relative(u, expected) < 1e-9
    assert np.abs(C @ u.ravel()).max() < 1e-12 * np.abs(u).max()
    assert np.abs(joined(mesh, sets["b.z0"], sets["a.z1"], "x") @ u.ravel()).max() > 1e-2 * np.abs(u).max()


# ------------------------------------------------------------------------------ several relations at the same nodes
def test_a_prescribed_slave_pulls_its_master():
    """The slave face "b.x0" imposed at u_x = 1e-5 by a displacement, its nodes tied to a free master: the master
    follows (the equations hold too, `saddle`: 1e-9, measured 4e-14), at the same 1e-5 on each of its nodes, for another
    value too."""
    setup = two_blocks((2, 2, 2), (3, 3, 3))
    mesh, sets = setup.mesh, setup.mesh.node_sets
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    setup.displacement("move", nodes="b.x0", x=1e-5)
    setup.force("pull", nodes="b.x1", x=1000.0, y=-400.0)
    u = np.asarray(static(setup).displacement)
    assert np.abs(u[sets["b.x0"], 0] - 1e-5).max() < 1e-20
    expected = saddle(mesh, [joined(mesh, sets["b.x0"], sets["a.x1"])],
                      [(sets["a.x0"], "xyz", 0.0), (sets["b.x0"], "x", 1e-5)], on(mesh, "b.x1", x=1000.0, y=-400.0))
    assert relative(u, expected) < 1e-9
    assert np.abs(u[sets["a.x1"], 0] - 1e-5).max() < 1e-17                        # no node of the master is left free
    moved = static(setup, {"move.x": 2e-5}).displacement
    assert np.abs(np.asarray(moved)[sets["a.x1"], 0] - 2e-5).max() < 1e-17


def four_blocks(order=(0, 1, 2, 3), swapped=()):
    """Four blocks of 2 x 2 x 2 cells around an edge along z, their faces in pairs bonded by four bonds, which close a
    cycle, declared in the ``order`` given, the slave and the master of those ``swapped`` exchanged; and the one mesh
    of 4 x 4 x 2 cells: ``(bonded, conformal, node map)``."""
    origins = {"a": (0.0, 0.0), "b": (1.0, 0.0), "c": (0.0, 1.0), "d": (1.0, 1.0)}
    mesh = combine({name: box(2, 2, 2, origin=(*o, 0.0)) for name, o in origins.items()})
    bonded, conformal = steel(mesh), steel(box(4, 4, 2, 2.0, 2.0, 1.0))
    pairs = [("b.x0", "a.x1"), ("d.x0", "c.x1"), ("c.y0", "a.y1"), ("d.y0", "b.y1")]
    for k in order:
        slave, master = pairs[k][::-1] if k in swapped else pairs[k]
        bonded.bond(f"glue{k}", slave=slave, master=master)
    bonded.displacement("clamp", nodes=["a.x0", "c.x0"], **CLAMP)
    conformal.displacement("clamp", nodes="x0", **CLAMP)
    bonded.force("pull", nodes="b.x1", x=1000.0, z=300.0)
    nodes = conformal.mesh.nodes
    conformal.force("pull", nodes=np.flatnonzero((nodes[:, 0] == 2.0) & (nodes[:, 1] <= 1.0)), x=1000.0, z=300.0)
    return bonded, conformal, matched(mesh.nodes, nodes)


@pytest.mark.parametrize("order, swapped", [((0, 1, 2, 3), ()), ((3, 1, 0, 2), (1, 2)), ((2, 3, 1, 0), (0, 1, 2, 3))])
def test_bonds_around_an_edge_equal_the_mesh_of_shared_nodes(order, swapped):
    """Four blocks around an edge, whose four bonds tie the nodes of the edge in a cycle (one equation in four implied
    by the others, some nodes slaves of two bonds), in three orders of declaration and of slave and master: as one mesh
    of shared nodes to 1e-12 (measured 6e-15), with the same number of unknowns."""
    bonded, conformal, index = four_blocks(order, swapped)
    bonded, conformal = bonded.build(), conformal.build()
    assert bonded.dofmap.n_free == conformal.dofmap.n_free
    assert relative(static(bonded).displacement, np.asarray(static(conformal).displacement)[index]) < 1e-12


def plinth(cells_left=2, cells_right=2, cells_top=3, order=(0, 1), one=False):
    """A block "top" 2 x 1 x 1 on two blocks side by side, "left" and "right", its lower face tied to both upper ones,
    by two bonds in the ``order`` given (the nodes of the line x = 1 are slaves of both), or ``one`` bond for the two;
    ``cells_*`` the cells along y, which set the nodes of the line."""
    mesh = combine({"left": box(2, cells_left, 1), "right": box(2, cells_right, 1, origin=(1.0, 0.0, 0.0)),
                    "top": box(6, cells_top, 1, 2.0, 1.0, 1.0, origin=(0.0, 0.0, 1.0))})
    setup = steel(mesh)
    if one:
        setup.bond("both", slave="top.z0", master=["left.z1", "right.z1"])
    else:
        for k in order:
            setup.bond(("glue_left", "glue_right")[k], slave="top.z0", master=("left.z1", "right.z1")[k])
    setup.displacement("clamp", nodes="left.z0", **CLAMP)
    setup.force("pull", nodes="right.x1", x=1000.0, z=-300.0)
    return setup


@pytest.mark.parametrize("cells", [(2, 2, 3), (2, 2, 1), (3, 3, 2)])
def test_a_node_tied_by_two_bonds_follows_both(cells, caplog):
    """A block over two others, bonded to each: a node of the line where the two meet follows both, which ties them to
    each other along it. Against the equations of both bonds imposed together (`saddle`, 1e-9, measured 2e-13), in the
    two orders of declaration (bit for bit); and its message at INFO level."""
    setup = plinth(*cells)
    mesh, sets = setup.mesh, setup.mesh.node_sets
    top, x = sets["top.z0"], mesh.nodes[sets["top.z0"], 0]
    C = [joined(mesh, top[x <= 1.0 + 1e-9], sets["left.z1"]), joined(mesh, top[x >= 1.0 - 1e-9], sets["right.z1"])]
    expected = saddle(mesh, C, [(sets["left.z0"], "xyz", 0.0)], on(mesh, "right.x1", x=1000.0, z=-300.0))
    with caplog.at_level(logging.INFO, BOND):
        ours = [np.asarray(static(plinth(*cells, order=order)).displacement) for order in ((0, 1), (1, 0))]
    assert relative(ours[0], expected) < 1e-9
    np.testing.assert_array_equal(ours[1], ours[0])
    assert any("'glue_left'" in m and "'glue_right'" in m and "fall on the masters: " in m for m in caplog.messages)


def test_masters_of_other_meshes_would_lock_their_edge():
    """The same with 2 cells along the line on the left and 3 on the right, and 6 above: the nodes of the line could
    only move as a straight line; refused, both bonds named. One bond for both masters is right: each node follows one
    of them (it says how many were on the joint) and the model builds."""
    with pytest.raises(ValueError, match="'glue_left', bond 'glue_right'.*straight line only.*slave=\\[...\\]"):
        plinth(2, 3, 6).build()
    with pytest.raises(ValueError, match="'glue_right'.*straight line only"):
        plinth(2, 3, 6, order=(1, 0)).build()
    structure = plinth(2, 3, 6, one=True).build()
    assert structure.topology.bonds[0].joint.sum() == 7
    assert "7 nodes on the joint of several pieces of the master" in repr(structure)


@pytest.mark.parametrize("through", ["a periodicity", "a constraint on the masters", "an offset", "a cross"])
def test_no_relation_brings_a_lock_past_the_refusal(through):
    """The masters of 2 and 3 cells again, where other relations hold the same nodes: the slaves of the line tied node
    to node to those of a far body (a periodicity: the equations of both bonds fall on the masters), the node of one
    master tied to a point of no surface, a cycle of four blocks, one of 3 x 3 x 3 cells, 1e-6 apart, four masters that
    meet at a point, two of which differ along their edge while the two others move freely. Refused all the same, with
    the same message (the edge was built as a straight line, without a word)."""
    if through == "a cross":
        def cross(cells):
            under = {f"m{k}": box(cells if k == 3 else 2, 2, 1, origin=(*o, 0.0))
                     for k, o in enumerate([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])}
            setup = steel(combine({**under, "top": box(12, 12, 1, 2.0, 2.0, 1.0, origin=(0.0, 0.0, 1.0))}))
            for k in range(4):
                setup.bond(f"glue{k}", slave="top.z0", master=f"m{k}.z1")
            return setup

        cross(4).build()                                                                        # 2 cells in 4: nested
        with pytest.raises(ValueError, match="bond 'glue1', bond 'glue3'.*straight line only"):
            cross(3).build()
        return
    if through == "an offset":
        origins = {"a": (0.0, 0.0), "b": (1.0, 0.0), "c": (0.0, 1.0), "d": (1.0, 1.0)}
        for gap in (0.0, 1e-6, 1e-3):
            setup = steel(combine({name: box(*(3 if name == "b" else 2,) * 3,
                                             origin=(x * (1.0 + gap), y * (1.0 + gap), 0.0))
                                   for name, (x, y) in origins.items()}))
            pairs = [("b.x0", "a.x1"), ("d.x0", "c.x1"), ("c.y0", "a.y1"), ("d.y0", "b.y1")]
            for k, (slave, master) in enumerate(pairs):
                setup.bond(f"glue{k}", slave=slave, master=master)
            with pytest.raises(ValueError, match="follow several masters at once.*straight line only"):
                setup.build()
        return
    mesh = combine({"left": box(2, 2, 1), "right": box(2, 3, 1, origin=(1.0, 0.0, 0.0)),
                    "top": box(6, 6, 1, 2.0, 1.0, 1.0, origin=(0.0, 0.0, 1.0)),
                    "far": box(1, 6, 1, origin=(4.0, 0.0, 1.0))})
    setup, sets, nodes = steel(mesh), mesh.node_sets, mesh.nodes
    setup.bond("glue_left", slave="top.z0", master="left.z1")
    setup.bond("glue_right", slave="top.z0", master="right.z1")
    setup.displacement("hold", nodes="far.x1", **CLAMP)
    setup.displacement("clamp", nodes="left.z0", **CLAMP)

    def line(name, x):
        mine = sets[name][(nodes[sets[name], 0] == x) & (nodes[sets[name], 2] == 1.0)]
        return mine[np.argsort(nodes[mine, 1])]

    if through == "a periodicity":
        pairs = list(zip(line("top.z0", 1.0), line("far.x0", 4.0)))
    else:
        pairs = [(line("left.z1", 1.0)[1], line("far.x0", 4.0)[0])]
    for k, (i, j) in enumerate(pairs):
        for c in "xyz":
            setup.constraint(f"same {c}{k}", [([i], c, 1.0), ([j], c, -1.0)])
    with pytest.raises(ValueError, match="'glue_left', bond 'glue_right'.*straight line only"):
        setup.build()


def test_the_supports_and_the_relations_of_each_side_hold_together():
    """Two masters of the same cells under the plinth, the edge of one held along x and the nodes of the other tied by a
    relation of their own (u_y = u_x / 2 + 1e-8, an inclined support): no master keeps all its motions, but no mesh
    differs, so nothing is refused; against the equations together (`saddle`, 1e-9, measured 1.2e-14)."""
    setup = plinth(2, 2, 3)
    mesh, sets = setup.mesh, setup.mesh.node_sets
    edge, tied = sets["left.x1"], sets["right.z1"]
    setup.displacement("slide", nodes=edge, x=0.0)
    setup.constraint("inclined", [(tied, "y", 1.0), (tied, "x", -0.5)], value=1e-8)
    top, x = sets["top.z0"], mesh.nodes[sets["top.z0"], 0]
    eye = np.eye(mesh.nodes.size)
    equations = [joined(mesh, top[x <= 1.0 + 1e-9], sets["left.z1"]),
                 joined(mesh, top[x >= 1.0 - 1e-9], sets["right.z1"]),
                 (eye[3 * tied + 1] - 0.5 * eye[3 * tied], np.full(tied.size, 1e-8))]
    held = np.setdiff1d(edge, sets["left.z0"])
    expected = saddle(mesh, equations, [(sets["left.z0"], "xyz", 0.0), (held, "x", 0.0)],
                      on(mesh, "right.x1", x=1000.0, z=-300.0))
    assert relative(static(setup).displacement, expected) < 1e-9


def test_a_chain_of_bonds_and_relations():
    """Blocks in an L, "b" bonded to "a" and "c" to "b" (a node of the corner of "b" is a slave of "a" and a master of
    "c"), the three meshes different; on the interface a relation (`Setup.constraint`) whose slaves are nodes of the
    slave face, and a support driven by a force on a line of "c": against the equations together (`saddle`, 1e-9,
    measured 2e-13), in two orders of declaration (bit for bit)."""
    mesh = combine({"a": box(2, 2, 2), "b": box(3, 3, 3, origin=(1.0, 0.0, 0.0)),
                    "c": box(4, 2, 4, origin=(1.0, 1.0, 0.0))})
    sets, nodes = mesh.node_sets, mesh.nodes
    corner = sets["b.x0"][(nodes[sets["b.x0"], 1] == 0.0)]
    line = sets["c.y1"][nodes[sets["c.y1"], 0] == 2.0]

    def model(order):
        setup = steel(mesh)
        for k in order:
            if k == 0:
                setup.bond("ab", slave="b.x0", master="a.x1")
            elif k == 1:
                setup.bond("bc", slave="c.y0", master="b.y1")
            elif k == 2:
                setup.constraint("skew", [(corner, "y", 1.0), (corner, "x", -0.5)], value=1e-6)
            else:
                setup.displacement("drive", nodes=line, z_force=-2000.0)
        setup.displacement("clamp", nodes="a.x0", **CLAMP)
        setup.force("pull", nodes="b.x1", x=1000.0)
        return setup

    eye = np.eye(nodes.size)
    skew = eye[3 * corner + 1] - 0.5 * eye[3 * corner]
    together = eye[3 * line[1:] + 2] - eye[3 * line[0] + 2]
    force = on(mesh, "b.x1", x=1000.0)
    force[line[0], 2] -= 2000.0
    expected = saddle(mesh, [joined(mesh, sets["b.x0"], sets["a.x1"]), joined(mesh, sets["c.y0"], sets["b.y1"]),
                             (skew, np.full(corner.size, 1e-6)), together], [(sets["a.x0"], "xyz", 0.0)], force)
    ours = [np.asarray(static(model(order)).displacement) for order in ((0, 1, 2, 3), (3, 2, 1, 0))]
    assert relative(ours[0], expected) < 1e-9
    np.testing.assert_array_equal(ours[1], ours[0])


def prescribed_faces(left, right, gap=0.0, phase=0.0):
    """The two blocks clamped and pulled, the faces of their bond prescribed along x ("left" the master, "right")."""
    setup = two_blocks(gap=gap)
    setup.displacement("left", nodes="a.x1", x=left)
    setup.displacement("right", nodes="b.x0", x=right, phase=phase)
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    setup.force("pull", nodes="b.x1", x=100.0)
    return setup


def test_the_values_that_a_bond_cannot_join_are_refused():
    """Both faces of a bond prescribed: the same motion is accepted, with or without an offset, and its reactions
    balance the load (1e-10 of it, measured 1.2e-12); others are refused (two values agree to 1e-3 of them), by the
    build, by the values of a computation, and for the inputs of a harmonic analysis taken one by one."""
    structure = prescribed_faces(1e-5, 1e-5).build()
    for s in (structure, prescribed_faces(1e-5, 1e-5, gap=0.1).build()):
        assert relative(np.asarray(static(s).reactions)[:, 0].sum(), -100.0 * 16) < 1e-10
    words = r"bond 'glue': the values \['left.x', 'right.x'\].*a jump of 1e-05 near node"
    with pytest.raises(ValueError, match="Setup: " + words):
        prescribed_faces(1e-5, 2e-5).build()
    with pytest.raises(ValueError, match="static_analysis: " + words):
        static(structure, {"left.x": 2e-5})
    static(structure, {"left.x": 2e-5, "right.x": 2e-5})
    static(structure, {"left.x": 1.0005e-5})
    with pytest.raises(ValueError, match="the input 'left' alone: bond 'glue'"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": [10.0]}, inputs=("left",))
    field = np.where(structure.mesh.nodes[:, 1] > 0.5, 1e-5, 0.0)          # two meshes, two interpolations of a step
    with pytest.raises(ValueError, match="cannot join"):
        prescribed_faces(field, field).build()
    linear = 1e-5 * structure.mesh.nodes[:, 1]
    prescribed_faces(linear, linear).build()


@pytest.mark.parametrize("gap", [0.01, 0.1])
def test_two_ends_apart_take_one_translation(gap):
    """The ends x = 0 of two blocks bonded ``gap`` apart, given one translation along the three axes, the gap included:
    accepted, and the blocks, under no load, follow it (1e-9 of it, measured 8.0e-14). The rotation of the gap leaves
    in the equations along x the displacement of the next nodes of the master, which take the translation too: these
    values were refused. So is one small rotation of both about any axis (7.4e-14). A jump along any axis, alone or with
    the translation, and the ends turned by unlike angles are refused, at the build and on the path of a computation:
    the jump along x with the translation was accepted 0.1 apart, where the blocks stayed as far from each other as
    the values say."""
    mesh = combine({"a": box(4, 2, 1, 1.0, 0.4, 0.2), "b": box(6, 3, 1, 1.0, 0.4, 0.2, origin=(0.0, 0.0, 0.2 + gap))})
    ends, shift = ("a.x0", "b.x0"), np.array([3e-5, -2e-5, 1e-4])

    def model(*motions):
        setup = steel(mesh)
        setup.bond("glue", slave="b.z0", master="a.z1")
        for end, motion in zip(ends, motions):
            setup.displacement(end[0], nodes=end, **dict(zip("xyz", np.broadcast_to(motion, mesh.nodes.shape).T)))
        return setup

    def turned(angle):
        return shift + np.cross([angle, 0.0, 0.0], mesh.nodes)

    structure = model(shift, shift).build()
    moved = np.broadcast_to(shift, mesh.nodes.shape)
    assert relative(static(structure).displacement, moved) < 1e-9
    for axis in np.eye(3):
        whole = shift + np.cross(1e-4 * axis, mesh.nodes)
        assert relative(static(model(whole, whole)).displacement, whole) < 1e-9
        for start in (shift, 0.0):
            with pytest.raises(ValueError, match="Setup: bond 'glue': .*cannot join"):
                model(start, start + 2e-5 * axis).build()
    with pytest.raises(ValueError, match="Setup: bond 'glue': .*cannot join"):
        model(turned(1e-4), turned(2e-4)).build()
    ramp = np.linspace(1.0, 2.0, 3)[:, None] * np.ones(mesh.n_nodes)
    both = {f"{end[0]}.{c}": ramp * v for end in ends for c, v in zip("xyz", shift)}
    run = dj.analysis.static_analysis
    assert relative(run(structure, None, path=both).displacement[-1], 2.0 * moved) < 1e-9
    with pytest.raises(ValueError, match="at increment 1 impose"):
        run(structure, None, path={**both, "b.y": ramp[:1] * shift[1] * np.ones((3, 1))})


@pytest.mark.parametrize("gap, guide", [(0.0, "yz"), (0.0, "xy"), (0.0025, "xy")])
def test_the_stiffness_of_a_carried_face_is_that_of_the_equations_picked(gap, guide):
    """A face of 221 nodes carried by a rigid connection, bonded to a face held along ``guide``: of its equations,
    linked by the connection, those that the round-off picks hold, and the combinations of `_bond._balanced` change
    the reactions alone. The stiffness matrix is that of the equations picked, to the bit: in contact the combinations
    were written on every node of the block, whose terms cancel when the connection is put in (17 816 entries became
    30 252 with their round-off, 1e-39 to 5e-17); apart (0.0025, a twentieth of a cell) each of them read the whole
    face (21 946 entries became 69 552, the build 2.6 GB, 80 GB with 825 nodes)."""
    mesh = combine({"a": box(16, 8, 1, 1.0, 0.4, 0.2),
                    "b": box(12, 16, 1, 1.0, 0.4, 0.2, origin=(0.0, 0.0, 0.2 + gap))})
    mesh = mesh.with_points("RP", [[0.5, 0.2, 0.5]])

    def stiffness():
        setup = steel(mesh)
        setup.bond("glue", slave="b.z0", master="a.z1")
        setup.connection("tie", nodes="b.z0", reference="RP", kind="rigid")
        setup.displacement("guide", nodes="a.z1", **dict.fromkeys(guide, 0.0))
        setup.displacement("clamp", nodes="a.z0", **CLAMP)
        return setup.build().stiffness().to_scipy().tocsr()

    combined = stiffness()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_bond, "_balanced", lambda rows, mixed, m: sp.csr_matrix(
            (np.ones(rows.size), (np.arange(rows.size), rows)), shape=(rows.size, m)))
        alone = stiffness()
    assert combined.nnz == alone.nnz and abs(combined - alone).nnz == 0


@pytest.mark.parametrize("gap", [0.0, 0.02])
@pytest.mark.parametrize("kind", ["rigid", "mean"])
def test_a_carried_face_shares_its_force_the_same_however_the_model_is_written(kind, gap, caplog):
    """Two blocks of unlike meshes, the face of one carried by a ``kind`` connection and bonded to the face of the
    other, held along y and z: more supports than the faces need, whose shares the equilibrium does not say. Model and
    load are symmetric about the plane y = 0.2: so are the displacements and the reactions, and they stay the same when
    the nodes are numbered otherwise and when the model is translated (1e-9 relative, measured 7.3e-15). The equation
    left out among those that say the same was the one of the round-off: 0.02 apart, the reactions were 57 % from
    symmetric, and changed by 94 % with the place of the model. Under a mean connection whose reference node is held
    too, the share is that of the nodes that the connection eliminates: said at WARNING level, the displacements alone
    compared."""
    blocks = {"a": box(4, 2, 1, 1.0, 0.4, 0.2), "b": box(3, 4, 1, 1.0, 0.4, 0.2, origin=(0.0, 0.0, 0.2 + gap))}
    first = combine(blocks).with_points("RP", [[0.5, 0.2, 0.5]])

    def solved(order, shift=0.0):
        new = np.argsort(order)
        mesh = dataclasses.replace(first, nodes=first.nodes[order] + shift,
                                   cells={name: new[cells] for name, cells in first.cells.items()},
                                   node_sets={name: np.sort(new[nodes]) for name, nodes in first.node_sets.items()})
        setup = steel(mesh)
        setup.bond("glue", slave="b.z0", master="a.z1")
        setup.connection("tie", nodes="b.z0", reference="RP", kind=kind)
        setup.displacement("guide", nodes="a.z1", y=0.0, z=0.0)
        setup.displacement("clamp", nodes="a.z0", **CLAMP)
        if kind == "mean":
            setup.displacement("turns", nodes="RP", rx=0.0, rz=0.0)
        setup.force("load", nodes="b.z1", x=1e4, z=-1e4, total=True)
        result = static(setup)
        return [np.asarray(field)[new, :3] for field in (result.displacement, result.reactions)]

    same, mirror = np.arange(first.n_nodes), np.array([1.0, -1.0, 1.0])
    apart = np.where(np.isin(same, first.node_sets["b"]), 1.0, 0.0)[:, None] * [0.0, 0.0, 1.0]        # in contact too
    other = matched(first.nodes * mirror + [0.0, 0.4, 0.0] + apart, first.nodes + apart)
    with caplog.at_level(logging.WARNING, logger=BOND):
        fields = zip(solved(same), solved(np.random.default_rng(3).permutation(first.n_nodes)),
                     solved(same, np.array([3.3, -7.7, 11.1])))
    said = [record.getMessage() for record in caplog.records if "the share of each support" in record.getMessage()]
    assert len(said) == (3 if kind == "mean" else 0) and all("connection 'tie'" in text for text in said)
    for field, *again in list(fields)[:1 if kind == "mean" else 2]:
        worst = max(relative(field[other] * mirror, field), *(relative(ours, field) for ours in again))
        assert worst < 1e-9


@pytest.mark.parametrize("parts", ["ab", "ba"])
def test_two_ends_apart_of_periodic_blocks(parts):
    """Two blocks bonded 0.02 apart along x, each periodic along z (one `constraint` per pair of nodes and component):
    one translation of their held edges is accepted and followed (1e-9 of it, measured 6.1e-15), a jump of 5 % along y
    or z refused, whichever is numbered first. The dofs that a periodicity gives beside the master read its second
    member and say nothing of a rigid motion: those of the last nodes were still counted, and the build fell on an
    index. (main took both jumps.)"""
    blocks = {"a": box(1, 3, 4, 0.2, 0.4, 0.6), "b": box(1, 4, 5, 0.2, 0.4, 0.6, origin=(0.22, 0.0, 0.0))}
    mesh, shift = combine({part: blocks[part] for part in parts}), np.array([1e-4, 2e-4, -1e-4])
    sets, x = mesh.node_sets, mesh.nodes

    def model(jump):
        setup = steel(mesh)
        setup.bond("glue", slave="b.x0", master="a.x1")
        for part, motion in (("a", shift), ("b", shift + jump)):
            low, high = (nodes[np.lexsort(x[nodes].T)] for nodes in (sets[f"{part}.z0"], sets[f"{part}.z1"]))
            for k, (i, j) in enumerate(zip(high, low)):
                for c in "xyz":
                    setup.constraint(f"same {part}{c}{k}", [([i], c, 1.0), ([j], c, -1.0)])
            edge = np.intersect1d(sets[f"{part}.y0"], sets[f"{part}.z0"])
            setup.displacement(part, nodes=edge, **dict(zip("xyz", motion)))
        return setup

    assert relative(static(model(0.0)).displacement, np.broadcast_to(shift, x.shape)) < 1e-9
    for jump in ([0.0, 1e-5, 0.0], [0.0, 0.0, 1e-5]):
        with pytest.raises(ValueError, match="Setup: bond 'glue': .*cannot join"):
            model(np.array(jump)).build()


def test_the_ends_are_compared_beside_a_traced_value():
    """Two ends 0.1 apart, and a support `side` on nodes of the cells beside the interface that no equation of the bond
    reads: the derivative along its value is right (1e-6, measured 4.6e-14, centred differences), and a jump of 10 %
    between the ends is refused under ``jax.grad`` too: only the slave nodes beside `side` are not compared."""
    mesh = combine({"a": box(4, 2, 2, 1.0, 0.4, 0.2), "b": box(6, 3, 1, 1.0, 0.4, 0.2, origin=(0.0, 0.0, 0.3))})
    setup, x = steel(mesh), mesh.nodes
    setup.bond("glue", slave="b.z0", master="a.z1")
    for end in ("a", "b"):
        setup.displacement(end, nodes=f"{end}.x0", x=1e-4, y=1e-4, z=1e-4)
    setup.displacement("side", nodes=np.flatnonzero((x[:, 0] == 0.25) & (x[:, 1] == 0.0) & (x[:, 2] == 0.1)), y=1e-4)
    structure = setup.build()

    def tip(y, jump=0.0):
        return static(structure, {"side.y": y, "b.y": 1e-4 + jump}).displacement[mesh.node_sets["b.x1"], 1].sum()

    measured = float(tip(2e-4) - tip(0.0)) / 2e-4
    assert abs(float(jax.grad(tip)(1e-4)) / measured - 1.0) < 1e-6
    for run in (tip, jax.grad(tip)):
        with pytest.raises(ValueError, match="bond 'glue': .*cannot join"):
            run(1e-4, 1e-5)


def test_the_values_and_the_path_of_the_two_faces_are_read_together():
    """One face given in ``values``, the other on ``path``: refused only when an increment cannot join them, in static
    and in time; the answer is that of both faces on the path (bit for bit). Traced values are not compared
    (``jax.vmap``)."""
    structure = prescribed_faces(1e-5, 1e-5).build()
    ramp = np.linspace(1e-5, 2e-5, 3)
    for run, more in ((dj.analysis.static_analysis, {}), (dj.analysis.transient_analysis, {"time": [0.0, 1e-4, 2e-4]})):
        constant = run(structure, {"left.x": 3e-5}, path={"right.x": np.full(3, 3e-5), **more}).displacement
        both = run(structure, None, path={"left.x": np.full(3, 3e-5), "right.x": np.full(3, 3e-5), **more}).displacement
        np.testing.assert_array_equal(constant, both)
        with pytest.raises(ValueError, match="'right.x'] at increment 1 impose"):
            run(structure, {"left.x": 1e-5}, path={"right.x": ramp, **more})
        with pytest.raises(ValueError, match="at increment 1 impose"):
            run(structure, None, path={"left.x": np.full(3, 1e-5), "right.x": ramp, **more})
    jumps = jax.vmap(lambda x: static(structure, {"left.x": x}).displacement)(jnp.asarray([1e-5, 2e-5]))
    assert np.isfinite(jumps).all()


def test_the_phases_of_the_two_faces_are_read_with_their_amplitudes():
    """The faces at 1e-5 and at -1e-5 with a phase pi are one harmonic motion: accepted, as both at 1e-5 (1e-12
    relative, measured 1.2e-16), while a static analysis, which reads the amplitudes alone, refuses them; the phases 0
    and 0.5 the other way round."""
    path = {"frequency": np.array([50.0, 400.0])}
    opposed, same = prescribed_faces(1e-5, -1e-5, phase=np.pi).build(), prescribed_faces(1e-5, 1e-5).build()
    ours, theirs = (dj.analysis.harmonic_analysis(s, None, path).displacement for s in (opposed, same))
    assert np.abs(ours - theirs).max() < 1e-12 * np.abs(theirs).max()
    with pytest.raises(ValueError, match="static_analysis: bond 'glue'.*cannot join"):
        static(opposed)
    apart = prescribed_faces(1e-5, 1e-5, phase=0.5).build()
    static(apart)
    with pytest.raises(ValueError, match="harmonic_analysis: bond 'glue'.*values and phases that agree"):
        dj.analysis.harmonic_analysis(apart, None, path)


def test_the_masters_cannot_be_locked_by_prescribed_slaves():
    """A slave face finer than its master, entirely prescribed by a motion that is linear along the face: its 48
    equations prescribe the 27 dofs of the master face (the 21 others are implied, and compatible), whose nodes take the
    linear field to 1e-12 relative (measured 3e-16)."""
    setup = two_blocks()
    nodes, sets = setup.mesh.nodes, setup.mesh.node_sets
    fields = {c: 1e-5 * nodes @ np.asarray(a) for c, a in zip("xyz", ([0, 1, 2], [0, -1, 1], [0, 3, 1]))}
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    setup.displacement("move", nodes="b.x0", **fields)
    u = np.asarray(static(setup).displacement)
    assert relative(u[sets["a.x1"]], np.stack([fields[c] for c in "xyz"], axis=1)[sets["a.x1"]]) < 1e-12


# ------------------------------------------------------------------------------------------- the pairing
def test_the_nodes_beyond_the_master_stay_free(caplog):
    """A slave face wider than its master: the nodes beyond its edges by more than 10 % of its facets are not tied, said
    at WARNING level with their number; those nearer are tied to the edge, and the six rigid motions stay (1e-12 of the
    largest entry, measured 1.7e-16). A slave far from its master is said at WARNING level, and one that faces none of
    it is refused."""
    def model(width, gap=0.0, lift=0.0, cells=10):
        a = box(2, 2, 2)
        b = box(2, cells, 2, 1.0, width, 1.0, origin=(1.0 + gap, lift, 0.0))
        setup = steel(combine({"a": a, "b": b}))
        setup.bond("glue", slave="b.x0", master="a.x1")
        return setup

    with caplog.at_level(logging.INFO, BOND):
        structure = model(1.25).build()
    nodes = structure.mesh.nodes
    bond = structure.topology.bonds[0]
    np.testing.assert_array_equal(np.sort(bond.beyond), [n for n in structure.mesh.node_sets["b.x0"]
                                                         if nodes[n, 1] > 1.0 + 1e-9])
    assert [r.levelname for r in caplog.records] == ["INFO", "WARNING"]
    assert "27 nodes tied to 4 quad4 facets of the master along x, y, z, at most 0 from it; 6 slave nodes beyond the " \
           "master, not tied by it" in caplog.text
    assert "6 of its 33 slave nodes are beyond the edges of the master and stay free" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, BOND):
        edge = model(1.04, cells=3).build()                                     # 0.08 of a facet beyond the edge
    assert [r.levelname for r in caplog.records] == ["INFO"] and edge.topology.bonds[0].beyond.size == 0
    K = edge.stiffness().to_scipy().toarray()
    values = np.linalg.eigvalsh(K) / np.abs(K).max()
    assert np.abs(values[:6]).max() < 1e-12 < 1e-3 < values[6]
    caplog.clear()
    with caplog.at_level(logging.WARNING, BOND):
        model(1.0, gap=0.5).build()
    assert "33 nodes are tied from farther than half the size of their facets, up to 0.5" in caplog.text
    with pytest.raises(ValueError, match="bond 'glue': no node of its slave facets projects on the master"):
        model(1.0, lift=5.0).build()


def overhang(width, degree=1, one=False):
    """A fine plate (1.4 x 0.2 x 0.3, its nodes 0.05 apart along x) bonded on a clamped pad of one cell, of length
    ``width``, and loaded at its free end; ``one``: the pad meshed as the plate, a row of nodes on the edge."""
    count = 28 // degree
    plate = box(count, 4 // degree, 2, 1.4, 0.2, 0.3, origin=(0.0, 0.0, 0.3))
    on = round(width * count / 1.4)
    if one:
        nodes = np.array(plate.nodes)
        nodes[:, 0] = np.interp(nodes[:, 0], [0.0, plate.nodes[on, 0], 1.4], [0.0, width, 1.4])
        plate = dj.model.Mesh(nodes, plate.cells, node_sets=plate.node_sets)
    pad = box(*((on, 4 // degree, 2) if one else (1, 1, 1)), width, 0.2, 0.3)
    setup = steel(combine({"pad": pad.with_degree(degree), "plate": plate.with_degree(degree)}))
    setup.bond("glue", slave="plate.z0", master="pad.z1")
    setup.displacement("clamp", nodes="pad.z0", **CLAMP)
    setup.force("load", nodes="plate.x1", z=-1000.0, total=True)
    return setup.build()


@pytest.mark.parametrize("degree, error", [(1, 0.2), (2, 0.12)])
def test_a_fine_plate_that_overhangs_a_coarse_pad_is_held_at_its_edge(degree, error):
    """The edge of the master is read at the nearest row of slave nodes (0.05 apart, corners and middle nodes): one row
    is tied beyond it at 0.02, none at 0.025 (half a cell, whatever the round-off), at 0.045 and at 0.05, all below
    10 % of the facet of the pad (0.06). The deflection against one mesh, the pad being one cell: required below
    ``error``, measured 19.2 % and 10.8 %; with a row tied 0.05 beyond: 37.3 % and 27.7 %."""
    for width, rows in ((0.98, [1.0]), (0.975, []), (0.955, []), (1.0, [])):
        structure = overhang(width, degree)
        bond = structure.topology.bonds[0]
        tied = structure.mesh.nodes[bond.slave[bond.over > 0.0], 0]
        np.testing.assert_allclose(np.unique(np.round(tied, 9)), rows)
    ours, one = (np.asarray(static(s).displacement)[s.mesh.node_sets["plate.x1"], 2].mean()
                 for s in (structure, overhang(1.0, degree, one=True)))
    assert relative(ours, one) < error


def test_the_nodes_that_another_bond_ties_are_not_said_free(caplog):
    """Two bonds side by side under one slave face: each leaves the nodes of the other one, tied there (no WARNING, the
    count at INFO level); the masters 0.04 apart, 8 % of a facet: the slave nodes of the gap follow the nearer edge
    alone, whatever the order of the declarations (bit for bit)."""
    with caplog.at_level(logging.INFO, BOND):
        plinth().build()
    assert all(r.levelname == "INFO" for r in caplog.records)
    assert "12 slave nodes beyond the master, not tied by it (12 tied by another bond)" in caplog.text

    def parted(order):
        mesh = combine({"left": box(2, 2, 1), "right": box(2, 2, 1, origin=(1.04, 0.0, 0.0)),
                        "top": box(8, 2, 1, 2.04, 1.0, 1.0, origin=(0.0, 0.0, 1.0))})
        setup = steel(mesh)
        for k in order:
            setup.bond(("left", "right")[k] + " glue", slave="top.z0", master=("left.z1", "right.z1")[k])
        setup.displacement("clamp", nodes="left.z0", **CLAMP)
        setup.force("pull", nodes="right.x1", x=1000.0, z=-300.0)
        return setup.build()

    both = [parted(order) for order in ((0, 1), (1, 0))]
    for structure in both:
        bonds = structure.topology.bonds
        assert np.intersect1d(bonds[0].slave, bonds[1].slave).size == 0
        assert sum(b.slave.size for b in bonds) == structure.mesh.node_sets["top.z0"].size
    np.testing.assert_array_equal(*(static(s).displacement for s in both))


def test_the_declaration_is_checked_at_its_line():
    """The refusals of `Setup.bond` at its line: a region unknown or empty, shared nodes, facets of two types,
    components that are none, the name of another declaration."""
    setup = two_blocks()
    with pytest.raises(ValueError, match="share 9 nodes"):
        setup.bond("twice", slave="a.x1", master="a.x1")
    with pytest.raises(ValueError, match="bond 'other': slave"):
        setup.bond("other", slave="b.x9", master="a.x1")
    for components in ("", "w", "xx", "rx", 3):
        with pytest.raises(ValueError, match="components= is a string of distinct letters of 'xyz'"):
            setup.bond("other", slave="b.x0", master="a.x1", components=components)
    with pytest.raises(ValueError, match="the name is already that of the material"):
        setup.bond("steel", slave="b.x0", master="a.x1")
    mixed = box(4, 2, 2, tet_from_x=0.5)
    setup = steel(combine({"a": mixed, "b": box(2, 2, 2, origin=(0.0, 0.0, 1.0))}))
    with pytest.raises(ValueError, match="bond 'glue'.*one facet type|bond 'glue'.*types"):
        setup.bond("glue", slave="b.z0", master="a.z1")
    plane = steel(combine({"a": rectangle(2, 2), "b": rectangle(3, 3, origin=(1.0, 0.0))}), "plane_strain")
    with pytest.raises(ValueError, match="distinct letters of 'xy'"):
        plane.bond("glue", slave="b.x0", master="a.x1", components="z")


def test_the_mapping_and_the_text_of_a_bond(caplog):
    """`to_mapping` through JSON and `from_mapping` give the same declarations (the components only when given) and the
    same displacements, bit for bit; the pickle too; ``repr(setup)`` names the regions and counts those given by
    numbers, without a table; ``repr(structure)`` says what the pairing took."""
    setup = two_blocks(components="xy")
    facets = setup._declarations["glue"].found["slave"]
    setup.bond("glue_z", slave=np.asarray(facets), master="a.x1", components="z")
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    setup.force("pull", nodes="b.x1", y=100.0)
    mapping = json.loads(json.dumps(setup.to_mapping()))
    assert [d.get("components") for d in mapping["declarations"] if d["kind"] == "bond"] == ["xy", "z"]
    assert "components" not in two_blocks().to_mapping()["declarations"][1]
    again = dj.model.Setup.from_mapping(mapping, setup.mesh)
    assert again.to_mapping() == setup.to_mapping()
    structure = setup.build()
    u = np.asarray(static(structure).displacement)
    np.testing.assert_array_equal(np.asarray(static(again).displacement), u)
    np.testing.assert_array_equal(np.asarray(static(pickle.loads(pickle.dumps(structure))).displacement), u)
    text = repr(setup)
    assert "bond 'glue_z' (slave=<9 rows>, master='a.x1', components='z')" in text.replace("numbers", "rows")
    assert max(len(line) for line in text.splitlines()) < 120
    assert "bond 'glue': 16 nodes tied to 4 quad4 facets of the master along x, y, at most 0 from it" in repr(structure)


# ------------------------------------------------------------------------------------------- the limits
def test_the_coordinates_of_the_build():
    """`Structure.with_nodes` on the same coordinates and on a motion that leaves each slave node on its point (the
    whole moved, stretched) is right: the stretched assembly equals the one built so (1e-12, measured 2e-14); one that
    moves the master alone is refused."""
    setup = two_blocks()
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    setup.force("pull", nodes="b.x1", y=100.0)
    structure = setup.build()
    stretched = setup.mesh.nodes * [1.5, 1.2, 0.8]
    moved = static(structure.with_nodes(stretched)).displacement
    assert relative(moved, static(rebuilt(setup, stretched)).displacement) < 1e-12
    shifted = np.array(setup.mesh.nodes)
    shifted[setup.mesh.node_sets["a.x1"], 1] *= 1.1
    with pytest.raises(ValueError, match=r"with_nodes: the coordinates move slave nodes of the bonds \['glue'\]"):
        structure.with_nodes(shifted)


def rebuilt(setup, nodes):
    mesh = dj.model.Mesh(nodes, setup.mesh.cells, node_sets=setup.mesh.node_sets)
    return dj.model.Setup.from_mapping(setup.to_mapping(), mesh)


def test_the_coordinates_that_change_the_facets_under_an_offset():
    """With surfaces 0.1 apart the rotation of the facets is in the relations: a stretch along the interface leaves the
    offset but not this rotation (the displacements were 5.7 % wrong), a rotation turns the axes of the relations:
    refused; a uniform scale and a translation leave the relations, and equal the assembly built so (1e-10, measured 0
    and 1.0e-14)."""
    setup = two_blocks(gap=0.1)
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    setup.force("pull", nodes="b.x1", y=100.0, z=50.0)
    structure, nodes = setup.build(), setup.mesh.nodes
    for stretch in ([1.0, 2.0, 2.0], [1.0, 1.0, 0.5], [0.5, 1.0, 1.0]):
        with pytest.raises(ValueError, match="or change these facets under their offset"):
            structure.with_nodes(nodes * np.asarray(stretch))
    c, s = np.cos(0.3), np.sin(0.3)
    for moved in (2.0 * nodes, nodes + [1.0, -2.0, 3.0]):
        u = static(structure.with_nodes(moved)).displacement
        assert relative(u, static(rebuilt(setup, moved)).displacement) < 1e-10
    with pytest.raises(ValueError, match="or change these facets under their offset"):           # blocks along the axes
        structure.with_nodes(nodes @ np.asarray([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]))


def test_traced_coordinates_are_said(caplog):
    """``jax.grad`` along a stretch of the whole assembly, whose slave nodes stay on their points, is right against
    centred finite differences (1e-7, measured 1.4e-9), with a WARNING that the bonds keep their weights."""
    setup = two_blocks()
    setup.displacement("clamp", nodes="a.x0", **CLAMP)
    setup.force("pull", nodes="b.x1", y=100.0)
    structure = setup.build()
    nodes, end = jnp.asarray(setup.mesh.nodes), setup.mesh.node_sets["b.x1"]

    def tip(s):
        return static(structure.with_nodes(nodes * jnp.asarray([1.0 + s, 1.0, 1.0]))).displacement[end, 1].mean()

    with caplog.at_level(logging.WARNING, BOND):
        slope = jax.grad(tip)(0.0)
    assert "with_nodes: the bonds ['glue'] keep the weights and the offsets of the build" in caplog.text
    assert relative(slope, (tip(1e-4) - tip(-1e-4)) / 2e-4) < 1e-7


def test_a_shell_bonded_by_its_face(caplog):
    """A shell bonded by its face on a block, its middle surface on it: the assembly keeps six rigid motions, the shell
    turns with the block although only its translations are tied (zeros below 1e-12 of the largest entry, measured
    2e-16), and no mechanism (the seventh, a bending of the sheet, above 1e-7, measured 6.2e-6): nothing at WARNING
    level (its offsets and its rotations: ``tests/test_bond_shells.py``)."""
    plate = rectangle(3, 3)
    sheet = dj.model.Mesh(np.column_stack([plate.nodes[:, :2], np.full(plate.n_nodes, 1.0)]), plate.cells)
    setup = dj.model.Setup(combine({"block": box(2, 2, 1), "sheet": sheet}))
    setup.material("steel", **STEEL)
    setup.elements("skin", cells="sheet", formulation="shell", thickness=0.05)
    setup.bond("glue", slave="sheet", master="block.z1")
    with caplog.at_level(logging.WARNING, BOND):
        structure = setup.build()
    assert not caplog.records
    K = structure.stiffness().to_scipy().toarray()
    values = np.linalg.eigvalsh(K) / np.abs(K).max()
    print(np.abs(values[:6]).max(), values[6])
    assert np.abs(values[:6]).max() < 1e-12 < 1e-7 < values[6]


def test_a_bonded_shell_in_modal_superposition():
    """The block of `test_a_shell_bonded_by_its_face`, clamped under its bonded shell and damped, pushed along
    x: the harmonic and the transient responses on 40 modes (of 75; a model with 6 dofs per node) against the direct
    ones, 1e-4 of the largest displacement (the modes left out; measured 4.2e-6 and 7.2e-7; on 20 modes 2.4e-4 and
    4.1e-5)."""
    plate = rectangle(3, 3)
    sheet = dj.model.Mesh(np.column_stack([plate.nodes[:, :2], np.full(plate.n_nodes, 1.0)]), plate.cells)
    setup = dj.model.Setup(combine({"block": box(2, 2, 1), "sheet": sheet}))
    setup.material("steel", **STEEL)
    setup.elements("skin", cells="sheet", formulation="shell", thickness=0.05)
    setup.bond("glue", slave="sheet", master="block.z1")
    setup.damping(mass=20.0, stiffness=1e-6)
    setup.displacement("clamp", nodes="block.z0", **CLAMP)
    setup.force("push", nodes="sheet", x=100.0, total=True)
    structure = setup.build()
    path = {"frequency": np.array([100.0, 900.0])}
    modal = dj.analysis.harmonic_settings(method="modal", modes=40)
    assert relative(dj.analysis.harmonic_analysis(structure, None, path, settings=modal).displacement,
                    dj.analysis.harmonic_analysis(structure, None, path).displacement) < 1e-4
    time = np.linspace(0.0, 2e-3, 101)
    few, full = (dj.analysis.transient_analysis(
        structure, None, {"time": time, "push.x": 100.0 * np.sin(1500.0 * time) ** 2},
        settings=dj.analysis.transient_settings(rho_inf=1.0, modes=modes)).displacement for modes in (40, None))
    assert relative(few, full) < 1e-4


# ------------------------------------------------------------------------------------------- with the connections
ORDERS = [("slave", (0, 1)), ("slave", (1, 0)), ("master", (0, 1)), ("master", (1, 0))]


def declared(setup, tied: str, other: str, side: str, order, **connection) -> None:
    """The bond of the faces ``tied`` (its ``side``) and ``other``, and the connection of ``tied`` to "RP", declared in
    the ``order`` given (0 the bond)."""
    for k in order:
        if k == 0:
            setup.bond("glue", **{side: tied, "master" if side == "slave" else "slave": other})
        else:
            setup.connection("tie", nodes=tied, reference="RP", **connection)


@pytest.mark.parametrize("kind, held", [("rigid", {}), ("rigid", {"x": 1e-5, "rz": 2e-5}), ("mean", {}),
                                        ("mean", {"x": 1e-5, "rz": 2e-5})])
def test_a_bond_on_the_face_of_a_connection(kind, held):
    """Two blocks whose meshes do not match, their interface face of "b" (3 x 3 cells) also that of a connection, rigid
    or mean, its reference node free or moved: the face is the slave or the master of the bond, declared before or after
    the connection. Against `saddle`, the face held by the equations Q u = 0, Q the motions that are no rigid motion
    (rigid), and by its motion of least squares (the components imposed): 1e-9, measured 9e-14; the two orders are equal
    bit for bit."""
    point = [1.0, 0.4, 0.3]
    bodies = combine({"a": box(2, 2, 2), "b": box(2, 3, 3, origin=(1.0, 0.0, 0.0))})
    sets, face = bodies.node_sets, bodies.node_sets["b.x0"]
    motions = rigid_motions(bodies.nodes - point)[face].reshape(-1, 6)                     # u = motions [u_r, theta]
    dofs = (3 * face[:, None] + np.arange(3)).ravel()
    moved = [("x", "y", "z", "rx", "ry", "rz").index(c) for c in held]
    rows, values = [np.linalg.pinv(motions)[moved]], [*held.values()]
    if kind == "rigid":
        rows.append(scipy.linalg.null_space(motions.T).T)
        values += [0.0] * rows[1].shape[0]
    Q = np.zeros((len(values), bodies.nodes.size))
    Q[:, dofs] = np.concatenate(rows)
    results = []
    for side, order in ORDERS:
        setup = steel(bodies.with_points("RP", [point]))
        declared(setup, "b.x0", "a.x1", side, order, kind=kind)
        setup.displacement("clamp", nodes="a.x0", **CLAMP)
        setup.force("pull", nodes="b.x1", x=1000.0, y=-400.0)
        if held:
            setup.displacement("move", nodes="RP", **held)
        results.append(np.asarray(static(setup).displacement)[:-1, :3])
        slave, master = ("b.x0", "a.x1") if side == "slave" else ("a.x1", "b.x0")
        expected = saddle(bodies, [joined(bodies, sets[slave], sets[master]), (Q, np.asarray(values))],
                          [(sets["a.x0"], "xyz", 0.0)], on(bodies, "b.x1", x=1000.0, y=-400.0))
        assert relative(results[-1], expected) < 1e-9
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[2], results[3])


@pytest.mark.parametrize("kind", ["rigid", "mean"])
def test_a_connection_and_a_bond_on_decimal_sizes(kind):
    """Two matching blocks of decimal sizes (0.3, 0.7 and 1.1 long), clamped on z = 0.1 across their bond, a face tied
    to a reference node moved along x, y, z: the arms of the connection hold zeros of round-off (1e-17), which the
    reading of the relations packed out of the arrays that it shared with them (the build said them singular). Against
    one mesh of shared nodes: 1e-9, measured 5.6e-15 (the displacements) at most, on the interface and at the end."""
    for length, height in ((0.3, 0.3), (0.7, 0.3), (1.1, 0.9)):
        size = (length, height, height)
        two = combine({"a": box(2, 2, 2, *size, origin=(0.1, 0.1, 0.1)),
                       "b": box(2, 2, 2, *size, origin=(0.1 + length, 0.1, 0.1))})
        one = box(4, 2, 2, 2.0 * length, height, height, origin=(0.1, 0.1, 0.1))
        for place in (0.1 + length, 0.1 + 2.0 * length):
            fields = []
            for mesh in (two, one):
                x = mesh.nodes
                clamped = np.flatnonzero(np.abs(x[:, 2] - 0.1) < 1e-9)
                face = np.flatnonzero((np.abs(x[:, 0] - place) < 1e-9) & (np.abs(x[:, 2] - 0.1) > 1e-9))
                if mesh is two and place < 0.2 + length:
                    face = np.intersect1d(face, mesh.node_sets["b"])
                setup = steel(mesh.with_points("RP", [x[face].mean(axis=0) + [0.05, 0.0, 0.0]]))
                if mesh is two:
                    setup.bond("glue", slave="b.x0", master="a.x1")
                setup.connection("tie", nodes=face, reference="RP", kind=kind)
                setup.displacement("clamp", nodes=clamped, **CLAMP)
                setup.displacement("move", nodes="RP", x=1e-5, y=0.0, z=0.0)
                fields.append(np.asarray(static(setup).displacement)[:-1, :3])
            assert relative(fields[0], fields[1][matched(two.nodes, one.nodes)]) < 1e-9


def test_the_relations_of_the_others_are_read_not_changed():
    """The reading of the other relations (`_bond._shared`) leaves their matrix as it is, with its zeros of round-off,
    bit for bit, and reads a periodicity whatever the unit of its coefficients."""
    C = sp.csr_matrix(np.array([[1.0, 1e-17, -0.5, 0.0, 0.0, 0.0], [0.0, 1e-20, 0.0, 0.0, -1e-20, 0.0]]))
    before = C.copy()
    merged = _bond._shared(C, 3).toarray()
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(C, name), getattr(before, name))
    assert merged.shape == (6, 5) and np.array_equal(merged[1], merged[4])


# ------------------------------------------------------------------------------------------- the analyses
def pressed(bonded: bool):
    """Two matching blocks on top of each other (bonded, or one mesh) pressed by 1 kN per node on a rigid plane."""
    if bonded:
        mesh = combine({"a": box(2, 2, 2), "b": box(2, 2, 2, origin=(0.0, 0.0, 1.0))})
    else:
        mesh = box(2, 2, 4, 1.0, 1.0, 2.0)
    setup = steel(mesh)
    low, high = ("a.z0", "b.z1") if bonded else ("z0", "z1")
    if bonded:
        setup.bond("glue", slave="b.z0", master="a.z1")
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("rest", slave=low, master="floor")
    setup.displacement("guide", nodes=high, x=0.0, y=0.0, z=-1e-5)
    return setup


def test_a_bond_with_a_contact_and_in_time():
    """The bonded blocks pressed on a rigid plane (penalty) and, clamped, a transient by generalized-alpha from a sudden
    force, against the mesh of shared nodes: displacements, pressures and history to 1e-10 (measured 1e-15, 1e-15 and
    4e-13). Central differences take it too (1e-9, measured 2e-16); with a contact they refuse the slaves of several
    masters, whose mass is not diagonal, naming the bond."""
    structures = [pressed(b).build() for b in (True, False)]
    index = matched(structures[0].mesh.nodes, structures[1].mesh.nodes)
    ours, theirs = (static(s) for s in structures)
    assert relative(ours.displacement, np.asarray(theirs.displacement)[index]) < 1e-10
    assert relative(np.sort(ours.contact.pressure), np.sort(theirs.contact.pressure)) < 1e-10
    bonded, conformal = two_blocks((2, 2, 2), (2, 2, 2)), steel(box(4, 2, 2, 2.0))
    histories = []
    for setup, start, end in ((bonded, "a.x0", "b.x1"), (conformal, "x0", "x1")):
        setup.displacement("clamp", nodes=start, **CLAMP)
        setup.force("pull", nodes=end, y=1000.0)
        histories.append(dj.analysis.transient_analysis(setup.build(), None, {"time": np.linspace(0.0, 2e-3, 21)}))
    index = matched(bonded.mesh.nodes, conformal.mesh.nodes)
    assert relative(histories[0].displacement, np.asarray(histories[1].displacement)[:, index]) < 1e-10
    explicit = dj.analysis.transient_settings(scheme="central-difference", mass="lumped", substeps=40)
    times = {"time": np.linspace(0.0, 5e-4, 11)}
    ours, theirs = (dj.analysis.transient_analysis(s.build(), None, times, settings=explicit)
                    for s in (bonded, conformal))
    assert relative(ours.displacement, np.asarray(theirs.displacement)[:, index]) < 1e-9
    b = two_blocks()
    b.rigid("floor", point=(-0.1, 0.0, 0.0), normal=(1.0, 0.0, 0.0))
    b.contact("rest", slave="a.x0", master="floor")
    b.displacement("guide", nodes="b.x1", **CLAMP)
    with pytest.raises(ValueError, match=r"a slave of the linear relations \(bond 'glue'\) has two masters"):
        dj.analysis.transient_analysis(b.build(), None, times, settings=explicit)


def test_the_derivatives_and_the_batches():
    """The end of the bar across meshes that do not match: ``jax.grad`` in E against centred finite differences (1e-7,
    measured 1e-8: their own error, h^2 of 1e-4), ``jax.vmap`` over E equal to the loop (1e-13, measured 0), ``jax.jit``
    (2e-16) and ``jax.eval_shape``."""
    setup = bar((2, 2, 2), (3, 3, 3))
    structure, end = setup.build(), setup.mesh.node_sets["b.x1"]

    def stretch(E):
        return static(structure, {"steel.E": E}).displacement[end, 0].mean()

    E, h = STEEL["E"], 1e-4 * STEEL["E"]
    slope = jax.grad(stretch)(E)
    assert relative(slope, (stretch(E + h) - stretch(E - h)) / (2 * h)) < 1e-7
    several = jnp.asarray([0.5, 1.0, 2.0]) * E
    assert relative(jax.vmap(stretch)(several), [stretch(e) for e in several]) < 1e-13
    assert relative(jax.jit(stretch)(E), stretch(E)) < 1e-13
    assert jax.eval_shape(stretch, E).shape == ()


def test_the_frequency_domain_the_modes_and_the_reduced_model():
    """The matching blocks bonded (a section 1 x 0.7: no double mode cut by the truncation) against the mesh of shared
    nodes: the harmonic response by the direct method and on 8 modes, the transient on 8 modes, and the static of the
    reduced model (10 modes and the load) to 1e-10 (measured 2.4e-14 at most)."""
    size = (1.0, 1.0, 0.7)
    bonded, conformal = two_blocks((2, 2, 2), (2, 2, 2), size=size), steel(box(4, 2, 2, 2.0, *size[1:]))
    index = matched(bonded.mesh.nodes, conformal.mesh.nodes)
    out = []
    for setup, start, end in ((bonded, "a.x0", "b.x1"), (conformal, "x0", "x1")):
        setup.displacement("clamp", nodes=start, **CLAMP)
        setup.force("pull", nodes=end, y=1000.0)
        setup.damping(stiffness=1e-5)
        structure = setup.build()
        node = structure.mesh.node_sets[end][:1]
        path = {"frequency": [50.0, 400.0]}
        modal = dj.analysis.harmonic_settings(method="modal", modes=8)
        fields = [dj.analysis.harmonic_analysis(structure, None, path).displacement,
                  dj.analysis.harmonic_analysis(structure, None, path, settings=modal).displacement,
                  dj.analysis.transient_analysis(structure, None, {"time": np.linspace(0.0, 1e-3, 11)},
                                                 settings=dj.analysis.transient_settings(modes=8)).displacement]
        end_of = static(reduction(structure, 10, keep=node)).displacement
        out.append([*(np.asarray(u)[:, index if setup is conformal else slice(None)] for u in fields), end_of])
    for ours, theirs in zip(*out):
        assert relative(ours, theirs) < 1e-10


def test_a_prescribed_slave_face_moving_in_time():
    """The slave face of the matching blocks moved along y by a sine (generalized-alpha), a force on the end: as the
    shared nodes moved so, displacements and total reactions to 1e-10 (measured 2e-16 and 8e-16)."""
    bonded, conformal = two_blocks((2, 2, 2), (2, 2, 2)), steel(box(4, 2, 2, 2.0))
    middle = np.flatnonzero(np.abs(conformal.mesh.nodes[:, 0] - 1.0) < 1e-9)
    time = np.linspace(0.0, 1e-3, 21)
    out = []
    for setup, start, moved, end in ((bonded, "a.x0", "b.x0", "b.x1"), (conformal, "x0", middle, "x1")):
        setup.displacement("clamp", nodes=start, **CLAMP)
        setup.force("pull", nodes=end, y=1000.0)
        setup.displacement("move", nodes=moved, y=0.0)
        out.append(dj.analysis.transient_analysis(setup.build(), None,
                                                  {"time": time, "move.y": 1e-6 * np.sin(2000.0 * time)}))
    index = matched(bonded.mesh.nodes, conformal.mesh.nodes)
    assert relative(out[0].displacement, np.asarray(out[1].displacement)[:, index]) < 1e-10
    assert relative(*(np.asarray(r.reactions).sum(axis=1) for r in out)) < 1e-10


# ------------------------------------------------------------------------------------------- the GPU, the size
@pytest.mark.gpu
def test_on_the_gpu_equals_the_cpu():
    """The cantilever of two halves meshed apart (hex20), its static and its gradient in E: the GPU equals the CPU to
    1e-8. On the V100S the first run takes 11.8 s and the next 0.082 s, on the CPU 4.3 s and 0.19 s (20 cores, shared;
    13/12/2026)."""
    structure = cantilever()[0].build()
    end = structure.mesh.node_sets["b.x1"]

    def tip(E):
        return static(structure, {"steel.E": E}).displacement[end, 2].mean()

    gpu_equals_cpu(lambda E: (static(structure, {"steel.E": E}).displacement, jax.grad(tip)(E)),
                   jnp.asarray(STEEL["E"]), rtol=1e-8, atol=1e-16)


@pytest.mark.slow
def test_a_large_bond():
    """Two blocks of 37 000 and 43 000 dofs whose interface has 1 024 slave nodes on 30 x 30 facets, against one mesh of
    the same size: the largest displacement to 5e-3 (measured 1.8e-3). Times of 13/12/2026 (the second call, one socket
    of 20 cores, shared): the build 6 to 8 s, of which the pairing 1.5 s, the equations 6 ms and the pattern of T^T K T
    3.6 s (one mesh: 1.7 s); the static 3.3 s (one mesh: 2.9 s), on the V100S 0.062 s (one mesh: 0.060 s)."""
    a, b = box(12, 30, 30, 0.4), box(13, 31, 31, 0.4, origin=(0.4, 0.0, 0.0))
    bonded, one = steel(combine({"a": a, "b": b})), steel(box(25, 31, 31, 0.8))
    bonded.bond("glue", slave="b.x0", master="a.x1")
    largest = []
    for setup, start, end in ((bonded, "a.x0", "b.x1"), (one, "x0", "x1")):
        setup.displacement("clamp", nodes=start, **CLAMP)
        setup.force("pull", nodes=end, x=1.0)
        structure = setup.build()
        largest.append(np.abs(np.asarray(static(structure).displacement)).max())
        if setup is bonded:
            assert structure.topology.bonds[0].slave.size == 1024
    assert relative(*largest) < 5e-3
