"""The rigid and mean connections (task T05.2, decision ``docs/decisions/2026-12-13-connections.md``):
`Setup.connection` ties the nodes of a region to a reference node by the linear relations of T05.1, `Mesh.with_points`
adds that node.

The references are independent of the library: the rigid motion u = a + w x (x - x_r) written in NumPy; the box
inertia of a rigid body by the parallel-axis theorem (Huygens); the nodal forces f_i = w_i / W F + w_i (J^-1 (M +
(x_r - c) x F)) x d_i written in NumPy; the same console loaded by a total force; Clapeyron's theorem (M theta = 2 W)
and the equilibrium of the support of a twisted bar; the central finite differences for the derivatives."""
import itertools
import logging
import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box
from devices import gpu_equals_cpu
from dyna_jax.model import Mesh, Setup
from dyna_jax.model.setup import SCHEMA
from helpers import STEEL

E = 210e9


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def grid(nx, ny, lx=1.0, ly=1.0):
    """A quad4 mesh of the rectangle [0, lx] x [0, ly], node (i, j) at i + (nx + 1) j; node sets x0, x1, y0, y1."""
    xs, ys = np.meshgrid(np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1))
    nodes = np.stack([xs.ravel(), ys.ravel()], 1)
    k = lambda i, j: i + (nx + 1) * j
    cells = [[k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)] for j in range(ny) for i in range(nx)]
    ids = np.arange(nodes.shape[0])
    return Mesh(nodes, {"quad4": np.asarray(cells)},
                node_sets={"x0": ids[nodes[:, 0] == 0], "x1": ids[nodes[:, 0] == lx], "y0": ids[nodes[:, 1] == 0]})


def block(n=2, ref=(1.0, 0.5, 0.5), nodes="x1", length=1.0):
    """A cube of n cells a side (the length 1 m, ``length`` along x), a reference point ``ref``, and its setup with the
    connection "tie" of ``nodes`` to it (a name, or the indices of the nodes of the block) in steel."""
    mesh = box(n, n, n, length, 1.0, 1.0).with_points("RP", [ref])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.connection("tie", nodes=nodes, reference="RP")
    return mesh, setup


def steel(mesh, clamp=None, **elements):
    """The setup of ``mesh`` in steel, the node set ``clamp`` held (None: none); ``elements`` given to every cell."""
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    if elements:
        setup.elements("all", **elements)
    if clamp is not None:
        setup.displacement("clamp", nodes=clamp, x=0.0, y=0.0, z=0.0)
    return setup


def solved(setup, **options):
    """``(displacement, reactions)`` of the static analysis of ``setup``, in NumPy."""
    result = dj.analysis.static_analysis(setup.build(), **options)
    return np.asarray(result.displacement), np.asarray(result.reactions)


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def nodal(structure, free):
    """A vector on the free dofs [n_free] as a nodal field [n_nodes, dofs_per_node] (zeros on the other dofs)."""
    dofmap = structure.dofmap
    full = np.zeros(dofmap.n_dofs)
    full[np.asarray(dofmap.free)] = np.asarray(free)
    return full.reshape(dofmap.n_nodes, dofmap.dofs_per_node)


def nodal_forces(x, nodes, ref, w, F, M):
    """f_i = w_i / W F + w_i (J^-1 (M + (x_r - c) x F)) x d_i of the nodes ``nodes``, in NumPy (the mean connection)."""
    W = w.sum()
    c = (w[:, None] * x[nodes]).sum(0) / W
    d = x[nodes] - c
    J = sum(wi * (di @ di * np.eye(3) - np.outer(di, di)) for wi, di in zip(w, d))
    torque = np.linalg.solve(J, M + np.cross(x[ref] - c, F))
    return w[:, None] / W * F + w[:, None] * np.cross(torque, d)


# ------------------------------------------------------------------------------------------ 0: with_points
def test_with_points_adds_nodes_in_no_cell_and_their_set():
    """The points are the last nodes, in a set of that name, the ids continue the largest, the cells, sets and facets
    are the same, a name that exists and a bad shape are refused; a [p, 2] array of a planar mesh is completed by z = 0
    (exact)."""
    mesh = box(2, 1, 1)
    again = mesh.with_points("P", [[2.0, 0, 0], [3.0, 1, 1]])
    assert again.n_nodes == mesh.n_nodes + 2
    np.testing.assert_array_equal(again.node_sets["P"], mesh.n_nodes + np.arange(2))
    np.testing.assert_array_equal(again.nodes[mesh.n_nodes:], [[2.0, 0, 0], [3.0, 1, 1]])
    assert set(again.node_sets) == set(mesh.node_sets) | {"P"} and again.cells.keys() == mesh.cells.keys()
    with raises(ValueError, "the node set 'P' exists already"):
        again.with_points("P", [[0.0, 0, 0]])
    with raises(ValueError, "points is [p, 3]"):
        mesh.with_points("Q", np.zeros((2, 4)))
    flat = grid(1, 1).with_points("P", [[2.0, 0.5]])
    np.testing.assert_array_equal(flat.nodes[-1], [2.0, 0.5, 0.0])
    ided = Mesh(mesh.nodes, mesh.cells, node_ids=10 + np.arange(mesh.n_nodes)).with_points("P", [[5.0, 5, 5]])
    assert ided.node_ids[-1] == 10 + mesh.n_nodes


# ------------------------------------------------------------------------------------------ 1: the rigid motion
def test_the_face_follows_the_rigid_motion_imposed_to_the_reference_node():
    """The face x = 1 of a clamped cube tied to a reference node at its centre, which takes a translation a and a
    rotation w: each node of the face has u = a + w x (x - x_r) to 1e-13 relative (NumPy; measured 1.4e-16), and its
    rotations do not exist (a hex8). The reaction of the reference node is the force that the clamp holds (1e-10
    relative to it, measured 8e-16)."""
    mesh, setup = block()
    a, w = np.array([1e-4, -2e-4, 3e-4]), np.array([2e-4, -1e-4, 4e-4])
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.displacement("drive", nodes="RP", x=a[0], y=a[1], z=a[2], rx=w[0], ry=w[1], rz=w[2])
    result = dj.analysis.static_analysis(setup.build())
    u = np.asarray(result.displacement)
    face = mesh.node_sets["x1"]
    expected = a + np.cross(w, mesh.nodes[face] - mesh.nodes[-1])
    np.testing.assert_allclose(u[face, :3], expected, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(u[-1], [*a, *w], rtol=0, atol=0)
    assert np.abs(u[face, 3:]).max() == 0.0                        # a hex8 face has no rotation dof
    reactions = np.asarray(result.reactions)
    force = -reactions[mesh.node_sets["x0"], :3].sum(0)             # equilibrium: the clamp holds what RP drives
    np.testing.assert_allclose(reactions[-1, :3], force, rtol=1e-10, atol=1e-6 * np.abs(force).max())


def test_a_body_all_tied_has_no_stiffness_of_its_own():
    """Every node of a cube tied to the reference node: the system has the 6 dofs of the reference node, and their
    6 x 6 stiffness TKT is zero to 1e-12 of the stiffness of the free cube (measured 1.2e-15): the cells of a body
    entirely tied have no energy on its rigid motions (T_e^T K_e T_e = 0, exactly the six modes of the rigid body)."""
    mesh = box(2, 2, 2).with_points("RP", [[1.5, 0.2, -0.3]])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.connection("body", nodes=np.arange(mesh.n_nodes - 1), reference="RP")
    structure = setup.build()
    K = np.asarray(structure.stiffness().todense())
    assert K.shape == (6, 6) and structure.dofmap.n_free == 6
    plain = Setup(box(2, 2, 2))
    plain.material("steel", **STEEL)
    scale = np.abs(np.asarray(plain.build().stiffness().todense())).max()
    assert np.abs(K).max() < 1e-12 * scale


# ------------------------------------------------------------------------------------------ 2: the inertia
def box_inertia(lx, ly, lz, rho, r):
    """Mass and 6 x 6 mass matrix [translations, rotations] of a box about a point at ``r`` from its centre: the
    inertia of the box plus m (|r|^2 I - r r^T) (Huygens), the coupling m [r]x."""
    m = rho * lx * ly * lz
    inertia = m / 12 * np.diag([ly ** 2 + lz ** 2, lx ** 2 + lz ** 2, lx ** 2 + ly ** 2]) + \
        m * ((r @ r) * np.eye(3) - np.outer(r, r))
    out = np.zeros((6, 6))
    out[:3, :3] = m * np.eye(3)
    out[:3, 3:] = -m * skew(r)
    out[3:, :3] = m * skew(r)
    out[3:, 3:] = inertia
    return out


def rigid_body(ref=(3.0, 1.0, 0.2)):
    """A 2 x 1 x 1 m block of steel (rho = 7850) entirely tied to a reference node ``ref`` outside it."""
    mesh = box(4, 2, 2, 2.0, 1.0, 1.0).with_points("RP", [ref])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.connection("body", nodes=np.arange(mesh.n_nodes - 1), reference="RP")
    return mesh, setup


def test_the_mass_of_a_rigid_body_is_its_mass_and_inertia_at_the_reference_node():
    """TMT of a block entirely tied to an offset reference node is the 6 x 6 matrix of the rigid body: the mass rho V
    (15700 kg), the inertia of the box plus the parallel-axis term and the coupling m [r]x, to 1e-12 relative to its
    largest term (measured 1.8e-14); the lumped mass is another approximation of the same inertia, not compared."""
    mesh, setup = rigid_body()
    M = np.asarray(setup.build().mass().todense())
    centre = np.array([1.0, 0.5, 0.5])
    expected = box_inertia(2.0, 1.0, 1.0, 7850.0, centre - mesh.nodes[-1])
    np.testing.assert_allclose(M, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("scheme, options", [("generalized-alpha", {"rho_inf": 1.0}), ("central-difference", {})])
def test_a_rigid_body_falls_with_the_acceleration_of_gravity(scheme, options):
    """Under a gravity g = -9.81 along z the reference node of the block entirely tied accelerates at g (the coupled
    mass and the weight of the cells go through T): the acceleration equals g to 1e-12 relative (generalized-alpha with
    rho_inf = 1, measured 3.8e-13; central differences, measured 2.1e-13; the solver at ``tol=1e-14``), and its
    other components stay 0 to 1e-9 of g (the weight acts on the centre of mass)."""
    mesh, setup = rigid_body()
    setup.gravity("g", z=-9.81)
    structure = setup.build()
    time = np.linspace(0.0, 0.02, 21)
    settings = dj.analysis.transient_settings(scheme=scheme, tol=1e-14, **options)
    result = dj.analysis.transient_analysis(structure, None, {"time": time}, settings=settings)
    acceleration = np.asarray(result.acceleration)[2:-1, -1]
    np.testing.assert_allclose(acceleration[:, 2], -9.81, rtol=1e-12)
    assert np.abs(acceleration[:, [0, 1]]).max() < 1e-9 * 9.81 and np.abs(acceleration[:, 3:]).max() < 1e-9 * 9.81


# ------------------------------------------------------------------------------------------ 3: the spreading
@pytest.mark.parametrize("weights", [None, "area", "table"])
def test_a_force_and_a_moment_spread_over_the_nodes_as_the_formula(weights):
    """A force F and a moment M on the reference node of a mean connection (reference off the centre of a face of 9
    nodes) load the nodes by f_i = w_i / W F + w_i (J^-1 (M + (x_r - c) x F)) x d_i written in NumPy, to 1e-13 relative
    (measured 3.9e-16), equal weights, ``"area"`` (the weights of a quad4 face, 1/16, 1/8, 1/4 of its area) and a table
    of weights; their resultant is F (1e-13) and their moment about the reference node is M (1e-13, measured 6e-16)."""
    mesh = box(2, 2, 2).with_points("RP", [[1.4, 0.3, 0.7]])
    face = mesh.node_sets["x1"]
    w = np.ones(face.size)
    given = None
    if weights == "area":
        given = "area"
        ordered = np.lexsort((mesh.nodes[face, 1], mesh.nodes[face, 2]))
        w = np.empty(face.size)
        w[ordered] = np.array([1 / 16, 1 / 8, 1 / 16, 1 / 8, 1 / 4, 1 / 8, 1 / 16, 1 / 8, 1 / 16])
    elif weights == "table":
        w = 1.0 + np.arange(face.size)
        given = np.zeros(mesh.n_nodes)
        given[face] = w
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.connection("load", nodes="x1", reference="RP", kind="mean", weights=given)
    F, M = np.array([10.0, -20.0, 30.0]), np.array([1.0, 2.0, -3.0])
    setup.force("push", nodes="RP", x=F[0], y=F[1], z=F[2], rx=M[0], ry=M[1], rz=M[2])
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    f = nodal(structure, structure.load())[face, :3]
    expected = nodal_forces(mesh.nodes, face, mesh.n_nodes - 1, w, F, M)
    np.testing.assert_allclose(f, expected, rtol=0, atol=1e-13 * np.abs(expected).max())
    np.testing.assert_allclose(f.sum(0), F, rtol=0, atol=1e-13 * np.abs(F).max())
    moment = np.cross(mesh.nodes[face] - mesh.nodes[-1], f).sum(0)
    np.testing.assert_allclose(moment, M, rtol=0, atol=1e-13 * np.abs(M).max())


def test_the_mean_connection_gives_the_rigid_motion_of_the_nodes_to_the_reference_node():
    """The nodes of the face moved as a rigid body (a + w x (x - c)) give the reference node the same rigid motion, on
    the 6 modes (3 translations, 3 rotations), to 1e-12 of the amplitude (measured 1.1e-16 relative): its translation is
    that of the point x_r and its rotation is w (u = Tq on the free dofs q that are the displacements of the
    face)."""
    mesh = box(2, 2, 2).with_points("RP", [[1.4, 0.3, 0.7]])
    face = mesh.node_sets["x1"]
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.connection("mean", nodes="x1", reference="RP", kind="mean")
    structure = setup.build()
    dofmap = structure.dofmap
    where = {int(g): k for k, g in enumerate(np.asarray(dofmap.free))}
    for mode in range(6):
        a, w = np.zeros(3), np.zeros(3)
        (a if mode < 3 else w)[mode % 3] = 1e-3
        field = a + np.cross(w, mesh.nodes[face] - mesh.nodes[-1])
        q = np.zeros(dofmap.n_free)
        for i, node in enumerate(face):
            for c in range(3):
                q[where[6 * int(node) + c]] = field[i, c]
        u = np.asarray(dofmap.expand(jnp.asarray(q)))
        np.testing.assert_allclose(u[-1], [*a, *w], rtol=0, atol=1e-12 * 1e-3)


# ------------------------------------------------------------------------------------------ 4: equivalence
def test_a_force_on_a_mean_reference_at_the_centre_is_a_total_force_on_the_face():
    """A console loaded by F on the reference node (at the centre of its end face) of a mean connection with equal
    weights equals the same console loaded by ``force(..., total=True)`` on the face: the displacements of the nodes
    agree to 1e-11 relative (measured 7.4e-13 at the default solver tolerance, ``tol=1e-12`` here; 2.4e-12 on the
    runner of GitHub), the nodal forces F / n being the same."""
    mesh = box(10, 2, 2, 1.0, 0.1, 0.1).with_points("TIP", [[1.0, 0.05, 0.05]])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    other = setup.copy()
    setup.connection("load", nodes="x1", reference="TIP", kind="mean")
    setup.force("push", nodes="TIP", z=-100.0)
    other.force("tip", nodes="x1", z=-100.0, total=True)
    u = np.asarray(dj.analysis.static_analysis(setup.build(), tol=1e-12).displacement)[:-1, :3]
    v = np.asarray(dj.analysis.static_analysis(other.build(), tol=1e-12).displacement)[:-1, :3]
    np.testing.assert_allclose(u, v, rtol=0, atol=1e-11 * np.abs(v).max())


# ------------------------------------------------------------------------------------------ 5: energy and reaction
def test_the_reaction_moment_of_a_twisted_bar_is_clapeyron_and_the_support_equilibrium():
    """A bar clamped at x = 0 whose end face is tied to a reference node on its axis, turned by theta_x = 1e-3: the
    reaction moment M of the reference node satisfies M theta = 2 W (W the strain energy of the displacement) to 1e-10
    relative (measured 8.6e-15), and equals the torque that the clamp resists (the sum of the moments of its reactions
    about the axis) to 1e-9 of M (measured 1.9e-14): the reaction is the force that the relations carry
    (r_P + B_S^T r_S)
        since the reference node has no cell stiffness of its own (its row of the stiffness is zero)."""
    mesh = box(8, 2, 2, 1.0, 0.1, 0.1).with_points("RP", [[1.0, 0.05, 0.05]])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.connection("end", nodes="x1", reference="RP")
    theta = 1e-3
    setup.displacement("twist", nodes="RP", x=0.0, y=0.0, z=0.0, rx=theta, ry=0.0, rz=0.0)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    u = jnp.asarray(result.displacement)
    work = float(structure.strain_energy(u))
    M = float(result.reactions[-1, 3])
    assert M != 0.0 and abs(M * theta - 2 * work) <= 1e-10 * 2 * work
    clamp = mesh.node_sets["x0"]
    reactions = np.asarray(result.reactions)[clamp, :3]
    torque = np.cross(mesh.nodes[clamp] - mesh.nodes[-1], reactions)[:, 0].sum()
    assert abs(M + torque) <= 1e-9 * abs(M)


# ------------------------------------------------------------------------------------------ 6: plane, axisymmetry
def test_in_plane_the_mean_connection_spreads_a_force_and_a_moment_and_the_rigid_one_is_refused():
    """On a quad4 plane-strain mesh, a force and the reference node of a mean connection (3 nodes of the edge x = 1,
    equal weights, the reference off their centre) load the nodes by the planar formula f_i = w_i / W F + w_i M' (-d_y,
    d_x) / J, with the moment of the force about the centre, to 1e-13 relative (measured 1.7e-16); ``"rigid"`` is
    refused at the build (the rotation about z has no dof of a planar model)."""
    mesh = grid(2, 2).with_points("RP", [[1.3, 0.2]])
    setup = Setup(mesh)
    setup.elements("flat", formulation="plane_strain")
    setup.material("steel", **STEEL)
    setup.connection("load", nodes="x1", reference="RP", kind="mean")
    F = np.array([5.0, -8.0])
    setup.force("push", nodes="RP", x=F[0], y=F[1])
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    structure = setup.build()
    face = mesh.node_sets["x1"]
    d = mesh.nodes[face, :2] - mesh.nodes[face, :2].mean(0)
    e = mesh.nodes[-1, :2] - mesh.nodes[face, :2].mean(0)
    J = (d ** 2).sum()
    moment = e[0] * F[1] - e[1] * F[0]
    expected = F / face.size + moment / J * np.stack([-d[:, 1], d[:, 0]], 1)
    f = nodal(structure, structure.load())[face, :2]
    np.testing.assert_allclose(f, expected, rtol=0, atol=1e-13 * np.abs(expected).max())
    np.testing.assert_allclose(f.sum(0), F, rtol=0, atol=1e-13 * np.abs(F).max())
    rigid = Setup(mesh)
    rigid.elements("flat", formulation="plane_strain")
    rigid.material("steel", **STEEL)
    rigid.connection("tie", nodes="x1", reference="RP")
    with raises(ValueError, "connection 'tie': kind='rigid' in a planar model"):
        rigid.build()


def test_in_axisymmetry_only_the_translation_along_the_axis_is_rigid():
    """In an axisymmetric model ``components="y"`` (the default) ties the axial displacement of the nodes to that of
    the reference node (equal to 1e-13 relative, measured 0), the other components are refused with the reason."""
    mesh = grid(2, 2, 1.0, 1.0).with_points("RP", [[0.0, 1.0]])
    setup = Setup(mesh)
    setup.elements("rev", formulation="axisymmetric")
    setup.material("steel", **STEEL)
    setup.displacement("base", nodes="y0", y=0.0)
    top = [6, 7, 8]
    setup.connection("cap", nodes=top, reference="RP")
    setup.displacement("push", nodes="RP", y=-1e-4)
    u = np.asarray(dj.analysis.static_analysis(setup.build()).displacement)
    np.testing.assert_allclose(u[top, 1], -1e-4, rtol=1e-13)
    bad = Setup(mesh)
    bad.elements("rev", formulation="axisymmetric")
    bad.material("steel", **STEEL)
    bad.connection("cap", nodes=top, reference="RP", components="xy")
    with raises(ValueError, "connection 'cap': components='xy' in an axisymmetric model"):
        bad.build()


# ------------------------------------------------------------------------------------------ 7: refusals
def test_the_refusals_name_the_connection_and_say_what_to_do():
    """Each refusal is a message that names the declaration (a `pytest.raises` with ``match``)."""
    mesh = box(2, 2, 2).with_points("RP", [[1.4, 0.3, 0.7]]).with_points("OTHER", [[3.0, 0.0, 0.0]])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    with raises(ValueError, "connection 'c': kind='slide' is one of ['rigid', 'mean']"):
        setup.connection("c", nodes="x1", reference="RP", kind="slide")
    with raises(ValueError, "connection 'c': reference is the region of one node"):
        setup.connection("c", nodes="x1", reference="x0")
    with raises(ValueError, "is among the nodes of the region"):
        setup.connection("c", nodes=[*mesh.node_sets["x1"], mesh.n_nodes - 2], reference="RP")
    with raises(ValueError, "weights= weighs the mean motion"):
        setup.connection("c", nodes="x1", reference="RP", weights="area")
    with raises(ValueError, "components has each of"):
        setup.connection("c", nodes="x1", reference="RP", components="xx")
    with raises(ValueError, "the weights are positive on the region"):
        setup.connection("c", nodes="x1", reference="RP", kind="mean", weights=np.zeros(mesh.n_nodes))
    aligned = Setup(mesh)
    aligned.material("steel", **STEEL)
    line = mesh.nodes[:, 1] == 0
    line &= mesh.nodes[:, 2] == 0
    aligned.connection("c", nodes=np.flatnonzero(line[:-2]), reference="RP", kind="mean", components="xyzrxryrz")
    with raises(ValueError, "connection 'c': kind='mean' needs the rotation of its nodes"):
        aligned.build()
    pinned = Setup(mesh)
    pinned.material("steel", **STEEL)
    pinned.connection("c", nodes="x1", reference="RP")
    pinned.displacement("hold", nodes=[int(mesh.node_sets["x1"][0])], z=0.0)
    with raises(ValueError, "connection 'c': the node"):
        pinned.build()
    twice = Setup(mesh)
    twice.material("steel", **STEEL)
    twice.constraint("skew", [("x1", "x", 1.0), ("RP", "x", -1.0)])
    twice.connection("c", nodes="x1", reference="RP")
    with raises(ValueError, "is the slave of an equation of constraint 'skew' too"):
        twice.build()
    contact = Setup(mesh)
    contact.material("steel", **STEEL)
    contact.connection("c", nodes="x1", reference="RP")
    contact.rigid("floor", point=(0.0, 0.0, -1.0), normal=(0.0, 0.0, 1.0))
    contact.contact("touch", slave="z0", master="floor")
    with raises(ValueError, "or the reference node of the connections ['c']) and the contacts ['touch']"):
        contact.build()


def test_a_node_of_two_rigid_connections_is_refused_unless_they_have_one_reference_node():
    """Two faces that share an edge, tied to two reference nodes: each node of the edge would follow one of the two
    rigid motions only, the first declared (the other face is then no rigid face): refused in both orders of the
    declarations. Tied to the same reference node the equations of the edge are the same: the displacements equal those
    of one connection of the two faces, 1e-12 of the largest (measured 0)."""
    mesh = box(2, 2, 2).with_points("A", [[1.0, 0.5, 0.5]]).with_points("B", [[0.5, 1.0, 0.5]])
    faces = {"first": "x1", "second": "y1"}
    for order in (("first", "second"), ("second", "first")):
        setup = steel(mesh)
        for name in order:
            setup.connection(name, nodes=faces[name], reference="A" if name == "first" else "B")
        with raises(ValueError, f"connection '{order[1]}': 3 of its nodes are tied along x by the connection "
                                f"'{order[0]}' too"):
            setup.build()
    results = []
    for names in (["x1", "y1"], [["x1", "y1"]]):
        setup = steel(mesh, clamp="z0")
        edge = np.union1d(*(mesh.node_sets[n] for n in ("x1", "y1")))
        low = mesh.node_sets["z0"]
        for k, region in enumerate(names):
            nodes = np.setdiff1d(edge if isinstance(region, list) else mesh.node_sets[region], low)
            setup.connection(f"tie{k}", nodes=nodes, reference="A")
        setup.force("push", nodes="A", x=1e4, rz=2e3)
        results.append(np.asarray(dj.analysis.static_analysis(setup.build()).displacement))
    np.testing.assert_allclose(results[0], results[1], rtol=0, atol=1e-12 * np.abs(results[1]).max())


# ------------------------------------------------------------------------------------------ 8: derivatives, mapping
def test_derivatives_of_the_reference_displacement_and_the_batch():
    """The derivative of the displacement of the reference node of a mean connection in the modulus ``steel.E`` and
    in the force equals the central finite difference: to 1e-7 relative in E (step 3e-5: the residual 1e-12 of the
    solver over h, 3e-8, and h^2 of a function of 1 / E; measured 4.3e-9, and 4.6e-8 on the runner of GitHub), to 1e-8
    in the force (step 1e-2, linear; measured 2.7e-11); the solver at ``tol=1e-12``. ``jax.vmap`` over 4 forces equals
    the loop to 1e-11 relative (measured 1.3e-13, 1.3e-12 with the instructions AVX2 alone)."""
    mesh = box(4, 2, 2, 1.0, 0.1, 0.1).with_points("TIP", [[1.0, 0.05, 0.05]])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.connection("load", nodes="x1", reference="TIP", kind="mean")
    setup.force("push", nodes="TIP", z=-100.0)
    structure = setup.build()

    def tip(values):
        return dj.analysis.static_analysis(structure, values, tol=1e-12).displacement[-1, 2]

    values = {"steel.E": jnp.asarray(E), "push.z": jnp.asarray(-100.0)}
    grad = jax.grad(tip)(values)
    for key, base, h, rtol in (("steel.E", E, 3e-5, 1e-7), ("push.z", -100.0, 1e-2, 1e-8)):
        up, down = dict(values), dict(values)
        up[key], down[key] = jnp.asarray(base * (1 + h)), jnp.asarray(base * (1 - h))
        fd = (float(tip(up)) - float(tip(down))) / (2 * base * h)
        assert abs(float(grad[key]) - fd) <= rtol * abs(fd)
    forces = jnp.asarray([-100.0, -50.0, 25.0, 80.0])
    batch = jax.vmap(lambda f: tip({"push.z": f}))(forces)
    loop = jnp.stack([tip({"push.z": f}) for f in forces])
    np.testing.assert_allclose(np.asarray(batch), np.asarray(loop), rtol=1e-11)


def test_the_mapping_round_trips_the_connections():
    """``to_mapping`` writes the kind (as ``"tie"``), the components and the weights only when they are not
    defaults, and ``from_mapping`` gives back the same mapping (exact); the schema is `SCHEMA`."""
    mesh = box(2, 2, 2).with_points("RP", [[1.4, 0.3, 0.7]]).with_points("Q", [[3.0, 0.3, 0.7]])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.connection("tie", nodes="x1", reference="RP")
    table = np.zeros(mesh.n_nodes)
    table[mesh.node_sets["x0"]] = np.arange(1, 10)
    setup.connection("spread", nodes="x0", reference="Q", kind="mean", components="xyz", weights=table)
    mapping = setup.to_mapping()
    assert mapping["schema"] == SCHEMA
    bodies = {d["name"]: d for d in mapping["declarations"]}
    assert set(bodies["tie"]) == {"kind", "name", "nodes", "reference", "values"}
    assert bodies["spread"]["tie"] == "mean" and bodies["spread"]["components"] == "xyz"
    assert bodies["spread"]["weights"] == table.tolist()
    again = Setup.from_mapping(mapping, mesh)
    assert again.to_mapping() == mapping


# ------------------------------------------------------------------------------------------ 8b: the review of T05.2
def mean_motion(x, reference, u):
    """The mean displacement and rotation of the nodes ``x`` [n, 3] moving by ``u`` [n, 3], at ``reference``: the rigid
    motion a + w x (x - x_r) of least squares, by `numpy.linalg.lstsq` (equal weights)."""
    rows = np.concatenate([np.concatenate([np.eye(3), -skew(d)], axis=1) for d in x - reference])
    return np.linalg.lstsq(rows, u.ravel(), rcond=None)[0]


SIX = {"x": 1e-4, "y": -2e-4, "z": 3e-4, "rx": 1e-4, "ry": 2e-4, "rz": -3e-4}


@pytest.mark.parametrize("names", [("x", "y", "z", "rx", "ry", "rz"), ("rx", "ry", "rz"), ("x", "y", "z"),
                                   ("x", "rz"), ("y",)])
def test_the_mean_motion_of_a_face_is_imposed_by_its_reference_node(names):
    """The reference node of a mean connection prescribed along ``names``, at the centre of the face and at 12 places
    drawn around it: the model builds (its slaves are chosen together, `_connections._slaves`; one by one, 30 of 30
    builds were refused with the six dofs, 7 of 30 with the translations), the mean motion of the face (the rigid motion
    of least squares, `mean_motion`) is the one imposed, to 1e-12 of its largest component (measured 3e-15), and the
    reactions balance, force and moment, to 1e-9 of the largest (measured 1.3e-14); Clapeyron: the work of the
    reference node is twice the strain energy, 1e-9 (measured 1.3e-14)."""
    rng = np.random.default_rng(3)
    imposed = {c: SIX[c] for c in names}
    for k in range(13):
        ref = np.array([1.0, 0.5, 0.5]) if k == 0 else rng.uniform(0.0, 1.5, 3)
        mesh = box(2, 2, 2).with_points("RP", [ref])
        setup = steel(mesh, "x0")
        setup.connection("mean", nodes="x1", reference="RP", kind="mean")
        setup.displacement("drive", nodes="RP", **imposed)
        structure = setup.build()
        if k > 2:
            continue                                                       # the choice of the slaves alone
        result = dj.analysis.static_analysis(structure)
        u, reactions = np.asarray(result.displacement), np.asarray(result.reactions)
        face = mesh.node_sets["x1"]
        motion = mean_motion(mesh.nodes[face], ref, u[face, :3])
        size = np.abs(motion).max()
        np.testing.assert_allclose(u[-1], motion, rtol=0, atol=1e-12 * size)
        for c, value in imposed.items():
            assert u[-1, "x y z rx ry rz".split().index(c)] == value
        assert np.abs(reactions[:, :3].sum(0)).max() <= 1e-9 * np.abs(reactions).max()
        moment = np.cross(mesh.nodes - ref, reactions[:, :3]).sum(0) + reactions[-1, 3:]
        assert np.abs(moment).max() <= 1e-9 * np.abs(reactions).max()
        work = float(structure.strain_energy(jnp.asarray(u)))
        assert abs(reactions[-1] @ u[-1] - 2 * work) <= 1e-9 * 2 * work


def test_a_mean_connection_without_free_nodes_is_refused_with_the_reason():
    """The mean motion of a face whose nodes are all held but one cannot be imposed along six dofs: refused, the
    message counts the dofs that remain."""
    mesh = box(2, 2, 2).with_points("RP", [[1.0, 0.5, 0.5]])
    setup = steel(mesh, "x0")
    setup.displacement("held", nodes=mesh.node_sets["x1"][1:], x=0.0, y=0.0, z=0.0)
    setup.connection("mean", nodes="x1", reference="RP", kind="mean")
    setup.displacement("drive", nodes="RP", **SIX)
    with raises(ValueError, "connection 'mean': 6 of the translations and rotations of its reference node are "
                            "prescribed or tied by another relation"):
        setup.build()


def test_the_order_of_a_mean_and_a_rigid_connection_changes_nothing():
    """The mean motion of a face follows P, a node that the rigid connection "arm" ties to RP, whose motion is imposed:
    in both orders of the declarations the mean motion of the face is the rigid motion of RP at P (1e-12 of it,
    measured 4e-16): it was lost when "mean" came first. A mean connection driven by its reference node beside a rigid
    face that shares an edge with it: the face stays rigid, to 1e-13 of its displacement (measured 0), and the
    displacements of the two orders are equal (1e-12, measured 0)."""
    mesh = box(2, 2, 2).with_points("P", [[1.2, 0.4, 0.5]]).with_points("RP", [[2.0, 0.5, 0.5]])
    face = mesh.node_sets["x1"]
    motion = np.array([1e-3, 0.0, -5e-4, 0.0, 2e-4, 1e-4])
    for rigid_first in (True, False):
        setup = steel(mesh, "x0")
        both = [lambda: setup.connection("arm", nodes="P", reference="RP"),
                lambda: setup.connection("mean", nodes="x1", reference="P", kind="mean")]
        for declare in (both if rigid_first else both[::-1]):
            declare()
        setup.displacement("drive", nodes="RP", **dict(zip(("x", "y", "z", "rx", "ry", "rz"), motion)))
        u, _ = solved(setup)
        at_p = motion[:3] + np.cross(motion[3:], mesh.nodes[-2] - mesh.nodes[-1])
        np.testing.assert_allclose(u[-2], [*at_p, *motion[3:]], rtol=0, atol=1e-15)
        np.testing.assert_allclose(mean_motion(mesh.nodes[face], mesh.nodes[-2], u[face, :3]), u[-2], rtol=0,
                                   atol=1e-12 * 1e-3)
    mesh = box(2, 2, 2).with_points("A", [[1.0, 0.5, 0.5]]).with_points("B", [[0.5, 0.0, 0.5]])
    edge, b = mesh.node_sets["y0"], mesh.n_nodes - 1
    fields = []
    for rigid_first in (True, False):
        setup = steel(mesh, "y1")
        both = [lambda: setup.connection("rigid", nodes="y0", reference="B"),
                lambda: setup.connection("mean", nodes="x1", reference="A", kind="mean", components="xyz")]
        for declare in (both if rigid_first else both[::-1]):
            declare()
        setup.displacement("drive", nodes="A", x=1e-4)
        u, _ = solved(setup)
        expected = u[b, :3] + np.cross(u[b, 3:], mesh.nodes[edge] - mesh.nodes[b])
        np.testing.assert_allclose(u[edge, :3], expected, rtol=0, atol=1e-13 * np.abs(expected).max())
        fields.append(u)
    np.testing.assert_allclose(fields[0], fields[1], rtol=0, atol=1e-12 * 1e-4)


def test_two_imposed_mean_motions_share_the_nodes_of_an_edge():
    """Two mean connections whose reference nodes have an imposed motion, on two faces with a common edge and on a face
    and a part of it: each chose its slaves without those of the other, and 22 pairs of faces of 48 were refused, their
    equations independent. The 30 pairs of adjacent faces of a cube build, by their translations and by their six dofs;
    for a pair of each kind, the mean motions are those imposed, in both orders of the declarations (1e-12 of them,
    measured 1e-15), the two displacements are equal (1e-10, measured 5e-15) and the work of the reactions is twice the
    energy (1e-9, measured 1.5e-15). Dependent equations are refused, the dofs that remain counted: one face twice; two
    halves of a face with three aligned nodes in common (a rotation about their line, 11 equations of 12)."""
    plain = box(2, 2, 2)
    faces = {name: plain.node_sets[name] for name in ("x0", "x1", "y0", "y1", "z0", "z1")}

    def declared(first, second, components, order=(0, 1), clamp=None):
        regions = [first, second]
        mesh = plain.with_points("P0", [plain.nodes[first].mean(0) + [0.1, 0.0, 0.2]])
        mesh = mesh.with_points("P1", [plain.nodes[second].mean(0) - [0.0, 0.3, 0.1]])
        setup = steel(mesh, clamp)
        for k in order:
            setup.connection(f"mean{k}", nodes=regions[k], reference=f"P{k}", kind="mean", components=components)
            setup.displacement(f"drive{k}", nodes=f"P{k}",
                               **{c: (1 - 3 * k) * SIX[c] for c in ("x y z" if components else " ".join(SIX)).split()})
        return setup

    for first, second in itertools.permutations(faces, 2):
        if first[0] != second[0]:
            for components in ("xyz", None):
                declared(faces[first], faces[second], components).build()
    for first, second in ((faces["x1"], faces["y1"]), (faces["x1"], faces["x1"][:4])):
        fields = []
        for order in ((0, 1), (1, 0)):
            setup = declared(first, second, None, order, clamp="x0" if second.size == 4 else "z0")
            structure = setup.build()
            result = dj.analysis.static_analysis(structure)
            u, reactions = np.asarray(result.displacement), np.asarray(result.reactions)
            for k, region in enumerate((first, second)):
                at = plain.n_nodes + k
                motion = mean_motion(plain.nodes[region], structure.mesh.nodes[at], u[region, :3])
                imposed = (1 - 3 * k) * np.array(list(SIX.values()))
                np.testing.assert_allclose(motion, imposed, rtol=0, atol=1e-12 * 6e-4)
            work = 2 * float(structure.strain_energy(jnp.asarray(u)))
            assert abs((reactions[-2:] * u[-2:]).sum() - work) <= 1e-9 * work
            fields.append(u)
        np.testing.assert_allclose(fields[0], fields[1], rtol=0, atol=1e-10 * np.abs(fields[0]).max())
    for halves in ((faces["x1"][:6], faces["x1"][3:]), (faces["x1"][3:], faces["x1"][:6])):
        with raises(ValueError, "and 5 independent dofs only are free to do so"):
            declared(*halves, None).build()
    with raises(ValueError, "connection 'mean1': 3 of the translations of its reference node are prescribed or tied by "
                            "another relation, so that its nodes must follow them, and 0 independent dofs only"):
        centre = plain.nodes[faces["x1"]].mean(0)
        setup = steel(plain.with_points("P0", [centre]).with_points("P1", [centre]), "x0")
        for k in (0, 1):
            setup.connection(f"mean{k}", nodes="x1", reference=f"P{k}", kind="mean", components="xyz")
            setup.displacement(f"drive{k}", nodes=f"P{k}", x=1e-4, y=0.0, z=0.0)
        setup.build()


def test_a_mean_motion_imposed_to_a_rigid_face_moves_its_reference_node():
    """A face tied to RP, free, and the mean motion of the same face imposed by P: the dofs of RP are the slaves, it has
    the rigid motion of P (1e-12 of it, measured 2e-16), in both orders of the declarations. With some nodes of the
    face out of the rigid connection too: the mean motion of the face is the one imposed (1e-12, measured 7e-16)."""
    mesh = box(2, 2, 2).with_points("P", [[1.0, 0.5, 0.5]]).with_points("RP", [[1.2, 0.4, 0.5]])
    face, (p, rp) = mesh.node_sets["x1"], (mesh.n_nodes - 2, mesh.n_nodes - 1)
    imposed = np.array(list(SIX.values()))
    for tied in (face, face[:6]):
        for rigid_first in (True, False):
            setup = steel(mesh, "x0")
            both = [lambda: setup.connection("rigid", nodes=tied, reference="RP"),
                    lambda: setup.connection("mean", nodes="x1", reference="P", kind="mean")]
            for declare in (both if rigid_first else both[::-1]):
                declare()
            setup.displacement("drive", nodes="P", **SIX)
            u, _ = solved(setup)
            np.testing.assert_allclose(mean_motion(mesh.nodes[face], mesh.nodes[p], u[face, :3]), imposed, rtol=0,
                                       atol=1e-12 * 3e-4)
            if tied.size == face.size:
                at = imposed[:3] + np.cross(imposed[3:], mesh.nodes[rp] - mesh.nodes[p])
                np.testing.assert_allclose(u[rp], [*at, *imposed[3:]], rtol=0, atol=1e-12 * 3e-4)


def test_rigid_connections_in_a_loop_are_refused():
    """The reference node of each rigid connection among the nodes of the next, in a loop of two or three: none carries
    the motion; refused by their names. The chain (the loop open) builds."""
    mesh = box(2, 2, 2).with_points("A", [[1.2, 0.5, 0.5]]).with_points("B", [[1.5, 0.6, 0.5]]).with_points(
        "C", [[2.0, 0.1, 0.3]])
    a, b, c = range(mesh.n_nodes - 3, mesh.n_nodes)
    face = mesh.node_sets["x1"]
    for closed in (True, False):
        for links in ((("one", [*face, b], "A"), ("two", [a], "B")),
                      (("one", [*face, c], "A"), ("two", [a], "B"), ("three", [b], "C"))):
            setup = steel(mesh, "x0")
            for name, nodes, reference in links:
                setup.connection(name, nodes=nodes if closed or name != "one" else face, reference=reference)
            if closed:
                with raises(ValueError, f"connections {[name for name, *_ in links]}: the reference node of each one "
                                        "is among the nodes of the next, in a loop"):
                    setup.build()
            else:
                setup.build()


def test_a_chain_of_rigid_connections_is_one_connection():
    """A face tied to RP1, RP1 tied to RP2: the rotations of RP1 follow too (it was a hinge, and the moment of RP2 17
    times too small). The solid moves as with the face tied to RP2, and RP2 has the same displacements under a force and
    the same reactions under an imposed motion: 1e-10 of the largest (measured 0)."""
    mesh = box(4, 2, 2, 1.0, 0.1, 0.1).with_points("RP1", [[1.0, 0.05, 0.05]]).with_points("RP2", [[1.5, 0.02, 0.05]])
    for load in ({"z": -100.0}, {"x": 0.0, "y": 0.0, "z": 0.0, "rx": 1e-3, "ry": 0.0, "rz": 1e-3}):
        found = []
        for chain in (True, False):
            setup = steel(mesh, "x0")
            if chain:
                setup.connection("wrist", nodes="RP1", reference="RP2")
            setup.connection("face", nodes="x1", reference="RP1" if chain else "RP2")
            (setup.force if len(load) == 1 else setup.displacement)("load", nodes="RP2", **load)
            u, reactions = solved(setup)
            found.append((np.delete(u, -2, axis=0), np.delete(reactions, -2, axis=0)))
        (u, r), (v, q) = found
        np.testing.assert_allclose(u, v, rtol=0, atol=1e-10 * np.abs(v).max())
        np.testing.assert_allclose(r, q, rtol=0, atol=1e-10 * np.abs(q).max())


def test_the_mapping_keeps_the_supports_driven_by_a_force():
    """The supports driven by a force (``z_force=``): ``from_mapping`` of the mapping gives the same mapping, value
    included (exact)."""
    setup = steel(box(2, 1, 1), "x0")
    setup.displacement("press", nodes="x1", z_force=-100.0)
    mapping = setup.to_mapping()
    again = Setup.from_mapping(mapping, box(2, 1, 1))
    assert again.to_mapping() == mapping and mapping["declarations"][-1]["values"]["z_force"] == -100.0


def tied_bar(kind, components=None, ref=(1.2, 0.05, 0.05), nodes="x1"):
    """A bar of 6 x 2 x 2 hex8 cells (1 x 0.1 x 0.12 m) clamped at x = 0, damped, its end tied to ``ref``."""
    mesh = box(6, 2, 2, 1.0, 0.1, 0.12).with_points("RP", [ref])
    setup = steel(mesh, "x0")
    setup.damping(mass=20.0, stiffness=1e-6)
    setup.connection("tie", nodes=nodes, reference="RP", kind=kind, components=components)
    return mesh, setup


def sprung_bar():
    """The same bar without connection: a rotational spring between two nodes of its end, and a relation."""
    plain = box(6, 2, 2, 1.0, 0.1, 0.12)
    end = [int(n) for n in plain.node_sets["x1"]]
    mesh = plain.with_cells("bush", [[end[0], end[8]]], element_set="spring")
    setup = steel(mesh, "x0")
    setup.elements("bushing", cells="spring", formulation="spring", x=1e3, y=1e3, z=1e3, rx=1e2, ry=1e2, rz=1e2)
    setup.damping(mass=20.0, stiffness=1e-6)
    setup.displacement("turn", nodes=[end[0]], rx=0.0, ry=0.0, rz=0.0)
    setup.constraint("level", [([end[3]], "z", 1.0), ([end[4]], "z", -1.0)])
    return mesh, setup


@pytest.mark.parametrize("model", ["rigid", "mean", "spring and constraint"])
def test_the_modal_superposition_takes_the_relations_of_a_model_with_rotations(model):
    """The responses on the modes of a model with rotations and relations (the check of the supports read the relations
    on 3 dofs per node: « index 124 exceeds matrix dimension 64 »): the harmonic response on 40 modes with the static
    correction against the direct one, 1e-5 of the largest displacement (the modes left out; measured 1.2e-6 rigid,
    1.3e-6 mean, 4.7e-8 for a rotational spring and a constraint, the bug of main), the transient one 1e-5 (measured
    7.3e-7, 8.0e-7 and 2.9e-8)."""
    mesh, setup = sprung_bar() if model.startswith("spring") else tied_bar(model)
    setup.force("tip", nodes="x1" if model.startswith("spring") else "RP", z=-100.0)
    structure = setup.build()
    path = {"frequency": np.array([20.0, 90.0])}
    direct = np.asarray(dj.analysis.harmonic_analysis(structure, None, path).displacement)
    modal = np.asarray(dj.analysis.harmonic_analysis(
        structure, None, path, settings=dj.analysis.harmonic_settings(method="modal", modes=40)).displacement)
    assert np.abs(direct - modal).max() <= 1e-5 * np.abs(direct).max()
    time = np.linspace(0.0, 1e-2, 101)
    path = {"time": time, "tip.z": -100.0 * np.sin(300.0 * time) ** 2}
    full = np.asarray(dj.analysis.transient_analysis(
        structure, None, path, settings=dj.analysis.transient_settings(rho_inf=1.0)).displacement)
    few = np.asarray(dj.analysis.transient_analysis(
        structure, None, path, settings=dj.analysis.transient_settings(rho_inf=1.0, modes=40)).displacement)
    assert np.abs(full - few).max() <= 1e-5 * np.abs(full).max()


def test_the_modal_superposition_says_that_a_tied_body_is_not_held():
    """The bar without its clamp, its end tied to a free reference node: the static correction has no K^-1, refused with
    the count of the free modes (6: the bar and its reference node move together), not by a singular factorization.
    Held by its reference node alone (its six dofs): accepted."""
    for held in (False, True):
        mesh = box(3, 1, 1, 1.0, 0.1, 0.12).with_points("RP", [[1.2, 0.05, 0.05]])
        setup = steel(mesh)
        setup.connection("tie", nodes="x1", reference="RP")
        setup.force("tip", nodes="x0", z=-100.0)
        if held:
            setup.displacement("hold", nodes="RP", x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
        structure, path = setup.build(), {"frequency": np.array([20.0])}
        settings = dj.analysis.harmonic_settings(method="modal", modes=20)
        if held:
            u = dj.analysis.harmonic_analysis(structure, None, path, settings=settings).displacement
            assert np.isfinite(u).all()
        else:
            with raises(ValueError, "6 of their 12 rigid-body modes"):
                dj.analysis.harmonic_analysis(structure, None, path, settings=settings)


def test_a_motion_of_the_reference_node_that_the_nodes_leave_free_is_refused():
    """A rigid connection on a line, along an axis or not, the reference node on it to round-off or not, or on one node,
    leaves rotations of its reference node without stiffness (« Factor is exactly singular » at the solve): refused at
    the build, naming the connection and the motion. Held by a displacement, or a second connection on the reference
    node that holds it, the model builds and solves. A component left out (``"xyzrx"``) is named too."""
    mesh = box(2, 2, 2)
    x = mesh.nodes
    diagonal = np.flatnonzero((np.abs(x[:, 0] - x[:, 1]) < 1e-12) & (x[:, 2] == 1.0))
    along = np.flatnonzero((x[:, 1] == 1.0) & (x[:, 2] == 1.0))
    corner = np.flatnonzero((x == 1.0).all(axis=1))
    for nodes, ref, count, motion in ((diagonal, (2.0, 2.0, 1.0), "1 motion", "node 27 rx 1, node 27 ry 1"),
                                      (along, (2.0, 1.0, 1.0), "1 motion", "node 27 rx 1"),
                                      (along, (2.0, 0.7 + 0.1 + 0.2, 1.0), "1 motion", "node 27 rx 1"),
                                      (diagonal, (0.3, 0.9, 0.2), "1 motion", "node 27 x"),
                                      (corner, (1.5, 0.8, 1.1), "3 motions", "node 27 ")):
        setup = steel(mesh.with_points("RP", [ref]), "z0")
        setup.connection("tie", nodes=nodes, reference="RP")
        setup.force("load", nodes="RP", z=-1e3)
        with raises(ValueError, f"connection 'tie': the tied nodes leave {count} of the reference node free, e.g. "
                                f"{motion}"):
            setup.build()
        held = setup.copy()
        if count == "1 motion":
            held.displacement("hold", nodes="RP", rx=0.0)
            u, _ = solved(held)
            assert np.isfinite(u).all() and abs(u[-1, 2]) > 0.0
        setup.connection("second", nodes=np.setdiff1d(mesh.node_sets["x1"], np.append(nodes, mesh.node_sets["z0"])),
                         reference="RP")
        assert np.isfinite(solved(setup)[0]).all()
    setup = steel(mesh.with_points("RP", [[1.0, 0.5, 0.5]]), "x0")
    setup.connection("twist", nodes="x1", reference="RP", kind="mean", components="xyzrx")
    setup.force("torque", nodes="RP", rx=1.0)
    with raises(ValueError, "connection 'twist': the tied nodes leave 2 motions of the reference node free"):
        setup.build()


def test_a_round_off_is_no_arm_and_a_far_reference_node_is_no_singularity():
    """Three nodes on a line through the reference node but for a node off by 6e-17 to 1e-9 of their distance: their
    rotation about the line has no stiffness (the system was singular, or the reference node turned by 55 rad): refused,
    with the two other rotations held too. A face tied to a reference node up to 1e6 times its size away, for parts of
    1e-6 to 1e3 m: the model builds, as before."""
    plain = box(2, 2, 2, 1.0, 0.3, 0.7)
    line = np.flatnonzero((plain.nodes[:, 1] > 0.29) & (plain.nodes[:, 2] > 0.69))
    for noise in (5.6e-17, 1e-12, 1e-9):
        x = np.array(plain.nodes)
        x[line[1], 1] = plain.nodes[line[0], 1] + noise
        mesh = Mesh(x, plain.cells, plain.node_sets).with_points("RP", [[2.0, *x[line[0], 1:]]])
        for held in ({}, {"ry": 0.0, "rz": 0.0}):
            setup = steel(mesh, "z0")
            setup.connection("line", nodes=line, reference="RP")
            if held:
                setup.displacement("hold", nodes="RP", **held)
            with raises(ValueError, "connection 'line': the tied nodes leave 1 motion of the reference node free, e.g. "
                                    "node 27 rx 1"):
                setup.build()
    for size, distance in itertools.product((1e-6, 1e-3, 1.0, 1e3), (1.0, 1e3, 1e6)):
        away = size * (np.array([1.0, 0.5, 0.5]) + distance * np.array([0.6, 0.48, 0.64]))
        for kind in ("rigid", "mean"):
            setup = steel(box(2, 2, 2, size, size, size).with_points("RP", [away]), "x0")
            setup.connection("far", nodes="x1", reference="RP", kind=kind)
            setup.build()


def test_a_point_mass_on_the_reference_node_of_a_rigid_connection():
    """A mass (and its inertia) at the reference node of a rigid connection, of no other cell: its dofs get their
    stiffness from the tied nodes (it was refused: « no cell stiffens »), K is that without the mass and M has it on the
    six dofs of the reference node (1e-13 of the largest entry, measured 0)."""
    mesh = box(2, 2, 2).with_points("RP", [[1.4, 0.3, 0.7]])
    reference = mesh.n_nodes - 1
    matrices = []
    for massed in (False, True):
        m = mesh.with_cells("mass", [[reference]], element_set="lump") if massed else mesh
        setup = steel(m, "x0")
        setup.connection("tie", nodes="x1", reference="RP")
        if massed:
            setup.elements("lump", cells="lump", formulation="point_mass", mass=50.0, inertia_x=1.0, inertia_y=2.0,
                           inertia_z=3.0)
        structure = setup.build()
        matrices.append([np.asarray(A.todense()) for A in (structure.stiffness(), structure.mass())])
    (K, M), (K2, M2) = matrices
    added = np.zeros(M.shape[0])
    added[structure.dofmap.index[6 * reference:6 * reference + 6]] = [50.0, 50.0, 50.0, 1.0, 2.0, 3.0]
    np.testing.assert_allclose(K2, K, rtol=0, atol=1e-13 * np.abs(K).max())
    np.testing.assert_allclose(M2, M + np.diag(added), rtol=0, atol=1e-13 * np.abs(M2).max())


def test_the_dense_block_of_an_imposed_mean_motion_is_said(monkeypatch, caplog):
    """The reference node prescribed ties every dof of the nodes together, (3 n)^2 nonzeros in K: a WARNING of the build
    above `_connections.FILL` (5 millions; 700 here for 27 dofs), nothing when the reference node is free, nor when it
    is prescribed along x alone (n^2: the 9 dofs along x)."""
    from dyna_jax.model import _connections
    monkeypatch.setattr(_connections, "FILL", 700)
    sizes = []
    for driven in ({}, {"x": 1e-4}, {"x": 1e-4, "y": 0.0, "z": 0.0}):
        caplog.clear()
        setup = steel(box(2, 2, 2).with_points("RP", [[1.0, 0.5, 0.5]]), "x0")
        setup.connection("mean", nodes="x1", reference="RP", kind="mean", components="xyz")
        if driven:
            setup.displacement("drive", nodes="RP", **driven)
        sizes.append(setup.build().stiffness().pattern.csc.nnz)
        said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(said) == (len(driven) == 3) and all("connection 'mean'" in m and "27 dofs" in m for m in said)
    assert sizes[2] > sizes[0]


def test_area_weights_of_node_numbers_and_in_a_traced_function():
    """``weights="area"`` takes the nodes by number as by name (the same weights, exact), refuses the nodes that no
    facet of the region covers, and a setup declared under ``jax.jit`` gives the same displacement (1e-12 relative,
    measured 0)."""
    mesh = box(2, 2, 2).with_points("RP", [[1.0, 0.5, 0.5]])
    face = mesh.node_sets["x1"]
    weights = []
    for region in ("x1", face, face.tolist()):
        setup = steel(mesh)
        setup.connection("mean", nodes=region, reference="RP", kind="mean", weights="area")
        weights.append(setup._declarations["mean"].found["weights"])
    np.testing.assert_array_equal(weights[0], weights[1])
    np.testing.assert_array_equal(weights[0], weights[2])
    assert weights[0].sum() == pytest.approx(1.0, rel=1e-14)
    with raises(ValueError, "connection 'mean': weights='area': 1 of its 10 nodes are on no facet"):
        setup.connection("mean", nodes=np.append(face, 0), reference="RP", kind="mean", weights="area")

    def tip(modulus):
        setup = steel(mesh, "x0")
        setup.connection("mean", nodes="x1", reference="RP", kind="mean", weights="area")
        setup.force("load", nodes="RP", z=1.0)
        return dj.analysis.static_analysis(setup.build(), {"steel.E": modulus}).displacement[-1, 2]

    assert float(jax.jit(tip)(E)) == pytest.approx(float(tip(E)), rel=1e-12)


def test_moved_nodes_of_a_connection_are_refused(caplog):
    """The arms and the weights are those of the build: ``with_nodes`` refuses coordinates that move the tied nodes from
    their reference node (the displacements were those of the former arms), takes those that move other nodes or the
    whole mesh by a translation, and says at WARNING level that it cannot compare traced ones."""
    mesh, setup = block(ref=(1.4, 0.3, 0.7))
    structure = setup.build()
    x = np.array(mesh.nodes)
    with raises(ValueError, "with_nodes: the nodes of the connections ['tie'] move from their reference nodes"):
        structure.with_nodes(jnp.asarray(x * np.array([2.0, 1.0, 1.0])))
    inside = x.copy()
    inside[mesh.node_sets["x0"], 0] -= 0.1
    caplog.clear()
    structure.with_nodes(inside)
    structure.with_nodes(x + np.array([3.0, 0.1, -0.7]))
    assert not caplog.records
    jax.eval_shape(lambda s: structure.with_nodes(x + s * (inside - x)), 0.0)
    assert [r.levelno for r in caplog.records if "the connections ['tie']" in r.getMessage()] == [logging.WARNING]


def test_the_initial_velocity_goes_to_the_reference_node(caplog):
    """A free bar that starts at 1 m/s, its end tied rigidly: without velocity on the reference node its end starts at
    rest, a WARNING of the build names the connection; with it every node starts at 1 m/s (exact), without message."""
    mesh = box(4, 1, 1, 1.0, 0.1, 0.1).with_points("RP", [[1.0, 0.05, 0.05]])
    for last in (mesh.n_nodes - 1, mesh.n_nodes):
        caplog.clear()
        setup = steel(mesh)
        setup.connection("tie", nodes="x1", reference="RP")
        setup.initial_velocity("start", nodes=np.arange(last), x=1.0)
        structure = setup.build()
        said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        result = dj.analysis.transient_analysis(structure, None, {"time": np.linspace(0.0, 1e-5, 3)})
        velocity = np.asarray(result.velocity)[0, mesh.node_sets["x1"], 0]
        if last == mesh.n_nodes:
            assert not said and (velocity == 1.0).all()
        else:
            assert len(said) == 1 and "the rigid connection 'tie' follow its reference node 20" in said[0]
            assert (velocity == 0.0).all()


def test_the_details_of_the_declarations():
    """A force along a component that a reference node of no cell does not have is refused (it did nothing); a point of
    two coordinates in a 3D mesh too (its z was 0), and a reference node out of the plane of a planar model; ``repr``
    counts the weights instead of writing them; a mean connection of one node takes any weight (3 x / 3 differs from x
    by a rounding)."""
    mesh = box(2, 2, 2, 0.3, 0.7, 1.1).with_points("RP", [[0.3, 0.35, 0.55]])
    setup = steel(mesh, "x0")
    setup.connection("push", nodes="x1", reference="RP", kind="mean", components="x")
    setup.force("side", nodes="RP", x=1.0, y=1e3)
    with raises(ValueError, "force 'side': y= on the reference node 27 of the connection 'push'"):
        setup.build()
    with raises(ValueError, "with_points: points of two coordinates in a mesh whose nodes are not all in z = 0"):
        mesh.with_points("Q", [[1.0, 0.5]])
    flat = Setup(grid(2, 2).with_points("RP", [[2.0, 0.5, 5.0]]))
    flat.elements("flat", formulation="plane_strain")
    flat.material("steel", **STEEL)
    flat.connection("mean", nodes="x1", reference="RP", kind="mean")
    with raises(ValueError, "connection 'mean': the model is planar (z = 0) and its reference node, or one of its "
                            "nodes, is at z = 5"):
        flat.build()
    for weight in (3.0, 0.7):
        one = int(mesh.node_sets["x1"][4])
        setup = steel(mesh.with_points("AT", [mesh.nodes[one]]), "x0")
        setup.connection("one", nodes=[one], reference="AT", kind="mean", components="xyz",
                         weights=np.full(mesh.n_nodes + 1, weight))
        setup.force("load", nodes="AT", z=1.0)
        u, _ = solved(setup)
        assert (u[-1] == u[one]).all() and f"weights=[{mesh.n_nodes + 1} values]" in repr(setup)


# ------------------------------------------------------------------------------------------ 9: the real case
@pytest.mark.slow
def test_the_pulled_bolt_specimen_of_the_real_case():
    """The tet10 specimen of ``Hole_Bearing_SB_S355M_10_15.inp`` (HYTWIN_USECASES; 11163 nodes, 5288 tet10, the shell
    R3D4 of the bolt skipped) in linear elasticity (S355M, E = 2.1e5 MPa, mm): the face TOP tied to the reference
    node RP-1 (0, 600, 0) with its rotations held, pulled by 0.05 mm, the hole held in place of the rigid bolt. Each
    node of TOP has the displacement of RP-1 (1e-13 of it: measured 0), the reaction of RP-1 equals minus the sum of
    those of the hole (1e-10 relative to the pull: measured 2.5e-13), and the initial stiffness, reaction over
    displacement, is 3.76e5 N/mm (reported, not compared: without the bolt, the plasticity and the large
    transformations nothing in the tests corresponds to it). Build 1.9 s, solve 2.1 s (CPU)."""
    root = os.environ.get("HYTWIN_USECASES")
    path = Path(root or "") / "static_bolt/extrait/04_Abaqus_INPUTS/Hole_Bearing_SB_S355M_10_15.inp"
    if not root or not path.is_file():
        pytest.skip(f"real data absent: set HYTWIN_USECASES to the folder holding {path.name}")
    deck = dj.exchange.read_deck(path, skip_elements={"R3D4"}, units="mm")
    mesh = Mesh.from_deck(deck)
    setup = Setup(mesh)
    setup.material("S355M", E=2.1e5, nu=0.3, rho=7.85e-9)
    setup.connection("grip", nodes="TOP", reference="RP-1")
    setup.displacement("pull", nodes="RP-1", x=0.0, y=0.05, z=0.0, rx=0.0, ry=0.0, rz=0.0)
    setup.displacement("pin", nodes="Hole", x=0.0, y=0.0, z=0.0)
    result = dj.analysis.static_analysis(setup.build())
    u, reactions = np.asarray(result.displacement), np.asarray(result.reactions)
    top, ref, hole = mesh.node_sets["TOP"], int(mesh.node_sets["RP-1"][0]), mesh.node_sets["Hole"]
    assert np.abs(u[top, :3] - u[ref, :3]).max() <= 1e-13 * 0.05
    pull = abs(reactions[ref, 1])
    assert np.abs(reactions[ref, :3] + reactions[hole, :3].sum(0)).max() <= 1e-10 * pull
    assert 1e5 < pull / 0.05 < 1e6


# ------------------------------------------------------------------------------------------ the shells (task T04.4)
def test_the_connections_hold_the_rotations_of_shells():
    """A clamped strip of 16 x 4 quad4 shells (1 x 0.2 x 0.02, nu = 0), its end tied rigidly to a reference node at
    the arm (0.5, 0, 0.3) that carries a force along z: the deflection and the slope of the node against Timoshenko's
    beam with the arm, tolerance 1e-3 (measured 3.0e-4 and 3e-11), and its x displacement, that of the arm of 0.3,
    tolerance 1e-9 (measured 3e-11). The shells weigh by their area, tolerance 1e-12 (measured 3e-16). A connection
    declared before the first shell is refused as the other declarations of a planar model."""
    L, b, t, young, arm = 1.0, 0.2, 0.02, 1e7, 0.5
    mesh = grid(16, 4, L, b).with_sets(element_sets={"SKIN": np.arange(64)})
    mesh = mesh.with_points("RP", [[L + arm, b / 2, 0.3]]).with_points("CENTRE", [[L / 2, b / 2, 0.0]])

    def strip(**elements):
        setup = Setup(mesh)
        setup.material("m", E=young, nu=0.0, rho=1.0)
        if elements:
            setup.elements("skin", cells="SKIN", **elements)
        return setup

    setup = strip(formulation="shell", thickness=t)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
    setup.connection("tip", nodes="x1", reference="RP")
    setup.force("push", nodes="RP", z=-1e-2)
    u = solved(setup, tol=1e-10)[0][mesh.node_sets["RP"][0]]
    inertia = b * t**3 / 12
    slope = 1e-2 * (L**2 / 2 + arm * L) / (young * inertia)
    shear = 1e-2 * L / (5 / 6 * young / 2 * b * t)
    deflection = -1e-2 * (L**3 / 3 + arm * L**2 / 2) / (young * inertia) - shear - arm * slope
    assert abs(u[2] / deflection - 1) < 1e-3 and abs(u[4] / slope - 1) < 1e-3
    assert abs(u[0] / (0.3 * slope) - 1) < 1e-9

    setup = strip(formulation="shell", thickness=t)
    setup.connection("mean", nodes="SKIN", reference="CENTRE", kind="mean", weights="area")
    assert abs(setup._declarations["mean"].found["weights"].sum() / (L * b) - 1) < 1e-12

    planar = Setup(grid(2, 2).with_points("TIP", [[1.0, 0.5, 0.0]]))
    planar.connection("mean", nodes="x1", reference="TIP", kind="mean", components="xy")
    with raises(ValueError, "the declarations ['mean'] are those of a planar model: declare the shells before"):
        planar.elements("skin", formulation="shell", thickness=t)


# ------------------------------------------------------------------------------------------ 10: GPU
@pytest.mark.gpu
def test_the_equivalence_of_the_console_on_the_gpu_equals_the_cpu():
    """The console of the mean connection (test 4) on the GPU (``"jacobi"``) equals the CPU (factorization) to 1e-8 of
    the largest displacement (2e-7 m: ``atol`` 2e-15, the entries near 1e-23 differ by 1e-17 in relative terms alone);
    the times are in the decision."""
    mesh = box(10, 2, 2, 1.0, 0.1, 0.1).with_points("TIP", [[1.0, 0.05, 0.05]])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.connection("load", nodes="x1", reference="TIP", kind="mean")
    setup.force("push", nodes="TIP", z=-100.0)
    structure = setup.build()
    gpu_equals_cpu(lambda f: dj.analysis.static_analysis(structure, {"push.z": f}).displacement, jnp.asarray(-100.0),
                   rtol=1e-8, atol=1e-8 * 2e-7)
