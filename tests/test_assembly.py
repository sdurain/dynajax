"""Assembly: fixed pattern, Dirichlet elimination, mesh checks."""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box
from helpers import STEEL


def built(mesh, *, E=STEEL["E"], clamp=False, z1=False, **force):
    """The structure of ``mesh`` in the material "steel" (`STEEL`, its E given: a number or one value per cell);
    ``clamp``: x0 held, ``z1``: u_z = 0 on z1; ``force``: the components of a force "tip" on each node of x1."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E, nu=STEEL["nu"], rho=STEEL["rho"])
    if clamp:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    if z1:
        setup.displacement("z1", nodes="z1", z=0.0)
    if force:
        setup.force("tip", nodes="x1", **force)
    return setup.build()


def dense_reference(structure, mesh, values=None):
    """Dense K on all dofs by explicit summation of the element matrices of every block (the solid default: the
    blocks are the cell types of the mesh, in its order), read from the private kernel of `Structure.stiffness`."""
    n = 3 * mesh.n_nodes
    K = np.zeros((n, n))
    for conn, Ke in zip(mesh.cells.values(), structure._element_stiffness(structure._params(values, "test"))):
        dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(conn.shape[0], -1)
        for e in range(conn.shape[0]):
            K[np.ix_(dofs[e], dofs[e])] += np.asarray(Ke[e])
    return K


@pytest.mark.parametrize("cell_type,tet_from_x", [("hex8", None), ("tet4", None), ("hex8", 0.5)])
def test_assembled_matrix_equals_the_sum_of_element_matrices(cell_type, tet_from_x):
    mesh = box(2, 2, 1, 1.0, 0.5, 0.2, cell_type=cell_type, tet_from_x=tet_from_x)
    structure = built(mesh)
    K = np.asarray(structure.stiffness().todense())
    np.testing.assert_allclose(K, dense_reference(structure, mesh), rtol=0, atol=1e-12 * np.abs(K).max())


def test_dirichlet_elimination_keeps_the_free_block():
    mesh = box(2, 2, 1, 1.0, 0.5, 0.2, tet_from_x=0.5)
    full = built(mesh)
    held = built(mesh, clamp=True, z1=True)
    K_full = dense_reference(full, mesh)
    free = held.dofmap.free
    np.testing.assert_allclose(np.asarray(held.stiffness().todense()), K_full[np.ix_(free, free)],
                               rtol=0, atol=1e-12 * np.abs(K_full).max())



MESHES = {"hex8 + tet4": lambda: box(2, 2, 1, 1.0, 0.5, 0.2, tet_from_x=0.5),
          "hex20": lambda: box(2, 1, 1, 1.0, 0.5, 0.2).with_degree(2),
          "tet10": lambda: box(1, 1, 1, 1.0, 0.5, 0.2, cell_type="tet4").with_degree(2)}


def graded(mesh):
    """A Young's modulus of steel that differs on every cell [n_cells] (the value "steel.E")."""
    return STEEL["E"] * (1.0 + 0.1 * np.arange(mesh.n_cells))


@pytest.mark.parametrize("name", MESHES)
def test_stiffness_is_the_hessian_of_the_strain_energy_on_the_free_dofs(name):
    mesh = MESHES[name]()
    structure = built(mesh, E=graded(mesh), clamp=True, z1=True)
    energy = lambda u_free: structure.strain_energy(structure.dofmap.expand(u_free))
    hessian = np.asarray(jax.hessian(energy)(jnp.zeros(structure.dofmap.n_free)))
    K = np.asarray(structure.stiffness().todense())
    np.testing.assert_allclose(hessian, K, rtol=0, atol=1e-12 * np.abs(K).max())


def test_strain_energy_gradient_is_the_internal_force_on_every_dof():
    """With prescribed dofs displaced: the gradient is K u on all dofs (K of the same mesh without any
    displacement), so its prescribed rows are the reactions; W is 1/2 u.K u and linear in E."""
    mesh = box(2, 2, 1, 1.0, 0.5, 0.2, tet_from_x=0.5)
    held = built(mesh, clamp=True)
    K_all = np.asarray(built(mesh).stiffness().todense())
    u = jnp.asarray(np.random.default_rng(0).standard_normal((mesh.n_nodes, 3)) * 1e-4)
    W, force = jax.jit(jax.value_and_grad(held.strain_energy))(u)
    scale = np.abs(K_all).max() * np.abs(u).max()
    np.testing.assert_allclose(np.asarray(force).ravel(), K_all @ np.asarray(u).ravel(), rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(float(W), 0.5 * np.asarray(u).ravel() @ K_all @ np.asarray(u).ravel(), rtol=1e-12)
    dW_dE = jax.grad(lambda E: held.strain_energy(u, {"steel.E": E}))(STEEL["E"])
    np.testing.assert_allclose(float(dW_dE), float(W) / STEEL["E"], rtol=1e-12)
    with pytest.raises(ValueError, match="nodal displacements"):
        held.strain_energy(u.ravel())


def test_pattern_is_a_valid_csc_and_matches_scipy():
    K = built(box(3, 2, 2), clamp=True).stiffness()
    csc = K.pattern.csc
    assert np.all(np.diff(csc.indptr) > 0)
    for c in range(csc.n):                                     # rows sorted inside each column
        assert np.all(np.diff(csc.indices[csc.indptr[c]:csc.indptr[c + 1]]) > 0)
    np.testing.assert_array_equal(K.to_scipy().toarray(), np.asarray(K.todense()))


def test_assembly_is_jittable_with_the_structure_as_argument():
    mesh = box(3, 2, 2, tet_from_x=0.5)
    structure = built(mesh, clamp=True)
    field = {"steel.E": graded(mesh)}
    values = jax.jit(lambda s, v: s.stiffness(v).values)(structure, field)
    eager = structure.stiffness(field).values
    np.testing.assert_allclose(values, eager, rtol=0, atol=1e-14 * float(np.abs(eager).max()))


def test_inverted_cell_is_rejected():
    mesh = box(2, 1, 1)
    cells = mesh.cells["hex8"].copy()
    cells[0] = cells[0][[4, 5, 6, 7, 0, 1, 2, 3]]                # top and bottom faces swapped
    with pytest.raises(ValueError, match="non-positive Jacobian"):
        built(dj.model.Mesh(mesh.nodes, {"hex8": cells}))


def test_orphan_node_is_dropped(caplog):
    """A node in no cell is no unknown (the rule of the setup, which replaces the refusal of an orphan node not
    held: dropped, said at INFO level): the free dofs are those of the cube, and the node does not move."""
    mesh = box(1, 1, 1)
    nodes = np.vstack([mesh.nodes, [[5.0, 5.0, 5.0]]])
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        structure = built(dj.model.Mesh(nodes, mesh.cells))
    assert structure.dofmap.n_dofs == 3 * 9 and structure.dofmap.n_free == 3 * 8
    assert "Setup: 1 nodes are in no cell, dropped from the model, e.g. [8]" in caplog.messages
    u = structure.dofmap.expand(jnp.ones(structure.dofmap.n_free))
    np.testing.assert_array_equal(np.asarray(u[8]), 0.0)


def test_shape_derivative_through_with_nodes():
    """A bar in uniaxial tension (rollers on x = 0): stretching it along x by s gives u = s u(1), du/ds = u."""
    mesh = box(4, 1, 1, 2.0, 0.1, 0.1)
    x0, sets = mesh.node_sets["x0"], mesh.node_sets
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("rollers_x", nodes="x0", x=0.0)
    setup.displacement("rollers_y", nodes=np.intersect1d(x0, sets["y0"]), y=0.0)
    setup.displacement("rollers_z", nodes=np.intersect1d(x0, sets["z0"]), z=0.0)
    setup.force("pull", nodes="x1", x=10000.0, total=True)
    structure = setup.build()
    f = structure.load()
    tip = structure.dofmap.free_dofs(mesh.node_sets["x1"][:1], "x")[0]
    nodes = jnp.asarray(mesh.nodes)

    def tip_displacement(s):
        stretched = structure.with_nodes(nodes * jnp.array([s, 1.0, 1.0]))
        return dj.linalg.factorize(stretched.stiffness()).solve(f)[tip]

    np.testing.assert_allclose(float(jax.grad(tip_displacement)(1.0)), float(tip_displacement(1.0)), rtol=1e-10)


def test_force_on_each_node_or_split_and_its_gradient():
    """``Setup.force``: on each node of its region, or with ``total=True`` split equally over them; the load is
    linear in its values (its tangent is that of the force); a region that gives no node is refused."""
    mesh = box(1, 1, 1)                                         # x1: 4 nodes
    force = jnp.array([2.0, -3.0, 5.0])
    components = dict(zip("xyz", force.tolist()))
    per_node = built(mesh, clamp=True, **components)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", **components, total=True)
    total = setup.build()
    by_hand = np.zeros((mesh.n_nodes, 3))
    by_hand[mesh.node_sets["x1"]] = force
    np.testing.assert_array_equal(per_node.dofmap.expand(per_node.load()), by_hand)
    np.testing.assert_allclose(total.dofmap.expand(total.load()), by_hand / 4, rtol=1e-15)
    np.testing.assert_allclose(per_node.dofmap.expand(per_node.load()).sum(axis=0), 4 * force)
    np.testing.assert_allclose(total.dofmap.expand(total.load()).sum(axis=0), force)
    keys = ("tip.x", "tip.y", "tip.z")
    _, tangent = jax.jvp(lambda f: total.load(dict(zip(keys, f))), (tuple(force),), (tuple(jnp.ones(3)),))
    np.testing.assert_allclose(total.dofmap.expand(tangent).sum(axis=0), jnp.ones(3))
    with pytest.raises(ValueError, match="gives no node"):
        setup.force("empty", nodes=np.zeros(0, dtype=np.int64), x=1.0, total=True)
