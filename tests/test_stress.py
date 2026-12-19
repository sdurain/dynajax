"""Stresses and strains of a displacement field (`Structure.stress_state`, decision 2026-11-20-stress-recovery).

The structures are built by a `model.Setup`: the material "steel" (`STEEL`) and the elements of every cell.

The extrapolation of every reference element and rule (constants, the element's own field, the corner element
of a reduced rule); the patch test (a linear displacement gives the exact constant strain and stress, at the
points and at the nodes, on distorted meshes of the 8 cell types, mixed meshes, 3D and the 3 hypotheses); the
sigma_zz and eps_zz rules; the virtual work of the point stresses equal to the gradient of the strain energy
(the law and the hypothesis of K); the nodal average with one E per cell; Lame's thick cylinder at the nodes
against the closed form; jit and vmap; the gradient in nu of a smoothed maximum of von Mises against finite
differences, and in the coordinates; d sigma / d E = sigma / E at imposed displacement (the named value
"steel.E"); von Mises and the principal values; the refusals.

The expected stresses are written here from the Lame coefficients (sigma = lambda tr(eps) I + 2 mu eps), not
from the library's law.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.elements import materials, reference_element, solid
from helpers import STEEL, directional_fd, relative_error

SOLID = ["hex8", "tet4", "hex20", "tet10", "hex8+tet4"]
PLANAR = ["quad4", "tri3", "quad8", "tri6", "quad4+tri3", "quad8+tri6"]
HYPOTHESES = list(solid.HYPOTHESES)
LINEAR = {"hex20": "hex8", "tet10": "tet4", "quad8": "quad4", "tri6": "tri3", "quad8+tri6": "quad4+tri3"}
#: Every rule of the reference elements: the default ones, the reduced ones, one point and 3 x 3 (x 3).
RULES = [(name, lambda name=name: reference_element(name)) for name in
         ["hex8", "tet4", "hex20", "tet10", "quad4", "quad8", "tri3", "tri6", "line2", "line3"]] + [
    (f"{name} {label}", lambda name=name, order=order: reference_element(name, order=order))
    for name, order, label in [("hex20", 2, "2x2x2"), ("quad8", 2, "2x2"), ("hex8", 1, "1 point"),
                               ("quad4", 1, "1 point"), ("hex8", 3, "3x3x3"), ("quad4", 3, "3x3")]]


def mesh_of(cell_type, seed=0):
    """A distorted mesh of ``cell_type`` cells (or of two types, ``"hex8+tet4"``...): the box [0, 1] x [0, 0.8]
    x [0, 0.6] or the rectangle [0, 1] x [0, 0.8] (x = r in axisymmetry: the edge x = 0 is the axis), interior
    corners moved by 15 % of a cell; quadratic cells then get every interior node moved by 3 % (curved edges)."""
    linear = LINEAR.get(cell_type, cell_type)
    if linear in ("hex8", "tet4", "hex8+tet4"):
        mesh = box(3, 2, 2, 1.0, 0.8, 0.6, tet_from_x=0.5) if linear == "hex8+tet4" else \
            box(3, 2, 2, 1.0, 0.8, 0.6, cell_type=linear)
        dim, step = 3, 0.3
    else:
        mesh = rectangle(3, 3, 1.0, 0.8, tri_from_x=0.5) if linear == "quad4+tri3" else \
            rectangle(3, 3, 1.0, 0.8, cell_type=linear)
        dim, step = 2, 0.27
    rng = np.random.default_rng(seed)

    def moved(mesh, amount):
        nodes = mesh.nodes.copy()
        lo, hi = nodes[:, :dim].min(axis=0), nodes[:, :dim].max(axis=0)
        inside = np.flatnonzero(np.all((nodes[:, :dim] > lo + 1e-9) & (nodes[:, :dim] < hi - 1e-9), axis=1))
        nodes[inside, :dim] += amount * step * rng.uniform(-1, 1, (inside.size, dim))
        return dj.model.Mesh(nodes, mesh.cells, mesh.node_sets)

    mesh = moved(mesh, 0.15)
    return moved(mesh.with_degree(2), 0.03) if linear != cell_type else mesh


def setup_of(mesh, hypothesis=None):
    """The setup of ``mesh``: the material "steel" (`STEEL`) and the elements "solid" of every cell, under the
    formulation ``hypothesis`` (None: solid cells; the thickness of a plane model 1)."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("solid", formulation=hypothesis)
    return setup


def isotropic(eps, E=STEEL["E"], nu=STEEL["nu"]):
    """sigma = lambda tr(eps) I + 2 mu eps of strains [..., 3, 3] (written here, independent of the library)."""
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    return lam * np.trace(eps, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) + 2 * mu * eps


def linear_field(mesh, hypothesis, seed=1):
    """A displacement whose strain is constant, and that strain [3, 3]: u = A x + b (3D, plane), or
    u_r = a r, u_z = b z + c r + d in axisymmetry (eps_rr = eps_tt = a, eps_zz = b, eps_rz = c / 2)."""
    rng = np.random.default_rng(seed)
    dim = 3 if hypothesis is None else 2
    x = mesh.nodes[:, :dim]
    if hypothesis == "axisymmetric":
        a, b, c, d = 1e-3 * rng.standard_normal(4)
        u = np.stack([a * x[:, 0], b * x[:, 1] + c * x[:, 0] + d], axis=1)
        return u, np.array([[a, c / 2, 0.0], [c / 2, b, 0.0], [0.0, 0.0, a]])
    A, b = 1e-3 * rng.standard_normal((dim, dim)), 1e-3 * rng.standard_normal(dim)
    eps = np.zeros((3, 3))
    eps[:dim, :dim] = 0.5 * (A + A.T)
    if hypothesis == "plane_stress":
        nu = STEEL["nu"]
        eps[2, 2] = -nu / (1 - nu) * (eps[0, 0] + eps[1, 1])
    return x @ A.T + b, eps


def random_field(mesh, dim, seed=2):
    return 1e-3 * np.random.default_rng(seed).standard_normal((mesh.n_nodes, dim))


def cases():
    return [(c, None) for c in SOLID] + [(c, h) for h in HYPOTHESES for c in PLANAR]


def case_id(case):
    return f"{case[0]}-{case[1] or '3d'}"


# ------------------------------------------------------------------------------------- extrapolation
@pytest.mark.parametrize("name,make", RULES, ids=[name for name, _ in RULES])
def test_extrapolation_gives_constants_and_the_field_of_the_element_back(name, make):
    """Point values of a nodal field a of the element (N a) come back as a at the nodes, through the
    pseudo-inverse of N; with a reduced rule, the nodal fields of the corner element (linear in the parent
    coordinates, mid-edge nodes at the mean of their corners) come back. Constants come back in every case."""
    ref = make()
    E = ref.extrapolation
    assert E.shape == (ref.n_nodes, ref.n_points)
    np.testing.assert_allclose(E @ np.ones(ref.n_points), np.ones(ref.n_nodes), rtol=0, atol=1e-13)
    rng = np.random.default_rng(0)
    if ref.n_points >= ref.n_nodes:
        assert np.linalg.matrix_rank(ref.N) == ref.n_nodes          # the rule determines the element's field
        a = rng.standard_normal((ref.n_nodes, 4))
    else:
        a = ref.nodes @ rng.standard_normal((ref.dim, 4)) + rng.standard_normal(4)  # linear in the parent coords
        if ref.n_points == 1:
            a = np.broadcast_to(a[:1], a.shape)                  # one point: constants only
    np.testing.assert_allclose(E @ (ref.N @ a), a, rtol=0, atol=1e-12 * np.abs(a).max())


def test_extrapolation_follows_the_rule_of_a_replaced_element():
    ref = reference_element("quad8")
    two = reference_element("quad8", order=2)
    reduced = dataclasses.replace(ref, points=two.points, weights=two.weights)
    assert reduced.extrapolation.shape == (8, 4)
    np.testing.assert_array_equal(reduced.extrapolation, two.extrapolation)
    corners = np.linalg.inv(reference_element("quad4").N)       # the quad4 of the corners, then the middles
    np.testing.assert_allclose(reduced.extrapolation[:4], corners, atol=1e-14)
    np.testing.assert_allclose(reduced.extrapolation[4:], (corners[[0, 1, 2, 3]] + corners[[1, 2, 3, 0]]) / 2,
                               atol=1e-14)


# ------------------------------------------------------------------------------------------ patch test
@pytest.mark.parametrize("case", cases(), ids=case_id)
def test_patch_test_constant_strain_and_stress_at_the_points_and_the_nodes(case):
    """A displacement of constant strain on a distorted mesh (curved edges for the quadratic cells) gives that
    strain and the stress of the isotropic law exactly (1e-12), at every point and every node."""
    cell_type, hypothesis = case
    mesh = mesh_of(cell_type)
    structure = setup_of(mesh, hypothesis).build()
    u, eps = linear_field(mesh, hypothesis)
    sigma = isotropic(eps)
    if hypothesis == "plane_stress":
        assert abs(sigma[2, 2]) < 1e-12 * np.abs(sigma).max()
    state = structure.stress_state(u)
    assert state.stress.shape == state.strain.shape == (mesh.n_nodes, 3, 3)
    assert len(state.point_stress) == len(mesh.cells)
    scale_s, scale_e = np.abs(sigma).max(), np.abs(eps).max()
    for ref, conn, ps, pe in zip(structure.topology.references, mesh.cells.values(), state.point_stress,
                                 state.point_strain):
        assert ps.shape == pe.shape == (conn.shape[0], ref.n_points, 3, 3)
        assert np.abs(np.asarray(ps) - sigma).max() < 1e-12 * scale_s
        assert np.abs(np.asarray(pe) - eps).max() < 1e-12 * scale_e
    assert np.abs(np.asarray(state.stress) - sigma).max() < 1e-12 * scale_s
    assert np.abs(np.asarray(state.strain) - eps).max() < 1e-12 * scale_e


@pytest.mark.parametrize("cell_type", ["quad4", "quad8+tri6"])
def test_sigma_zz_and_eps_zz_follow_the_hypothesis(cell_type):
    """On a field that is not a patch: plane strain eps_zz = 0, sigma_zz = nu (sigma_xx + sigma_yy); plane
    stress sigma_zz = 0, eps_zz = -nu / (1 - nu) (eps_xx + eps_yy); axisymmetry eps_tt = u_r / r at the points.
    At the points and, the averages being linear, at the nodes; no shear out of the plane."""
    mesh = mesh_of(cell_type)
    u = random_field(mesh, 2)
    nu = STEEL["nu"]
    for hypothesis in HYPOTHESES:
        structure = setup_of(mesh, hypothesis).build()
        state = structure.stress_state(u)
        for s, e in [(state.stress, state.strain)] + list(zip(state.point_stress, state.point_strain)):
            s, e = np.asarray(s), np.asarray(e)
            scale_s, scale_e = np.abs(s).max(), np.abs(e).max()
            assert np.abs(s[..., 2, :2]).max() == np.abs(s[..., :2, 2]).max() == 0.0
            assert np.abs(e[..., 2, :2]).max() == np.abs(e[..., :2, 2]).max() == 0.0
            np.testing.assert_allclose(s, np.swapaxes(s, -1, -2), rtol=0, atol=1e-14 * scale_s)
            if hypothesis == "plane_strain":
                assert np.abs(e[..., 2, 2]).max() == 0.0
                assert np.abs(s[..., 2, 2] - nu * (s[..., 0, 0] + s[..., 1, 1])).max() < 1e-12 * scale_s
            elif hypothesis == "plane_stress":
                assert np.abs(s[..., 2, 2]).max() < 1e-12 * scale_s
                assert np.abs(e[..., 2, 2] + nu / (1 - nu) * (e[..., 0, 0] + e[..., 1, 1])).max() < 1e-12 * scale_e
        if hypothesis == "axisymmetric":
            for ref, conn, e in zip(structure.topology.references, mesh.cells.values(), state.point_strain):
                ur, r = ref.N @ u[conn][..., 0].T, ref.N @ mesh.nodes[conn][..., 0].T     # [n_points, n_cells]
                np.testing.assert_allclose(np.asarray(e[..., 2, 2]), (ur / r).T, rtol=1e-13)


@pytest.mark.parametrize("case", [("hex20", None), ("hex8+tet4", None)] +
                         [(c, h) for h in HYPOTHESES for c in ("quad4+tri3", "quad8+tri6")], ids=case_id)
def test_virtual_work_of_the_point_stresses_is_the_gradient_of_the_strain_energy(case):
    """sum over the points of dV sigma : d eps / d u_a (with sigma_tt N_a / r in axisymmetry) equals
    d W / d u_a, W = `Structure.strain_energy`: the stresses are those of the law and the hypothesis of K."""
    cell_type, hypothesis = case
    mesh = mesh_of(cell_type)
    structure = setup_of(mesh, hypothesis).build()
    d = structure.dofmap.dofs_per_node
    u = random_field(mesh, d)
    state = structure.stress_state(u)
    work = np.zeros((mesh.n_nodes, d))
    radii = structure.radii or [None] * len(mesh.cells)
    for ref, conn, (dN_dx, dV), sigma, r in zip(structure.topology.references, mesh.cells.values(),
                                                structure.geometry, state.point_stress, radii):
        sigma = np.asarray(sigma)
        cell = np.einsum("cqaj,cqij,cq->cai", np.asarray(dN_dx), sigma[..., :d, :d], np.asarray(dV))
        if r is not None:
            cell[..., 0] += np.einsum("qa,cq,cq->ca", ref.N, sigma[..., 2, 2] / np.asarray(r), np.asarray(dV))
        np.add.at(work, conn, cell)
    gradient = np.asarray(jax.jit(jax.grad(lambda u: structure.strain_energy(u)))(jnp.asarray(u)))
    assert np.abs(work - gradient).max() < 1e-12 * np.abs(gradient).max()


@pytest.mark.parametrize("case", [("hex20", None), ("hex8+tet4", None), ("quad8+tri6", "axisymmetric"),
                                  ("quad4+tri3", "plane_stress")], ids=case_id)
def test_the_stresses_are_exactly_symmetric(case):
    """t_ij and t_ji are the same number, for the stress and the strain, at the points and at the nodes, for a random
    displacement (tolerance 0: `model.stress._symmetric`). Task T01.8: on the GPU sigma_xy and sigma_yx came 1 ulp
    apart at the points (XLA contracts the two halves of the gradient of sym into multiply-adds in either order), up
    to 1.3e-14 relative at the nodes (the extrapolation), and a scene written then read back (`view.write_scene`
    writes the symmetric part) differed from its result."""
    cell_type, hypothesis = case
    mesh = mesh_of(cell_type)
    structure = setup_of(mesh, hypothesis).build()
    state = structure.stress_state(random_field(mesh, structure.dofmap.dofs_per_node))
    for tensor in [*state.point_stress, state.stress, *state.point_strain, state.strain]:
        tensor = np.asarray(tensor)
        np.testing.assert_array_equal(tensor, np.swapaxes(tensor, -1, -2))


def test_nodes_take_the_mean_of_the_cells_around_them():
    """One E per cell ("steel.E" a field) under a constant strain: each point carries the stress of its cell, each
    node the mean of the stresses of the cells that touch it (across materials: no average per part)."""
    mesh = mesh_of("quad8+tri6")
    structure = setup_of(mesh, "plane_strain").build()
    u, eps = linear_field(mesh, "plane_strain")
    E = STEEL["E"] * (1.0 + np.arange(structure.n_cells) % 3)
    state = structure.stress_state(u, {"steel.E": E})
    unit = isotropic(eps, E=1.0)
    expected, count, start = np.zeros((mesh.n_nodes, 3, 3)), np.zeros(mesh.n_nodes), 0
    for conn, ps in zip(mesh.cells.values(), state.point_stress):
        e = E[start:start + conn.shape[0]]
        assert np.abs(np.asarray(ps) - e[:, None, None, None] * unit).max() < 1e-12 * np.abs(ps).max()
        for cell, value in zip(conn, e):
            expected[cell] += value * unit
            count[cell] += 1
        start += conn.shape[0]
    expected /= count[:, None, None]
    assert np.abs(np.asarray(state.stress) - expected).max() < 1e-12 * np.abs(expected).max()


def test_structures_of_the_same_shapes_share_the_compiled_programs_and_values_may_be_partial():
    """The compiled work of a block is keyed by its shapes, the law and the hypothesis: a second structure on the
    same mesh compiles nothing, and the caches keep no structure alive. The values given are partial (a number
    for "steel.nu", the others declared): the same state, nothing compiled again."""
    import gc
    import weakref

    from dyna_jax.model import stress

    mesh = mesh_of("quad4+tri3")
    u, _ = linear_field(mesh, "plane_stress")
    setup = setup_of(mesh, "plane_stress")
    first = setup.build()
    expected = first.stress_state(u)
    sizes = stress._points._cache_size(), stress._to_nodes._cache_size()
    topology = weakref.ref(first.topology)
    del first
    gc.collect()
    assert topology() is None
    second = setup.build()
    state = second.stress_state(u, {"steel.nu": STEEL["nu"]})
    assert (stress._points._cache_size(), stress._to_nodes._cache_size()) == sizes
    for a, b in zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(state)):
        np.testing.assert_array_equal(np.asarray(b), np.asarray(a))


def test_a_node_of_no_cell_has_no_stress_and_u_is_checked():
    """A node of no cell (dropped from the model by the build) has no stress; u is checked, and so are the keys of
    the values (an unknown one fails with the close names)."""
    base = mesh_of("quad4")
    mesh = dj.model.Mesh(np.vstack([base.nodes, [[5.0, 5.0, 0.0]]]), base.cells, base.node_sets)
    structure = setup_of(mesh, "plane_stress").build()
    u, _ = linear_field(mesh, "plane_stress")
    state = structure.stress_state(u)
    assert np.abs(np.asarray(state.stress[-1])).max() == np.abs(np.asarray(state.strain[-1])).max() == 0.0
    with pytest.raises(ValueError, match=r"nodal displacements \[%d, 2\]" % mesh.n_nodes):
        structure.stress_state(u[:, :1])
    with pytest.raises(ValueError, match="jax.vmap"):
        structure.stress_state(np.stack([u, u]))
    with pytest.raises(ValueError, match="'steel.n' is no named value of this structure; close names: 'steel.nu'"):
        structure.stress_state(u, {"steel.n": 0.3})


# ------------------------------------------------------------------------------------------- accuracy
LAME = dict(a=1.0, b=2.0, ua=1e-3, ub=0.4e-3)


def lame_stresses(r, hypothesis, a, b, ua, ub, E=STEEL["E"], nu=STEEL["nu"]):
    """sigma_rr, sigma_tt, sigma_zz of a thick cylinder with u(a) = ua, u(b) = ub: u = A r + B / r (any
    material, eps_zz = 0 in plane strain and axisymmetry with fixed ends, sigma_zz = 0 in plane stress)."""
    A = (ub * b - ua * a) / (b ** 2 - a ** 2)
    B = a * b * (ua * b - ub * a) / (b ** 2 - a ** 2)
    err, ett = A - B / r ** 2, A + B / r ** 2
    if hypothesis == "plane_stress":
        c = E / (1 - nu ** 2)
        return c * (err + nu * ett), c * (ett + nu * err), 0.0 * r
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    return lam * (err + ett) + 2 * mu * err, lam * (err + ett) + 2 * mu * ett, lam * (err + ett)


def cylinder_components(sigma, n, hypothesis):
    """sigma_rr, sigma_tt, sigma_zz of stresses [..., 3, 3]; ``n`` [..., 2] the radial direction in plane (in
    axisymmetry x, y, 2 are r, z, theta)."""
    if hypothesis == "axisymmetric":
        return sigma[..., 0, 0], sigma[..., 2, 2], sigma[..., 1, 1]
    t, plane = np.stack([-n[..., 1], n[..., 0]], axis=-1), sigma[..., :2, :2]
    return (np.einsum("...i,...ij,...j->...", n, plane, n), np.einsum("...i,...ij,...j->...", t, plane, t),
            sigma[..., 2, 2])


def lame_errors(hypothesis, n):
    """Largest error of sigma_rr, sigma_tt, sigma_zz at the nodes and at the points, relative to the largest
    exact stress, of the thick cylinder with n quad8 across the wall (`static_analysis`, imposed radii)."""
    a, b = LAME["a"], LAME["b"]
    if hypothesis != "axisymmetric":
        polar = rectangle(n, n, b - a, np.pi / 2, (a, 0.0)).with_degree(2)            # (r, theta), mapped exactly
        r, t = polar.nodes[:, 0], polar.nodes[:, 1]
        mesh = dj.model.Mesh(np.stack([r * np.cos(t), r * np.sin(t)], axis=1), polar.cells, polar.node_sets)
        radial = np.stack([np.cos(t), np.sin(t)], axis=1)
    else:
        mesh = rectangle(n, 2, b - a, 0.5, (a, 0.0)).with_degree(2)
        r = mesh.nodes[:, 0]
        radial = np.stack([np.ones_like(r), np.zeros_like(r)], axis=1)
    A = (LAME["ub"] * b - LAME["ua"] * a) / (b ** 2 - a ** 2)
    B = a * b * (LAME["ua"] * b - LAME["ub"] * a) / (b ** 2 - a ** 2)
    ux, uy = ((A * r + B / r)[:, None] * radial).T                     # the exact field, imposed on the edges
    setup = setup_of(mesh, hypothesis)
    if hypothesis != "axisymmetric":
        setup.displacement("radii", nodes=["x0", "x1"], x=ux, y=uy)
        setup.displacement("cut_x", nodes="y0", y=uy)
        setup.displacement("cut_y", nodes="y1", x=ux)
    else:
        setup.displacement("radii", nodes=["x0", "x1"], x=ux)
        setup.displacement("ends", nodes=["y0", "y1"], y=uy)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    state = structure.stress_state(result.displacement)
    exact = lame_stresses(r, hypothesis, **LAME)
    scale = max(np.abs(e).max() for e in exact)
    computed = cylinder_components(np.asarray(state.stress), radial, hypothesis)
    nodes = max(np.abs(c - e).max() for c, e in zip(computed, exact)) / scale
    (conn,), (ref,) = mesh.cells.values(), structure.topology.references
    x = np.einsum("qa,cai->cqi", ref.N, mesh.nodes[conn][..., :2])               # the points
    rq = x[..., 0] if hypothesis == "axisymmetric" else np.linalg.norm(x, axis=-1)
    n = np.stack([np.ones_like(rq), 0 * rq], axis=-1) if hypothesis == "axisymmetric" else x / rq[..., None]
    computed = cylinder_components(np.asarray(state.point_stress[0]), n, hypothesis)
    points = max(np.abs(c - e).max() for c, e in zip(computed, lame_stresses(rq, hypothesis, **LAME))) / scale
    return nodes, points


@pytest.mark.parametrize("hypothesis", HYPOTHESES)
def test_lame_thick_cylinder_stresses_at_the_nodes(hypothesis):
    """Thick cylinder (b / a = 2), radial displacements imposed on both radii: quad8, n x n curved cells on the
    quarter annulus in plane, n x 2 in axisymmetry (u_z = 0 on both ends). The radial, hoop and axial stresses
    against Lame's closed form converge in h^2 (measured ratios 3.4 to 3.7 from n = 6 to 12), at the points and
    at the nodes; the largest error is at the inner radius, where B / r^2 is the steepest: at the nodes 1.5 to
    1.7 % for n = 6, 0.40 to 0.47 % for n = 12; at the points 0.65 to 0.77 %, then 0.19 to 0.22 %."""
    (nodes_6, points_6), (nodes_12, points_12) = lame_errors(hypothesis, 6), lame_errors(hypothesis, 12)
    assert nodes_6 < 2e-2 and points_6 < 1e-2, (nodes_6, points_6)
    assert nodes_12 < 6e-3 and points_12 < 3e-3, (nodes_12, points_12)
    assert nodes_6 / nodes_12 > 3.2 and points_6 / points_12 > 3.2, (nodes_6 / nodes_12, points_6 / points_12)


# ------------------------------------------------------------------------------------ transformations
def test_jit_equals_the_direct_call_and_vmap_a_loop():
    """`stress_state` under jit (the structure and its values arguments) equals the direct call; vmap over
    "steel.E" (one per cell) and u equals a loop over the cases."""
    mesh = mesh_of("quad8+tri6")
    structure = setup_of(mesh, "axisymmetric").build()
    u = random_field(mesh, 2)
    direct = structure.stress_state(u)
    jitted = jax.jit(lambda s, values, u: s.stress_state(u, values))(structure, structure.values, u)
    for a, b in zip(jax.tree_util.tree_leaves(direct), jax.tree_util.tree_leaves(jitted)):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=0, atol=1e-14 * np.abs(a).max())
    rng = np.random.default_rng(3)
    E = STEEL["E"] * (1.0 + rng.uniform(size=(3, structure.n_cells)))
    us = 1e-3 * rng.standard_normal((3, mesh.n_nodes, 2))
    batch = jax.vmap(lambda E, u: structure.stress_state(u, {"steel.E": E}))(E, us)
    for k in range(3):
        one = structure.stress_state(us[k], {"steel.E": E[k]})
        for a, b in zip(jax.tree_util.tree_leaves(one), jax.tree_util.tree_leaves(batch)):
            np.testing.assert_allclose(np.asarray(b[k]), np.asarray(a), rtol=0, atol=1e-14 * np.abs(a).max())


def smoothed_max(values, width):
    """A smooth maximum of ``values``: ``width log sum exp(values / width)``."""
    return width * jax.scipy.special.logsumexp(values / width)


@pytest.mark.parametrize("hypothesis", ["plane_stress", "axisymmetric", None])
def test_gradient_in_nu_of_a_smoothed_max_of_von_mises_matches_finite_differences(hypothesis):
    """A loaded block, clamped at x = 0 (on y = 0 in plane), solved (`linalg.factorize`, differentiable) then its
    nodal von Mises smoothed to a maximum: d / d "steel.nu" by reverse mode against a central difference."""
    if hypothesis is None:
        mesh = box(3, 1, 1, 1.0, 0.3, 0.3).with_degree(2)
        d = 3
    else:
        mesh = rectangle(4, 2, 1.0, 0.3, (0.2, 0.0)).with_degree(2)
        d = 2
    setup = setup_of(mesh, hypothesis)
    if hypothesis is None:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    else:
        setup.displacement("clamp", nodes="y0", x=0.0, y=0.0)
    setup.force("pull", nodes="x1", x=1e3)
    setup.force("push", nodes="y1", y=-2e3)
    structure = setup.build()
    f = structure.load()

    def objective(nu):
        values = {"steel.nu": nu}
        u = structure.dofmap.expand(dj.linalg.factorize(structure.stiffness(values)).solve(f))
        stress = structure.stress_state(u.reshape(-1, d), values).stress
        return smoothed_max(materials.von_mises(stress), 1e3)

    nu = 0.3
    gradient = float(jax.jit(jax.grad(objective))(nu))
    fd = float(directional_fd(jax.jit(objective), nu, 1.0, 1e-5))
    assert abs(gradient - fd) < 1e-6 * abs(fd), (gradient, fd)


def test_gradient_in_the_coordinates_matches_finite_differences():
    """d / d nodes of a sum of the nodal stresses at a fixed displacement (`with_nodes`), along a random
    direction, against a central difference."""
    mesh = mesh_of("quad8+tri6")
    structure = setup_of(mesh, "axisymmetric").build()
    u = random_field(mesh, 2)
    weights = np.random.default_rng(4).standard_normal((mesh.n_nodes, 3, 3))
    objective = lambda nodes: jnp.sum(weights * structure.with_nodes(nodes).stress_state(u).stress)
    nodes = jnp.asarray(mesh.nodes[:, :2])
    direction = jnp.asarray(np.random.default_rng(5).standard_normal(nodes.shape))
    _, jvp = jax.jvp(objective, (nodes,), (direction,))
    fd = directional_fd(objective, nodes, direction, 1e-6)
    assert abs(float(jvp) - float(fd)) < 1e-6 * abs(float(fd))


@pytest.mark.parametrize("case", [("hex8+tet4", None)] + [("quad8+tri6", h) for h in HYPOTHESES], ids=case_id)
def test_stress_is_linear_in_E_at_imposed_displacement(case):
    """At a given displacement, d sigma / d E = sigma / E exactly and the strain does not depend on E (forward
    mode, per point and per node; in plane stress eps_zz is a ratio of the Lame coefficients, independent of E
    to round-off)."""
    cell_type, hypothesis = case
    mesh = mesh_of(cell_type)
    structure = setup_of(mesh, hypothesis).build()
    u = random_field(mesh, structure.dofmap.dofs_per_node)
    state = lambda E: structure.stress_state(u, {"steel.E": E})
    E = STEEL["E"]
    value, tangent = jax.jvp(state, (E,), (1.0,))
    for s, ds in zip(jax.tree_util.tree_leaves((value.stress, value.point_stress)),
                     jax.tree_util.tree_leaves((tangent.stress, tangent.point_stress))):
        assert np.abs(np.asarray(ds) - np.asarray(s) / E).max() < 1e-13 * np.abs(s).max() / E
    for e, de in zip(jax.tree_util.tree_leaves((value.strain, value.point_strain)),
                     jax.tree_util.tree_leaves((tangent.strain, tangent.point_strain))):
        assert np.abs(np.asarray(de)).max() <= (1e-13 * np.abs(e).max() / E if hypothesis == "plane_stress" else 0.0)


# ------------------------------------------------------------------------------------------ invariants
def test_von_mises_in_tension_shear_and_hydrostatic_pressure():
    s, tau, p = 3.0e8, 1.2e8, 5.0e7
    tension = np.diag([s, 0.0, 0.0])
    shear = np.array([[0.0, tau, 0.0], [tau, 0.0, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(float(materials.von_mises(tension)), s, rtol=1e-15)
    np.testing.assert_allclose(float(materials.von_mises(-tension)), s, rtol=1e-15)
    np.testing.assert_allclose(float(materials.von_mises(shear)), np.sqrt(3) * tau, rtol=1e-15)
    batch = np.stack([tension, shear, p * np.eye(3)]).reshape(3, 1, 3, 3)
    np.testing.assert_allclose(np.asarray(materials.von_mises(batch)), [[s], [np.sqrt(3) * tau], [0.0]], rtol=1e-15,
                               atol=1e-7)
    for zero in (np.zeros((3, 3)), p * np.eye(3)):        # the safe square root: a finite gradient, zero
        gradient = np.asarray(jax.grad(materials.von_mises)(jnp.asarray(zero)))
        assert np.isfinite(gradient).all() and np.abs(gradient).max() == 0.0
    hydrostatic = 0.1 * np.eye(3)                           # trace / 3 does not round back to 0.1: the kink
    assert float(materials.von_mises(hydrostatic)) < 1e-15
    gradient = np.asarray(jax.grad(materials.von_mises)(jnp.asarray(hydrostatic)))
    assert np.isfinite(gradient).all() and np.linalg.norm(gradient) <= np.sqrt(1.5) * (1 + 1e-12)
    # d vm / d s = 3/2 dev(s) / vm away from zero
    rng = np.random.default_rng(6)
    t = rng.standard_normal((3, 3))
    t = t + t.T
    dev = t - np.trace(t) / 3 * np.eye(3)
    np.testing.assert_allclose(np.asarray(jax.grad(materials.von_mises)(jnp.asarray(t))),
                               1.5 * dev / float(materials.von_mises(t)), rtol=1e-13)


def test_principal_values_are_sorted_and_differentiable_when_distinct():
    rng = np.random.default_rng(7)
    t = rng.standard_normal((4, 2, 3, 3))
    t = t + np.swapaxes(t, -1, -2)
    values = np.asarray(materials.principal(t))
    assert values.shape == (4, 2, 3)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(t)[..., ::-1], rtol=1e-13, atol=1e-14)
    assert np.all(np.diff(values, axis=-1) <= 0.0)
    np.testing.assert_allclose(values.sum(-1), np.trace(t, axis1=-2, axis2=-1), atol=1e-13)
    one = jnp.asarray(t[0, 0])
    direction = rng.standard_normal((3, 3))
    direction = jnp.asarray(direction + direction.T)
    _, jvp = jax.jvp(materials.principal, (one,), (direction,))
    np.testing.assert_allclose(np.asarray(jvp), directional_fd(materials.principal, one, direction, 1e-6),
                               rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(np.asarray(materials.principal(np.diag([1.0, 3.0, 2.0]))), [3.0, 2.0, 1.0])


def test_plane_stress_condensation_is_unchanged():
    """The condensed law shares its step with the stresses: its tangent stays E / (1 - nu^2) [[1, nu], [nu, 1]]
    on the normal strains, its energy that of sigma_zz = 0 (the factored `_plane_stress_strain`)."""
    E, nu = 2.0, 0.25
    law = materials.plane_stress(materials.isotropic_elastic)
    C = np.asarray(jax.jit(jax.hessian(lambda e: law(e, E, nu)))(jnp.zeros((3, 3))))
    np.testing.assert_allclose([[C[0, 0, 0, 0], C[0, 0, 1, 1]], [C[1, 1, 0, 0], C[1, 1, 1, 1]]],
                               E / (1 - nu ** 2) * np.array([[1.0, nu], [nu, 1.0]]), rtol=1e-14)
    eps = jnp.array([[1e-3, 2e-4, 0.0], [2e-4, -5e-4, 0.0], [0.0, 0.0, 0.0]])
    full = np.asarray(materials._plane_stress_strain(materials.isotropic_elastic, eps, E, nu))
    assert abs(full[2, 2] + nu / (1 - nu) * (eps[0, 0] + eps[1, 1])) < 1e-18
    np.testing.assert_allclose(float(law(eps, E, nu)), 0.5 * np.sum(isotropic(full, E, nu) * full), rtol=1e-14)
    assert relative_error(np.asarray(jax.grad(law)(eps, E, nu))[:2, :2], isotropic(full, E, nu)[:2, :2]) < 1e-14
