"""Contact on the quadratic faces of solid cells (tri6 of tet10, quad8 of hex20): the positive basis of their pairs,
the mean gap at the points of the slave facets, the size h, the projection on curved facets and their free edges
(`model.contact`, decision ``docs/decisions/2026-11-25-contact-quadratic-facets.md``).

The references are independent of the solver:

* the integrals of the shape functions over a facet (zero at the corners of a tri6, -A/12 at those of a quad8: the
  reason of the positive basis), written by hand;
* the uniform compression of a block on a rigid plane and of two blocks with coincident nodes (uniaxial stress, which
  hex20 and tet10 represent exactly): the closed-form pressure p = delta / (1 / kappa + H / E), kappa = c E / h, and
  the contact forces equal to the nodal loads of that uniform pressure, ``surface.area_vectors`` of the facets (zero
  at the corners of a tri6, pointing into the master at those of a quad8);
* the same field turned in space: the displacements everywhere;
* the shrink fit of two thick tubes in plane strain (Lame: Timoshenko and Goodier, *Theory of Elasticity*, 1970,
  section 28), their curved faces quadratic, the pressure p = delta / (C + 1 / kappa) with the compliance C of the two
  tubes at their common radius;
* Hertz in 3D (Johnson, *Contact Mechanics*, 1985, chapter 4): a rigid sphere on a block graded toward the contact
  point, made quadratic (tests marked ``slow``);
* the balance of forces, the homogeneity of the penalty problem (linear in E and in the gap; a homothety of the
  geometry scales the forces), finite differences, the loops of a ``vmap``.
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, graded_box, tube
from dyna_jax.analysis import static
from dyna_jax.elements import reference_element, surface
from dyna_jax.model import Mesh
from dyna_jax.model import contact as _contact
from helpers import stack

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest): the exact cases hold to 1e-10
pytestmark = pytest.mark.usefixtures("on_the_cpu")
CELLS = ("hex8", "tet4")            # made quadratic: hex20 (quad8 faces) and tet10 (tri6 faces)
E, NU, C = 1000.0, 0.3, 100.0
E_STAR = E / (1.0 - NU ** 2)


def setup_of(mesh):
    """The setup of ``mesh``: the material "polymer" (E, NU) on every cell (solids by default)."""
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    return setup


def facets_of(mesh, nodes):
    """The facets (type, nodes [f, n]) of the skin of ``mesh`` whose nodes all belong to ``nodes`` (one type)."""
    (kind, facets), = [(t, f[np.isin(f, nodes).all(axis=1)]) for t, f in mesh.boundary().facets.items()
                       if np.isin(f, nodes).all(axis=1).any()]
    return kind, facets


def uniform_loads(mesh, nodes, pressure):
    """[n_nodes, 3] the nodal loads of a uniform ``pressure`` pushing on the facets of the skin whose nodes all belong
    to ``nodes`` (`elements.surface.area_vectors`: -p int N_a n dS)."""
    kind, facets = facets_of(mesh, nodes)
    ref = reference_element(kind)
    areas = jax.vmap(lambda x: surface.area_vectors(ref, x))(jnp.asarray(mesh.nodes[facets]))
    return np.asarray(jax.ops.segment_sum(-pressure * areas.reshape(-1, 3), facets.ravel(), mesh.n_nodes))


# ------------------------------------------------------------------------------------------ the positive basis
@pytest.mark.parametrize("name, plain, corner, middle", [("tri6", 0.0, 1 / 6, 1 / 6),
                                                         ("quad8", -1 / 12, 1 / 6, 1 / 12)])
def test_the_positive_basis_of_a_quadratic_facet(name, plain, corner, middle):
    """The integral of N over a flat facet is 0 (tri6) or -A/12 (quad8) at its corners, A/3 at its middle nodes;
    the positive basis N^ = T N (`_positive_basis`) is a partition of unity, nonnegative on the parent domain, and
    alpha (`_SHARE`) the smallest share that makes it so; its integrals are A/6 at every node of a tri6, A/6 at the
    corners and A/12 at the middle nodes of a quad8, and positive on curved and warped facets; the denser rule of the
    points against a deformable master (`_points_rule`) integrates the polynomials of degree 4 as the rule of the
    facet."""
    ref = reference_element(name)
    k = 3 if name == "tri6" else 4
    T = _contact._positive_basis(ref)
    area = ref.weights.sum()
    np.testing.assert_allclose(ref.weights @ ref.N / area, [plain] * k + [1 / 3] * k, atol=1e-15)
    np.testing.assert_allclose(T.sum(axis=0), 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(ref.weights @ ref.N @ T.T / area, [corner] * k + [middle] * k, rtol=1e-14)
    grid = np.stack(np.meshgrid(*[np.linspace(-1.0, 1.0, 81)] * 2, indexing="ij"), -1).reshape(-1, 2)
    if name == "tri6":
        grid = (grid + 1.0) / 2.0
        grid = grid[grid.sum(axis=1) <= 1.0]
    N = ref.shape_functions(grid)
    assert (N @ T.T).min() >= -1e-15
    alpha = _contact._SHARE[name]
    smaller = T.copy()
    smaller[T == alpha] -= 0.05
    smaller[np.arange(k, ref.n_nodes), np.arange(k, ref.n_nodes)] += 0.1
    np.testing.assert_allclose(smaller.sum(axis=0), 1.0)
    assert (N @ smaller.T).min() < -1e-3
    rng = np.random.default_rng(0)
    flat = np.concatenate([ref.nodes, np.zeros((ref.n_nodes, 1))], axis=1)
    for _ in range(20):                         # the middle nodes moved off their place, a corner lifted
        x = flat + np.concatenate([np.zeros((k, 3)), 0.1 * rng.standard_normal((k, 3))])
        x[0, 2] += 0.3
        dS = np.asarray(surface.geometry(ref, x)[0])
        assert (dS @ ref.N @ T.T).min() > 0.0
    dense = _contact._points_rule(ref, deformable=True)
    assert dense.n_points == {"tri6": 28, "quad8": 36}[name] and _contact._points_rule(ref, False) is ref
    for a in range(5):
        for b in range(5 - a):
            monomial = lambda r: r.weights @ (r.points[:, 0] ** a * r.points[:, 1] ** b)
            np.testing.assert_allclose(monomial(dense), monomial(ref), rtol=1e-13, atol=1e-16)


# ------------------------------------------------------------------------------------------- exact blocks
@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("gap", (None, 2e-4))
def test_a_quadratic_block_pressed_on_a_rigid_plane_is_exact(cell, gap):
    """A block of rectangular facets (0.25 x 0.4) made quadratic, on z = 0, held on its symmetry planes, pressed by
    u_z = -delta on its top: uniform uniaxial stress p = (delta - gap) / (1 / kappa + H / E), kappa = c E / h with
    h = sqrt(0.25 x 0.4) for the quad8 facets and for the tri6 cut from them alike; the gaps -p / kappa, the
    pressures, the reaction, the energy to 1e-10; the contact forces are the nodal loads of the uniform pressure p
    (along the normal only, zero at the corners of a tri6, into the plane at those of a quad8: their integral of N is
    negative) to 1e-10 (measured 4.4e-13 at most, 3 Newton steps); a pair for every slave node; with a given gap, the
    gap at rest is that gap."""
    W, D, H, delta = 1.0, 0.8, 2.0, 1e-3
    mesh = box(4, 2, 6, W, D, H, cell_type=cell).with_degree(2)
    s = mesh.node_sets
    setup = setup_of(mesh)
    setup.displacement("sx", nodes="x0", x=0.0)
    setup.displacement("sy", nodes="y0", y=0.0)
    setup.displacement("press", nodes="z1", z=-delta)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 2.0))
    setup.contact("touch", slave="z0", master="floor", penalty=C, gap=gap)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    kappa = C * E / np.sqrt(0.25 * 0.4)
    p = (delta - (gap or 0.0)) / (1.0 / kappa + H / E)
    P = p * W * D
    state = result.contact
    np.testing.assert_array_equal(structure.contact_nodes, s["z0"])
    np.testing.assert_allclose(state.gap, -p / kappa, rtol=1e-10)
    np.testing.assert_allclose(state.pressure, p, rtol=1e-10)
    np.testing.assert_allclose(-jnp.sum(result.reactions[s["z1"], 2]), P, rtol=1e-10)
    loads = uniform_loads(mesh, s["z0"], p)
    np.testing.assert_allclose(state.force, loads, rtol=0, atol=1e-10 * P)
    corners = np.unique(facets_of(mesh, s["z0"])[1][:, :3 if cell == "tet4" else 4])
    if cell == "hex8":
        assert (loads[corners, 2] < 0.0).all()                  # the corners of a quad8 pulled into the plane
    else:
        np.testing.assert_allclose(loads[corners, 2], 0.0, atol=1e-14 * P)
    np.testing.assert_allclose(state.energy, 0.5 * P * p / kappa, rtol=1e-9)
    assert int(result.iterations) <= 4
    if gap is not None:
        np.testing.assert_allclose(structure.contact_state(jnp.zeros((mesh.n_nodes, 3))).gap, gap, rtol=1e-14)


@pytest.mark.parametrize("cell", CELLS)
def test_an_inclined_rigid_plane_is_exact_on_quadratic_faces(cell):
    """The quadratic block and the plane turned in space (normal n = Q e_z); the exact field (uniaxial stress along
    n, free expansion along the plane) imposed on the top face: the solution is that field everywhere, to 1e-10, the
    pressures p, the contact forces sum to p A along n."""
    W, H, p = 1.0, 2.0, 3.0
    a, b = np.pi / 6, np.pi / 5
    Q = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ \
        np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    local = box(3, 3, 4, W, W, H, cell_type=cell).with_degree(2)
    mesh = Mesh(local.nodes @ Q.T, local.cells, local.node_sets)
    n = Q[:, 2]
    kappa = C * E / (W / 3)
    strain_n, strain_t = -p / E, NU * p / E
    xl = local.nodes
    exact = strain_t * xl[:, :1] * Q[:, 0] + strain_t * xl[:, 1:2] * Q[:, 1] + (-p / kappa + strain_n * xl[:, 2:]) * n
    setup = setup_of(mesh)
    setup.displacement("press", nodes="z1", x=exact[:, 0], y=exact[:, 1], z=exact[:, 2])
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=n)
    setup.contact("touch", slave="z0", master="floor", penalty=C)
    result = dj.analysis.static_analysis(setup.build(), tol=1e-12)
    np.testing.assert_allclose(result.displacement, exact, rtol=0, atol=1e-10 * np.abs(exact).max())
    np.testing.assert_allclose(result.contact.pressure, p, rtol=1e-10)
    force = np.asarray(result.contact.force)
    np.testing.assert_allclose(force.sum(axis=0), p * W * W * n, rtol=0, atol=1e-10 * p)
    np.testing.assert_allclose(force, uniform_loads(mesh, local.node_sets["z0"], p), rtol=0, atol=1e-10 * p)


def two_blocks(lower_cell, upper_cell, n_lower, n_upper, delta=1e-3, degrees=(2, 2)):
    """A block of n_upper x n_upper cells (slave, on top, H1 = 1) on a block of n_lower x n_lower cells (master,
    below, H2 = 2), sharing the plane z = 0, of the ``degrees`` (lower, upper); both on their symmetry planes, the
    lower one held on its bottom, the upper one pressed by u_z = -delta on its top. Returns the mesh, the structure
    and the number of cells of the lower block."""
    lower = box(n_lower, n_lower, 3, 1.0, 1.0, 2.0, origin=(0.0, 0.0, -2.0), cell_type=lower_cell)
    mesh = stack(lower.with_degree(degrees[0]),
                 box(n_upper, n_upper, 4, 1.0, 1.0, 1.0, cell_type=upper_cell).with_degree(degrees[1]))
    setup = setup_of(mesh)
    setup.displacement("sx", nodes=["lower_x0", "upper_x0"], x=0.0)
    setup.displacement("sy", nodes=["lower_y0", "upper_y0"], y=0.0)
    setup.displacement("base", nodes="lower_z0", z=0.0)
    setup.displacement("press", nodes="upper_z1", z=-delta)
    setup.contact("touch", slave="upper_z0", master="lower_z1", penalty=C)
    return mesh, setup.build(), sum(c.shape[0] for c in lower.cells.values())


@pytest.mark.parametrize("lower, upper, degrees", [pytest.param("hex8", "hex8", (2, 2), marks=pytest.mark.slow),
                                                   pytest.param("tet4", "tet4", (2, 2), marks=pytest.mark.slow),
                                                   ("hex8", "hex8", (1, 2)), ("tet4", "tet4", (1, 2)),
                                                   ("hex8", "hex8", (2, 1)), ("tet4", "tet4", (2, 1))])
def test_coincident_quadratic_blocks_carry_a_uniform_pressure_exactly(lower, upper, degrees):
    """Two blocks with coincident nodes on z = 0, the lower one (master) three times stiffer: hex20 on hex20, tet10
    on tet10, a quadratic slave on a linear master (its middle nodes at the middle of the master edges) and a linear
    slave on a quadratic master (integrated at points too: its nodes alone leave the middle nodes of the master
    without load, off by 6 %): the
    uniform stress p = delta / (1 / kappa + H1 / E1 + H2 / E2), kappa = c E_master / h; the pressures (a uniform
    field on the plane interface), the gaps, the force through the contact, the reactions on both ends to 1e-10; the
    contact forces on the slave are the nodal loads of p, those on the master their opposite, and sum to zero; at
    rest, every gap is exactly zero (measured 2.4e-12 at most)."""
    delta = 1e-3
    mesh, structure, n_lower = two_blocks(lower, upper, 4, 4, delta, degrees)
    Es = jnp.where(jnp.arange(structure.n_cells) < n_lower, 3.0 * E, E)
    result = dj.analysis.static_analysis(structure, {"polymer.E": Es}, tol=1e-12)
    kappa = C * 3.0 * E / 0.25
    p = delta / (1.0 / kappa + 1.0 / E + 2.0 / (3.0 * E))
    state, s = result.contact, mesh.node_sets
    np.testing.assert_array_equal(structure.contact_state(jnp.zeros((mesh.n_nodes, 3))).gap, 0.0)
    np.testing.assert_allclose(state.gap, -p / kappa, rtol=1e-10)
    np.testing.assert_allclose(state.pressure, p, rtol=1e-10)
    np.testing.assert_allclose(-jnp.sum(result.reactions[s["upper_z1"], 2]), p, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(result.reactions[s["lower_z0"], 2]), p, rtol=1e-10)
    force = np.asarray(state.force)
    np.testing.assert_allclose(force[s["upper_z0"]], uniform_loads(mesh, s["upper_z0"], p)[s["upper_z0"]],
                               rtol=0, atol=1e-10 * p)
    np.testing.assert_allclose(force[s["lower_z1"]], -uniform_loads(mesh, s["lower_z1"], -p)[s["lower_z1"]],
                               rtol=0, atol=1e-10 * p)
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-12 * p)


@pytest.mark.parametrize("lower, upper, n_upper, degrees, tolerance", [
    ("hex8", "hex8", 7, (2, 2), 0.005), pytest.param("tet4", "hex8", 7, (2, 2), 0.02, marks=pytest.mark.slow),
    ("hex8", "tet4", 5, (2, 2), 0.005), ("tet4", "tet4", 5, (2, 2), 0.005), ("hex8", "hex8", 7, (2, 1), 0.005),
    pytest.param("tet4", "hex8", 7, (2, 1), 0.02, marks=pytest.mark.slow), ("tet4", "tet4", 5, (2, 1), 0.005)])
def test_non_coincident_quadratic_blocks(lower, upper, n_upper, degrees, tolerance):
    """The slave finer than the master (n_upper cells across on 3), hex20 or tet10 each, or a hex8 or tet4 slave on
    them: the force through the contact equals both reactions to 1e-10 and sums to zero over both surfaces, the total
    within 1e-6 of the coincident closed form (measured 6e-9 to 2.8e-7); the pressure is uniform within 0.5 % (2 % for
    a hex20 or hex8 slave on a tet10 master; measured 0.09 %, 1.06 %, 0.13 %, 0.15 %, and for the linear slaves
    0.13 %, 1.8 %, 2e-12), the corners of the slave face included: the points of the slave facets sample the master
    across its edges (the nodes of a linear slave alone: 14 to 34 %)."""
    delta = 1e-3
    mesh, structure, _ = two_blocks(lower, upper, 3, n_upper, delta, degrees)
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    kappa = C * E / (1.0 / n_upper)
    p = delta / (1.0 / kappa + 3.0 / E)
    state, s = result.contact, mesh.node_sets
    top = -float(jnp.sum(result.reactions[s["upper_z1"], 2]))
    np.testing.assert_allclose(jnp.sum(result.reactions[s["lower_z0"], 2]), top, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(state.force[s["upper_z0"], 2]), top, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(state.force, axis=0), 0.0, atol=1e-12 * top)
    np.testing.assert_allclose(top, p, rtol=1e-6)
    np.testing.assert_array_equal(structure.contact_nodes, s["upper_z0"])
    np.testing.assert_allclose(state.pressure, p, rtol=tolerance)


# ---------------------------------------------------------------------------------------- curved faces
A_TUBE, B_TUBE, C_TUBE, LENGTH, FIT = 0.5, 1.0, 1.5, 0.25, 1e-3       # radii, slab, radial interference


def shrink_fit(cell, n_inner, n_outer, slave="outer", length=(LENGTH, LENGTH), z_cells=(1, 1)):
    """Two quarter tubes in plane strain made quadratic (`tube`, the middle nodes on the arcs): the inner one
    (A_TUBE to B_TUBE, n_inner cells along the arc) and the outer one (B_TUBE to C_TUBE, n_outer), fitted with the
    radial interference FIT (``gap=-FIT``), the slave the inner face of the outer tube (``slave="outer"``) or the
    outer face of the inner one; held on their symmetry planes and on z = 0 (and on their top, plane strain, when
    both have the same length)."""
    mesh = stack(tube(2, n_inner, z_cells[0], A_TUBE, B_TUBE, length[0], cell_type=cell, degree=2),
                 tube(2, n_outer, z_cells[1], B_TUBE, C_TUBE, length[1], cell_type=cell, degree=2))
    setup = setup_of(mesh)
    planes = ["lower_z0", "upper_z0"] + (["lower_z1", "upper_z1"] if length[0] == length[1] else [])
    setup.displacement("plane", nodes=planes, z=0.0)
    setup.displacement("sy", nodes=["lower_start", "upper_start"], y=0.0)
    setup.displacement("sx", nodes=["lower_end", "upper_end"], x=0.0)
    surfaces = ("upper_inner", "lower_outer") if slave == "outer" else ("lower_outer", "upper_inner")
    setup.contact("fit", slave=surfaces[0], master=surfaces[1], penalty=C, gap=-FIT)
    return mesh, setup.build()


def lame(n_slave, penalty=C):
    """The pressure of the shrink fit in plane strain (Lame), the compliance of the outer tube under an inner
    pressure plus that of the inner tube under an outer one at the radius B_TUBE, and that of the penalty,
    1 / kappa with h the side of the square of the area of a slave facet (B_TUBE (pi / 2) / n_slave x LENGTH)."""
    a, b, c = A_TUBE, B_TUBE, C_TUBE
    compliance = b * (1 + NU) / E * ((c ** 2 + (1 - 2 * NU) * b ** 2) / (c ** 2 - b ** 2)
                                     + ((1 - 2 * NU) * b ** 2 + a ** 2) / (b ** 2 - a ** 2))
    h = np.sqrt(b * np.pi / 2 / n_slave * LENGTH)
    return FIT / (compliance + h / (penalty * E))


@pytest.mark.parametrize("cell, n_inner, n_outer, slave, tolerance", [
    ("hex8", 6, 6, "outer", 2e-3), ("hex8", 4, 6, "outer", 0.02), ("hex8", 6, 4, "inner", 0.02),
    ("tet4", 6, 6, "outer", 0.03), ("tet4", 4, 6, "outer", 0.05)])
def test_a_shrink_fit_on_curved_quadratic_faces(cell, n_inner, n_outer, slave, tolerance):
    """The shrink fit of two thick tubes whose faces are curved quad8 (hex20) or tri6 (tet10), coincident or not
    along the arc, the slave outside or inside: the pressure at every slave node within 0.2 % of Lame's (measured
    0.07 %) with coincident hex20 faces, 2 % without (0.94 %, 0.96 %), 3 % and 5 % with tet10 (2.2 %, 3.4 %); the
    force through the contact, its resultant along x on the slave (p B_TUBE LENGTH for a uniform p on the quarter),
    within 1e-3 (1.1e-4 to 1.8e-4); the contact forces balance; the gap at rest is -FIT exactly."""
    mesh, structure = shrink_fit(cell, n_inner, n_outer, slave)
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    p = lame(n_outer if slave == "outer" else n_inner)
    state = result.contact
    slave_nodes = mesh.node_sets["upper_inner" if slave == "outer" else "lower_outer"]
    np.testing.assert_array_equal(structure.contact_nodes, slave_nodes)
    np.testing.assert_allclose(state.pressure, p, rtol=tolerance)
    force = np.asarray(state.force)
    sign = 1.0 if slave == "outer" else -1.0                  # the fit pushes the outer tube outward
    np.testing.assert_allclose(sign * force[slave_nodes, 0].sum(), p * B_TUBE * LENGTH, rtol=1e-3)
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-12 * p)
    np.testing.assert_allclose(structure.contact_state(jnp.zeros((mesh.n_nodes, 3))).gap, -FIT, rtol=1e-12)
    assert int(result.iterations) <= 4


@pytest.mark.parametrize("cell", CELLS)
def test_a_slave_beyond_a_curved_free_edge_gets_no_pair(cell, caplog):
    """The outer tube (slave) longer than the inner one (master: 0.5 against 0.75): the master's free edge at z = 0.5
    is an arc of its quadratic facets, which the closest points of the slave points beyond it do not leave the chord
    of by less than 0.18 (the test of the straight edges would pair them): every point above z = 0.5 is beyond, the
    slave nodes above it have no pair and the build counts them, those at z = 0.5 and below have one; the fit is
    balanced."""
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.structure"):
        mesh, structure = shrink_fit(cell, 4, 6, length=(0.5, 0.75), z_cells=(2, 3))
    p = structure.topology.contacts[0]
    z = mesh.nodes[:, 2]
    np.testing.assert_array_equal(np.sort(p.removed), np.intersect1d(mesh.node_sets["upper_inner"],
                                                                     np.flatnonzero(z > 0.5 + 1e-9)))
    np.testing.assert_array_equal(structure.contact_nodes, np.intersect1d(mesh.node_sets["upper_inner"],
                                                                          np.flatnonzero(z <= 0.5 + 1e-9)))
    carriers, N = p.carriers
    assert np.einsum("Pa,Pa->P", N, z[carriers]).max() < 0.5
    assert f"({p.removed.size} slave nodes outside their master, without pair)" in caplog.text
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    force = np.asarray(result.contact.force)
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-12 * np.abs(force).max())
    assert np.asarray(result.contact.pressure).min() > 0.0


# -------------------------------------------------------------------------------------- derivatives, vmap
@pytest.fixture(scope="module")
def fit():
    """The shrink fit of hex20 tubes, 4 cells on 6 along the arc; ``load(values, structure)``: the resultant along x
    of the contact forces on the slave."""
    mesh, structure = shrink_fit("hex8", 4, 6)
    slave = mesh.node_sets["upper_inner"]

    def load(values, model=structure):
        return jnp.sum(dj.analysis.static_analysis(model, values, tol=1e-12).contact.force[slave, 0])

    return mesh, structure, load


def test_vmap_over_the_interference_and_no_recompilation(fit):
    """``vmap`` over the given gap equals the loop to 1e-10 (measured 3e-11: the lanes of the conjugate gradient
    stop together), linear in it; new values compile nothing."""
    _, structure, load = fit
    gaps = jnp.array([-1e-3, -2e-3, -0.5e-3])
    mapped = jax.vmap(lambda g: load({"fit.gap": g}))(gaps)
    np.testing.assert_allclose(mapped, [load({"fit.gap": g}) for g in gaps], rtol=1e-10)
    np.testing.assert_allclose(mapped / gaps, mapped[0] / gaps[0], rtol=1e-9)
    size = static._equilibrium._cache_size()
    load({"fit.gap": -1.5e-3, "polymer.E": 2.0 * E, "fit.penalty": 50.0})
    assert static._equilibrium._cache_size() == size


def test_exact_identities_of_a_quadratic_contact(fit):
    """Every pair closed, the problem is linear in the interference and homogeneous of degree 1 in E: g dF/dg = F
    and E dF/dE = F to 1e-9; a homothety of the geometry (`Structure.with_nodes`, the interference kept) leaves the
    displacements and scales the forces: s dF/ds = F at s = 1 (the derivatives through the points of the slave
    facets, their weights and the normals of the curved master) to 1e-9; measured 1.2e-11 to 1.5e-11."""
    mesh, structure, load = fit
    F = load(None)
    np.testing.assert_allclose(-1e-3 * jax.grad(lambda g: load({"fit.gap": g}))(-1e-3), F, rtol=1e-9)
    np.testing.assert_allclose(E * jax.grad(lambda e: load({"polymer.E": e}))(E), F, rtol=1e-9)
    nodes = jnp.asarray(mesh.nodes)
    np.testing.assert_allclose(jax.grad(lambda s: load(None, structure.with_nodes(s * nodes)))(1.0), F, rtol=1e-9)


def test_derivatives_of_a_quadratic_contact_match_finite_differences(fit):
    """grad of the resultant in nu and the interference against central differences of steps 1e-3 of them (every pair
    closed: the same active set) to 1e-6 (measured 2e-7 and 2e-8), in the penalty to 1e-3 (9e-5: a derivative 1e-5 F
    / c, below which the differences carry the round-off of the solves); ``jacfwd`` = ``jacrev`` to 1e-7 (measured
    1.1e-8: the tolerance of the linear solves of the tangents)."""
    _, structure, load = fit
    values = {"polymer.nu": jnp.float64(NU), "fit.penalty": jnp.float64(C), "fit.gap": jnp.float64(-FIT)}
    gradient = jax.grad(load)(values)
    for key, x in values.items():
        step = 1e-3 * abs(float(x))
        plus, minus = dict(values, **{key: x + step}), dict(values, **{key: x - step})
        difference = (load(plus) - load(minus)) / (2 * step)
        np.testing.assert_allclose(gradient[key], difference, rtol=1e-3 if key == "fit.penalty" else 1e-6)
    keys = list(values)
    flat = lambda v: load(dict(zip(keys, v)))
    v = jnp.stack([values[k] for k in keys])
    np.testing.assert_allclose(jax.jacfwd(flat)(v), jax.jacrev(flat)(v), rtol=1e-7)


def test_a_load_path_and_the_scene_of_a_quadratic_contact(fit):
    """The interference raised then lowered along a load path (`analysis.static_analysis`, ``path={"fit.gap": ...}``):
    each increment equals its own analysis to 1e-10; the scene of a contact between two quadratic surfaces holds its
    slave nodes, its master surface, and the pressures of its pairs on their nodes."""
    mesh, structure, load = fit
    gaps = -FIT * jnp.array([0.5, 1.0, 1.5, 0.75])
    history = dj.analysis.static_analysis(structure, None, {"fit.gap": gaps}, tol=1e-12)
    slave = mesh.node_sets["upper_inner"]
    for i, g in enumerate(gaps):
        np.testing.assert_allclose(jnp.sum(history.contact.force[i][slave, 0]), load({"fit.gap": g}), rtol=1e-10)
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    scene = dj.view.scene(structure, result)
    contact, = scene.meta["contacts"]
    np.testing.assert_array_equal(contact["slave"], structure.contact_nodes)
    assert contact["master"]["kind"] == "surface"
    pressure = np.asarray(scene.fields["contact_pressure"].values)[0]
    np.testing.assert_array_equal(pressure[structure.contact_nodes], result.contact.pressure)


# ------------------------------------------------------------------------------------------------ Hertz
R_BALL, A_BALL = 1.0, 0.05                       # the radius of the ball, the radius of contact sought
#: Hertz in 3D (slow): the cells, h = a / RESOLUTION (quadratic cells: their middle nodes at h / 2), and the
#: tolerances of the radius of contact and of the peak pressure (p0 at the measured P and a, and the largest pressure).
HERTZ_3D = {"hex8": (4, 0.01, 0.01), "tet4": (4, 0.01, 0.02)}


@pytest.mark.slow
@pytest.mark.parametrize("cell", HERTZ_3D)
def test_hertz_in_3d_a_rigid_sphere_on_a_quadratic_block(cell):
    """A rigid sphere pressed into the quarter of a block of side 8 a graded toward the contact point, made
    quadratic (hex20 or tet10, h = a / 4 over 1.5 a, then growing by 1.3): the radius of contact from the moments of
    the contact forces (a^2 = 5/2 sum F r^2 / sum F, the nodal loads of the pressure field) within 1 % of Hertz's
    (3 P R / (4 E*))^(1/3), p0 = 3 P / (2 pi a^2) within 1 % and the largest nodal pressure (the pressure field at the
    nodes) within 1 % (hex20) or 2 % (tet10) of Hertz's p0; the balance of the forces to 1e-8."""
    n, tolerance_a, tolerance_p = HERTZ_3D[cell]
    mesh = graded_box(8 * A_BALL, 8 * A_BALL, 8 * A_BALL, A_BALL / n, fine=1.5 * A_BALL, growth=1.3,
                      cell_type=cell).with_degree(2)
    setup = setup_of(mesh)
    setup.displacement("sx", nodes="x0", x=0.0)
    setup.displacement("sy", nodes="y0", y=0.0)
    setup.displacement("base", nodes="z0", z=0.0)
    setup.rigid("ball", shape="sphere", point=(0.0, 0.0, R_BALL), radius=R_BALL)
    setup.contact("touch", slave="z1", master="ball", penalty=C)
    structure = setup.build()
    nodes = structure.contact_nodes
    r = np.hypot(mesh.nodes[nodes, 0], mesh.nodes[nodes, 1])
    depth = A_BALL ** 2 / R_BALL
    result = dj.analysis.static_analysis(structure, {"ball.point": jnp.array([0.0, 0.0, R_BALL - depth])})
    jax.clear_caches()        # one compiled program per mesh: release it (vm.max_map_count, see conftest)
    F = -np.asarray(result.contact.force[nodes, 2])
    P = 4.0 * F.sum()
    a = np.sqrt(2.5 * np.sum(F * r ** 2) / F.sum())
    a_hertz = (3 * P * R_BALL / (4 * E_STAR)) ** (1 / 3)
    p0_hertz = 3 * P / (2 * np.pi * a_hertz ** 2)
    assert 0.045 < a_hertz / R_BALL < 0.056
    np.testing.assert_allclose(a, a_hertz, rtol=tolerance_a)
    np.testing.assert_allclose(3 * P / (2 * np.pi * a ** 2), p0_hertz, rtol=tolerance_p)
    np.testing.assert_allclose(np.asarray(result.contact.pressure).max(), p0_hertz, rtol=tolerance_p)
    balance = np.sum(np.asarray(result.reactions[:, 2]) + np.asarray(result.contact.force[:, 2]))
    np.testing.assert_allclose(4.0 * balance / P, 0.0, atol=1e-8)
