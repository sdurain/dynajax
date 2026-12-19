"""Elements (hex8, tet4, hex20, tet10): shape functions, quadrature, rigid-body modes, energy, mass, patch
tests (linear fields for all, pure bending for the quadratic cells), locking against beam theory. The
shape functions and the rules of the planar cells and segments too (their mechanics: test_planar.py)."""
import dataclasses
from math import factorial

import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box
from dyna_jax.elements import hex8, hex20, materials, reference, reference_element, solid, tet4, tet10, tri3, tri6

MODULES = {"hex8": hex8, "tet4": tet4, "hex20": hex20, "tet10": tet10}
ALL = list(MODULES)
#: Every reference element, with its dimension: solids, planar cells, segments.
DIMENSION = {"hex8": 3, "tet4": 3, "hex20": 3, "tet10": 3, "quad4": 2, "tri3": 2, "quad8": 2, "tri6": 2,
             "line2": 1, "line3": 1}
EVERY = list(DIMENSION)
QUADRATIC = {"hex20": "hex8", "tet10": "tet4"}          # quadratic type -> linear type it is built from
PARENT_VOLUME = {"hex8": 8.0, "tet4": 1.0 / 6.0, "hex20": 8.0, "tet10": 1.0 / 6.0}
# an affine map: the cells it produces are exact parallelepipeds or tetrahedra
AFFINE = np.array([[1.0, 0.2, 0.0], [0.0, 0.6, 0.1], [0.0, 0.0, 0.4]])


def distorted_cell(cell_type, seed=0):
    """A distorted cell with a positive Jacobian (non-affine for hex8; curved edges for hex20, tet10)."""
    rng = np.random.default_rng(seed)
    nodes = MODULES[cell_type].NODES @ AFFINE.T
    return jnp.asarray(nodes + 0.03 * rng.standard_normal(nodes.shape))


def unit_mesh(cell_type, n=3):
    """The unit cube meshed with n^3 hex8 (6 n^3 tet4), made quadratic for hex20 and tet10."""
    if cell_type in QUADRATIC:
        return box(n, n, n, cell_type=QUADRATIC[cell_type]).with_degree(2)
    return box(n, n, n, cell_type=cell_type)


def element_stiffness(cell_type, x_e, E=210e9, nu=0.3):
    ref = reference_element(cell_type)
    dN_dx, dV = solid.geometry(ref, x_e)
    return solid.stiffness_matrix(dN_dx, dV, E, nu)


def free_stiffness(mesh, nu):
    """K on every dof of ``mesh`` (no displacement declared), E = 1."""
    setup = dj.model.Setup(mesh)
    setup.material("unit", E=1.0, nu=nu)
    return setup.build().stiffness()


@pytest.mark.parametrize("cell_type", EVERY)
def test_shape_functions_partition_of_unity_and_nodal_interpolation(cell_type):
    ref = reference_element(cell_type)
    np.testing.assert_allclose(ref.shape_functions(ref.nodes), np.eye(ref.n_nodes), atol=1e-15)
    points = np.random.default_rng(1).uniform(0, 0.3, (20, ref.dim))
    np.testing.assert_allclose(ref.shape_functions(points).sum(axis=1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(ref.shape_gradients(points).sum(axis=1), 0.0, atol=1e-14)
    np.testing.assert_array_equal(ref.N, ref.shape_functions(ref.points))
    assert ref.dim == DIMENSION[cell_type] == ref.nodes.shape[1] == ref.dN.shape[2]


@pytest.mark.parametrize("cell_type", EVERY)
def test_shape_gradients_match_finite_differences(cell_type):
    ref = reference_element(cell_type)
    points = np.random.default_rng(2).uniform(0, 0.3, (5, ref.dim))
    eps = 1e-6
    for d in range(ref.dim):
        step = np.zeros(ref.dim)
        step[d] = eps
        fd = (ref.shape_functions(points + step) - ref.shape_functions(points - step)) / (2 * eps)
        np.testing.assert_allclose(ref.shape_gradients(points)[..., d], fd, atol=1e-9)


@pytest.mark.parametrize("cell_type", EVERY)
def test_shape_functions_reproduce_their_polynomials(cell_type):
    """The interpolant of a field of the element's space is exact: linear fields for every cell, every
    complete quadratic for the quadratic ones (serendipity included), and bilinear products for quad4 and
    hex8. One family per kind of cell, whatever the dimension."""
    ref = reference_element(cell_type)
    points = np.random.default_rng(6).uniform(-0.2, 0.3, (12, ref.dim))
    monomials = [np.zeros(ref.dim, int)] + list(np.eye(ref.dim, dtype=int))
    if ref.n_nodes > 2 ** ref.dim:                                                       # quadratic
        monomials += [np.eye(ref.dim, dtype=int)[i] + np.eye(ref.dim, dtype=int)[j]
                      for i in range(ref.dim) for j in range(i, ref.dim)]
    elif ref.n_nodes == 2 ** ref.dim:                                                    # multilinear
        monomials += [np.array(c) for c in np.ndindex(*([2] * ref.dim))]
    for power in monomials:
        field = lambda x: np.prod(x ** power, axis=-1)
        np.testing.assert_allclose(ref.shape_functions(points) @ field(ref.nodes), field(points), atol=1e-14)


@pytest.mark.parametrize("cell_type", ALL)
def test_stiffness_is_symmetric_with_exactly_six_rigid_body_modes(cell_type):
    K = np.asarray(element_stiffness(cell_type, distorted_cell(cell_type)))
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-6 * np.abs(K).max())
    eig = np.linalg.eigvalsh(K)
    assert np.all(np.abs(eig[:6]) < 1e-10 * eig[-1])
    assert np.all(eig[6:] > 1e-6 * eig[-1])


@pytest.mark.parametrize("cell_type", ALL)
def test_stiffness_equals_the_hessian_of_the_strain_energy(cell_type):
    """Explicit B^T C B contraction against 1/2 u^T K u = W(u) for the energy written directly."""
    ref, x_e = reference_element(cell_type), distorted_cell(cell_type)
    u = np.random.default_rng(3).standard_normal(3 * ref.n_nodes) * 1e-3
    K = element_stiffness(cell_type, x_e, 70e9, 0.33)
    W = solid.strain_energy(*solid.geometry(ref, jnp.asarray(x_e)), jnp.asarray(u).reshape(-1, 3), 70e9, 0.33)
    np.testing.assert_allclose(float(W), 0.5 * u @ np.asarray(K) @ u, rtol=1e-12)


def test_material_tangent_is_hookes_law():
    E, nu = 210e9, 0.3
    lam, mu = materials.lame(E, nu)
    C = np.asarray(solid.material_tangent(jnp.zeros((3, 3)), E, nu))
    d = np.eye(3)
    expected = (lam * np.einsum("ij,kl->ijkl", d, d)
                + mu * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d)))
    np.testing.assert_allclose(C, expected, rtol=1e-14, atol=1e-14 * E)


@pytest.mark.parametrize("cell_type", ALL)
def test_mass_matrix_carries_the_total_mass(cell_type):
    """v^T M v = rho V for a rigid translation; affine cells have an exact volume."""
    ref = reference_element(cell_type)
    x_e = jnp.asarray(MODULES[cell_type].NODES @ AFFINE.T)
    rho = 7850.0
    _, dV = solid.geometry(ref, x_e)
    M = np.asarray(solid.mass_matrix(ref.N, dV, rho, 3))
    parent_volume = PARENT_VOLUME[cell_type]
    v = np.tile([1.0, 0.0, 0.0], ref.n_nodes)
    np.testing.assert_allclose(v @ M @ v, rho * parent_volume * np.linalg.det(AFFINE), rtol=1e-13)
    np.testing.assert_allclose(M, M.T, atol=1e-14 * np.abs(M).max())


@pytest.mark.parametrize("cell_type,tet_from_x", [("hex8", None), ("tet4", None), ("hex8", 0.5),
                                                  ("hex20", None), ("tet10", None)])
def test_patch_test_linear_field_gives_zero_interior_forces(cell_type, tet_from_x):
    """A linear displacement on a distorted mesh (hex8, tet4, or both; hex20 and tet10 with curved
    edges, every interior node moved): K u vanishes at interior nodes.

    In the mixed mesh the hex8 / tet4 interface (x = 2/3) stays planar: a distorted hex face is a
    bilinear surface that two flat triangles cannot follow.
    """
    mesh = unit_mesh(cell_type) if tet_from_x is None else box(3, 3, 3, cell_type=cell_type, tet_from_x=tet_from_x)
    rng = np.random.default_rng(4)
    nodes = mesh.nodes.copy()
    interior = np.flatnonzero(np.all((nodes > 1e-9) & (nodes < 1 - 1e-9), axis=1))
    moved = interior if tet_from_x is None else interior[~np.isclose(nodes[interior, 0], 2.0 / 3.0)]
    amplitude = 0.02 if cell_type in QUADRATIC else 0.05    # a mid-edge node must stay near its edge middle
    nodes[moved] += amplitude * rng.uniform(-1, 1, (moved.size, 3))
    K = free_stiffness(dj.model.Mesh(nodes, mesh.cells), nu=0.25)               # nothing held: only K u is used
    A = rng.standard_normal((3, 3))
    forces = np.asarray(K @ jnp.asarray((nodes @ A.T).reshape(-1))).reshape(-1, 3)
    assert np.abs(forces[interior]).max() < 1e-12 * np.abs(forces).max()


# ------------------------------------------------------------------------------- quadratic elements
def _monomials(degree):
    return [(a, b, c) for a in range(degree + 1) for b in range(degree + 1) for c in range(degree + 1)
            if a + b + c <= degree]


def test_tet10_rule_is_exact_to_degree_5_with_positive_weights():
    """14 points inside the unit tetrahedron, positive weights; int x^a y^b z^c = a! b! c! / (a+b+c+3)!."""
    ref = reference_element("tet10")
    assert ref.n_points == 14 and (ref.weights > 0).all()
    assert (ref.points > 0).all() and (ref.points.sum(axis=1) < 1).all()
    for a, b, c in _monomials(5):
        exact = factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3)
        x, y, z = ref.points.T
        assert np.sum(ref.weights * x ** a * y ** b * z ** c) == pytest.approx(exact, rel=1e-13, abs=1e-17), (a, b, c)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_gauss_legendre_is_exact_to_degree_2_order_minus_1_per_direction(dim):
    """gauss_legendre(order, dim) on [-1, 1]^dim integrates x^a y^b ... exactly for every a, b < 2 order."""
    for order in (1, 2, 3):
        points, weights = reference.gauss_legendre(order, dim)
        assert points.shape == (order ** dim, dim) and weights.shape == (order ** dim,)
        for power in np.ndindex(*([2 * order] * dim)):
            exact = np.prod([(1 - (-1) ** (k + 1)) / (k + 1) for k in power])
            assert np.sum(weights * np.prod(points ** np.array(power), axis=1)) == pytest.approx(exact, abs=1e-13)
        power = (2 * order,) + (0,) * (dim - 1)                 # one degree more: not exact
        exact = 2.0 ** dim / (2 * order + 1)
        assert abs(np.sum(weights * points[:, 0] ** (2 * order)) - exact) > 1e-3 * exact, power
    with pytest.raises(ValueError, match="order"):
        reference.gauss_legendre(0, 2)


@pytest.mark.parametrize("module,degree", [(tri3, 2), (tri6, 5)])
def test_triangle_rules_are_exact_with_positive_interior_points(module, degree):
    """int x^a y^b over the unit triangle = a! b! / (a + b + 2)!, to degree 2 (tri3, 3 points) and 5
    (tri6, Radon's 7 points); points inside, weights positive; the next degree is not exact."""
    assert (module.WEIGHTS > 0).all() and (module.POINTS > 0).all() and (module.POINTS.sum(axis=1) < 1).all()
    x, y = module.POINTS.T
    for a in range(degree + 2):
        for b in range(degree + 2 - a):
            exact = factorial(a) * factorial(b) / factorial(a + b + 2)
            value = np.sum(module.WEIGHTS * x ** a * y ** b)
            if a + b <= degree:
                assert value == pytest.approx(exact, rel=1e-13, abs=1e-17), (a, b)
    assert any(abs(np.sum(module.WEIGHTS * x ** a * y ** (degree + 1 - a)) - factorial(a) * factorial(degree + 1 - a)
                   / factorial(degree + 3)) > 1e-6 for a in range(degree + 2))


def test_hex20_rule_is_full_or_reduced_gauss():
    """3x3x3 Gauss by default (exact to degree 5 per direction), 2x2x2 on request (C3D20R)."""
    assert reference_element("hex20").n_points == 27 and reference_element("hex20", order=2).n_points == 8
    ref = reference_element("hex20")
    for a, b, c in [(a, b, c) for a in range(6) for b in range(6) for c in range(6)]:
        exact = np.prod([(1 - (-1) ** (k + 1)) / (k + 1) for k in (a, b, c)])
        x, y, z = ref.points.T
        assert np.sum(ref.weights * x ** a * y ** b * z ** c) == pytest.approx(exact, abs=1e-13), (a, b, c)


def test_reference_element_is_the_one_entry_with_its_order():
    """`reference_element(cell_type, order=None)`: the number of Gauss points per direction of the hypercubes (their
    full rule by default), one rule for the simplices; the modules of the types give no second entry."""
    for cell_type, default in [("hex8", 8), ("hex20", 27), ("quad4", 4), ("quad8", 9), ("line2", 2), ("line3", 3)]:
        ref = reference_element(cell_type)
        assert ref.name == cell_type and ref.n_points == default
        dim = ref.dim
        assert reference_element(cell_type, order=np.int64(1)).n_points == 1
        assert reference_element(cell_type, order=4).n_points == 4 ** dim
        np.testing.assert_array_equal(reference_element(cell_type, order=4).points, reference.gauss_legendre(4, dim)[0])
    for cell_type, points in [("tet4", 4), ("tet10", 14), ("tri3", 3), ("tri6", 7)]:
        assert reference_element(cell_type).n_points == points
        with pytest.raises(ValueError, match=f"a {cell_type} has one quadrature rule"):
            reference_element(cell_type, order=2)
    for order in (0, 2.0, True, "2"):
        with pytest.raises(ValueError, match="an integer >= 1"):
            reference_element("hex8", order=order)
    with pytest.raises(ValueError, match="unknown cell type 'wedge6'"):
        reference_element("wedge6")
    assert not any(hasattr(module, "reference") for module in (hex8, hex20, tet4, tet10, tri3, tri6, dj.elements.quad4,
                                                               dj.elements.quad8, dj.elements.segment))
    assert not hasattr(dj.elements, "FACETS") and not hasattr(dj.elements.segment, "FACETS")


def _fine_reference(cell_type):
    """The same element with a much finer rule: collapsed (Duffy) Gauss 8x8x8 on the tetrahedron, Gauss 8^3
    on the cube. Exact far beyond the degree of the mass and stiffness integrands of affine cells."""
    x, w = np.polynomial.legendre.leggauss(8)
    if cell_type == "tet10":
        t, c = (x + 1) / 2, w / 2
        t1, t2, t3 = (a.ravel() for a in np.meshgrid(t, t, t, indexing="ij"))
        c1, c2, c3 = (a.ravel() for a in np.meshgrid(c, c, c, indexing="ij"))
        points = np.stack([t1, (1 - t1) * t2, (1 - t1) * (1 - t2) * t3], axis=1)
        weights = c1 * c2 * c3 * (1 - t1) ** 2 * (1 - t2)
    else:
        points, weights = reference.gauss_legendre(8, 3)
    return dataclasses.replace(reference_element(cell_type), points=points, weights=weights)


@pytest.mark.parametrize("cell_type", ["hex20", "tet10"])
def test_mass_and_stiffness_are_integrated_exactly_on_affine_cells(cell_type):
    """The default rule gives the same consistent mass and stiffness as a far finer rule on an affine
    cell: the 14-point rule of tet10 integrates its degree-4 mass, which the 4-point rule cannot."""
    x_e = jnp.asarray(MODULES[cell_type].NODES @ AFFINE.T)
    for ref in (reference_element(cell_type), _fine_reference(cell_type)):
        dN_dx, dV = solid.geometry(ref, x_e)
        K, M = solid.stiffness_matrix(dN_dx, dV, 210e9, 0.3), solid.mass_matrix(ref.N, dV, 7850.0, 3)
        if ref.n_points < 100:
            K_rule, M_rule = np.asarray(K), np.asarray(M)
    assert np.abs(K_rule - np.asarray(K)).max() < 1e-12 * np.abs(K).max()
    assert np.abs(M_rule - np.asarray(M)).max() < 1e-13 * np.abs(M).max()
    if cell_type == "tet10":                                    # the 4-point rule of tet4 underintegrates
        ref4 = dataclasses.replace(reference_element("tet10"), points=tet4.POINTS, weights=tet4.WEIGHTS)
        _, dV = solid.geometry(ref4, x_e)
        assert (np.abs(np.asarray(solid.mass_matrix(ref4.N, dV, 7850.0, 3)) - np.asarray(M)).max()
                > 1e-3 * np.abs(M).max())


def pure_bending(x, rotation, kappa=1e-3, nu=0.3):
    """Exact displacement of a prism in pure bending (zero body force, stress sigma_xx = E kappa z),
    expressed in axes rotated by ``rotation``: u(x) = R u0(R^T x). Quadratic in the coordinates."""
    y0 = x @ rotation                                           # coordinates in the bending axes
    X, Y, Z = y0.T
    u0 = np.stack([kappa * X * Z, -nu * kappa * Y * Z, -kappa * X ** 2 / 2 - nu * kappa * (Z ** 2 - Y ** 2) / 2], 1)
    return u0 @ rotation.T


@pytest.mark.parametrize("cell_type", ["hex20", "tet10", "tet4"])
def test_pure_bending_is_exact_for_quadratic_cells(cell_type):
    """Quadratic patch test: the exact pure-bending field (quadratic, zero body force) on affine cells
    (a graded parallelepiped grid; for tetrahedra, straight edges and interior corners moved too) leaves
    no force at interior nodes. tet4 cannot represent it: its residual is large. hex8 is left out: on
    parallelepipeds the trilinear interpolant of a quadratic field is Galerkin-orthogonal to the trilinear
    test functions, so its interior residual vanishes too (measured 4e-15); its locking shows in
    `test_quadratic_cells_do_not_lock_in_bending`."""
    rng = np.random.default_rng(5)
    linear = box(3, 3, 3, cell_type=QUADRATIC.get(cell_type, cell_type))
    graded = np.interp(linear.nodes, [0.0, 1 / 3, 2 / 3, 1.0], [0.0, 0.2, 0.55, 1.0])
    nodes = graded @ AFFINE.T
    if cell_type in ("tet10", "tet4"):                         # tetrahedra stay affine when corners move
        inside = np.flatnonzero(np.all((linear.nodes > 1e-9) & (linear.nodes < 1 - 1e-9), axis=1))
        nodes[inside] += 0.03 * rng.uniform(-1, 1, (inside.size, 3))
    mesh = dj.model.Mesh(nodes, linear.cells)
    if cell_type in QUADRATIC:
        mesh = mesh.with_degree(2)
    K = free_stiffness(mesh, nu=0.3)
    rotation, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    u = pure_bending(mesh.nodes, rotation)
    forces = np.asarray(K @ jnp.asarray(u.reshape(-1))).reshape(-1, 3)
    boundary = np.zeros(mesh.n_nodes, bool)
    boundary[np.unique(np.concatenate([linear.node_sets[f] for f in ("x0", "x1", "y0", "y1", "z0", "z1")]))] = True
    if cell_type in QUADRATIC:                                 # middle nodes of boundary edges
        boundary = np.isin(np.arange(mesh.n_nodes), _boundary_nodes(mesh))
    residual = np.abs(forces[~boundary]).max() / np.abs(forces).max()
    if cell_type in QUADRATIC:
        assert residual < 1e-12
    else:
        assert residual > 1e-3


def _boundary_nodes(mesh):
    """Nodes on faces that belong to one cell only (corner nodes of the faces, then their middles)."""
    cell_type, conn = next(iter(mesh.cells.items()))
    faces = dj.exchange.FACES[cell_type]
    keys = [np.sort(conn[:, list(f)], axis=1) for f in faces]
    by_size = {}
    for k in keys:
        by_size.setdefault(k.shape[1], []).append(k)
    on_boundary = set()
    for size, groups in by_size.items():
        stacked = np.concatenate(groups)
        unique, counts = np.unique(stacked, axis=0, return_counts=True)
        on_boundary.update(unique[counts == 1].ravel().tolist())
    corners = np.array(sorted(on_boundary))
    edges = np.array({"hex20": hex20.EDGES, "tet10": tet10.EDGES}[cell_type])
    ends = conn[:, edges]                                       # [n_cells, n_edges, 2]
    middle = conn[:, len(MODULES[cell_type].CORNERS):]
    on_edge = np.isin(ends, corners).all(axis=-1)
    return np.union1d(corners, middle[on_edge])


@pytest.mark.parametrize("cell_type,refine", [("hex20", 1), ("tet10", 1), ("hex20", 2), ("tet10", 2)])
def test_quadratic_cells_do_not_lock_in_bending(cell_type, refine):
    """Slender cantilever (L/h = 10) under a tip load, one cell (refine=1) or two (refine=2) through the
    thickness: hex20 and tet10 are within 3 % (then 1.5 %) of Timoshenko's deflection, where hex8 and
    tet4 on the same coarse mesh lock (measured: 0.64 and 0.22 of it)."""
    L, B, H, E, nu, P = 1.0, 0.1, 0.1, 210e9, 0.3, 1000.0
    I, A, G = B * H ** 3 / 12, B * H, E / (2 * (1 + nu))
    timoshenko = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * A)

    def deflection(mesh):
        setup = dj.model.Setup(mesh)
        setup.material("steel", E=E, nu=nu)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        setup.force("tip", nodes="x1", z=-P, total=True)
        structure = setup.build()
        u = dj.linalg.factorize(structure.stiffness()).solve(structure.load())
        u = np.asarray(structure.dofmap.expand(u)).reshape(-1, 3)
        return -u[mesh.node_sets["x1"], 2].mean()

    linear = box(10 * refine, refine, refine, L, B, H, cell_type=QUADRATIC[cell_type])
    ratio = deflection(linear.with_degree(2)) / timoshenko
    assert (0.97 if refine == 1 else 0.985) < ratio < 1.0
    if refine == 1:
        assert deflection(linear) / timoshenko < (0.7 if cell_type == "hex20" else 0.3)
