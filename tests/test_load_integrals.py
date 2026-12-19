"""The facets of the solid cells and the integrals of the distributed loads: `surface.geometry` (area element and
outward normal of a tri3, quad4, tri6, quad8 facet in 3D), `surface.area_vectors` (int N_a n dS, a pressure, on a
facet of either dimension) and `solid.nodal_volumes` (int N_a dV, gravity).

Against closed forms: the area, the normal and the nodal shares of flat facets (line2, line3, tri3, quad4, tri6,
quad8), the nodal volumes of affine cells (the eight cell types), the ring in axisymmetry (each face, each node,
the volume of revolution). Against the divergence theorem, on meshes whose every node is moved (curved facets):
the area vectors of each closed skin sum to zero, and sum x_a . A_a is d times the volume of the cells, to
round-off; the normals of every face of every cell point out of it. The nodal volumes are the row sums of the
unit mass; the integrals are differentiable in the node coordinates and map over a block of facets.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from box import box, rectangle
from dyna_jax.elements import reference_element, segment, solid, surface
from dyna_jax.model import Mesh
from helpers import directional_fd

SOLID = ["hex8", "tet4", "hex20", "tet10"]
PLANAR = ["quad4", "tri3", "quad8", "tri6"]
LINEAR = {"hex20": "hex8", "tet10": "tet4", "quad8": "quad4", "tri6": "tri3"}
#: Facet type of each cell type.
FACET = {"hex8": "quad4", "tet4": "tri3", "hex20": "quad8", "tet10": "tri6",
         "quad4": "line2", "tri3": "line2", "quad8": "line3", "tri6": "line3"}
#: int N_a over a flat facet or an affine cell, as a fraction of its measure: the corners, then the mid-side nodes.
SHARES = {"line2": [1 / 2] * 2, "line3": [1 / 6, 1 / 6, 2 / 3],
          "tri3": [1 / 3] * 3, "quad4": [1 / 4] * 4, "tri6": [0.0] * 3 + [1 / 3] * 3,
          "quad8": [-1 / 12] * 4 + [1 / 3] * 4,
          "tet4": [1 / 4] * 4, "hex8": [1 / 8] * 8, "tet10": [-1 / 20] * 4 + [1 / 5] * 6,
          "hex20": [-1 / 8] * 8 + [1 / 6] * 12}
#: Measure of the parent domain: [-1, 1]^d, the unit triangle and tetrahedron.
PARENT = {"line2": 2.0, "line3": 2.0, "tri3": 0.5, "tri6": 0.5, "quad4": 4.0, "quad8": 4.0,
          "tet4": 1 / 6, "tet10": 1 / 6, "hex8": 8.0, "hex20": 8.0}


def mesh_of(cell_type, jitter=0.0, inner=False, n=None, size=None, origin=None, seed=3):
    """A box (3 x 2 x 2 cells) or a rectangle (3 x 2) of ``cell_type`` cells, every node moved at random by
    ``jitter`` times the cell size after the cells are made quadratic (curved facets, the outer ones too), or
    the inner nodes only with ``inner`` (the skin unchanged). The Jacobians stay positive (checked)."""
    planar = cell_type in PLANAR
    n = n or ((3, 2) if planar else (3, 2, 2))
    size = size or ((0.6, 0.4) if planar else (0.6, 0.4, 0.4))
    origin = origin or (0.0,) * len(n)
    linear = LINEAR.get(cell_type, cell_type)
    mesh = rectangle(*n, *size, origin=origin, cell_type=linear) if planar \
        else box(*n, *size, origin=origin, cell_type=linear)
    mesh = mesh.with_degree(2) if cell_type in LINEAR else mesh
    if jitter:
        rng = np.random.default_rng(seed)
        nodes = mesh.nodes.copy()
        low, high = np.array(origin), np.array(origin) + size
        moved = np.all((nodes[:, :len(n)] > low + 1e-9) & (nodes[:, :len(n)] < high - 1e-9), axis=1) if inner \
            else np.ones(len(nodes), bool)
        step = jitter * np.array(size) / np.array(n)
        nodes[moved, :len(n)] += step * rng.uniform(-1.0, 1.0, (moved.sum(), len(n)))
        mesh = Mesh(nodes, mesh.cells, mesh.node_sets)
    for t, ref, x in cells_of(mesh):
        assert (solid.jacobian_determinants(ref, x) > 0).all(), t
    return mesh


def cells_of(mesh):
    """(cell type, reference, coordinates [c, n, d]) of each block of cells."""
    for cell_type, conn in mesh.cells.items():
        ref = reference_element(cell_type)
        yield cell_type, ref, mesh.nodes[conn][..., :ref.dim]


def facets_of(boundary, mesh):
    """(reference, nodes [f, n], coordinates [f, n, d], owning cell [f]) of each facet type of ``boundary``."""
    start = 0
    for facet_type, nodes in boundary.facets.items():
        ref = reference_element(facet_type)
        stop = start + nodes.shape[0]
        yield ref, nodes, mesh.nodes[nodes][..., :ref.dim + 1], boundary.cell[start:stop]
        start = stop


def area_vectors(ref, x, hypothesis=None):
    """`surface.area_vectors` of a block of facets, [f, n, d]."""
    return np.asarray(jax.jit(jax.vmap(lambda x_e: surface.area_vectors(ref, x_e, hypothesis)))(jnp.asarray(x)))


def nodal_volumes(ref, x, hypothesis=None):
    """`solid.nodal_volumes` of a block of cells, [c, n]."""
    return np.asarray(jax.jit(jax.vmap(lambda x_e: solid.nodal_volumes(ref, x_e, hypothesis)))(jnp.asarray(x)))


def cell_volumes(mesh, hypothesis=None):
    """The volume of each cell, the sum of its nodal volumes, [n_cells] in the global cell order."""
    return np.concatenate([nodal_volumes(ref, x, hypothesis).sum(axis=1) for _, ref, x in cells_of(mesh)])


def affine_cell(cell_type, seed=0, shift=None):
    """The reference cell mapped by a random affine map of positive determinant: (coordinates, determinant)."""
    ref = reference_element(cell_type)
    rng = np.random.default_rng(seed)
    A = np.eye(ref.dim) + 0.3 * rng.standard_normal((ref.dim, ref.dim))
    if np.linalg.det(A) < 0:
        A[:, 0] *= -1.0
    shift = rng.uniform(0.5, 1.0, ref.dim) * 3.0 if shift is None else np.asarray(shift)
    return ref.nodes @ A.T + shift, np.linalg.det(A)


def distorted_cell(cell_type, seed=0):
    """An affine cell (away from the axis), every node moved by 3 % of its size: curved edges when quadratic."""
    x, _ = affine_cell(cell_type, seed)
    return x + 0.03 * np.random.default_rng(seed + 1).standard_normal(x.shape)


# ------------------------------------------------------------------------------------------- flat facets
@pytest.mark.parametrize("facet_type", ["line2", "line3", "tri3", "quad4", "tri6", "quad8"])
def test_flat_facets_have_their_area_normal_and_nodal_shares(facet_type):
    """A flat facet x = o + xi u + eta v (a segment o + xi u in 2D): the area (|u x v| times the parent area,
    2 |u| for a segment), the unit normal u x v / |u x v| (u turned clockwise) at every point, A_a = share_a
    times the area times the normal; the facet mapped by (v, u) has the opposite area vectors."""
    ref = reference_element(facet_type)
    o, u, v = np.array([0.4, -0.2, 0.7]), np.array([0.3, 0.1, -0.2]), np.array([-0.05, 0.25, 0.15])
    if ref.dim == 1:
        x, flipped = o[:2] + ref.nodes * u[:2], o[:2] - ref.nodes * u[:2]
        area, normal = 2.0 * np.linalg.norm(u[:2]), np.array([u[1], -u[0]]) / np.linalg.norm(u[:2])
        dS, normals = segment.geometry(ref, jnp.asarray(x))
    else:
        x = o + ref.nodes[:, :1] * u + ref.nodes[:, 1:] * v
        flipped = o + ref.nodes[:, :1] * v + ref.nodes[:, 1:] * u
        cross = np.cross(u, v)
        area, normal = PARENT[facet_type] * np.linalg.norm(cross), cross / np.linalg.norm(cross)
        dS, normals = surface.geometry(ref, jnp.asarray(x))
    assert float(dS.sum()) == pytest.approx(area, rel=1e-14)
    np.testing.assert_allclose(np.asarray(normals), np.tile(normal, (ref.n_points, 1)), rtol=0, atol=1e-15)
    expected = np.array(SHARES[facet_type])[:, None] * area * normal
    np.testing.assert_allclose(np.asarray(surface.area_vectors(ref, x)), expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(surface.area_vectors(ref, flipped)), -expected, rtol=0, atol=1e-15)


# --------------------------------------------------------------------------------------- outward normals
@pytest.mark.parametrize("cell_type", SOLID)
def test_normals_point_out_of_every_face_of_every_cell(cell_type):
    """Every face of every cell (``groups`` one label per cell), every node moved by 5 % of a cell (curved
    quadratic faces): the normal is a unit vector at every point and points away from the centre of its cell
    (the divergence theorem checks each cell of a more distorted mesh, below). On the box itself, the skin is the
    six faces: each normal is the axis of its face, outward, and the areas sum to that of the box."""
    mesh = mesh_of(cell_type, jitter=0.05)
    centers = mesh.cell_centers()
    for ref, _, x, cell in facets_of(mesh.boundary(groups=np.arange(mesh.n_cells)), mesh):
        dS, normal = jax.vmap(lambda x_e: surface.geometry(ref, x_e))(jnp.asarray(x))
        points = np.einsum("qa,fai->fqi", ref.N, x)
        np.testing.assert_allclose(np.linalg.norm(normal, axis=-1), 1.0, rtol=1e-14)
        assert (np.einsum("fqi,fqi->fq", np.asarray(normal), points - centers[cell][:, None]) > 0).all()
        assert (np.asarray(dS) > 0).all()

    mesh, total = mesh_of(cell_type, jitter=0.1, inner=True), 0.0           # the inner nodes only: the same skin
    for ref, _, x, _ in facets_of(mesh.boundary(), mesh):
        dS, normal = jax.vmap(lambda x_e: surface.geometry(ref, x_e))(jnp.asarray(x))
        total += float(dS.sum())
        on_axis = np.isclose(np.abs(np.asarray(normal)), 1.0, rtol=0, atol=1e-14)
        assert (on_axis.sum(-1) == 1).all()
        axis = on_axis.argmax(-1)                                            # [f, q]
        far = np.isclose(x[np.arange(len(x))[:, None], 0, axis], np.array([0.6, 0.4, 0.4])[axis])
        np.testing.assert_allclose(np.take_along_axis(np.asarray(normal), axis[..., None], -1)[..., 0],
                                   np.where(far, 1.0, -1.0), rtol=0, atol=1e-14)
    assert total == pytest.approx(2 * (0.6 * 0.4 + 0.4 * 0.4 + 0.4 * 0.6), rel=1e-13)


# ------------------------------------------------------------------------------------------ closed skins
@pytest.mark.parametrize("cell_type", SOLID + PLANAR)
def test_closed_skins_have_no_vector_area_and_enclose_their_volume(cell_type):
    """The divergence theorem, to round-off, on a mesh whose every node is moved by 10 % of a cell (curved
    facets): for the whole skin, for each of two parts (the facets between them kept on both sides) and for
    each cell (every face of every cell: one facet turned inward would break it), sum A_a = int n dS = 0 and
    sum x_a . A_a = int x . n dS = d V, V the sum of the nodal volumes of the cells (d = 3, or 2 per unit
    thickness in plane)."""
    mesh = mesh_of(cell_type, jitter=0.1)
    d = 2 if cell_type in PLANAR else 3
    volumes = cell_volumes(mesh)
    part = (mesh.cell_centers()[:, 0] > 0.3).astype(np.int64)
    for groups in (None, part, np.arange(mesh.n_cells)):
        label = np.zeros(mesh.n_cells, np.int64) if groups is None else groups
        n = label.max() + 1
        vector_area, flux, scale = np.zeros((n, d)), np.zeros(n), np.zeros(n)
        for ref, _, x, cell in facets_of(mesh.boundary(groups=groups), mesh):
            A = area_vectors(ref, x)
            np.add.at(vector_area, label[cell], A.sum(axis=1))
            np.add.at(flux, label[cell], np.einsum("fai,fai->f", x, A))
            np.add.at(scale, label[cell], np.linalg.norm(A.sum(axis=1), axis=-1))
        assert (np.abs(vector_area).max(axis=1) < 1e-14 * scale).all()
        np.testing.assert_allclose(flux, d * np.bincount(label, volumes), rtol=1e-13)


# ------------------------------------------------------------------------------------------ axisymmetry
@pytest.mark.parametrize("cell_type", PLANAR)
def test_ring_in_axisymmetry(cell_type):
    """A ring of rectangular section, a <= r <= b, 0 <= z <= h, its inner nodes moved: the area vectors of its
    faces (inner -2 pi a h e_r, outer 2 pi b h e_r, bottom and top -+pi (b^2 - a^2) e_z) and of each node of a
    face (outer: 2 pi b times the shares of the length; top: int N_a 2 pi r dr, 2 pi L (2 r_a + r_o) / 6 on a
    line2, 2 pi L r_a / 6 and 2 pi L (r_1 + r_2) / 3 on a line3); sum A_r = 2 pi times the area of the
    section, the integral of div e_r = 1 / r over the volume; sum x_a . A_a = 3 V and the nodal volumes sum to
    V = pi (b^2 - a^2) h; on the cells of the linear mesh, each nodal volume is int N_a 2 pi r dA."""
    a, b, h = 0.4, 1.0, 0.3
    mesh = mesh_of(cell_type, jitter=0.2, inner=True, n=(3, 2), size=(b - a, h), origin=(a, 0.0))
    V = np.pi * (b * b - a * a) * h
    faces = {"x0": (-2 * np.pi * a * h, 0.0), "x1": (2 * np.pi * b * h, 0.0),
             "y0": (0.0, -np.pi * (b * b - a * a)), "y1": (0.0, np.pi * (b * b - a * a))}
    total, flux = np.zeros(2), 0.0
    for ref, nodes, x, _ in facets_of(mesh.boundary(), mesh):
        A = area_vectors(ref, x, "axisymmetric")
        total += A.sum(axis=(0, 1))
        flux += np.einsum("fai,fai->", x, A)
        on = {name: np.isin(nodes, ids).all(axis=1) for name, ids in mesh.node_sets.items()}
        assert sum(on.values()).tolist() == [1] * len(nodes)                  # each facet on one face
        for name, expected in faces.items():
            np.testing.assert_allclose(A[on[name]].sum(axis=(0, 1)), expected, rtol=1e-14, atol=1e-15)
        L = np.linalg.norm(x[:, 1] - x[:, 0], axis=-1)[:, None]               # [f, 1]
        np.testing.assert_allclose(A[on["x1"]][..., 0], 2 * np.pi * b * L[on["x1"]] * SHARES[ref.name], rtol=1e-14)
        r, length = x[on["y1"]][..., 0], L[on["y1"]]
        top = 2 * np.pi * length * (2 * r[:, :2] + r[:, 1::-1]) / 6 if ref.name == "line2" else \
            2 * np.pi * length * np.c_[r[:, :2] / 6, (r[:, 0] + r[:, 1]) / 3]
        np.testing.assert_allclose(A[on["y1"]][..., 1], top, rtol=1e-14)
        np.testing.assert_allclose(A[on["y1"]][..., 0], 0.0, atol=1e-15)
    np.testing.assert_allclose(total, [2 * np.pi * (b - a) * h, 0.0], rtol=1e-14, atol=1e-15)
    assert flux == pytest.approx(3 * V, rel=1e-14)
    assert cell_volumes(mesh, "axisymmetric").sum() == pytest.approx(V, rel=1e-14)

    linear = mesh_of(LINEAR.get(cell_type, cell_type), n=(3, 2), size=(b - a, h), origin=(a, 0.0))
    for linear_type, ref, x in cells_of(linear):
        V_a, r = nodal_volumes(ref, x, "axisymmetric"), x[..., 0]
        if linear_type == "quad4":                       # N_a = N(r) N(z): int N(z) dz = dz / 2, int N(r) 2 pi r dr
            dr, dz = np.ptp(r, axis=1)[:, None], np.ptp(x[..., 1], axis=1)[:, None]
            other = r.min(axis=1)[:, None] + r.max(axis=1)[:, None] - r
            expected = dz / 2 * 2 * np.pi * dr * (2 * r + other) / 6
        else:                                          # int lam_a r dA = A (2 r_a + r_b + r_c) / 12
            e1, e2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
            area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])[:, None]
            expected = 2 * np.pi * area * (r + r.sum(axis=1, keepdims=True)) / 12
        np.testing.assert_allclose(V_a, expected, rtol=1e-14)


# ---------------------------------------------------------------------------------------- nodal volumes
@pytest.mark.parametrize("cell_type", SOLID + PLANAR)
def test_nodal_volumes_of_affine_cells_are_their_shares(cell_type):
    """On an affine cell, V_a = share_a times its volume, det A times that of the parent: the corners of the
    quadratic cells take -1/8 (hex20), -1/20 (tet10), -1/12 (quad8), 0 (tri6). A planar cell is per unit
    thickness under each plane hypothesis and under None."""
    ref = reference_element(cell_type)
    x, det = affine_cell(cell_type)
    expected = np.array(SHARES[cell_type]) * det * PARENT[cell_type]
    for hypothesis in ((None, "plane_strain", "plane_stress") if ref.dim == 2 else (None,)):
        np.testing.assert_allclose(np.asarray(solid.nodal_volumes(ref, x, hypothesis)), expected, rtol=1e-13,
                                   atol=1e-15 * det)


@pytest.mark.parametrize("cell_type,hypothesis", [(t, None) for t in SOLID] + [(t, h) for t in PLANAR
                                                  for h in ("plane_strain", "axisymmetric")])
def test_nodal_volumes_are_the_row_sums_of_the_unit_mass(cell_type, hypothesis):
    """On a distorted cell (curved edges when quadratic), V_a = sum_b M_ab of the consistent mass of density 1
    (`solid.mass_matrix` on the measure of `solid._block_geometry`), the shape functions summing to one."""
    ref = reference_element(cell_type)
    x = distorted_cell(cell_type)
    _, dV, _ = solid._block_geometry(ref, jnp.asarray(x)[None], hypothesis)
    M = np.asarray(solid.mass_matrix(ref.N, dV[0], 1.0, ref.dim)).reshape(ref.n_nodes, ref.dim, ref.n_nodes, ref.dim)
    np.testing.assert_allclose(np.asarray(solid.nodal_volumes(ref, x, hypothesis)), M[:, 0, :, 0].sum(axis=1),
                               rtol=1e-13)


# ------------------------------------------------------------------------------------------ JAX and errors
@pytest.mark.parametrize("kind,cell_type,hypothesis", [("facet", "quad8", None), ("facet", "tri6", None),
                                                       ("facet", "line3", "axisymmetric"),
                                                       ("cell", "hex20", None), ("cell", "tet10", None),
                                                       ("cell", "quad8", "axisymmetric")])
def test_integrals_are_differentiable_in_the_node_coordinates_and_map_over_a_block(kind, cell_type, hypothesis):
    """The shape derivative of A_a (int N_a dV): jacfwd equals jacrev and a central difference along a random
    direction, on a curved facet (cell); vmap over a block under jit equals a loop."""
    ref = reference_element(cell_type)
    x = distorted_cell(cell_type)
    if kind == "facet":                                         # a curved facet in 2D or 3D
        x = np.c_[x, 0.3 + 0.05 * np.random.default_rng(5).standard_normal(ref.n_nodes)]
    fun = (lambda y: surface.area_vectors(ref, y, hypothesis)) if kind == "facet" \
        else (lambda y: solid.nodal_volumes(ref, y, hypothesis))
    forward, reverse = jax.jacfwd(fun)(jnp.asarray(x)), jax.jacrev(fun)(jnp.asarray(x))
    np.testing.assert_allclose(np.asarray(forward), np.asarray(reverse), rtol=1e-13, atol=1e-15)
    direction = np.random.default_rng(9).standard_normal(x.shape)
    np.testing.assert_allclose(np.einsum("...ij,ij->...", np.asarray(forward), direction),
                               directional_fd(fun, jnp.asarray(x), jnp.asarray(direction), 1e-6), rtol=1e-7,
                               atol=1e-10)
    block = np.stack([x + 0.01 * k * direction for k in range(4)])
    np.testing.assert_allclose(np.asarray(jax.jit(jax.vmap(fun))(jnp.asarray(block))),
                               np.stack([np.asarray(fun(jnp.asarray(y))) for y in block]), rtol=1e-14, atol=1e-16)


def test_refusals():
    """A facet whose reference and coordinates disagree, a planar hypothesis on a facet or a cell of a solid, an
    unknown hypothesis: a ValueError that says what is expected."""
    tri3, line2, hex8 = (reference_element(t) for t in ("tri3", "line2", "hex8"))
    with pytest.raises(ValueError, match=r"\[3, 3\] node coordinates"):
        surface.area_vectors(tri3, np.eye(3)[:, :2])
    with pytest.raises(ValueError, match=r"\[3, 3\] node coordinates"):
        surface.geometry(tri3, np.eye(3)[:, :2])
    with pytest.raises(ValueError, match="triangle or quadrilateral reference"):
        surface.geometry(line2, np.eye(2))
    with pytest.raises(ValueError, match="triangle or quadrilateral reference"):
        surface.area_vectors(hex8, hex8.nodes)
    with pytest.raises(ValueError, match="triangle or quadrilateral reference"):    # the reference first
        surface.area_vectors(hex8, hex8.nodes, "axisymmetric")
    with pytest.raises(ValueError, match=r"\[2, 2\] node coordinates.*keep \(x, y\)"):
        surface.area_vectors(line2, np.eye(2, 3))
    with pytest.raises(ValueError, match="a facet of a solid cell takes None"):
        surface.area_vectors(tri3, np.eye(3), "axisymmetric")
    with pytest.raises(ValueError, match="hypothesis must be one of"):
        surface.area_vectors(line2, np.eye(2), "axisymmetrical")
    with pytest.raises(ValueError, match=r"\[8, 3\] node coordinates"):
        solid.nodal_volumes(hex8, hex8.nodes[:, :2])
    with pytest.raises(ValueError, match="a solid cell takes None"):
        solid.nodal_volumes(hex8, hex8.nodes, "plane_strain")
    with pytest.raises(ValueError, match="hypothesis must be one of"):
        solid.nodal_volumes(reference_element("quad4"), reference_element("quad4").nodes, "plane")
    with pytest.raises(ValueError, match=r"\[4, 2\] node coordinates.*keep \(x, y\)"):
        solid.nodal_volumes(reference_element("quad4"), np.c_[reference_element("quad4").nodes, np.zeros(4)])
