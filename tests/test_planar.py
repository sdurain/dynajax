"""Planar cells (quad4, quad8, tri3, tri6) under the three hypotheses, and their facets (line2, line3).

The laws (plane stress = classical D), the element (rigid modes: 3 in plane, 1 in axisymmetry), the
assembly (sum of the element matrices, K = Hessian of the strain energy for every type and hypothesis),
the masses, patch tests (linear fields; in axisymmetry u_r = a r, u_z = b z + c r), Lame's thick cylinder
under imposed displacements, a plane-stress cantilever against Timoshenko, modes against the extruded 3D
model, the refusals, and the segments (measure, outward normals, the facets of `Mesh.boundary`).

The structures are built by a `model.Setup`: the material "material" on every cell (its values `STEEL` or `UNIT`),
the elements "plate" of every cell, their formulation (a planar hypothesis) and their thickness; in plane the
integration weights are areas, the thickness a value that multiplies them at each use.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.elements import materials, reference_element, segment, solid
from helpers import STEEL, directional_fd, relative_error

PLANAR = ["quad4", "tri3", "quad8", "tri6"]
LINEAR = {"quad4": "quad4", "tri3": "tri3", "quad8": "quad4", "tri6": "tri3"}
HYPOTHESES = list(solid.HYPOTHESES)
UNIT = {"E": 1.0, "nu": 0.3, "rho": 1.0}


def planar_mesh(cell_type, nx=3, ny=3, lx=1.0, ly=1.0, origin=(0.0, 0.0), distort=0.0, straight=False, seed=0):
    """A rectangle of ``cell_type`` cells (quad4 + tri3 or quad8 + tri6 with ``cell_type="mixed"``), the
    interior nodes moved by ``distort`` times the cell size. Quadratic cells: the corners only and straight
    edges with ``straight``, otherwise every interior node, the middles too (curved edges)."""
    linear = rectangle(nx, ny, lx, ly, origin, tri_from_x=origin[0] + lx / 2) if cell_type.startswith("mixed") \
        else rectangle(nx, ny, lx, ly, origin, cell_type=LINEAR[cell_type])
    quadratic_cells = cell_type in ("quad8", "tri6", "mixed quadratic")
    rng = np.random.default_rng(seed)
    step = distort * min(lx / nx, ly / ny)

    def moved(mesh):
        nodes = mesh.nodes.copy()
        lo, hi = np.array(origin), np.array(origin) + [lx, ly]
        inside = np.flatnonzero(np.all((nodes[:, :2] > lo + 1e-9) & (nodes[:, :2] < hi - 1e-9), axis=1))
        nodes[inside, :2] += step * rng.uniform(-1, 1, (inside.size, 2))
        return dj.model.Mesh(nodes, mesh.cells, mesh.node_sets)

    if not quadratic_cells:
        return moved(linear)
    return moved(linear).with_degree(2) if straight else moved(linear.with_degree(2))


def interior(mesh, origin=(0.0, 0.0), size=(1.0, 1.0)):
    lo, hi = np.array(origin), np.array(origin) + size
    return np.all((mesh.nodes[:, :2] > lo + 1e-9) & (mesh.nodes[:, :2] < hi - 1e-9), axis=1)


def distorted_cell(cell_type, seed=0, shift=(0.3, 0.1)):
    """One distorted cell with a positive Jacobian, away from the axis (x > 0)."""
    rng = np.random.default_rng(seed)
    nodes = reference_element(cell_type).nodes @ np.array([[1.0, 0.2], [0.1, 0.7]]).T + shift
    if cell_type.startswith("quad"):
        nodes = nodes + 1.0
    return nodes + 0.03 * rng.standard_normal(nodes.shape)


def element_stiffness(cell_type, x_e, hypothesis, E=1.0, nu=0.3):
    ref = reference_element(cell_type)
    dN_dx, dV, radius = solid._block_geometry(ref, jnp.asarray(x_e)[None], hypothesis)
    hoop = None if radius is None else ref.N / radius[0][:, None]
    density = materials.plane_stress(materials.isotropic_elastic) if hypothesis == "plane_stress" \
        else materials.isotropic_elastic
    K = solid.stiffness_matrix(dN_dx[0], dV[0], E, nu, density=density, hoop=hoop)
    return np.asarray(K), (dN_dx[0], dV[0], hoop, density)


def setup_of(mesh, hypothesis=None, material=STEEL, **parameters):
    """The setup of ``mesh``: the material "material" (its values ``material``) on every cell, the elements "plate"
    of every cell under the formulation ``hypothesis`` and its ``parameters`` (the thickness of a plane model, 1 by
    default; None: a solid)."""
    setup = dj.model.Setup(mesh)
    setup.material("material", **material)
    setup.elements("plate", formulation=hypothesis, **parameters)
    return setup


# --------------------------------------------------------------------------------------------- laws
def test_plane_stress_and_plane_strain_tangents_are_the_classical_ones():
    """In Voigt form (xx, yy, xy): plane stress E/(1-nu^2) [[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]],
    plane strain the in-plane block of the 3D tangent. The condensed law ignores eps_zz."""
    E, nu = 210e9, 0.3
    voigt = lambda C: np.array([[C[0, 0, 0, 0], C[0, 0, 1, 1], C[0, 0, 0, 1]],
                                [C[1, 1, 0, 0], C[1, 1, 1, 1], C[1, 1, 0, 1]],
                                [C[0, 1, 0, 0], C[0, 1, 1, 1], C[0, 1, 0, 1]]])
    stress = np.asarray(solid.material_tangent(jnp.zeros((3, 3)), E, nu,
                                               density=materials.plane_stress(materials.isotropic_elastic)))
    expected = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    np.testing.assert_allclose(voigt(stress), expected, rtol=1e-14, atol=1e-14 * E)
    assert np.abs(stress[2, 2]).max() == 0.0 and np.abs(stress[:, :, 2, 2]).max() == 0.0
    lam, mu = materials.lame(E, nu)
    strain = np.asarray(solid.material_tangent(jnp.zeros((3, 3)), E, nu))
    np.testing.assert_allclose(voigt(strain), [[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]], rtol=1e-14)
    eps = jnp.asarray(np.random.default_rng(0).standard_normal((3, 3)))
    eps = 0.5 * (eps + eps.T)
    condensed = materials.plane_stress(materials.isotropic_elastic)
    assert float(condensed(eps, E, nu)) == pytest.approx(float(condensed(eps.at[2, 2].set(7.0), E, nu)), rel=1e-14)


# ------------------------------------------------------------------------------------------ element
@pytest.mark.parametrize("hypothesis", HYPOTHESES)
@pytest.mark.parametrize("cell_type", PLANAR)
def test_planar_stiffness_is_symmetric_with_its_rigid_body_modes(cell_type, hypothesis):
    """3 rigid modes in plane (2 translations, 1 rotation), 1 in axisymmetry (the axial translation: a
    radial one strains the hoop), for a distorted cell, with the full rules."""
    K, _ = element_stiffness(cell_type, distorted_cell(cell_type), hypothesis)
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-13 * np.abs(K).max())
    eig = np.linalg.eigvalsh(K)
    rigid = 1 if hypothesis == "axisymmetric" else 3
    assert np.all(np.abs(eig[:rigid]) < 1e-12 * eig[-1]) and np.all(eig[rigid:] > 1e-6 * eig[-1])


@pytest.mark.parametrize("hypothesis", HYPOTHESES)
@pytest.mark.parametrize("cell_type", PLANAR)
def test_planar_element_stiffness_is_the_hessian_of_its_energy(cell_type, hypothesis):
    K, (dN_dx, dV, hoop, density) = element_stiffness(cell_type, distorted_cell(cell_type), hypothesis, 70e9, 0.33)
    n = reference_element(cell_type).n_nodes
    energy = lambda u: solid.strain_energy(dN_dx, dV, u.reshape(n, 2), 70e9, 0.33, density=density, hoop=hoop)
    hessian = np.asarray(jax.jit(jax.hessian(energy))(jnp.zeros(2 * n)))
    np.testing.assert_allclose(hessian, K, rtol=0, atol=1e-12 * np.abs(K).max())


# ----------------------------------------------------------------------------------------- assembly
def dense_reference(structure, mesh):
    """Dense K on all dofs by explicit summation of the element matrices of every block (d dofs per node; one
    elements declaration: a block per cell type, in the order of the mesh), read from the private kernel of
    `Structure.stiffness`."""
    d = structure.dofmap.dofs_per_node
    K = np.zeros((d * mesh.n_nodes,) * 2)
    for conn, Ke in zip(mesh.cells.values(), structure._element_stiffness(structure._params(None, "test"))):
        dofs = (d * conn[:, :, None] + np.arange(d)).reshape(conn.shape[0], -1)
        for e in range(conn.shape[0]):
            K[np.ix_(dofs[e], dofs[e])] += np.asarray(Ke[e])
    return K


@pytest.mark.parametrize("cell_type", ["mixed", "mixed quadratic"])
def test_planar_assembly_is_the_sum_of_the_element_matrices_on_the_free_dofs(cell_type):
    mesh = planar_mesh(cell_type, 4, 2, 1.0, 0.5, distort=0.1)
    setup = setup_of(mesh, "plane_strain")
    full = setup.build()
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.displacement("top", nodes="y1", y=0.0)
    held = setup.build()
    K_full = dense_reference(full, mesh)
    np.testing.assert_allclose(np.asarray(full.stiffness().todense()), K_full, rtol=0,
                               atol=1e-12 * np.abs(K_full).max())
    free = held.dofmap.free
    np.testing.assert_allclose(np.asarray(held.stiffness().todense()), K_full[np.ix_(free, free)],
                               rtol=0, atol=1e-12 * np.abs(K_full).max())
    assert held.dofmap.n_free == 2 * mesh.n_nodes - 2 * mesh.node_sets["x0"].size - np.setdiff1d(
        mesh.node_sets["y1"], mesh.node_sets["x0"]).size


@pytest.mark.parametrize("hypothesis", HYPOTHESES)
@pytest.mark.parametrize("cell_type", ["mixed", "mixed quadratic"])
def test_planar_stiffness_is_the_hessian_of_the_strain_energy(cell_type, hypothesis):
    """K assembled = jax.hessian of Structure.strain_energy on the free dofs, E per cell (the value
    "material.E" a field), cells touching the axis in axisymmetry (x = r >= 0); the mixed meshes hold the four
    types (quad4 + tri3, quad8 + tri6), each element alone is checked above."""
    mesh = planar_mesh(cell_type, 2, 2, distort=0.1)
    setup = setup_of(mesh, hypothesis)
    setup.displacement("bottom", nodes="y0", y=0.0)
    structure = setup.build()
    values = {"material.E": STEEL["E"] * (1.0 + 0.1 * np.arange(structure.n_cells))}
    energy = lambda u_free: structure.strain_energy(structure.dofmap.expand(u_free), values)
    hessian = np.asarray(jax.jit(jax.hessian(energy))(jnp.zeros(structure.dofmap.n_free)))
    K = np.asarray(structure.stiffness(values).todense())
    np.testing.assert_allclose(hessian, K, rtol=0, atol=1e-12 * np.abs(K).max())


def test_thickness_scales_the_plane_matrices_and_axisymmetry_counts_the_whole_revolution():
    """K and M are proportional to the thickness (1 by default), also when given as a value; in axisymmetry
    the measure is 2 pi r: the mass of a rectangle [r0, r1] x [0, h] is rho pi (r1^2 - r0^2) h. In plane the
    integration weights are the areas, and the volume of the cells holds the thickness."""
    mesh = planar_mesh("quad8", 3, 2, 0.5, 0.2, origin=(0.1, 0.0), distort=0.1, straight=True)
    unit = setup_of(mesh, "plane_stress").build()
    thin = setup_of(mesh, "plane_stress", thickness=0.01).build()
    for a, b in ((unit.stiffness(), thin.stiffness()), (unit.mass(), thin.mass()),
                 (unit.stiffness(), unit.stiffness({"plate.thickness": 0.01}))):
        a = 0.01 * np.asarray(a.values)
        np.testing.assert_allclose(np.asarray(b.values), a, rtol=0, atol=1e-14 * np.abs(a).max())
    axi = setup_of(mesh, "axisymmetric").build()
    volume = sum(float(dV.sum()) for _, dV in axi.geometry)
    assert volume == pytest.approx(np.pi * (0.6 ** 2 - 0.1 ** 2) * 0.2, rel=1e-13)
    assert float(axi.cell_volume.sum()) == pytest.approx(volume, rel=1e-14)
    assert axi.radii is not None and unit.radii is None
    for structure in (unit, thin):
        assert sum(float(dV.sum()) for _, dV in structure.geometry) == pytest.approx(0.5 * 0.2, rel=1e-13)
    assert float(thin.cell_volume.sum()) == pytest.approx(0.01 * 0.5 * 0.2, rel=1e-13)


@pytest.mark.parametrize("hypothesis", HYPOTHESES)
@pytest.mark.parametrize("cell_type", PLANAR + ["mixed quadratic"])
def test_planar_mass_carries_the_total_mass(cell_type, hypothesis):
    """v^T M v = rho V for a translation along x and along y: V = t A in plane, the volume of revolution
    in axisymmetry (exact on straight-edged cells)."""
    lx, ly, x0 = 0.4, 0.3, 0.05
    mesh = planar_mesh(cell_type, 3, 2, lx, ly, origin=(x0, 0.0), distort=0.2, straight=True)
    thickness = {} if hypothesis == "axisymmetric" else {"thickness": 0.02}
    structure = setup_of(mesh, hypothesis, **thickness).build()
    M = np.asarray(structure.mass().todense())
    volume = np.pi * ((x0 + lx) ** 2 - x0 ** 2) * ly if hypothesis == "axisymmetric" else 0.02 * lx * ly
    for component in range(2):
        v = np.zeros((mesh.n_nodes, 2))
        v[:, component] = 1.0
        assert v.ravel() @ M @ v.ravel() == pytest.approx(STEEL["rho"] * volume, rel=1e-12)
    np.testing.assert_allclose(M, M.T, atol=1e-14 * np.abs(M).max())


# --------------------------------------------------------------------------------------- patch tests
@pytest.mark.parametrize("hypothesis", ["plane_strain", "plane_stress"])
@pytest.mark.parametrize("cell_type", PLANAR + ["mixed", "mixed quadratic"])
def test_plane_patch_test_linear_field_gives_zero_interior_forces(cell_type, hypothesis):
    """A linear displacement on a distorted mesh (quadratic cells: every interior node moved, curved
    edges): K u vanishes at interior nodes."""
    mesh = planar_mesh(cell_type, 3, 3, distort=0.25 if cell_type in ("quad4", "tri3", "mixed") else 0.1)
    structure = setup_of(mesh, hypothesis, UNIT).build()
    A = np.random.default_rng(1).standard_normal((2, 2))
    u = mesh.nodes[:, :2] @ A.T + [0.3, -0.2]
    forces = np.asarray(structure.stiffness() @ jnp.asarray(u.reshape(-1))).reshape(-1, 2)
    assert np.abs(forces[interior(mesh)]).max() < 1e-12 * np.abs(forces).max()


@pytest.mark.parametrize("origin", [(0.0, 0.0), (0.5, 0.0)])
@pytest.mark.parametrize("cell_type", PLANAR + ["mixed quadratic"])
def test_axisymmetric_patch_test(cell_type, origin):
    """u_r = a r, u_z = b z + c r + d on a distorted mesh (straight edges), touching the axis or not.
    Constant strains (eps_rr = eps_tt = a, eps_zz = b, gamma_rz = c) and constant stresses; with c = 0 they
    are in equilibrium and K u vanishes at the interior nodes and at the nodes on the axis. With c != 0
    the axial equilibrium d sigma_rz / dr + sigma_rz / r = 0 needs the body force b_z = -mu c / r: K u is
    then its consistent load ``-2 pi mu c int N_a dA`` there."""
    mesh = planar_mesh(cell_type, 3, 3, origin=origin, distort=0.25, straight=True)
    structure = setup_of(mesh, "axisymmetric", UNIT).build()
    r, z = mesh.nodes[:, 0], mesh.nodes[:, 1]
    mu = UNIT["E"] / (2 * (1 + UNIT["nu"]))
    on_axis = (r == 0.0) & (z > 1e-9) & (z < 1 - 1e-9)
    assert on_axis.any() == (origin[0] == 0.0)
    checked = interior(mesh, origin) | on_axis
    area = np.zeros(mesh.n_nodes)                               # int N_a dA, by the rules of the cells
    for cell_type_, conn in mesh.cells.items():
        ref = reference_element(cell_type_)
        det = solid.jacobian_determinants(ref, mesh.nodes[conn][..., :2])
        np.add.at(area, conn, np.einsum("qa,q,cq->ca", ref.N, ref.weights, det))
    for c in (0.0, 0.15):
        u = np.stack([0.3 * r, -0.2 * z + c * r + 0.1], axis=1)
        forces = np.asarray(structure.stiffness() @ jnp.asarray(u.reshape(-1))).reshape(-1, 2)
        load = np.stack([np.zeros(mesh.n_nodes), -2 * np.pi * mu * c * area], axis=1)
        assert np.abs(forces[checked] - load[checked]).max() < 1e-12 * np.abs(forces).max(), c


# ----------------------------------------------------------------------------------------- accuracy
LAME = dict(a=1.0, b=2.0, ua=1e-3, ub=0.4e-3)


def lame(r, a, b, ua, ub):
    """Radial displacement of a thick cylinder with u(a) = ua, u(b) = ub: A r + B / r (any material)."""
    A = (ub * b - ua * a) / (b ** 2 - a ** 2)
    B = a * b * (ua * b - ub * a) / (b ** 2 - a ** 2)
    return A * r + B / r


@pytest.mark.parametrize("hypothesis", ["plane_strain", "axisymmetric"])
def test_lame_thick_cylinder_under_imposed_displacements(hypothesis):
    """Thick cylinder (b / a = 2), radial displacements imposed on both radii (the displacements of the setup,
    fields of the exact values): quad8 (6 x 6 cells, curved on the quarter annulus in plane strain; 6 x 2 in
    axisymmetry, u_z = 0 on both ends) gives the field A r + B / r within 1e-4 (measured 2e-5 and 7e-6)."""
    a, b = LAME["a"], LAME["b"]
    if hypothesis == "plane_strain":
        polar = rectangle(6, 6, b - a, np.pi / 2, (a, 0.0)).with_degree(2)            # (r, theta), mapped exactly
        r, t = polar.nodes[:, 0], polar.nodes[:, 1]
        mesh = dj.model.Mesh(np.stack([r * np.cos(t), r * np.sin(t)], axis=1), polar.cells, polar.node_sets)
        exact = lame(r, **LAME)[:, None] * np.stack([np.cos(t), np.sin(t)], axis=1)
        setup = setup_of(mesh, hypothesis)
        setup.displacement("radii", nodes=["x0", "x1"], x=exact[:, 0], y=exact[:, 1])
        setup.displacement("cut_x", nodes="y0", y=exact[:, 1])
        setup.displacement("cut_y", nodes="y1", x=exact[:, 0])
    else:
        mesh = rectangle(6, 2, b - a, 0.5, (a, 0.0)).with_degree(2)
        exact = np.stack([lame(mesh.nodes[:, 0], **LAME), np.zeros(mesh.n_nodes)], axis=1)
        setup = setup_of(mesh, hypothesis)
        setup.displacement("radii", nodes=["x0", "x1"], x=exact[:, 0])
        setup.displacement("ends", nodes=["y0", "y1"], y=exact[:, 1])
    u = np.asarray(dj.analysis.static_analysis(setup.build()).displacement)     # by lifting: K_ff u_f = -K_fp u_p
    assert relative_error(u, exact) < 1e-4


def cantilever_deflection(mesh, P=1000.0, thickness=0.02, E=210e9, nu=0.3):
    setup = setup_of(mesh, "plane_stress", {"E": E, "nu": nu, "rho": 1.0}, thickness=thickness)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.force("tip", nodes="x1", y=-P, total=True)
    structure = setup.build()
    u = dj.linalg.factorize(structure.stiffness()).solve(structure.load())
    return -float(structure.dofmap.expand(u)[mesh.node_sets["x1"], 1].mean())


@pytest.mark.parametrize("cell_type,refine", [("quad8", 1), ("tri6", 1), ("quad8", 2), ("tri6", 2)])
def test_plane_stress_cantilever_against_timoshenko(cell_type, refine):
    """Cantilever L / h = 10 in plane stress, tip load, one (refine=1) or two cells through the height:
    quad8 and tri6 within 1.5 % (then 1 %) of Timoshenko's deflection (measured 0.9906, then 0.9966),
    where quad4 and tri3 on the coarse mesh lock (0.67 and 0.23)."""
    L, H, T, E, nu, P = 1.0, 0.1, 0.02, 210e9, 0.3, 1000.0
    I, A, G = T * H ** 3 / 12, T * H, E / (2 * (1 + nu))
    timoshenko = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * A)
    linear = rectangle(10 * refine, refine, L, H, cell_type=LINEAR[cell_type])
    ratio = cantilever_deflection(linear.with_degree(2)) / timoshenko
    assert (0.985 if refine == 1 else 0.99) < ratio < 1.0
    if refine == 1:
        assert cantilever_deflection(linear) / timoshenko < (0.7 if cell_type == "quad8" else 0.3)


# -------------------------------------------------------------------------------------------- modes
@pytest.mark.parametrize("quadratic_cells", [False, True])
def test_plane_strain_modes_equal_those_of_the_extruded_3d_model(quadratic_cells):
    """Plane strain = a 3D layer of thickness t with u_z = 0 everywhere: the in-plane fields of hex8
    (hex20) constant through the layer are those of quad4 (quad8), integrated alike, so the first
    frequencies agree to round-off (the modes antisymmetric through the thin layer are far above)."""
    T = 0.01
    planar, solid3d = rectangle(6, 2, 0.6, 0.15), box(6, 2, 1, 0.6, 0.15, T)
    if quadratic_cells:
        planar, solid3d = planar.with_degree(2), solid3d.with_degree(2)
    setup2, setup3 = setup_of(planar, "plane_strain", thickness=T), setup_of(solid3d)
    setup2.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup3.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup3.displacement("layer", nodes=np.arange(solid3d.n_nodes), z=0.0)
    s2, s3 = setup2.build(), setup3.build()
    f2 = dj.analysis.modal_analysis(s2.stiffness(), s2.mass(), 6).frequencies
    f3 = dj.analysis.modal_analysis(s3.stiffness(), s3.mass(), 6).frequencies
    np.testing.assert_allclose(np.asarray(f2), np.asarray(f3), rtol=1e-10)


@pytest.mark.parametrize("hypothesis,rigid", [("plane_stress", 3), ("axisymmetric", 1)])
def test_free_planar_structure_has_its_rigid_modes(hypothesis, rigid):
    mesh = rectangle(6, 2, 0.6, 0.15, origin=(0.2, 0.0)).with_degree(2)
    structure = setup_of(mesh, hypothesis).build()
    f = np.asarray(dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), rigid + 2).frequencies)
    assert np.all(f[:rigid] < 1e-3) and np.all(f[rigid:] > 100.0)


# ----------------------------------------------------------------------------------- differentiation
def test_planar_structure_is_a_pytree_and_its_geometry_follows_the_nodes():
    """jit with the structure and its values as arguments; d(strain energy)/d(nodes) through with_nodes (the
    radii of an axisymmetric model follow) against finite differences; [n, 2] and [n, 3] coordinates alike."""
    mesh = planar_mesh("quad8", 2, 2, origin=(0.2, 0.0), distort=0.1, straight=True)
    setup = setup_of(mesh, "axisymmetric")
    setup.displacement("bottom", nodes="y0", y=0.0)
    structure = setup.build()
    u = jnp.asarray(np.random.default_rng(2).standard_normal((mesh.n_nodes, 2)) * 1e-3)
    energy = jax.jit(lambda s, values: s.strain_energy(u, values))
    assert float(energy(structure, structure.values)) == pytest.approx(float(structure.strain_energy(u)), rel=1e-14)
    np.testing.assert_allclose(np.asarray(structure.with_nodes(jnp.asarray(mesh.nodes[:, :2])).stiffness().values),
                               np.asarray(structure.stiffness().values), rtol=1e-15)
    shape = lambda x: structure.with_nodes(x).strain_energy(u)
    x = jnp.asarray(mesh.nodes[:, :2])
    direction = jnp.asarray(np.random.default_rng(3).standard_normal(x.shape))
    ad = float(jnp.vdot(jax.grad(shape)(x), direction))
    assert ad == pytest.approx(float(directional_fd(shape, x, direction, 1e-6)), rel=1e-6)


# ------------------------------------------------------------------------------------------- refusals
def test_planar_models_are_checked_when_built():
    """The planar rules of a setup, at the line that declares (the elements, the displacement, the force), at
    ``Setup(mesh)`` (the segments) or at the build (the Jacobians, planar cells beside solids); then those of the
    dofs, the DOE and the segments."""
    mesh = rectangle(2, 1)
    with pytest.raises(ValueError, match="need formulation="):
        setup_of(mesh)
    with pytest.raises(ValueError, match="need formulation="):
        setup_of(mesh, "plane")
    with pytest.raises(ValueError, match="take formulation='solid'"):
        setup_of(box(1, 1, 1), "plane_strain")
    with pytest.raises(TypeError, match="the formulation 'solid' takes no parameter, not \\['thickness'\\]"):
        setup_of(box(1, 1, 1), thickness=1.0)
    with pytest.raises(TypeError, match="the formulation 'axisymmetric' takes no parameter, not \\['thickness'\\]"):
        setup_of(mesh, "axisymmetric", thickness=1.0)
    with pytest.raises(ValueError, match="thickness= is positive"):
        setup_of(mesh, "plane_stress", thickness=0.0)
    with pytest.raises(ValueError, match="z = 0"):
        setup_of(dj.model.Mesh(mesh.nodes + [0, 0, 1e-3], mesh.cells), "plane_strain")
    with pytest.raises(ValueError, match="x < 0"):
        setup_of(rectangle(2, 1, origin=(-0.5, 0.0)), "axisymmetric")
    with pytest.raises(ValueError, match="z= in a planar model"):
        setup_of(mesh, "plane_strain").displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    flipped = dj.model.Mesh(mesh.nodes, {"quad4": mesh.cells["quad4"][:, ::-1]})
    with pytest.raises(ValueError, match="counter-clockwise"):
        setup_of(flipped, "plane_strain").build()
    mixed = dj.model.Mesh(np.vstack([mesh.nodes, box(1, 1, 1).nodes + 5.0]),
                          {"quad4": mesh.cells["quad4"], "hex8": box(1, 1, 1).cells["hex8"] + mesh.n_nodes})
    with pytest.raises(ValueError, match=r"the quad4 cells of a 3D model are shells \(the mesh has the solid cells"):
        setup_of(mixed, "plane_strain")
    with pytest.raises(ValueError, match="segments"):
        setup_of(dj.model.Mesh(mesh.nodes, {"line2": np.array([[0, 1]])}))
    setup = setup_of(mesh, "plane_strain")
    with pytest.raises(ValueError, match="z= in a planar model"):
        setup.force("push", nodes=[0], x=1.0, y=0.0, z=0.0)
    structure = setup.build()
    with pytest.raises(ValueError, match=r"nodal displacements \[6, 2\]"):
        structure.strain_energy(jnp.zeros((mesh.n_nodes, 3)))
    with pytest.raises(ValueError, match=r"nodal field \[6, 2\]"):
        structure.dofmap.restrict(jnp.zeros((mesh.n_nodes, 3)))
    with pytest.raises(ValueError, match="letters among 'xy'"):
        structure.dofmap.free_dofs([1], "z")
    with pytest.raises(ValueError, match="letters among 'xyz'"):
        dj.assembly.DofMap.build(2, [([0], ["xy"])])
    with pytest.raises(ValueError, match="planar nodal field"):              # x and y only (step G reads them)
        dj.doe.Select("u", components="z")({"u": jnp.zeros((mesh.n_nodes, 2))})
    with pytest.raises(ValueError, match="tri_from_x"):
        rectangle(2, 1, cell_type="tri3", tri_from_x=0.5)
    off_plane = dj.model.Mesh(np.vstack([mesh.nodes, [0.5, 0.5, 1.0]]), mesh.cells)   # a node of no cell, off the plane
    assert setup_of(off_plane, "plane_strain").build().dofmap.n_free == 12              # dropped from the model


def test_planar_dof_map_and_mesh_in_two_columns():
    mesh = dj.model.Mesh(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), {"quad4": [[0, 1, 2, 3]]})
    np.testing.assert_array_equal(mesh.nodes[:, 2], 0.0)
    setup = setup_of(mesh, "plane_stress")
    setup.displacement("corner", nodes=[0], x=0.0, y=0.0)
    setup.displacement("edge", nodes=[3], x=0.0)
    setup.force("pull", nodes=[1, 2], x=2.0, y=-1.0, total=True)
    structure = setup.build()
    dofmap = structure.dofmap
    assert (dofmap.dofs_per_node, dofmap.n_dofs, dofmap.n_free) == (2, 8, 5)
    assert structure.topology.hypotheses == ("plane_stress",)
    np.testing.assert_array_equal(dofmap.free, [2, 3, 4, 5, 7])
    np.testing.assert_array_equal(dofmap.free_dofs([1, 2], "y"), [1, 3])
    field = jnp.arange(8.0).reshape(4, 2)
    np.testing.assert_array_equal(dofmap.restrict(field), [2, 3, 4, 5, 7])
    assert dofmap.expand(dofmap.restrict(field)).shape == (4, 2)
    np.testing.assert_array_equal(structure.load(), [1.0, -0.5, 1.0, -0.5, 0.0])


# ------------------------------------------------------------------------------------------ segments
def test_segment_measure_normals_and_consistent_weights():
    """line2 and line3: the length, the unit normal (the tangent turned clockwise), int N_a dS = L/2, L/2
    and L/6, L/6, 2L/3 on a straight segment; a line3 on a circular arc; in axisymmetry int 2 pi r dS is
    the area of the frustum, pi (r0 + r1) L; per unit thickness in plane (the thickness is a value of the elements)."""
    x0, x1 = np.array([0.3, 0.1]), np.array([0.7, 0.4])
    L = np.linalg.norm(x1 - x0)
    for cell_type, nodes, weights in (("line2", np.stack([x0, x1]), [0.5, 0.5]),
                                      ("line3", np.stack([x0, x1, (x0 + x1) / 2]), [1 / 6, 1 / 6, 2 / 3])):
        ref = reference_element(cell_type)
        dS, normal = segment.geometry(ref, jnp.asarray(nodes))
        np.testing.assert_allclose(np.asarray(ref.N).T @ np.asarray(dS), np.array(weights) * L, rtol=1e-14)
        np.testing.assert_allclose(np.asarray(normal), np.tile([0.3, -0.4], (ref.n_points, 1)) / 0.5, rtol=1e-14)
        dS, _ = segment.geometry(ref, jnp.asarray(nodes), "axisymmetric")
        assert float(dS.sum()) == pytest.approx(np.pi * (x0[0] + x1[0]) * L, rel=1e-14)
        dS, _ = segment.geometry(ref, jnp.asarray(nodes), "plane_stress")
        assert float(dS.sum()) == pytest.approx(L, rel=1e-14)
    angles = np.array([0.0, np.pi / 6, np.pi / 12])                 # ends, then middle, on the unit circle
    dS, normal = segment.geometry(reference_element("line3"),
                                  jnp.asarray(np.stack([np.cos(angles), np.sin(angles)], 1)))
    assert float(dS.sum()) == pytest.approx(np.pi / 6, rel=1e-4)       # the arc, by a parabola (7e-5 short)
    points = reference_element("line3").N @ np.stack([np.cos(angles), np.sin(angles)], 1)
    assert np.all(np.einsum("qi,qi->q", np.asarray(normal), points) > 0.99)   # outward of the disc
    with pytest.raises(ValueError, match="unknown cell type 'line4'"):
        reference_element("line4")


@pytest.mark.parametrize("cell_type", PLANAR)
def test_facets_are_the_edges_of_the_cell_with_outward_normals(cell_type):
    """The facets of one cell (`Mesh.boundary`): the corners of each are those of exchange.FACES (same order), its
    side; a quadratic facet has its middle node; on a counter-clockwise cell the normal points out (away from the
    centroid)."""
    x_e = distorted_cell(cell_type)
    ref = reference_element(cell_type)
    boundary = dj.model.Mesh(x_e, {cell_type: [list(range(ref.n_nodes))]}).boundary()
    (facet_type, facets), = boundary.facets.items()
    assert facet_type == ("line3" if cell_type in ("quad8", "tri6") else "line2")
    assert boundary.side.tolist() == list(range(len(dj.exchange.FACES[cell_type])))
    assert [tuple(f[:2]) for f in facets.tolist()] == [tuple(f) for f in dj.exchange.FACES[cell_type]]
    facet = reference_element(facet_type)
    for f in facets.tolist():
        if len(f) == 3:
            np.testing.assert_allclose(ref.nodes[f[2]], ref.nodes[list(f[:2])].mean(axis=0))
        _, normal = segment.geometry(facet, jnp.asarray(x_e[list(f)]))
        outward = np.asarray(facet.N) @ x_e[list(f)] - x_e.mean(axis=0)
        assert np.all(np.einsum("qi,qi->q", np.asarray(normal), outward) > 0)
