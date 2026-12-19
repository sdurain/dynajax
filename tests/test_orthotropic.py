"""The orthotropic law (`elements.materials.orthotropic_elastic`, ``Setup.material(name, law="orthotropic_elastic",
Ex, Ey, Ez, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz)``, step O of the plan ``docs/plans/2026-11-27-pin-disc.md``).

Every oracle is written here, independently of the library: the compliance in Voigt form from the definition of the
Poisson ratios (nu_ij = -eps_j / eps_i under sigma_i alone), the closed forms of a uniform stress (the traction along
each axis, the three pure shears, any uniform stress), and, slow, a hex8 in numpy (full integration and the mean
dilatation, any D) against the stiffness that ANSYS exported for the blade, the pad and the mass of the pin-disc of
the author's thesis (``HYTWIN_USECASES``: ``pin_disc/frein.cdb``; ``HYTWIN_PINDISC``: the folder of ``full/K.npz``).

The tests: the isotropic limit equals the isotropic law to round-off; the patch test; the traction and the pure
shears of a cube, exact; the plane models; the refusals (a stiffness that is not positive definite, at the line, at
the build and with given values; the axisymmetric model); the blocks split by law and the damping by region across
them; the modulus of the contact penalty; vmap and grad against the closed forms and central differences, and a
second derivative.
"""
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.elements import materials, solid
from dyna_jax.model import Assembly, Mesh, Part, ProductTree, Setup, Zone
from helpers import relative_error

ORTHO = "orthotropic_elastic"
#: A strongly orthotropic material, every value distinct (a swapped index changes the figures); arbitrary units.
COMPOSITE = dict(Ex=150.0, Ey=10.0, Ez=12.0, nu_xy=0.3, nu_yz=0.45, nu_xz=0.25, G_xy=5.0, G_yz=3.5, G_xz=4.5)
#: The order of the strains and stresses in Voigt form, with the engineering shears gamma = 2 eps.
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def raises(error, text):
    return pytest.raises(error, match=text.replace("(", r"\(").replace(")", r"\)").replace("[", r"\[")
                         .replace("]", r"\]").replace(".", r"\.").replace("+", r"\+").replace("*", r"\*"))


def compliance(Ex, Ey, Ez, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz):
    """S [6, 6] (Voigt, `VOIGT`) from the definitions: a stress sigma_i alone strains i by sigma_i / E_i and j by
    -nu_ij sigma_i / E_i; a shear stress tau_ij gives gamma_ij = tau_ij / G_ij."""
    E = np.array([Ex, Ey, Ez])
    S = np.diag(np.concatenate([1.0 / E, 1.0 / np.array([G_yz, G_xz, G_xy])]))
    for (i, j), nu in {(0, 1): nu_xy, (1, 2): nu_yz, (0, 2): nu_xz}.items():
        S[j, i] = S[i, j] = -nu / E[i]               # eps_j of sigma_i; its transpose by the symmetry of the energy
    return S


def voigt(C):
    """The tangent C [3, 3, 3, 3] in Voigt form [6, 6] (engineering shears)."""
    C = np.asarray(C)
    return np.array([[C[i, j, k, l] for k, l in VOIGT] for i, j in VOIGT])


def tensor(s6):
    """A stress in Voigt form [6] as a symmetric tensor [3, 3]."""
    s = np.zeros((3, 3))
    for (i, j), value in zip(VOIGT, s6):
        s[i, j] = s[j, i] = value
    return s


def isotropic_limit(E, nu):
    G = E / (2.0 * (1.0 + nu))
    return dict(Ex=E, Ey=E, Ez=E, nu_xy=nu, nu_yz=nu, nu_xz=nu, G_xy=G, G_yz=G, G_xz=G)


def tangent(values):
    """D [6, 6] of the orthotropic law of the library at zero strain (`elements.solid.material_tangent`)."""
    law = materials.orthotropic_elastic
    return voigt(solid.material_tangent(jnp.zeros((3, 3)), *(values[p] for p in COMPOSITE), density=law))


def jittered(mesh, amplitude=0.08, seed=5):
    """``mesh`` with its strictly interior nodes moved at random (the faces stay plane and structured)."""
    d = 2 if all(t in ("quad4", "tri3", "quad8", "tri6") for t in mesh.cells) else 3
    nodes = mesh.nodes.copy()
    low, high = nodes[:, :d].min(axis=0), nodes[:, :d].max(axis=0)
    inside = np.flatnonzero(np.all((nodes[:, :d] > low + 1e-9) & (nodes[:, :d] < high - 1e-9), axis=1))
    nodes[inside, :d] += amplitude * np.random.default_rng(seed).uniform(-1.0, 1.0, (inside.size, d))
    return Mesh(nodes, mesh.cells, mesh.node_sets)


def nearest(mesh, point):
    return np.array([int(np.argmin(np.linalg.norm(mesh.nodes[:, :len(point)] - point, axis=1)))])


def held(setup, mesh, d=3):
    """Isostatic supports of the unit cube (3-2-1) or square (2-1): nothing else is held."""
    if d == 3:
        setup.displacement("origin", nodes=nearest(mesh, [0, 0, 0]), x=0.0, y=0.0, z=0.0)
        setup.displacement("along_x", nodes=nearest(mesh, [1, 0, 0]), y=0.0, z=0.0)
        setup.displacement("along_y", nodes=nearest(mesh, [0, 1, 0]), z=0.0)
    else:
        setup.displacement("origin", nodes=nearest(mesh, [0, 0]), x=0.0, y=0.0)
        setup.displacement("along_x", nodes=nearest(mesh, [1, 0]), y=0.0)


def uniform_stress(setup, mesh, sigma, n):
    """The consistent nodal forces of the uniform stress ``sigma`` [3, 3] on the six faces of the unit cube meshed
    by n x n facets per face (structured faces): the traction sigma n on each face, times the share of the facet
    area of each node, 1 / n^2 inside a face, half on an edge, a quarter at a corner."""
    for axis in range(3):
        for side, sign in ((0, -1.0), (1, 1.0)):
            nodes = mesh.node_sets[f"{'xyz'[axis]}{side}"]
            x = mesh.nodes[nodes]
            share = np.prod([np.where((x[:, a] > 1e-9) & (x[:, a] < 1 - 1e-9), 1.0, 0.5) / n
                             for a in range(3) if a != axis], axis=0)
            components = {}
            for c in range(3):
                if sigma[axis, c] != 0.0:
                    field = np.zeros(mesh.n_nodes)
                    field[nodes] = sign * sigma[axis, c] * share
                    components["xyz"[c]] = field
            if components:
                setup.force(f"face_{'xyz'[axis]}{side}", nodes=nodes, **components)


def cube(sigma, n=2, material=COMPOSITE, cell_type="hex8"):
    """The unit cube under the uniform stress ``sigma`` (`uniform_stress`), isostatic supports, its interior moved."""
    mesh = box(n, n, n, cell_type=cell_type)
    mesh = jittered(mesh.with_degree(2) if cell_type == "hex20" else mesh, 0.3 / n)
    setup = Setup(mesh)
    setup.material("composite", law=ORTHO, **material)
    held(setup, mesh)
    uniform_stress(setup, mesh, np.asarray(sigma, dtype=float), n)
    return mesh, setup.build()


# ------------------------------------------------------------------------------------------------ the law
def test_the_tangent_is_the_inverse_of_the_compliance_and_the_isotropic_limit_is_the_isotropic_law():
    """D of the law is S^-1 of the definitions of the ratios (the composite, every value distinct), symmetric; with
    E, nu and G = E / (2 (1 + nu)) for the three axes it is the isotropic tangent, to round-off, under plane stress
    too; the energy of a strain is 1/2 e . D e."""
    D = tangent(COMPOSITE)
    S = compliance(**COMPOSITE)
    assert relative_error(D, np.linalg.inv(S)) < 1e-14
    assert np.abs(D - D.T).max() < 1e-14 * np.abs(D).max()
    assert np.abs(D[:3, 3:]).max() == 0.0                         # no normal strain couples with a shear one
    E, nu = 210e9, 0.3
    limit = isotropic_limit(E, nu)
    iso = voigt(solid.material_tangent(jnp.zeros((3, 3)), E, nu))
    assert relative_error(tangent(limit), iso) < 1e-15
    flat = materials.plane_stress
    for law, args in ((flat(materials.isotropic_elastic), (E, nu)), (flat(materials.orthotropic_elastic),
                                                                     tuple(limit[p] for p in COMPOSITE))):
        C = voigt(solid.material_tangent(jnp.zeros((3, 3)), *args, density=law))
        np.testing.assert_allclose(C[np.ix_([0, 1, 5], [0, 1, 5])], E / (1 - nu ** 2) * np.array(
            [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]), rtol=1e-14, atol=1e-14 * E)
    eps = np.random.default_rng(0).standard_normal((3, 3))
    eps = 0.5 * (eps + eps.T)
    e6 = np.array([eps[i, j] * (1.0 if i == j else 2.0) for i, j in VOIGT])
    psi = float(materials.orthotropic_elastic(jnp.asarray(eps), *COMPOSITE.values()))
    assert psi == pytest.approx(0.5 * e6 @ np.linalg.solve(S, e6), rel=1e-14)


ISOTROPIC_LIMIT = [("hex8 and tet4", None), ("hex20", None), ("tet10", None), ("quad4 and tri3", "plane_strain"),
                   ("quad8", "plane_stress")]


def limit_mesh(cells):
    return {"hex8 and tet4": lambda: box(3, 2, 2, 0.6, 0.4, 0.4, tet_from_x=0.3),
            "hex20": lambda: box(2, 2, 2).with_degree(2),
            "tet10": lambda: box(2, 2, 1, cell_type="tet4").with_degree(2),
            "quad4 and tri3": lambda: rectangle(3, 2, 0.6, 0.4, tri_from_x=0.3),
            "quad8": lambda: rectangle(3, 2).with_degree(2)}[cells]()


@pytest.mark.parametrize("cells, hypothesis", ISOTROPIC_LIMIT)
def test_the_isotropic_limit_of_a_structure_equals_the_isotropic_law(cells, hypothesis):
    """The stiffness, the mass, the strain energy and the stresses of a structure whose material is the orthotropic
    law at its isotropic limit equal those of the isotropic law, to round-off, in 3D, plane strain and plane
    stress."""
    mesh = jittered(limit_mesh(cells), 0.02)
    d = 2 if hypothesis else 3
    E, nu = 70e9, 0.33
    structures = []
    for law, values in ((None, dict(E=E, nu=nu)), (ORTHO, isotropic_limit(E, nu))):
        setup = Setup(mesh)
        setup.material("alloy", law=law, rho=2700.0, **values)
        if hypothesis:
            setup.elements("plate", formulation=hypothesis, thickness=0.02)
        structures.append(setup.build())
    iso, ortho = structures
    K0, K1 = iso.stiffness(), ortho.stiffness()
    assert np.abs(np.asarray(K1.values - K0.values)).max() < 1e-14 * np.abs(np.asarray(K0.values)).max()
    assert np.array_equal(np.asarray(iso.mass().values), np.asarray(ortho.mass().values))
    u = jnp.asarray(1e-3 * np.random.default_rng(1).standard_normal((mesh.n_nodes, d)))
    assert float(ortho.strain_energy(u)) == pytest.approx(float(iso.strain_energy(u)), rel=1e-14)
    s0, s1 = iso.stress_state(u), ortho.stress_state(u)
    assert relative_error(np.asarray(s1.stress), np.asarray(s0.stress)) < 1e-14
    assert relative_error(np.asarray(s1.strain), np.asarray(s0.strain)) < 1e-14


# ----------------------------------------------------------------------------------------- patch test
PATCH = [("hex8", None), ("tet4", None), ("hex20", None), ("tet10", None), ("quad4", "plane_stress"),
         ("tri3", "plane_strain"), ("quad8", "plane_stress"), ("tri6", "plane_strain")]


@pytest.mark.parametrize("cell_type, hypothesis", PATCH)
def test_patch_test(cell_type, hypothesis):
    """A linear displacement A x imposed on the boundary of a distorted mesh: the free interior nodes take it
    exactly, and the stress at every point is the uniform one of the compliance written here (sigma = S^-1 e in
    3D; in plane strain with eps_zz = 0; in plane stress from the in-plane compliance, sigma_zz = 0 and eps_zz =
    S_zx sigma_xx + S_zy sigma_yy)."""
    planar = hypothesis is not None
    linear = {"hex20": "hex8", "tet10": "tet4", "quad8": "quad4", "tri6": "tri3"}.get(cell_type, cell_type)
    mesh = rectangle(3, 3, cell_type=linear) if planar else box(3, 3, 3, cell_type=linear)
    mesh = mesh.with_degree(2) if linear != cell_type else mesh
    mesh = jittered(mesh, 0.015 if linear != cell_type else 0.06)
    d = 2 if planar else 3
    A = np.random.default_rng(2).standard_normal((d, d)) * 1e-3
    x = mesh.nodes[:, :d]
    boundary = np.flatnonzero(np.any((x < 1e-9) | (x > 1 - 1e-9), axis=1))
    setup = Setup(mesh)
    setup.material("composite", law=ORTHO, **COMPOSITE)
    if planar:
        setup.elements("plate", formulation=hypothesis)
    imposed = x @ A.T
    setup.displacement("edge", nodes=boundary, **{"xyz"[c]: imposed[:, c] for c in range(d)})
    structure = setup.build()
    u = np.asarray(dj.analysis.static_analysis(structure, tol=1e-13).displacement)
    assert np.abs(u - imposed).max() < 1e-10 * np.abs(imposed).max()
    S = compliance(**COMPOSITE)
    G = np.zeros((3, 3))
    G[:d, :d] = A
    eps = 0.5 * (G + G.T)
    e6 = np.array([eps[i, j] * (1.0 if i == j else 2.0) for i, j in VOIGT])
    if hypothesis == "plane_stress":                     # the in-plane compliance (xx, yy, xy), sigma_zz = 0
        plane = [0, 1, 5]
        s6 = np.zeros(6)
        s6[plane] = np.linalg.solve(S[np.ix_(plane, plane)], e6[plane])
        eps[2, 2] = S[2] @ s6
    else:
        s6 = np.linalg.solve(S, e6)                       # 3D, and plane strain (e6 has eps_zz = 0)
    state = structure.stress_state(jnp.asarray(u))
    for block_stress, block_strain in zip(state.point_stress, state.point_strain):
        assert np.abs(np.asarray(block_stress) - tensor(s6)).max() < 1e-9 * np.abs(s6).max()
        assert np.abs(np.asarray(block_strain) - eps).max() < 1e-9 * np.abs(eps).max()


# -------------------------------------------------------------------------- traction and shear of a cube
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_uniaxial_traction_of_a_cube_is_exact(axis):
    """A traction sigma along x, y or z on a cube with isostatic supports (its interior moved): u = diag(eps) x at
    every node, the strains of the definitions of the ratios (written out: under sigma_x, eps = sigma (1, -nu_xy,
    -nu_xz) / Ex; under sigma_y, sigma (-nu_xy / Ex, 1 / Ey, -nu_yz / Ey); under sigma_z, sigma (-nu_xz / Ex,
    -nu_yz / Ey, 1 / Ez)), and the stress sigma along that axis alone at every point."""
    c = COMPOSITE
    sigma = 2.0
    stress = np.zeros((3, 3))
    stress[axis, axis] = sigma
    mesh, structure = cube(stress, n=3)
    expected = sigma * [np.array([1.0 / c["Ex"], -c["nu_xy"] / c["Ex"], -c["nu_xz"] / c["Ex"]]),
                        np.array([-c["nu_xy"] / c["Ex"], 1.0 / c["Ey"], -c["nu_yz"] / c["Ey"]]),
                        np.array([-c["nu_xz"] / c["Ex"], -c["nu_yz"] / c["Ey"], 1.0 / c["Ez"]])][axis]
    u = np.asarray(dj.analysis.static_analysis(structure, tol=1e-13).displacement)
    assert np.abs(u - mesh.nodes * expected).max() < 1e-11 * np.abs(expected).max()
    for points in structure.stress_state(jnp.asarray(u)).point_stress:
        assert np.abs(np.asarray(points) - stress).max() < 1e-10 * sigma


@pytest.mark.parametrize("pair", ["xy", "yz", "xz"])
def test_pure_shear_of_a_cube_is_exact(pair):
    """A shear stress tau on the four faces of its pair (the consistent nodal forces of uniform tractions): gamma =
    tau / G of that pair, the shear modulus of the engineering strain, and u the simple shear that the supports
    leave (u_x = gamma y for xy, u_y = gamma z for yz, u_x = gamma z for xz) at every node; tau alone at every
    point."""
    i, j = ("xyz".index(pair[0]), "xyz".index(pair[1]))
    tau = 1.5
    stress = np.zeros((3, 3))
    stress[i, j] = stress[j, i] = tau
    mesh, structure = cube(stress, n=3)
    gamma = tau / COMPOSITE[f"G_{pair}"]
    expected = np.zeros_like(mesh.nodes)
    moved, along = {"xy": (0, 1), "yz": (1, 2), "xz": (0, 2)}[pair]
    expected[:, moved] = gamma * mesh.nodes[:, along]
    u = np.asarray(dj.analysis.static_analysis(structure, tol=1e-13).displacement)
    assert np.abs(u - expected).max() < 1e-11 * gamma
    state = structure.stress_state(jnp.asarray(u))
    for points, strains in zip(state.point_stress, state.point_strain):
        assert np.abs(np.asarray(points) - stress).max() < 1e-10 * tau
        assert np.asarray(strains)[..., i, j] == pytest.approx(gamma / 2, rel=1e-10)


@pytest.mark.parametrize("hypothesis", ["plane_stress", "plane_strain"])
def test_plane_models_take_z_as_the_normal_to_the_plane(hypothesis):
    """A traction sigma_x on a square plate (its interior moved): in plane stress, eps = sigma (1, -nu_xy) / Ex in
    the plane, eps_zz = -nu_xz sigma / Ex, sigma_zz = 0; in plane strain, eps_zz = 0 and sigma_zz = nu_xz (Ez / Ex)
    sigma, so that eps_xx = (sigma - nu_xz sigma_zz) / Ex and eps_yy = -nu_xy sigma / Ex - nu_yz sigma_zz / Ey."""
    c = COMPOSITE
    sigma = 3.0
    mesh = jittered(rectangle(3, 3), 0.08)
    setup = Setup(mesh)
    setup.material("composite", law=ORTHO, **c)
    setup.elements("plate", formulation=hypothesis, thickness=0.1)
    held(setup, mesh, d=2)
    setup.pressure("left", facets="x0", p=-sigma)
    setup.pressure("right", facets="x1", p=-sigma)
    structure = setup.build()
    u = np.asarray(dj.analysis.static_analysis(structure, tol=1e-13).displacement)
    if hypothesis == "plane_stress":
        sz = 0.0
        eps = sigma * np.array([1.0 / c["Ex"], -c["nu_xy"] / c["Ex"], -c["nu_xz"] / c["Ex"]])
    else:
        sz = c["nu_xz"] * c["Ez"] / c["Ex"] * sigma
        eps = np.array([(sigma - c["nu_xz"] * sz) / c["Ex"], -c["nu_xy"] * sigma / c["Ex"] - c["nu_yz"] * sz / c["Ey"],
                        0.0])
    assert np.abs(u - mesh.nodes[:, :2] * eps[:2]).max() < 1e-11 * np.abs(eps).max()
    state = structure.stress_state(jnp.asarray(u))
    for points, strains in zip(state.point_stress, state.point_strain):
        assert np.abs(np.asarray(points) - np.diag([sigma, 0.0, sz])).max() < 1e-10 * sigma
        assert np.abs(np.asarray(strains) - np.diag(eps)).max() < 1e-10 * np.abs(eps).max()


# -------------------------------------------------------------------------------------------- refusals
def test_a_stiffness_that_is_not_positive_definite_is_refused():
    """At the line (numbers, or a field on cells=), at the build (a field declared without cells=, on the cells the
    material takes) and with the values given to a structure: a modulus that is not positive, a pair whose
    1 - nu_ij nu_ji is not positive, a determinant that is not; the messages say which. Under jax.vmap and jax.jit
    the values are traced (a number written in the jitted function too) and not checked, as every value."""
    mesh = box(2, 1, 1)
    bad_pair = {**COMPOSITE, "nu_yz": 1.0}                    # nu_yz nu_zy = 1 x 12 / 10 > 1
    bad_det = isotropic_limit(1.0, 0.6)                       # its pairs 1 - 0.36 > 0, its determinant < 0
    for values, text in (({**COMPOSITE, "Ey": -1.0}, "Ey is a modulus, positive, got -1"),
                         ({**COMPOSITE, "G_xz": 0.0}, "G_xz is a modulus, positive, got 0"),
                         (bad_pair, "its stiffness is not positive definite: 1 - nu_yz nu_zy = -0.2 with nu_ji = "
                                    "nu_ij E_j / E_i"),
                         (bad_det, "its stiffness is not positive definite: 1 - nu_xy nu_yx - nu_yz nu_zy - nu_xz "
                                   "nu_zx - 2 nu_yx nu_zy nu_xz = -0.512")):
        with raises(ValueError, f"material 'pad': {text}"):
            Setup(mesh).material("pad", law=ORTHO, **values)
    field = np.full(mesh.n_cells, COMPOSITE["nu_yz"])
    field[1] = 1.0
    with raises(ValueError, "material 'pad': its stiffness is not positive definite: 1 - nu_yz nu_zy = -0.2"):
        bad = Setup(mesh)
        bad.material("pad", law=ORTHO, **{**COMPOSITE, "nu_yz": field})     # a field: checked on its cells, at assign
        bad.assign("pad", cells=[1])
    setup = Setup(mesh)
    setup.material("pad", law=ORTHO, **{**COMPOSITE, "nu_yz": field})         # cell 1 is not its own
    setup.assign("pad", cells=[0])
    setup.material("rest", law=ORTHO, **{**COMPOSITE, "nu_yz": field})                   # checked at its assign
    with raises(ValueError, "material 'rest': its stiffness is not positive definite: 1 - nu_yz nu_zy = -0.2"):
        setup.assign("rest", cells=[1])
    setup.material("rest", law=ORTHO, **COMPOSITE)
    setup.assign("rest", cells=[1])
    structure = setup.build()
    with raises(ValueError, "stiffness: the material 'rest' with the values ['rest.nu_yz']: its stiffness is not "
                            "positive definite: 1 - nu_yz nu_zy = -0.2"):
        structure.stiffness({"rest.nu_yz": 1.0})
    with raises(ValueError, "the material 'pad' with the values ['pad.Ex']: Ex is a modulus, positive, got -2"):
        dj.analysis.static_analysis(structure, {"pad.Ex": -2.0})
    structure.stiffness({"pad.nu_yz": field})                # its cell 1 is not the pad's: accepted
    sweep = jax.vmap(lambda nu: structure.stiffness({"rest.nu_yz": nu}).values)(jnp.array([0.4, 1.0]))
    assert sweep.shape[0] == 2                                # traced: not checked
    jitted = jax.jit(lambda s: s.stiffness({"rest.nu_xy": 4.0}).values)    # under jit, the 4.0 is traced too
    assert jitted(structure).shape == structure.stiffness().values.shape
    # a material that the tree names on one part and that cells= gives another one: its field is checked on both
    mesh = mesh.with_sets(element_sets={"LEFT": np.array([0]), "RIGHT": np.array([1])})
    tree = ProductTree(Assembly("bench", [Part("left", zone=Zone(elements="LEFT"), material="pad"),
                                          Part("right", zone=Zone(elements="RIGHT"))]))
    setup = Setup(mesh, tree)
    bad_left = np.full(mesh.n_cells, COMPOSITE["nu_yz"])
    bad_left[0] = 1.0                                         # cell 0, the tree's part of the pad
    setup.material("pad", law=ORTHO, **{**COMPOSITE, "nu_yz": bad_left})  # its line: cell 1
    setup.assign("pad", cells="bench/right")
    with raises(ValueError, "material 'pad': its stiffness is not positive definite: 1 - nu_yz nu_zy = -0.2"):
        setup.build()


def test_what_the_setup_refuses():
    """The keywords of the law (a missing one; nu_yx, which is not one of its three ratios, with the close names);
    an axisymmetric model without a frame (its third direction is the hoop one), at the build, naming the two frames
    that give its axes there (task T03.4, `tests/test_material_orientation.py`)."""
    mesh = rectangle(2, 2, origin=(1.0, 0.0))
    with raises(TypeError, "material 'pad': the law 'orthotropic_elastic' takes ['Ex', 'Ey', 'Ez', 'nu_xy', 'nu_yz', "
                           "'nu_xz', 'G_xy', 'G_yz', 'G_xz'], rho, damping_mass and damping_stiffness, not ['nu_yx']"):
        Setup(mesh).material("pad", law=ORTHO, **{**COMPOSITE, "nu_yx": 0.3})
    with raises(TypeError, "material 'pad': the law 'orthotropic_elastic' needs ['Ex', 'Ey', 'Ez', 'nu_xy', 'nu_yz', "
                           "'nu_xz', 'G_xy', 'G_yz', 'G_xz']; missing ['G_xz']"):
        Setup(mesh).material("pad", law=ORTHO, **{k: v for k, v in COMPOSITE.items() if k != "G_xz"})
    with raises(TypeError, "the law 'isotropic_elastic' takes ['E', 'nu'], rho, damping_mass and damping_stiffness, "
                           "not ['Ex']"):
        Setup(mesh).material("pad", Ex=1.0, E=1.0, nu=0.3)
    setup = Setup(mesh)
    setup.material("pad", law=ORTHO, **COMPOSITE)
    setup.elements("ring", formulation="axisymmetric")
    with raises(ValueError, "material 'pad': the law 'orthotropic_elastic' is in the axes of its material, and 4 of "
                            "its cells are in an axisymmetric model without a frame (e.g. [0, 1, 2, 3]): its third "
                            "direction is the hoop one (x the radius, y the axis), not z; give their assignment the "
                            "axes of the material, a cylindrical frame"):
        setup.build()


# ---------------------------------------------------------------------- blocks, contact, setup as data
def test_two_laws_in_one_elements_declaration_split_its_blocks():
    """A mesh of two materials, one isotropic (x < 0.5: hex8 and tet4, or quad4 and tri3) and one orthotropic at
    its isotropic limit (tet4, or tri3), in the one group of the solid cells (and in one planar elements
    declaration): the build splits the blocks by law, then by type, and K, the energy and the stresses equal those
    of the isotropic law everywhere, to round-off."""
    for planar in (False, True):
        mesh = rectangle(4, 2, tri_from_x=0.25) if planar else box(4, 2, 2, tet_from_x=0.25)
        half = mesh.cells_where(lambda x, y, z: x < 0.5)
        E, nu = 3.0, 0.25
        structures = []
        for law, values in ((None, dict(E=E, nu=nu)), (ORTHO, isotropic_limit(E, nu))):
            setup = Setup(mesh)
            setup.material("left", E=E, nu=nu)
            setup.assign("left", cells=half)
            setup.material("right", law=law, **values)
            setup.assign("right", cells=np.setdiff1d(np.arange(mesh.n_cells), half))
            if planar:
                setup.elements("plate", formulation="plane_strain")
            structures.append(setup.build())
        iso, mixed = structures
        linear, simplex = ("quad4", "tri3") if planar else ("hex8", "tet4")
        blocks = [(law.__name__, ref.name) for law, ref in zip(mixed.topology.laws, mixed.topology.references)]
        assert blocks == [("isotropic_elastic", linear), ("isotropic_elastic", simplex), (ORTHO, simplex)]
        assert mixed.topology.parameters == (("E", "nu"),) * 2 + (tuple(COMPOSITE),)
        assert len(iso.topology.references) == 2
        K0, K1 = iso.stiffness(), mixed.stiffness()
        assert np.abs(np.asarray(K1.values - K0.values)).max() < 1e-14 * np.abs(np.asarray(K0.values)).max()
        u = jnp.asarray(np.random.default_rng(3).standard_normal((mesh.n_nodes, 2 if planar else 3)))
        assert float(mixed.strain_energy(u)) == pytest.approx(float(iso.strain_energy(u)), rel=1e-14)
        assert relative_error(np.asarray(mixed.stress_state(u).stress), np.asarray(iso.stress_state(u).stress)) \
            < 1e-14


def test_the_damping_by_region_across_the_blocks_of_two_laws():
    """Rayleigh's damping by region (step A; in the materials since MD8) on the blocks split by law: an isotropic
    material (x < 0.5: hex8 and tet4) and the orthotropic composite (tet4) in the one group of the solid cells, two
    regions that cross the three blocks (z < 0.5 and the cells that remain), each law a damped material per region.
    C (``_damping``, the consistent and the lumped mass, the declared and given values) is the sum over the regions
    of alpha_r M_r + beta_r K_r by scipy, M_r and K_r from the public matrices with the materials masked outside the
    region (rho zero; the moduli doubled minus once: K is linear in the common scale of the moduli of a law), to
    1e-14 of its largest entry; its force without a matrix (``_damping_force``) is C v (1e-14)."""
    mesh = box(4, 2, 2, tet_from_x=0.25)
    left = mesh.cells_where(lambda x, y, z: x < 0.5)
    low = mesh.cells_where(lambda x, y, z: z < 0.5)
    regions = {"low": low, "high": np.setdiff1d(np.arange(mesh.n_cells), low)}
    laws = {"iso": ({"E": 3.0, "nu": 0.25, "rho": 2.0}, left),
            "pad": ({"law": ORTHO, "rho": 1.5, **COMPOSITE}, np.setdiff1d(np.arange(mesh.n_cells), left))}
    declared = {"low": (300.0, 0.02), "high": (100.0, 0.05)}
    setup = Setup(mesh)
    for law, (values, cells) in laws.items():
        for region, (alpha, beta) in declared.items():
            setup.material(f"{law}_{region}", **values, damping_mass=alpha, damping_stiffness=beta)
            setup.assign(f"{law}_{region}", cells=np.intersect1d(cells, regions[region]))
    structure = setup.build()
    assert [law.__name__ for law in structure.topology.laws] == ["isotropic_elastic", "isotropic_elastic", ORTHO]
    assert all(np.isin(cells, left).any() and not np.isin(cells, left).all() for cells in regions.values())
    names = [f"{law}_{region}" for law in laws for region in declared]
    moduli = {f"{name}.{k}": v for name in names
              for k, v in ({"E": 3.0} if name.startswith("iso") else COMPOSITE).items() if k[0] in "EG"}

    def expected(values, lumped):
        total = 0.0
        for region, cells in regions.items():
            mask = np.zeros(mesh.n_cells)
            mask[cells] = 1.0
            rho = {f"{name}.rho": laws[name.split("_")[0]][0]["rho"] * mask for name in names}
            M = structure.mass(rho, lumped=lumped).to_scipy()
            K = structure.stiffness({k: v * (1.0 + mask) for k, v in moduli.items()}).to_scipy() - \
                structure.stiffness().to_scipy()
            alpha, beta = values[region]
            total = total + alpha * M + beta * K
        return total

    v = np.random.default_rng(6).standard_normal((mesh.n_nodes, 3))
    other = {f"{law}_{region}.damping_{key}": value for law in laws
             for region, pair in {"low": (120.0, 0.07), "high": (40.0, 0.01)}.items()
             for key, value in zip(("mass", "stiffness"), pair)}
    for given, values in ((None, declared), (other, {"low": (120.0, 0.07), "high": (40.0, 0.01)})):
        for lumped in (False, True):
            params = structure._params(given, "test")
            C = structure._damping(params, lumped=lumped)
            assert C.pattern is structure.stiffness().pattern
            reference = expected(values, lumped)
            error = relative_error(C.to_scipy().toarray(), reference.toarray())
            force = structure._damping_force(params, jnp.asarray(v), lumped=lumped)
            force_error = relative_error(np.asarray(structure.dofmap.restrict(force)),
                                         reference @ np.asarray(structure.dofmap.restrict(jnp.asarray(v))))
            print(f"lumped={lumped} values={'given' if given else 'declared'}: C {error:.1e}, C v {force_error:.1e}")
            assert error < 1e-14 and force_error < 1e-14


def test_the_kernels_refuse_options_given_by_position():
    """The parameters of the law come after the arrays of the cell, the options by keyword: a density given by
    position is refused with that message, and the plane-stress form of a law keeps the names of its parameters."""
    ref = dj.elements.reference_element("hex8")
    dN_dx, dV = solid.geometry(ref, jnp.asarray(ref.nodes))
    with raises(TypeError, "the law 'isotropic_elastic' takes the 2 parameters ['E', 'nu'] after the arrays of the "
                           "cell, got 3; density=, hoop=, hypothesis= and mean= are keywords"):
        solid.stiffness_matrix(dN_dx, dV, 1.0, 0.3, materials.isotropic_elastic)
    with raises(TypeError, "the law 'orthotropic_elastic' takes the 9 parameters"):
        solid.strain_energy(dN_dx, dV, jnp.zeros((8, 3)), 1.0, 0.3, density=materials.orthotropic_elastic)
    assert materials._parameters(materials.plane_stress(materials.orthotropic_elastic)) == tuple(COMPOSITE)
    K = solid.stiffness_matrix(dN_dx, dV, *COMPOSITE.values(), density=materials.orthotropic_elastic)
    assert K.shape == (24, 24)


def test_two_laws_keep_one_warning_per_declaration_and_no_placeholder_nan(caplog):
    """The blocks of two laws in one declaration: the warning of the spurious modes of reduced integration says the
    declaration once per cell type (a column of two hex20, one cell of each law); under ``jax_debug_nans`` the
    stiffness, the energy and the stresses of a model of two laws compute (the cells of the other law are not given
    a NaN placeholder)."""
    import logging
    mesh = box(1, 1, 2).with_degree(2)
    setup = Setup(mesh)
    setup.material("iso", E=3.0, nu=0.25)
    setup.assign("iso", cells=[0])
    setup.material("ortho", law=ORTHO, **COMPOSITE)
    setup.assign("ortho", cells=[1])
    setup.elements("column", integration="reduced")
    with caplog.at_level(logging.WARNING, logger="dyna_jax.model.structure"):
        structure = setup.build()
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and warned[0].startswith("elements 'column': 2 hex20 cells in reduced integration")
    assert [law.__name__ for law in structure.topology.laws] == ["isotropic_elastic", ORTHO]
    u = jnp.asarray(np.random.default_rng(6).standard_normal((mesh.n_nodes, 3)))
    with jax.debug_nans(True):
        assert np.isfinite(np.asarray(structure.stiffness().values)).all()
        assert np.isfinite(float(structure.strain_energy(u)))
        assert np.isfinite(np.asarray(structure.stress_state(u).stress)).all()


def test_a_law_without_a_modulus_is_refused_by_the_contact_with_what_to_add(monkeypatch):
    mesh = box(2, 2, 1, 1.0, 1.0, 0.5)
    setup = Setup(mesh)
    setup.material("block", law=ORTHO, **COMPOSITE)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="floor")
    structure = setup.build()
    monkeypatch.setattr(materials, "_MODULI", {materials.isotropic_elastic: ("E",)})
    with raises(ValueError, "the law 'orthotropic_elastic' of the material 'block' has no modulus for the penalty of "
                            "the contact: add the parameters whose mean it is to elements.materials._MODULI"):
        structure.contact_state(jnp.zeros((mesh.n_nodes, 3)))


def test_the_contact_penalty_takes_the_mean_of_the_three_moduli():
    """kappa = c E / h with E the mean of Ex, Ey and Ez on an orthotropic slave: the contact state of a block pressed
    into a rigid floor equals that of an isotropic block of E = (Ex + Ey + Ez) / 3."""
    mesh = box(2, 2, 1, 1.0, 1.0, 0.5)
    states = []
    mean = (COMPOSITE["Ex"] + COMPOSITE["Ey"] + COMPOSITE["Ez"]) / 3.0
    for law, values in ((None, dict(E=mean, nu=0.3)), (ORTHO, COMPOSITE)):
        setup = Setup(mesh)
        setup.material("block", law=law, **values)
        setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
        setup.contact("touch", slave="z0", master="floor", penalty=10.0)
        setup.displacement("top", nodes="z1", z=-0.01)
        structure = setup.build()
        u = jnp.zeros((mesh.n_nodes, 3)).at[:, 2].set(-1e-3)
        states.append(structure.contact_state(u))
    iso, ortho = states
    assert float(jnp.abs(iso.pressure).max()) > 0.0
    assert relative_error(np.asarray(ortho.pressure), np.asarray(iso.pressure)) < 1e-15
    assert relative_error(np.asarray(ortho.force), np.asarray(iso.force)) < 1e-15


def test_an_orthotropic_setup_written_and_read_back_gives_the_same_structure():
    mesh = box(2, 1, 1)
    setup = Setup(mesh)
    setup.material("pad", law=ORTHO, rho=2400.0, **{**COMPOSITE, "Ey": np.linspace(9.0, 11.0, mesh.n_cells)})
    again = Setup.from_mapping(setup.to_mapping(), mesh)
    assert again.to_mapping() == setup.to_mapping()
    a, b = setup.build(), again.build()
    assert np.array_equal(np.asarray(a.stiffness().values), np.asarray(b.stiffness().values))
    assert list(a.values) == [f"pad.{p}" for p in COMPOSITE] + ["pad.rho"]


# ------------------------------------------------------------------------------------------- vmap, grad
GENERAL = np.array([[2.0, 0.7, -0.4], [0.7, -1.0, 0.5], [-0.4, 0.5, 1.5]])        # a uniform stress, every entry


def test_vmap_and_grad_of_the_nine_values_against_the_compliance():
    """Under a uniform stress sigma (every entry nonzero) the work of the loads is f . u = s . S s (the unit cube,
    s = sigma in Voigt form): jax.grad of f . u through static_analysis in the nine named values against central
    differences of that closed form; jax.vmap over Ey and G_yz equals the loop, and the closed form; the second
    derivative in Ex against that of the closed form, s . (d2 S / dEx2) s = 2 (s_xx^2 - 2 nu_xy s_xx s_yy - 2 nu_xz
    s_xx s_zz) / Ex^3 (S_xx = 1 / Ex, S_xy = -nu_xy / Ex, S_xz = -nu_xz / Ex)."""
    mesh, structure = cube(GENERAL, n=2)
    s6 = np.array([GENERAL[i, j] for i, j in VOIGT])
    f = structure.load()

    def work(values):
        u = dj.analysis.static_analysis(structure, values, tol=1e-13).displacement
        return f @ structure.dofmap.restrict(u)

    values = {f"composite.{k}": jnp.asarray(v) for k, v in COMPOSITE.items()}
    closed = lambda **p: s6 @ compliance(**p) @ s6
    assert float(work(values)) == pytest.approx(closed(**COMPOSITE), rel=1e-11)
    gradient = jax.jit(jax.grad(work))(values)
    for k, v in COMPOSITE.items():
        h = 1e-6 * v
        fd = (closed(**{**COMPOSITE, k: v + h}) - closed(**{**COMPOSITE, k: v - h})) / (2 * h)
        assert float(gradient[f"composite.{k}"]) == pytest.approx(fd, rel=1e-7, abs=1e-9 * abs(closed(**COMPOSITE))), k
    Ey, Gyz = jnp.array([8.0, 10.0, 14.0]), jnp.array([2.0, 3.5, 6.0])
    swept = jax.jit(jax.vmap(lambda e, g: work({"composite.Ey": e, "composite.G_yz": g})))(Ey, Gyz)
    loop = [float(work({"composite.Ey": e, "composite.G_yz": g})) for e, g in zip(Ey, Gyz)]
    np.testing.assert_allclose(np.asarray(swept), loop, rtol=1e-13)
    np.testing.assert_allclose(loop, [closed(**{**COMPOSITE, "Ey": float(e), "G_yz": float(g)})
                                      for e, g in zip(Ey, Gyz)], rtol=1e-11)
    c = COMPOSITE
    second = jax.jit(jax.grad(jax.grad(lambda x: work({"composite.Ex": x}))))(c["Ex"])
    expected = 2.0 * (s6[0] ** 2 - 2 * c["nu_xy"] * s6[0] * s6[1] - 2 * c["nu_xz"] * s6[0] * s6[2]) / c["Ex"] ** 3
    assert float(second) == pytest.approx(expected, rel=1e-9)


def test_vmap_over_whole_materials_and_the_stiffness_is_linear_in_the_moduli_of_one_axis():
    """jax.vmap over the nine values of a material at once equals the loop (the stiffness); K is affine in each
    shear modulus (psi is linear in it): K(15) - K(10) = K(10) - K(5) in G_xy."""
    mesh = jittered(box(2, 2, 2), 0.05)
    setup = Setup(mesh)
    setup.material("composite", law=ORTHO, **COMPOSITE)
    structure = setup.build()
    rng = np.random.default_rng(4)
    batch = {f"composite.{k}": jnp.asarray(v * (1.0 + 0.1 * rng.uniform(-1, 1, 3))) for k, v in COMPOSITE.items()}
    swept = np.asarray(jax.jit(jax.vmap(lambda values: structure.stiffness(values).values))(batch))
    for n in range(3):
        one = structure.stiffness({k: v[n] for k, v in batch.items()}).values
        assert relative_error(swept[n], np.asarray(one)) < 1e-14
    stiffness = lambda g: np.asarray(structure.stiffness({"composite.G_xy": g}).values)
    np.testing.assert_allclose(stiffness(15.0) - stiffness(10.0), stiffness(10.0) - stiffness(5.0), rtol=0,
                               atol=1e-13 * np.abs(stiffness(10.0)).max())


# ------------------------------------------------------------------------------- the pin-disc against ANSYS
#: The materials of the pin-disc (the deck and generate_model.py of the thesis): the pad orthotropic in the global
#: axes, Ex = Ez = 2.0 GPa, Ey = 1.7 GPa, its three ratios 0.15 read by the deck with the second axis loaded (p_ij),
#: G_xy = G_xz = Exz / 2.3 and G_yz = Ey / 2.3 written on 9 digits in the deck.
PAD_DECK = dict(Ex=2.0e9, Ey=1.7e9, Ez=2.0e9, p=0.15, G_xy=869565217.0, G_yz=739130435.0, G_xz=869565217.0)


def pad_values(converted=True):
    """The values of the pad for `orthotropic_elastic`: nu_ij = p_ij E_i / E_j (the conversion of the docstring), or
    the deck's numbers unconverted."""
    d = PAD_DECK
    E = {"x": d["Ex"], "y": d["Ey"], "z": d["Ez"]}
    nu = {f"nu_{a}{b}": d["p"] * (E[a] / E[b] if converted else 1.0) for a, b in ("xy", "yz", "xz")}
    return dict(Ex=d["Ex"], Ey=d["Ey"], Ez=d["Ez"], **nu, G_xy=d["G_xy"], G_yz=d["G_yz"], G_xz=d["G_xz"])


#: The Voigt order of the oracle `hex8_numpy` (xx, yy, zz, xy, yz, xz), from that of `VOIGT` (xx, yy, zz, yz, xz, xy).
TO_ORACLE = [0, 1, 2, 5, 3, 4]


def _rows_error(K, reference, rows):
    """The difference of two stiffnesses on the rows ``rows``, Frobenius, relative to ``reference``."""
    D = (K[rows] - reference[rows]).tocoo()
    return float(np.sqrt((D.data ** 2).sum() / (reference[rows].tocoo().data ** 2).sum()))


@pytest.mark.slow
def test_the_blade_the_pad_and_the_mass_of_the_pin_disc_against_ansys():
    """The deck of the pin-disc (97,872 hex8), the four materials in the one group of the solid cells, the pad
    orthotropic with the converted ratios, every cell in the mean dilatation (``integration="bbar"``, ANSYS's element
    of this deck). On the rows of the nodes of one body only (blade, mass, pad: their entries come from that body's
    cells), the stiffness of dyna_jax equals that of ANSYS: 1e-12 for the isotropic bodies, 1e-9 for the pad (the deck
    prints its shear moduli on 9 digits); on the pad it equals the numpy hex8 of `hex8_numpy` with the D written here
    (`compliance`), to round-off; the deck's ratios given unconverted (named values of the same structure) miss ANSYS
    by more than 1e-3."""
    import time

    from hex8_numpy import assembled, element_stiffness
    root, matrices = os.environ.get("HYTWIN_USECASES"), os.environ.get("HYTWIN_PINDISC")
    deck_path = Path(root or "") / "pin_disc" / "frein.cdb"
    if not root or not deck_path.is_file():
        pytest.skip("real data absent: set HYTWIN_USECASES to the folder holding pin_disc/frein.cdb")
    if not matrices or not (Path(matrices) / "full" / "K.npz").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding full/K.npz (the matrices of ANSYS)")
    began = time.perf_counter()
    deck = dj.exchange.read_deck(deck_path, units="m")
    mesh, tree = Mesh.from_deck(deck), ProductTree.from_deck(deck)
    setup = Setup(mesh, tree)
    for part, (E, nu, rho) in {"frein/DISC": (130e9, 0.21, 7110.0), "frein/LAME": (77e9, 0.32, 2760.0),
                               "frein/MASS": (210e9, 0.30, 7850.0)}.items():
        setup.material(part.split("/")[1].lower(), E=E, nu=nu, rho=rho)
        setup.assign(part.split("/")[1].lower(), cells=part)
    setup.material("pad", law=ORTHO, rho=2400.0, **pad_values())
    setup.assign("pad", cells="frein/PATIN")
    setup.elements("all", integration="bbar")
    structure = setup.build()
    assert structure.dofmap.n_free == 3 * mesh.n_nodes                   # nothing held: the dofs of ANSYS
    assert [law.__name__ for law in structure.topology.laws] == ["isotropic_elastic", ORTHO]
    built = time.perf_counter()
    K = structure.stiffness().to_scipy().tocsr()
    assembled_at = time.perf_counter()
    ansys = sp.load_npz(Path(matrices) / "full" / "K.npz").tocsr()
    nodes = {part: mesh.nodes_of(tree.cells(part, mesh)) for part in tree.paths("part")}

    def own_rows(part):
        """The dofs of the nodes of ``part`` that no other body holds, and their count."""
        own = np.setdiff1d(nodes[part], np.concatenate([v for p, v in nodes.items() if p != part]))
        return (3 * own[:, None] + np.arange(3)).ravel(), own.size

    report = {part: (own_rows(part)[1], _rows_error(K, ansys, own_rows(part)[0]))
              for part in ("frein/LAME", "frein/MASS", "frein/PATIN")}
    assert report["frein/LAME"][1] < 1e-12 and report["frein/MASS"][1] < 1e-12, report
    assert report["frein/PATIN"][1] < 1e-9, report
    pad = tree.cells("frein/PATIN", mesh)
    D = np.linalg.inv(compliance(**pad_values()))[np.ix_(TO_ORACLE, TO_ORACLE)]
    conn = mesh.cells["hex8"][pad]
    oracle = assembled(conn, element_stiffness(mesh.nodes[conn], D, bbar=True), mesh.n_nodes)
    rows = own_rows("frein/PATIN")[0]
    against_oracle = _rows_error(K, oracle, rows)
    assert against_oracle < 1e-13
    unconverted = {f"pad.nu_{pair}": PAD_DECK["p"] for pair in ("xy", "yz", "xz")}
    miss = _rows_error(structure.stiffness(unconverted).to_scipy().tocsr(), ansys, rows)
    assert miss > 1e-3
    print(f"\npin-disc against ANSYS (own nodes, error): {report}; the pad against the numpy hex8 "
          f"{against_oracle:.3g}; its ratios unconverted {miss:.3g}; build {built - began:.1f} s, K "
          f"{assembled_at - built:.1f} s, all "
          f"{time.perf_counter() - began:.1f} s")
