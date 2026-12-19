"""The axes of a material (task T03.4, decision ``docs/decisions/2026-12-15-material-frames.md``): a frame of
`Setup.frame` given to an assignment, ``Setup.assign(material, cells, frame=)``, read by the kernels on R^T eps R.

Every oracle is written here, independently of the library: the compliance of the orthotropic law from the definitions
of its constants (`test_orthotropic.compliance`), turned in NumPy (R^T sigma R, then R eps_m R^T); the off-axis
modulus of a ply (R.M. Jones, *Mechanics of Composite Materials*, 1999, ch. 2); the thick tube of a cylindrically
anisotropic material under an inner pressure (S.G. Lekhnitskii, *Theory of Elasticity of an Anisotropic Body*, 1963),
checked here by its equilibrium and its compatibility, and Lame's tube at its isotropic limit; the model turned as a
block. The derivatives against central differences, ``jax.vmap`` against the loop.

The tests: the identity frame gives the model without frame bit for bit; a cube turned as a block with its frame gives
the stiffness and the displacements turned; a uniform traction off the axes of the material; the tube in plane strain,
in axisymmetry and in 3D; the derivatives with respect to the angle of the fibres, to the origin of a cylindrical frame
and to the nodes; the refusals; the mapping and the pickles; the GPU against the CPU.
"""
import json
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import dyna_jax as dj
from box import box, rectangle, tube
from dyna_jax.model import Mesh, Setup
from dyna_jax.model.setup import SCHEMA
from test_orthotropic import COMPOSITE, ORTHO, VOIGT, compliance, held, isotropic_limit, jittered, raises, \
    uniform_stress

jax.config.update("jax_enable_x64", True)

#: The pressure on the bore of the tubes (`tube_model`), and their radii.
P, INNER, OUTER = 1.0, 1.0, 2.0


def dense(matrix):
    return np.asarray(matrix.todense())


def turning(angle):
    """The axes (rows) of a frame turned by ``angle`` about z: x_m = (c, s, 0), y_m = (-s, c, 0), z_m = z."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def strain_of(stress, R, S=None):
    """The strain [3, 3] in the global axes of the orthotropic composite whose axes are the columns of ``R``, under the
    global ``stress`` [3, 3]: sigma_m = R^T sigma R, eps_m = S sigma_m (Voigt, engineering shears), eps = R eps_m
    R^T, all in NumPy."""
    S = compliance(**COMPOSITE) if S is None else S
    sigma_m = R.T @ stress @ R
    e6 = S @ np.array([sigma_m[i, j] for i, j in VOIGT])
    eps_m = np.zeros((3, 3))
    for (i, j), value in zip(VOIGT, e6):
        eps_m[i, j] = eps_m[j, i] = value if i == j else value / 2.0
    return R @ eps_m @ R.T


def two_models(mesh, d, formulation=None, frame=None):
    """The composite on every cell of ``mesh``, without frame and with ``frame`` (keywords of `Setup.frame`), clamped
    on ``x0`` and pulled on ``x1``: the two structures."""
    out = []
    for given in (None, frame):
        setup = Setup(mesh)
        if formulation is not None:
            setup.elements("all", formulation=formulation)
        setup.material("ply", law=ORTHO, **COMPOSITE)
        if given is not None:
            setup.frame("axes", **given)
        setup.assign("ply", cells=np.arange(mesh.n_cells), frame=None if given is None else "axes")
        setup.displacement("clamp", nodes="x0", **dict.fromkeys("xyz"[:d], 0.0))
        setup.force("pull", nodes="x1", x=1.0, y=0.5, total=True)
        out.append(setup.build())
    return out


# ----------------------------------------------------------------------------------------- the identity frame
@pytest.mark.parametrize("mesh, d, formulation", [(box(2, 2, 2), 3, None), (box(2, 1, 1, cell_type="tet4"), 3, None),
                                                  (rectangle(3, 2), 2, "plane_strain"),
                                                  (rectangle(3, 2), 2, "plane_stress")])
def test_the_identity_frame_is_the_model_without_frame_bit_for_bit(mesh, d, formulation):
    """A rectangular frame of the global axes (``axes=np.eye(d)``) gives K, the displacements, the strain energy and
    the stresses and strains at the points and at the nodes of the model without frame identical to the bit (max |
    difference| 0, measured), in 3D (hex8, tet4), in plane strain and in plane stress (the condensation on eps_zz in
    the axes of the material); its stresses in the axes of the material (``stress_state(frame="material")``) are the
    global ones, bit for bit; the named value ``"axes.axes"`` is the identity; the results pass ``jax.jit`` (the
    stresses at the nodes in the axes of the material within 1e-12 of the largest of the eager ones: measured 0) and
    ``jax.eval_shape``, and the structure ``repr``."""
    plain, framed = two_models(mesh, d, formulation, {"axes": np.eye(d)})
    assert np.array_equal(np.asarray(framed.values["axes.axes"]), np.eye(d))
    assert np.array_equal(dense(plain.stiffness()), dense(framed.stiffness()))
    u, v = (dj.analysis.static_analysis(s).displacement for s in (plain, framed))
    assert np.array_equal(np.asarray(u), np.asarray(v))
    assert float(plain.strain_energy(u)) == float(framed.strain_energy(u))
    for state in (framed.stress_state(u), framed.stress_state(u, frame="material")):
        for a, b in zip(jax.tree_util.tree_leaves(plain.stress_state(u)), jax.tree_util.tree_leaves(state)):
            assert np.array_equal(np.asarray(a), np.asarray(b))
    jitted = jax.jit(lambda s, u: s.stress_state(u, frame="material").stress)(framed, u)
    assert np.allclose(jitted, framed.stress_state(u).stress, rtol=0.0, atol=1e-12 * np.abs(jitted).max())
    shapes = jax.eval_shape(lambda s, u: s.stress_state(u, frame="material"), framed, u)
    assert shapes.stress.shape == (mesh.n_nodes, 3, 3)
    assert repr(framed).startswith("Structure of ")


def test_the_cells_without_frame_beside_a_frame_keep_their_matrices():
    """Two assignments of one material in one block, one in a frame turned by 40 degrees and one without frame: the
    cell stiffness matrices of the cells without frame are those of the model without any frame, bit for bit (the
    identity in their place, `Structure._frames`), those of the frame differ."""
    mesh = box(4, 1, 1)
    plain = Setup(mesh)
    plain.material("ply", law=ORTHO, **COMPOSITE)
    mixed = plain.copy()
    mixed.frame("turned", axes=np.asarray(turning(np.radians(40.0))))
    mixed.assign("ply", cells=[0, 1], frame="turned", name="left")
    mixed.assign("ply", cells=[2, 3], name="right")
    plain, mixed = plain.build(), mixed.build()
    assert len(mixed.topology.cells) == 1 and mixed.topology.cell_frames[0].tolist() == [0, 0, -1, -1]
    K0, K1 = (np.asarray(s._element_stiffness(s._params(None, "t"))[0]) for s in (plain, mixed))
    assert np.array_equal(K0[2:], K1[2:]) and np.abs(K0[:2] - K1[:2]).max() > 0.1 * np.abs(K0).max()


# -------------------------------------------------------------------------------------------- turned as a block
@pytest.mark.parametrize("cell_type", ["hex8", "tet4"])
def test_a_cube_turned_with_its_frame_turns_its_stiffness_and_its_displacements(cell_type):
    """The composite cube (2 x 2 x 2, its interior moved) in the global axes, and the same cube turned as a block by Q
    (three angles) with the frame of the axes Q e_x, Q e_y, Q e_z: K_turned = T K T^T, T the rotation of the dofs, to
    1e-13 of the largest entry (measured 1.4e-16 for the hex8, 2.6e-16 for the tet4); clamped on one face and pulled on
    the other by Q f, its displacements turned back are those of the cube, to 1e-12 of the largest (measured 2.2e-15,
    1.6e-15)."""
    Q = Rotation.from_euler("zyx", [0.3, -0.7, 1.1]).as_matrix()
    mesh = jittered(box(2, 2, 2, cell_type=cell_type), 0.15)
    turned = Mesh(mesh.nodes @ Q.T, mesh.cells, mesh.node_sets)
    force = np.array([0.3, -0.2, 1.0])
    out = []
    for m, frame, f in ((mesh, None, force), (turned, Q.T, Q @ force)):
        setup = Setup(m)
        setup.material("ply", law=ORTHO, **COMPOSITE)
        if frame is not None:
            setup.frame("block", axes=frame)
        setup.assign("ply", cells=np.arange(m.n_cells), frame=None if frame is None else "block")
        free = setup.build()
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        setup.force("pull", nodes="x1", **dict(zip("xyz", f)), total=True)
        out.append((dense(free.stiffness()), np.asarray(dj.analysis.static_analysis(setup.build()).displacement)))
    (K0, u0), (K1, u1) = out
    T = np.kron(np.eye(mesh.n_nodes), Q)
    assert np.abs(T @ K0 @ T.T - K1).max() < 1e-13 * np.abs(K0).max()
    assert np.abs(u1 @ Q - u0).max() < 1e-12 * np.abs(u0).max()


# ---------------------------------------------------------------------------------- the traction off the axes
def test_a_uniform_traction_off_the_axes_of_the_material():
    """The cube of 3 x 3 x 3 hex8 (its interior moved, isostatic supports) under the uniform stress sigma_xx = s (the
    consistent forces of the traction on two faces), the composite in a frame at theta = 30 degrees about z: the strain
    at every point is S_mesh s e_x, the compliance turned in NumPy, the shear eps_xy of the coupling of the traction
    and the shear included (eps_xy = -0.64 eps_xx), to 1e-11 of the largest (measured 2.8e-14); the apparent modulus s
    / eps_xx is Jones' off-axis modulus 1 / E(theta) = cos^4 / E_x + (1 / G_xy - 2 nu_xy / E_x) sin^2 cos^2 + sin^4 /
    E_y, the formula checked against S_mesh to 1e-14 (measured 0) and the cube to 1e-12 (measured 1.3e-14); the
    stresses in the axes of the material (``frame="material"``) are R^T sigma R at every point, to 1e-11 of s
    (measured 3.9e-14)."""
    theta, s, n = np.radians(30.0), 2.0, 3
    mesh = jittered(box(n, n, n), 0.1)
    setup = Setup(mesh)
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.frame("fibres", axes=np.asarray(turning(theta)))
    setup.assign("ply", cells=np.arange(mesh.n_cells), frame="fibres")
    held(setup, mesh)
    sigma = np.zeros((3, 3))
    sigma[0, 0] = s
    uniform_stress(setup, mesh, sigma, n)
    structure = setup.build()
    u = dj.analysis.static_analysis(structure).displacement
    R = np.asarray(turning(theta)).T
    expected = strain_of(sigma, R)
    assert abs(expected[0, 1]) > 0.1 * abs(expected[0, 0])                       # the shear of the coupling
    strain = np.asarray(structure.stress_state(u).point_strain[0])
    assert np.abs(strain - expected).max() < 1e-11 * np.abs(expected).max()
    c, sn = np.cos(theta), np.sin(theta)
    jones = c ** 4 / COMPOSITE["Ex"] + (1.0 / COMPOSITE["G_xy"] - 2.0 * COMPOSITE["nu_xy"] / COMPOSITE["Ex"]) * \
        sn ** 2 * c ** 2 + sn ** 4 / COMPOSITE["Ey"]
    assert abs(expected[0, 0] / s - jones) < 1e-14 * jones
    assert np.abs(strain[..., 0, 0] / s - jones).max() < 1e-12 * jones
    material = np.asarray(structure.stress_state(u, frame="material").point_stress[0])
    assert np.abs(material - R.T @ sigma @ R).max() < 1e-11 * s


# ------------------------------------------------------------------------------------------- Lekhnitskii's tube
def lekhnitskii(material=COMPOSITE, a=INNER, b=OUTER, p=P):
    """The tube a <= r <= b of a cylindrically anisotropic material (x_m radial, y_m tangential, z_m axial) in plane
    strain under the pressure p on its bore: r -> (sigma_r, sigma_t), and k. With S' the compliance of the plane
    reduced by eps_z = 0 (S'_ij = S_ij - S_iz S_jz / S_zz, i, j in r, theta), the stress function of Lekhnitskii gives
    sigma_r = A r^(k-1) + B r^(-k-1), sigma_t = d(r sigma_r) / dr = k (A r^(k-1) - B r^(-k-1)), k^2 = S'_rr / S'_tt,
    A and B from sigma_r(a) = -p and sigma_r(b) = 0 (a system 2 x 2)."""
    S = compliance(**material)
    reduced = S[:2, :2] - np.outer(S[:2, 2], S[:2, 2]) / S[2, 2]
    k = np.sqrt(reduced[0, 0] / reduced[1, 1])
    A, B = np.linalg.solve([[a ** (k - 1), a ** (-k - 1)], [b ** (k - 1), b ** (-k - 1)]], [-p, 0.0])
    return (lambda r: (A * r ** (k - 1) + B * r ** (-k - 1), k * (A * r ** (k - 1) - B * r ** (-k - 1)))), k, \
        reduced


def test_the_closed_form_of_the_tube_is_in_equilibrium_compatible_and_lame_at_the_isotropic_limit():
    """The oracle of `lekhnitskii`, checked here: its boundary values (sigma_r(a) = -p, sigma_r(b) = 0, to 1e-14);
    its equilibrium d sigma_r / dr + (sigma_r - sigma_t) / r = 0 and its compatibility eps_r = d(r eps_t) / dr (eps =
    S' sigma, eps_t = u / r, eps_r = du / dr) by central differences of step 1e-5 on 50 radii, to 1e-8 of p (measured
    3.7e-10 and 2.5e-12); at the isotropic limit (k = 1) Lame's stresses p a^2 / (b^2 - a^2) (1 -+ b^2 / r^2), to
    1e-13 of p (measured 4.4e-16)."""
    exact, k, reduced = lekhnitskii()
    assert 0.1 < k < 0.5                                                  # strongly anisotropic: k = 0.296
    assert abs(exact(INNER)[0] + P) < 1e-14 and abs(exact(OUTER)[0]) < 1e-14
    r, h = np.linspace(INNER, OUTER, 50)[1:-1], 1e-5
    s_r, s_t = exact(r)
    d_r = (exact(r + h)[0] - exact(r - h)[0]) / (2.0 * h)
    assert np.abs(d_r + (s_r - s_t) / r).max() < 1e-8 * P
    strain = lambda r: reduced @ np.stack(exact(r))                       # [2, n]: eps_r, eps_t
    rotated = lambda r: r * strain(r)[1]
    assert np.abs(strain(r)[0] - (rotated(r + h) - rotated(r - h)) / (2.0 * h)).max() < 1e-8 * P
    E, nu = 70.0, 0.3
    lame, k, _ = lekhnitskii(isotropic_limit(E, nu))
    assert abs(k - 1.0) < 1e-15
    A = P * INNER ** 2 / (OUTER ** 2 - INNER ** 2)
    s_r, s_t = lame(r)
    assert np.abs(s_r - A * (1 - OUTER ** 2 / r ** 2)).max() < 1e-13 * P
    assert np.abs(s_t - A * (1 + OUTER ** 2 / r ** 2)).max() < 1e-13 * P


def annulus(nr, nt):
    """The quarter annulus INNER <= r <= OUTER, 0 <= theta <= pi / 2 in z = 0, nr x nt quad8 whose middle nodes lie on
    the arcs (the polar map of a quadratic rectangle of (r, theta)); node sets ``inner``, ``outer``, ``start`` (y = 0),
    ``end`` (x = 0)."""
    polar = rectangle(nr, nt, OUTER - INNER, np.pi / 2, origin=(INNER, 0.0)).with_degree(2)
    r, theta = polar.nodes[:, 0], polar.nodes[:, 1]
    names = {"x0": "inner", "x1": "outer", "y0": "start", "y1": "end"}
    return Mesh(np.stack([r * np.cos(theta), r * np.sin(theta), 0.0 * r], axis=1), polar.cells,
                {names[key]: value for key, value in polar.node_sets.items()})


def tube_model(kind, n, material=COMPOSITE, frame=True):
    """The tube of `lekhnitskii` under P on its bore, ``kind``: ``"plane_strain"`` (a quarter annulus of n x 2n quad8,
    its two planes of symmetry), ``"axisymmetric"`` (a meridian of n x 1 quad8 in (r, z), z held at both ends: the
    plane strain of a cylinder) or ``"solid"`` (a quarter tube of n x 2n x 1 hex20, z held at both ends, the planes of
    symmetry); the material in a cylindrical frame (``frame``), else in the global axes. The mesh and the
    structure."""
    if kind == "plane_strain":
        mesh = annulus(n, 2 * n)
    elif kind == "axisymmetric":
        mesh = rectangle(n, 1, OUTER - INNER, 0.25, origin=(INNER, 0.0)).with_degree(2)
    else:
        mesh = tube(n, 2 * n, 1, INNER, OUTER, 0.25, degree=2)
    setup = Setup(mesh)
    if kind != "solid":
        setup.elements("tube", formulation=kind)
    setup.material("wound", law=ORTHO, **material)
    if frame:
        setup.frame("revolution", shape="cylindrical", **({"axis": "z"} if kind == "solid" else {}))
    setup.assign("wound", cells=np.arange(mesh.n_cells), frame="revolution" if frame else None)
    if kind == "axisymmetric":
        setup.displacement("ends", nodes=["y0", "y1"], y=0.0)
        setup.pressure("bore", facets="x0", p=P)
    else:
        setup.displacement("start", nodes="start", y=0.0)
        setup.displacement("end", nodes="end", x=0.0)
        if kind == "solid":
            setup.displacement("ends", nodes=["z0", "z1"], z=0.0)
        setup.pressure("bore", facets="inner", p=P)
    return mesh, setup.build()


def polar_error(kind, n, material=COMPOSITE):
    """The errors of `tube_model` against `lekhnitskii`, over P: the largest of sigma_r and sigma_t at the points, the
    stresses of the global axes turned to the polar axes of each point (in axisymmetry, the components r and the hoop
    one); the largest shear sigma_rt at the points (zero in the closed form); the largest error of the radial
    displacement at the nodes, u = r eps_t, over its largest value."""
    mesh, structure = tube_model(kind, n, material)
    exact, _, reduced = lekhnitskii(material)
    u = np.asarray(dj.analysis.static_analysis(structure).displacement)
    state = structure.stress_state(u)
    worst, shear = 0.0, 0.0
    for ref, conn, sigma in zip(structure.topology.references, structure.topology.connectivities,
                                state.point_stress):
        x = np.einsum("qa,cad->cqd", ref.N, mesh.nodes[conn])
        sigma = np.asarray(sigma)
        if kind == "axisymmetric":
            r, s_r, s_t, s_rt = x[..., 0], sigma[..., 0, 0], sigma[..., 2, 2], sigma[..., 0, 2]
        else:
            r = np.hypot(x[..., 0], x[..., 1])
            e_r = np.stack([x[..., 0] / r, x[..., 1] / r, 0.0 * r], -1)
            e_t = np.stack([-x[..., 1] / r, x[..., 0] / r, 0.0 * r], -1)
            s_r, s_t, s_rt = (np.einsum("cqi,cqij,cqj->cq", a, sigma, b) for a, b in ((e_r, e_r), (e_t, e_t),
                                                                                    (e_r, e_t)))
        want_r, want_t = exact(r)
        worst = max(worst, np.abs(s_r - want_r).max(), np.abs(s_t - want_t).max())
        shear = max(shear, np.abs(s_rt).max())
    X = mesh.nodes
    if kind == "axisymmetric":
        r, u_r = X[:, 0], u[:, 0]
    else:
        r = np.hypot(X[:, 0], X[:, 1])
        u_r = (u[:, 0] * X[:, 0] + u[:, 1] * X[:, 1]) / r
    want = r * (reduced @ np.stack(exact(r)))[1]
    return worst / P, shear / P, np.abs(u_r - want).max() / np.abs(want).max()


@pytest.mark.parametrize("kind, coarse, fine, bounds", [("plane_strain", 8, 16, (1.4e-3, 3.6e-7, 2.1e-8)),
                                                        ("axisymmetric", 8, 16, (1.4e-3, 1e-14, 1.8e-8)),
                                                        ("solid", 4, 8, (4.9e-3, 2.8e-6, 3.2e-7))])
def test_the_tube_of_a_cylindrically_anisotropic_material(kind, coarse, fine, bounds):
    """Lekhnitskii's tube (k = 0.296) in a cylindrical frame, against the closed form: the largest error of sigma_r and
    sigma_t at the points over p, the largest spurious shear sigma_rt there over p, the largest error of the radial
    displacement at the nodes. The quarter annulus of quad8 in plane strain (8 x 16 cells, then 16 x 32: measured
    4.27e-3, then 1.18e-3; sigma_rt 2.4e-6, then 3.1e-7; u_r 2.7e-7, then 1.8e-8), the meridian in axisymmetry (8 x
    1, then 16 x 1 quad8: 4.26e-3, then 1.18e-3; sigma_rt 0 exactly, the axes a permutation; u_r 2.4e-7, then
    1.5e-8) and the quarter tube of hex20 (4 x 8 x 1, then 8 x 16 x 1: 1.41e-2, then 4.27e-3; sigma_rt 1.7e-5, then
    2.4e-6; u_r 4.1e-6, then 2.7e-7, the figures of the plane strain of the same cells). The axes of the material are
    those of each point of the rule: the stresses fall as h^2 (by 3.3 to 3.6 when the cells halve, the bound 2.5) and
    the displacements as h^4 (by 15 to 16, the bound 10), the orders of the quadratic cells, the plane and 3D figures
    those of the axisymmetry, where the axes are exact. With the axes of the centre of each cell (before the review of
    the task) the 8 x 16 annulus erred by 4.36e-2 on the stresses, 9.1e-3 on sigma_rt and 2.1e-3 on u_r (O(h^2) on the
    displacements). The bound of each fine mesh: its figure plus some 15 %."""
    coarse, fine = polar_error(kind, coarse), polar_error(kind, fine)
    assert fine[0] < coarse[0] / 2.5 and fine[2] < coarse[2] / 10.0, (coarse, fine)
    assert all(e < b for e, b in zip(fine, bounds)), (fine, bounds)


@pytest.mark.parametrize("kind", ["plane_strain", "axisymmetric", "solid"])
def test_a_frame_changes_nothing_at_the_isotropic_limit(kind):
    """The tube of an orthotropic material at its isotropic limit (E = 70, nu = 0.3, G = E / (2 (1 + nu))) in its
    cylindrical frame gives the displacements of the same tube in the global axes, to 1e-10 of the largest (measured
    1.4e-14, 4.3e-15 and 6.8e-14): the frame turns an isotropic tensor into itself (in axisymmetry, without a frame
    the law is refused: there the reference is the isotropic law)."""
    material = isotropic_limit(70.0, 0.3)
    turned = dj.analysis.static_analysis(tube_model(kind, 2, material)[1]).displacement
    if kind == "axisymmetric":
        mesh = rectangle(2, 1, OUTER - INNER, 0.25, origin=(INNER, 0.0)).with_degree(2)
        setup = Setup(mesh)
        setup.elements("tube", formulation=kind)
        setup.material("wound", E=70.0, nu=0.3)
        setup.displacement("ends", nodes=["y0", "y1"], y=0.0)
        setup.pressure("bore", facets="x0", p=P)
        plain = setup.build()
    else:
        plain = tube_model(kind, 2, material, frame=False)[1]
    u = dj.analysis.static_analysis(plain).displacement
    assert np.abs(np.asarray(turned) - np.asarray(u)).max() < 1e-10 * np.abs(u).max()


# ---------------------------------------------------------------------------------------------- the derivatives
def cantilever(n=6):
    """A beam of the composite 3 x 0.5 x 0.5 (n x 2 x 2 hex8) clamped at x = 0 under a total force along z at x = 3,
    its fibres in the frame ``"fibres"`` turned about z (`turning`, 0.5 rad declared): the structure, and its
    deflection, the mean of u_z at the tip, a function of the angle."""
    mesh = box(n, 2, 2, 3.0, 0.5, 0.5)
    setup = Setup(mesh)
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.frame("fibres", axes=np.asarray(turning(0.5)))
    setup.assign("ply", cells=np.arange(mesh.n_cells), frame="fibres")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-0.01, total=True)
    structure = setup.build()
    tip = mesh.node_sets["x1"]
    return structure, lambda a: dj.analysis.static_analysis(structure, {"fibres.axes": turning(a)}).displacement[
        tip, 2].mean()


def test_the_derivative_with_respect_to_the_angle_of_the_fibres_and_vmap():
    """The deflection of the cantilever (`cantilever`) against the angle of its fibres: ``jax.grad`` equals the
    central differences of step 1e-4 to 1e-7 relative (measured 1.2e-8), and ``jax.jvp`` equals it to 1e-12
    (measured 8.4e-15); ``jax.vmap`` over 8 angles equals the loop to 1e-12 of the largest (measured 1.9e-13: the
    batched assembly and solve are not the operations of one case, their round-off times the condition of K of a
    slender beam); the deflection at the declared angle is that of the structure without values (the named value
    ``"fibres.axes"``)."""
    structure, deflection = cantilever()
    a, h = 0.5, 1e-4
    grad = float(jax.grad(deflection)(a))
    fd = (float(deflection(a + h)) - float(deflection(a - h))) / (2.0 * h)
    assert abs(grad - fd) < 1e-7 * abs(fd)
    assert abs(float(jax.jvp(deflection, (a,), (1.0,))[1]) - grad) < 1e-12 * abs(grad)
    angles = jnp.linspace(0.0, np.pi / 2, 8)
    swept = jax.vmap(deflection)(angles)
    loop = np.array([float(deflection(x)) for x in angles])
    assert np.abs(np.asarray(swept) - loop).max() <= 1e-12 * np.abs(loop).max()
    tip = structure.mesh.node_sets["x1"]
    assert float(dj.analysis.static_analysis(structure).displacement[tip, 2].mean()) == float(deflection(0.5))


def test_the_derivative_with_respect_to_the_origin_of_a_cylindrical_frame():
    """A plate 1 x 1 x 0.25 (4 x 4 x 1 hex8) of the composite in a cylindrical frame about z through (-0.5, -0.3, 0)
    (the points of the cells fixed, the frame moves), clamped at x = 0 and pulled along x: the gradient of the mean u_x
    of the free end with respect to ``"hoop.origin"`` equals the central differences of step 1e-5 to 1e-7 relative
    (measured 8.9e-11 and 6.7e-10), and its component along the axis is zero (exactly: a move along the axis does not
    change the radial direction)."""
    mesh = box(4, 4, 1, 1.0, 1.0, 0.25)
    setup = Setup(mesh)
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.frame("hoop", shape="cylindrical", origin=(-0.5, -0.3, 0.0), axis=(0.0, 0.0, 1.0))
    setup.assign("ply", cells=np.arange(mesh.n_cells), frame="hoop")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("pull", nodes="x1", x=0.1, total=True)
    structure = setup.build()
    end = mesh.node_sets["x1"]
    stretch = lambda o: dj.analysis.static_analysis(structure, {"hoop.origin": o}).displacement[end, 0].mean()
    origin, h = jnp.array([-0.5, -0.3, 0.0]), 1e-5
    grad = np.asarray(jax.grad(stretch)(origin))
    for i in range(2):
        e = h * np.eye(3)[i]
        fd = (float(stretch(origin + e)) - float(stretch(origin - e))) / (2.0 * h)
        assert abs(grad[i] - fd) < 1e-7 * abs(fd), (i, grad[i], fd)
    assert grad[2] == 0.0

def test_a_cell_on_the_axis_and_out_of_the_frame_keeps_the_derivatives_finite():
    """A plate 3 x 3 x 1 (hex8) about the z axis, one material in one block: its middle cell without frame, the 8
    others in a cylindrical frame about z whose origin is a point of the rule of the middle cell (to the bit). The axes
    of the frame are computed on its own cells only (`Structure._frames`): computed on every cell of the block and then
    selected, the middle one gave NaN, and the gradient NaN (measured before the fix). The gradient of the mean u_x
    of the free end with respect to ``"hoop.origin"`` equals the central differences of step 1e-5 to 1e-7 relative
    (measured 6.9e-10 and 2.3e-9), and with respect to the nodes (``with_nodes``, a shear growing along z) to 1e-6
    (step 1e-6, measured 3.3e-8)."""
    mesh = box(3, 3, 1, 3.0, 3.0, 0.5, origin=(-1.5, -1.5, 0.0))
    setup = Setup(mesh)
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.frame("hoop", shape="cylindrical", axis="z")
    setup.assign("ply", cells=[c for c in range(mesh.n_cells) if c != 4], frame="hoop", name="wound")
    setup.assign("ply", cells=[4], name="core")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("pull", nodes="x1", x=0.1, y=0.05, total=True)
    structure = setup.build()
    point = np.asarray(structure.frame_points[0][4, 0])
    origin, end = jnp.array([point[0], point[1], 0.0]), mesh.node_sets["x1"]
    stretch = lambda o: dj.analysis.static_analysis(structure, {"hoop.origin": o}).displacement[end, 0].mean()
    grad, h = np.asarray(jax.grad(stretch)(origin)), 1e-5
    for i in range(2):
        e = h * np.eye(3)[i]
        fd = (float(stretch(origin + e)) - float(stretch(origin - e))) / (2.0 * h)
        assert abs(grad[i] - fd) < 1e-7 * abs(fd), (i, grad[i], fd)
    X = jnp.asarray(mesh.nodes)
    shear = jnp.stack([X[:, 0] * X[:, 2], 0.5 * X[:, 1] * X[:, 2], 0.0 * X[:, 0]], axis=1)
    moved = lambda t: dj.analysis.static_analysis(structure.with_nodes(X + t * shear),
                                                  {"hoop.origin": origin}).displacement[end, 0].mean()
    t, h = 0.1, 1e-6
    grad = float(jax.grad(moved)(t))
    fd = (float(moved(t + h)) - float(moved(t - h))) / (2.0 * h)
    assert abs(grad - fd) < 1e-6 * abs(fd)



def test_the_derivative_with_respect_to_the_nodes_of_a_cylindrical_model():
    """The quarter tube of hex8 (2 x 4 x 1) of the composite in a cylindrical frame, under the pressure on its bore:
    `Structure.with_nodes` recomputes the points of the rule of the cells (`Structure.frame_points`), so that the axes
    of their material follow the nodes. On a mesh twisted about the axis (each node turned by 0.1 (r - a)) its points
    and K are those of a build on that mesh, to 1e-14 and 1e-13 of the largest (measured 0 and 0); the derivative of
    the mean radial displacement of the bore with respect to the twist (``jax.grad`` through ``with_nodes``) equals the
    central differences of step 1e-6 to 1e-6 relative (measured 7.4e-8), and holding the points
    (``jax.lax.stop_gradient``) changes it by 15 % (the bound: 5 %): the turn of the axes of the cells is in the
    derivative."""
    def built(mesh):
        setup = Setup(mesh)
        setup.material("wound", law=ORTHO, **COMPOSITE)
        setup.frame("revolution", shape="cylindrical", axis="z")
        setup.assign("wound", cells=np.arange(mesh.n_cells), frame="revolution")
        setup.displacement("start", nodes="start", y=0.0)
        setup.displacement("end", nodes="end", x=0.0)
        setup.displacement("ends", nodes=["z0", "z1"], z=0.0)
        setup.pressure("bore", facets="inner", p=P)
        return setup.build()

    mesh = tube(2, 4, 1, INNER, OUTER, 0.25)
    structure = built(mesh)
    X = jnp.asarray(mesh.nodes)
    twist = jnp.stack([-X[:, 1], X[:, 0], 0.0 * X[:, 0]], axis=1) * (jnp.hypot(X[:, 0], X[:, 1]) - INNER)[:, None]
    moved = np.asarray(X + 0.1 * twist)
    again = built(Mesh(moved, mesh.cells, mesh.node_sets))
    shaped = structure.with_nodes(moved)
    assert np.abs(np.asarray(shaped.frame_points[0]) - np.asarray(again.frame_points[0])).max() < 1e-14 * OUTER
    K, K_again = dense(shaped.stiffness()), dense(again.stiffness())
    assert np.abs(K - K_again).max() < 1e-13 * np.abs(K_again).max()
    bore = mesh.node_sets["inner"]

    def opening(t, held=False):
        moved = structure.with_nodes(X + t * twist)
        if held:
            moved.frame_points = tuple(jax.lax.stop_gradient(x) for x in moved.frame_points)
        return jnp.mean(jnp.hypot(*dj.analysis.static_analysis(moved).displacement[bore, :2].T))

    t, h = 0.1, 1e-6
    grad = float(jax.grad(opening)(t))
    fd = (float(opening(t + h)) - float(opening(t - h))) / (2.0 * h)
    assert abs(grad - fd) < 1e-6 * abs(fd)
    assert abs(float(jax.grad(opening)(t, True)) - grad) > 0.05 * abs(grad)


# -------------------------------------------------------------------------------------------------- the refusals
def test_what_the_frames_of_the_materials_refuse():
    """At the line of ``assign``: a frame that is no name, a frame on a law the same in every axis. At the build: a
    frame not declared (the close names), a material declared again isotropic, axes per node, a frame that a support
    names too (accepted, its values refused: given or traced), a cylindrical frame off the axis of revolution in
    axisymmetry (not one on it to the round-off, 1e-12 of the mesh), a point of the rule of a cell on the axis of a
    cylindrical frame. On given values (not traced): axes not orthonormal, left-handed or of parallel rows, a zero axis,
    an origin that puts a point on the axis; a path of the axes; the axes in a reduced model (frozen there);
    ``stress_state(frame=)`` of another word. Each message checked."""
    mesh = box(2, 2, 1)
    cells = np.arange(mesh.n_cells)
    base = Setup(mesh)
    base.material("ply", law=ORTHO, rho=1.0, **COMPOSITE)                  # rho: the mass of the reduction
    base.material("steel", E=1.0, nu=0.3)
    base.frame("fibres", axes=np.eye(3))
    with raises(TypeError, "assign 'ply@cells': frame= is the name of a frame, setup.frame(name, axes=...), got 'int'"):
        base.copy().assign("ply", cells=cells, frame=3)
    with raises(ValueError, "assign 'steel@cells': frame='fibres' gives the axes of an anisotropic material (the laws "
                            "['orthotropic_elastic']), and the material 'steel' has the law 'isotropic_elastic', the "
                            "same in every axis: leave frame= out"):
        base.copy().assign("steel", cells=cells, frame="fibres")
    setup = base.copy()
    setup.assign("ply", cells=cells, frame="fibre")
    with raises(ValueError, "assign 'ply@cells': frame='fibre' is not declared as a frame: setup.frame('fibre', "
                            "axes=...); close names: 'fibres'"):
        setup.build()
    setup = base.copy()
    setup.assign("ply", cells=cells, frame="fibres")
    setup.material("ply", E=1.0, nu=0.3)
    with raises(ValueError, "assign 'ply@cells': frame='fibres' gives the axes of an anisotropic material"):
        setup.build()
    setup = base.copy()
    setup.frame("normals", axes=np.broadcast_to(np.eye(3), (mesh.n_nodes, 3, 3)))
    setup.assign("ply", cells=cells, frame="normals")
    with raises(ValueError, "assign 'ply@cells': the frame 'normals' has axes per node, and the axes of a material are "
                            "those of its cells: give the frame one set of axes [d, d]"):
        setup.build()
    setup = base.copy()
    setup.assign("ply", cells=cells, frame="fibres")
    setup.displacement("slide", nodes="x0", x=0.0, frame="fibres")
    shared = setup.build()
    assert "fibres.axes" not in shared.values
    why = ("stiffness: 'fibres.axes' is no named value of this structure: the frame 'fibres' gives the axes of the "
           "material of the assignments ['ply@cells'] and those of the components of the nodes of displacement "
           "'slide', which are numbers of the build (their relations, their directions): its axes are the numbers of "
           "its declaration, not a value given or traced (the material would turn, and not the supports); to sweep the "
           "axes of the material, give its assignments a frame of their own, setup.frame('fibres_material', ...) with "
           "the same numbers")
    with raises(ValueError, why):
        shared.stiffness({"fibres.axes": np.eye(3)})
    with raises(ValueError, why):                                                    # traced: refused as well
        jax.jit(lambda axes: shared.stiffness({"fibres.axes": axes}).values)(jnp.eye(3))
    plane = Setup(rectangle(2, 1, origin=(1.0, 0.0)))
    plane.elements("ring", formulation="axisymmetric")
    plane.material("ply", law=ORTHO, **COMPOSITE)
    plane.frame("hoop", shape="cylindrical", origin=(0.5, 0.0))
    plane.assign("ply", cells=[0, 1], frame="hoop")
    with raises(ValueError, "assign 'ply@cells': the cylindrical frame 'hoop' in an axisymmetric model has its origin "
                            "at x = 0.5, and its axis is the axis of revolution, x = 0 (x the radius): leave origin= "
                            "out"):
        plane.build()
    plane.frame("hoop", shape="cylindrical", origin=(1e-12, 0.0))     # on the axis to the round-off: accepted
    assert plane.build().topology.material_frames[0].keys == ()
    setup = base.copy()
    corner = 0.25 - 0.25 / np.sqrt(3.0)                                          # a point of the rule of cell 0
    setup.frame("hoop", shape="cylindrical", origin=(corner, corner, 0.0), axis="z")
    setup.assign("ply", cells=cells, frame="hoop")
    with raises(ValueError, "frame 'hoop' of the assignments ['ply@cells']: 1 of its cells have a point of their rule "
                            "on its axis (within 1e-06 of the size of the mesh), where the radial direction of the "
                            "material does not exist, e.g. cells [0], the nearest point that of cell 0, at"):
        setup.build()
    setup = base.copy()
    setup.frame("hoop", shape="cylindrical", origin=(-1.0, 0.0, 0.0), axis="z")
    setup.assign("ply", cells=[0, 1], frame="fibres", name="flat")
    setup.assign("ply", cells=[2, 3], frame="hoop", name="wound")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("pull", nodes="x1", x=1.0, total=True)
    structure = setup.build()
    for axes, why in ((2.0 * np.eye(3), "its axes are not orthonormal, |A A^T - I| = 3 (at most 1e-10)"),
                      (np.diag([1.0, 1.0, -1.0]), "its axes are left-handed (their determinant is -1)"),
                      (np.array([[1.0, 0, 0], [1.0, 0, 0], [0, 0, 1.0]]), "its axes are not orthonormal")):
        with raises(ValueError, f"stiffness: the value 'fibres.axes': {why}"):
            structure.stiffness({"fibres.axes": axes})
    with raises(ValueError, "stiffness: the value 'hoop.axis' is a nonzero vector, got [0.0, 0.0, 0.0]"):
        structure.stiffness({"hoop.axis": np.zeros(3)})
    point = np.asarray(structure.frame_points[0][3, 0])                         # a point of cell 3, of the frame
    with raises(ValueError, "stiffness: the frame 'hoop' with the values ['hoop.origin']: 1 of its cells have a point "
                            "of their rule on its axis"):
        structure.stiffness({"hoop.origin": np.array([point[0], point[1], 0.0])})
    path = {"fibres.axes": jnp.stack([jnp.eye(3)] * 2)}
    with raises(ValueError, "the axes of the frame 'fibres' are those of a material, they enter K, the same at every "
                            "increment"):
        dj.analysis.static_analysis(structure, path=path)
    from helpers import reduction
    reduced = reduction(structure)
    with raises(ValueError, "'fibres.axes' is a value of the frame 'fibres', which enters K, M or C: frozen in the "
                            "reduced model"):
        dj.analysis.static_analysis(reduced, {"fibres.axes": np.eye(3)})
    with raises(ValueError, "stress_state: frame= is None (the global axes) or 'material'"):
        structure.stress_state(jnp.zeros((mesh.n_nodes, 3)), frame="global")


def test_one_cylindrical_frame_serves_the_material_and_the_supports():
    """The quarter tube of hex8 (2 x 4 x 1) of the composite under the pressure on its bore: one cylindrical frame
    gives the axes of its material and the components of the supports of its two planes of symmetry (tangential
    displacement zero), and the build takes it (no named value of the frame: its numbers). Its displacements are those
    of two frames of the same numbers, one for the material and one for the supports, bit for bit (measured 0), and
    those of the global supports of the planes (y = 0 on one, x = 0 on the other) to 1e-12 of the largest (measured
    0)."""
    mesh = tube(2, 4, 1, INNER, OUTER, 0.25)

    def solved(material, supports):
        setup = Setup(mesh)
        setup.material("wound", law=ORTHO, **COMPOSITE)
        for name in {material, supports} - {None}:
            setup.frame(name, shape="cylindrical", axis="z")
        setup.assign("wound", cells=np.arange(mesh.n_cells), frame=material)
        if supports is None:
            setup.displacement("start", nodes="start", y=0.0)
            setup.displacement("end", nodes="end", x=0.0)
        else:
            setup.displacement("symmetry", nodes=["start", "end"], y=0.0, frame=supports)
        setup.displacement("ends", nodes=["z0", "z1"], z=0.0)
        setup.pressure("bore", facets="inner", p=P)
        structure = setup.build()
        return structure, np.asarray(dj.analysis.static_analysis(structure).displacement)

    shared, u = solved("revolution", "revolution")
    assert not any(key.startswith("revolution.") for key in shared.values)
    _, v = solved("revolution", "planes")                                   # two frames of the same numbers
    _, w = solved("revolution", None)
    assert np.array_equal(u, v)
    assert np.abs(u - w).max() < 1e-12 * np.abs(w).max(), np.abs(u - w).max() / np.abs(w).max()


# ------------------------------------------------------------------------------------- the mapping, the pickles
def test_the_mapping_and_the_pickles_round_trip_two_frames():
    """One damped material in two directions (a rectangular frame and a cylindrical one, two assignments, MD8: the
    damping in the material): ``to_mapping`` writes ``"frame"`` on the assignments that have one (only them), the
    damping in the values of the material; through JSON ``from_mapping`` gives the same mapping and K identical to the
    bit; the structure and the setup pickle and give the same K and stresses (bit for bit)."""
    mesh = box(2, 2, 1)
    setup = Setup(mesh)
    setup.material("ply", law=ORTHO, **COMPOSITE, damping_stiffness=1e-6)
    setup.frame("fibres", axes=np.asarray(turning(np.radians(30.0))))
    setup.frame("hoop", shape="cylindrical", origin=(-1.0, 0.0, 0.0), axis="z")
    setup.assign("ply", cells=[0, 1], frame="fibres", name="flat")
    setup.assign("ply", cells=[2], frame="hoop", name="wound")
    setup.assign("ply", cells=[3], name="plain")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("pull", nodes="x1", x=1.0, total=True)
    mapping = setup.to_mapping()
    assert mapping["schema"] == SCHEMA
    bodies = {b["name"]: b for b in mapping["declarations"]}
    assert bodies["flat"]["frame"] == "fibres" and bodies["wound"]["frame"] == "hoop" and "frame" not in bodies["plain"]
    assert bodies["ply"]["values"]["damping_stiffness"] == 1e-6 and bodies["wound"]["values"] == {}
    back = Setup.from_mapping(json.loads(json.dumps(mapping)), mesh)
    assert back.to_mapping() == mapping
    structure, again = setup.build(), back.build()
    assert sorted(k for k in structure.values if k.split(".")[0] in ("fibres", "hoop")) == \
        ["fibres.axes", "hoop.axis", "hoop.origin"]
    assert np.array_equal(dense(structure.stiffness()), dense(again.stiffness()))
    u = dj.analysis.static_analysis(structure).displacement
    pickled = pickle.loads(pickle.dumps(structure))
    assert np.array_equal(dense(pickled.stiffness()), dense(structure.stiffness()))
    assert np.array_equal(np.asarray(pickled.stress_state(u, frame="material").stress),
                          np.asarray(structure.stress_state(u, frame="material").stress))
    assert np.array_equal(dense(pickle.loads(pickle.dumps(setup)).build().stiffness()), dense(structure.stiffness()))


# ------------------------------------------------------------------------------------------------------ the GPU
@pytest.mark.gpu
def test_the_tube_in_3d_on_the_gpu():
    """The quarter tube of hex20 (4 x 8 x 1, 573 free dofs) of the composite in its cylindrical frame (`tube_model`),
    on the GPU and on the CPU: the displacements and the stresses at the points in the axes of the material, a function
    of the axis of the frame, 1e-8 of the largest of each (measured 1.0e-12 and 1.1e-11, the axes at the points). First
    call, its compilation included, and second: 4.0 s and 0.049 s on the CPU, 4.9 s and 0.047 s on the GPU (V100S, the
    machine shared: a load of 15 on 40 cores, the GPU idle)."""
    from devices import gpu_equals_cpu
    _, structure = tube_model("solid", 4)

    def solve(axis):
        values = {"revolution.axis": axis}
        u = dj.analysis.static_analysis(structure, values).displacement
        sigma = structure.stress_state(u, values, frame="material").point_stress[0]
        return [x / jnp.abs(x).max() for x in (u, sigma)]

    gpu_equals_cpu(solve, jnp.array([0.0, 0.0, 1.0]), rtol=0.0, atol=1e-8)
