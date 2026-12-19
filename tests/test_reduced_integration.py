"""The reduced integration of hex20 and quad8: ``Setup.elements(..., integration="reduced")`` (step R of the plan of
the app ``docs/plans/2026-11-22-elements-et-degre.md``).

A block in reduced integration has two rules: the reduced one (hex20 2 x 2 x 2, quad8 2 x 2) for the stiffness, the
energy, the internal forces, the lifting, the hoop terms and the stresses; the full one for the mass, the volumes of
the gravity and ``cell_volume``. What is checked, and against what:

* the patch test (a linear field on a distorted mesh: K u vanishes at the interior nodes) of hex20 with straight
  edges and of quad8 with curved edges, in plane and in axisymmetry; its limit, a hex20 with curved edges (the
  error goes with the square of the curvature, exact at the full rule: an independent sum of int grad N_a dV);
* the spectrum of free blocks: exactly the 6 rigid modes for 2 x 2 x 2 reduced hex20, more for a cell alone and for
  a column of single cells (the screws of the bracket), which a support at its base does not remove;
* a coarse cantilever closer to Timoshenko's deflection in reduced (3D and plane stress);
* the mass, ``cell_volume`` and the gravity equal bit for bit to those of full integration, and a block in full
  integration unchanged bit for bit beside a reduced one; the stresses at the reduced points;
* the declaration (normalized, written, read back), its refusals, the INFO of the simplices, the log of the build,
  the Jacobians at the two rules, the notes of the Abaqus reader;
* ``jax.vmap`` and ``jax.grad`` (values and coordinates) against loops and central finite differences;
* the compiled programs shared by two builds (one reference element per type and rule).
"""
import json
import logging
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from bracket import bracket
from dyna_jax.elements import reference_element, solid
from dyna_jax.elements.reference import gauss_legendre
from dyna_jax.model import Assembly, Mesh, Part, PartDefinition, ProductTree, Setup, Zone
from dyna_jax.model import structure as _structure
from helpers import directional_fd, relative_error

UNIT = {"E": 1.0, "nu": 0.25}


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def built(mesh, integration, formulation=None, material=UNIT, **parameters):
    """The structure of ``mesh``: one material, every cell in one elements declaration of this integration."""
    setup = Setup(mesh)
    setup.material("unit", **material)
    setup.elements("all", formulation=formulation, integration=integration, **parameters)
    return setup.build()


def moved(mesh, amplitude, seed, planar=False):
    """``mesh`` with its interior nodes moved at random by ``amplitude`` (in the unit cube or square)."""
    nodes = mesh.nodes.copy()
    columns = slice(0, 2) if planar else slice(0, 3)
    inside = np.flatnonzero(np.all((nodes[:, columns] > 1e-9) & (nodes[:, columns] < 1 - 1e-9), axis=1))
    shift = np.random.default_rng(seed).uniform(-1, 1, (inside.size, 2 if planar else 3))
    nodes[inside, columns] += amplitude * shift
    return Mesh(nodes, mesh.cells, mesh.node_sets)


def interior_forces(structure, u, inside):
    """The largest force of K u at the nodes ``inside`` over the largest one."""
    d = u.shape[1]
    forces = np.asarray(structure.stiffness() @ jnp.asarray(u.reshape(-1))).reshape(-1, d)
    return np.abs(forces[inside]).max() / np.abs(forces).max()


def zero_modes(structure) -> int:
    """The number of zero eigenvalues of the stiffness on its free dofs (dense, to 1e-9 of the largest)."""
    w = np.linalg.eigvalsh(structure.stiffness().to_scipy().toarray())
    return int((np.abs(w) < 1e-9 * np.abs(w).max()).sum())


# ------------------------------------------------------------------------------------------- patch tests
def test_the_patch_test_of_reduced_hex20_with_straight_edges_and_its_limit_on_curved_ones():
    """A linear displacement on 3 x 3 x 3 hex20 whose interior corners are moved (straight edges, the middles in the
    middle of the edges: the trilinear geometry of `with_degree(2)`): K u vanishes at the interior nodes in reduced
    integration as in full. With curved edges (every interior node moved), the 2 x 2 x 2 rule no longer integrates
    the forces of a linear field exactly: the residual goes with the square of the distortion (measured 3.2e-3,
    8.1e-4, 2.0e-4 at 0.02, 0.01, 0.005), while the full rule stays exact; an independent NumPy sum of int grad N_a
    dV over the cells of an interior node vanishes from the order 3 on, not at 2."""
    straight = moved(box(3, 3, 3), 0.05, 4).with_degree(2)
    inside = np.all((straight.nodes > 1e-9) & (straight.nodes < 1 - 1e-9), axis=1)
    u = straight.nodes @ np.random.default_rng(4).standard_normal((3, 3)).T
    for integration in ("full", "reduced"):
        assert interior_forces(built(straight, integration), u, inside) < 1e-12, integration
    residuals = []
    for amplitude in (0.02, 0.01):
        curved = moved(box(3, 3, 3).with_degree(2), amplitude, 4)
        u = curved.nodes @ np.random.default_rng(5).standard_normal((3, 3)).T
        assert interior_forces(built(curved, "full"), u, inside) < 1e-12
        residuals.append(interior_forces(built(curved, "reduced"), u, inside))
    assert 1e-4 < residuals[1] < residuals[0] < 1e-2
    assert residuals[0] / residuals[1] == pytest.approx(4.0, rel=0.1)          # the square of the curvature
    ref = reference_element("hex20")
    for order, exact in ((2, False), (3, True), (4, True)):
        points, weights = gauss_legendre(order, 3)
        total, scale = np.zeros((curved.n_nodes, 3)), 0.0
        dN = ref.shape_gradients(points)
        for conn in curved.cells["hex20"]:
            J = np.einsum("ai,qaj->qij", curved.nodes[conn], dN)
            grad = np.einsum("qaj,qji->qai", dN, np.linalg.inv(J))
            terms = np.einsum("qai,q->ai", grad, weights * np.linalg.det(J))
            np.add.at(total, conn, terms)
            scale = max(scale, np.abs(terms).max())
        gap = np.abs(total[inside]).max() / scale            # measured 1.7e-3 at the order 2, 2e-15 from 3 on
        assert (gap < 1e-12) == exact and (exact or gap > 1e-6), (order, gap)


@pytest.mark.parametrize("formulation", ["plane_strain", "plane_stress"])
@pytest.mark.parametrize("straight", [True, False])
def test_the_patch_test_of_reduced_quad8_in_plane(formulation, straight):
    """A linear displacement on 3 x 3 distorted quad8, straight or curved edges: K u vanishes at the interior nodes
    in reduced integration (the 2 x 2 rule is exact for it in 2D, curved edges included)."""
    linear = rectangle(3, 3)
    mesh = moved(linear, 0.25 / 3, 1, planar=True).with_degree(2) if straight else \
        moved(linear.with_degree(2), 0.1 / 3, 1, planar=True)
    inside = np.all((mesh.nodes[:, :2] > 1e-9) & (mesh.nodes[:, :2] < 1 - 1e-9), axis=1)
    u = mesh.nodes[:, :2] @ np.random.default_rng(1).standard_normal((2, 2)).T + [0.3, -0.2]
    assert interior_forces(built(mesh, "reduced", formulation), u, inside) < 1e-12


def test_the_axisymmetric_patch_test_of_reduced_quad8():
    """u_r = a r, u_z = b z + d on distorted quad8 touching the axis (constant strains, eps_tt = a, the hoop terms
    at the reduced points): K u vanishes at the interior nodes and at those on the axis."""
    mesh = moved(rectangle(3, 3), 0.25 / 3, 2, planar=True).with_degree(2)
    r, z = mesh.nodes[:, 0], mesh.nodes[:, 1]
    checked = np.all((mesh.nodes[:, :2] > 1e-9) & (mesh.nodes[:, :2] < 1 - 1e-9), axis=1) | \
        ((r == 0.0) & (z > 1e-9) & (z < 1 - 1e-9))
    u = np.stack([0.3 * r, -0.2 * z + 0.1], axis=1)
    structure = built(mesh, "reduced", "axisymmetric")
    assert structure.topology.references[0].n_points == 4 and structure.radii[0].shape[1] == 4
    assert interior_forces(structure, u, checked) < 1e-12


# ------------------------------------------------------------------------------------------- spurious modes
@pytest.mark.slow
def test_the_free_spectrum_of_reduced_hex20_and_quad8_and_the_warning_of_the_build(caplog):
    """Zero eigenvalues of K of free blocks: 2 x 2 x 2 reduced hex20 have exactly the 6 rigid modes (as 2 x 2 x 1,
    3 x 3 x 1, 3 x 2 x 1, a layer of one cell, and 2 x 1 x 2, 2 x 1 x 4, a wall of one cell); a hex20 alone has 12,
    a row of two 9, of three 10; a column 1 x 1 x n of single cells keeps n + 1 spurious modes (n = 2, 4); the full
    rule none. A quad8 alone has 4 (3 rigid), a row of quad8 3. The build warns of the cells that have another cell
    across a facet in fewer than two of their directions (none of them in 2D): exactly where the spurious modes
    are, naming them."""
    warned = lambda: [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    for counts, full, reduced in [((2, 2, 2), 6, 6), ((2, 2, 1), 6, 6), ((3, 3, 1), 6, 6), ((3, 2, 1), 6, 6),
                                  ((2, 1, 2), 6, 6), ((2, 1, 4), 6, 6), ((1, 1, 1), 6, 12), ((2, 1, 1), 6, 9),
                                  ((3, 1, 1), 6, 10), ((1, 1, 2), 6, 9), ((1, 1, 4), 6, 11)]:
        mesh = box(*counts, *counts).with_degree(2)
        assert zero_modes(built(mesh, "full")) == full, counts
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dyna_jax.model.structure"):
            assert zero_modes(built(mesh, "reduced")) == reduced, counts
        alone = int(np.prod(counts)) if reduced > 6 else 0
        assert warned() == ([f"elements 'all': {alone} hex20 cells in reduced integration have another cell across a "
                             "facet in fewer than two of their three directions (a cell alone, a row or a column one "
                             f"cell across), e.g. cells {list(range(min(alone, 5)))}: the reduced rule leaves them "
                             "spurious zero-energy modes (a singular stiffness, zero frequencies); keep the full rule "
                             "on them, setup.elements(name, cells=..., integration='full')"] if alone else []), counts
    for counts, reduced in [((1, 1), 4), ((2, 1), 3), ((4, 1), 3), ((2, 2), 3)]:
        mesh = rectangle(*counts, *counts).with_degree(2)
        assert zero_modes(built(mesh, "full", "plane_strain")) == 3
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dyna_jax.model.structure"):
            assert zero_modes(built(mesh, "reduced", "plane_strain")) == reduced, counts
        assert len(warned()) == (reduced > 3) and all("in none of their two directions" in m for m in warned())


def test_a_column_of_single_reduced_cells_keeps_spurious_modes_under_a_support():
    """The screws of the bracket are columns 1 x 1 x n of hex20: clamped at their base, n zero eigenvalues remain in
    reduced integration (a singular stiffness), none in full; a column 2 x 2 x n has none. Hence the notebook 10
    reduces the plate only (`test_the_bracket_warns_of_its_screws_in_reduced_integration`)."""
    for counts, reduced in [((1, 1, 1), 1), ((1, 1, 2), 2), ((1, 1, 4), 4), ((2, 2, 4), 0)]:
        mesh = box(*counts, *counts).with_degree(2)
        modes = []
        for integration in ("full", "reduced"):
            setup = Setup(mesh)
            setup.material("unit", **UNIT)
            setup.elements("column", integration=integration)
            setup.displacement("base", nodes="z0", x=0.0, y=0.0, z=0.0)
            modes.append(zero_modes(setup.build()))
        assert modes == [0, reduced], counts


# ------------------------------------------------------------------------------------------- accuracy
def test_a_coarse_cantilever_in_bending_is_closer_to_the_beam_theory_in_reduced():
    """Tip load on a cantilever L / h = 10 of 4 x 2 x 2 hex20 (3D) and of 4 x 2 quad8 (plane stress, L / h = 10):
    the reduced rule, softer, is closer to Timoshenko's deflection (measured 0.965 -> 0.984 in 3D, 0.984 -> 0.993 in
    plane stress), and stays below it."""
    E, nu, P, L, h = 210e3, 0.3, 1.0, 10.0, 1.0
    G = E / (2 * (1 + nu))
    timoshenko = P * L ** 3 / (3 * E * h ** 4 / 12) + P * L / (5 / 6 * G * h * h)
    ratios = []
    for integration in ("full", "reduced"):
        mesh = box(4, 2, 2, L, h, h).with_degree(2)
        setup = Setup(mesh)
        setup.material("steel", E=E, nu=nu)
        setup.elements("beam", integration=integration)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        setup.force("tip", nodes="x1", z=-P, total=True)
        u = dj.analysis.static_analysis(setup.build()).displacement
        ratios.append(-float(u[mesh.node_sets["x1"], 2].mean()) / timoshenko)
    assert 0.96 < ratios[0] < 0.97 < 0.98 < ratios[1] < 1.0
    L, H, T = 1.0, 0.1, 0.02
    timoshenko = P * L ** 3 / (3 * E * T * H ** 3 / 12) + P * L / (5 / 6 * G * T * H)
    planar = []
    for integration in ("full", "reduced"):
        mesh = rectangle(4, 2, L, H).with_degree(2)
        setup = Setup(mesh)
        setup.material("steel", E=E, nu=nu)
        setup.elements("beam", formulation="plane_stress", integration=integration, thickness=T)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
        setup.force("tip", nodes="x1", y=-P, total=True)
        u = dj.analysis.static_analysis(setup.build()).displacement
        planar.append(-float(u[mesh.node_sets["x1"], 1].mean()) / timoshenko)
    assert 0.98 < planar[0] < 0.99 < planar[1] < 1.0


# ------------------------------------------------------------------------------------------- the two rules
@pytest.fixture(scope="module")
def bracket_models():
    """The bracket of notebook 10 (`meshes/bracket.py`, 160 hex20), its plate in an elements declaration in full and
    in reduced integration (the same blocks), the screws in full by default: the mesh, the two structures and the
    setup of the full one."""
    mesh = bracket()
    tree = ProductTree(Assembly("bracket", [Part("plate", zone=Zone(elements="PLATE"), material="alu")] +
                                [Part(f"screw_{k}", "M8", zone=Zone(elements=f"SCREW_{k}")) for k in range(1, 5)]),
                       definitions={"M8": PartDefinition("M8", material="steel")})
    models = {}
    for integration in ("full", "reduced"):
        setup = Setup(mesh, tree)
        setup.material("alu", E=70e3, nu=0.33, rho=2.7e-9)
        setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
        setup.elements("plate", cells="bracket/plate", integration=integration)
        setup.displacement("clamp", nodes="BASE", x=0.0, y=0.0, z=0.0)
        setup.pressure("joint", facets="FACE_JOINT", p=2.0)
        setup.force("screws", nodes="SCREW_HEADS", z=-500.0, total=True)
        setup.gravity("weight", z=-9810.0)
        models[integration] = setup.build()
        if integration == "full":
            full_setup = setup
    return mesh, models, full_setup


def test_the_mass_the_volumes_and_the_gravity_keep_the_full_rule_bit_for_bit(bracket_models):
    """Reduced plate against full plate: the plate's stiffness rule has 8 points, its full dV 27 (the screws one rule,
    ``full_dV`` None); M, ``cell_volume`` and the load of the gravity alone are identical bit for bit, and they
    follow the nodes alike (`with_nodes`); the stiffness differs, and the element matrices of the screws (a block in
    full integration beside the reduced one) are identical bit for bit."""
    mesh, models, _ = bracket_models
    full, reduced = models["full"], models["reduced"]
    plate, screws = reduced.topology.references
    assert (plate.n_points, screws.n_points) == (8, 27)
    assert reduced.geometry[0][0].shape == (144, 8, 20, 3) and reduced.full_dV[0].shape == (144, 27)
    assert reduced.full_dV[1] is None and full.full_dV == (None, None)
    assert reduced.topology.full_references == full.topology.references == full.topology.full_references
    gravity = {"joint.p": 0.0, "screws.z": 0.0}
    for a, b in [(full.mass().values, reduced.mass().values), (full.cell_volume, reduced.cell_volume),
                 (full.load(gravity), reduced.load(gravity))]:
        np.testing.assert_array_equal(np.asarray(b), np.asarray(a))
    assert not np.array_equal(np.asarray(full.stiffness().values), np.asarray(reduced.stiffness().values))
    params = full._params(None, "stiffness")
    np.testing.assert_array_equal(np.asarray(reduced._element_stiffness(params)[1]),
                                  np.asarray(full._element_stiffness(params)[1]))
    nodes = jnp.asarray(mesh.nodes) * jnp.array([1.1, 1.0, 0.9])
    np.testing.assert_array_equal(np.asarray(reduced.with_nodes(nodes).cell_volume),
                                  np.asarray(full.with_nodes(nodes).cell_volume))
    assert float(reduced.with_nodes(nodes).cell_volume.sum()) == pytest.approx(
        0.99 * float(full.cell_volume.sum()), rel=1e-13)
    assert any(leaf is reduced.full_dV[0] for leaf in jax.tree_util.tree_leaves(reduced))     # a leaf: traced
    again = jax.tree_util.tree_unflatten(*reversed(jax.tree_util.tree_flatten(reduced)))
    np.testing.assert_array_equal(np.asarray(again.mass().values), np.asarray(reduced.mass().values))


def test_the_bracket_warns_of_its_screws_in_reduced_integration(bracket_models, caplog):
    """Every cell of the bracket reduced: the build warns of the 16 cells of the screws (columns one cell across, 4
    cells each), whose spurious modes make the stiffness singular (the factorization refuses it); the plate alone
    reduced (12 x 6 x 2 cells, the model of notebook 10) warns of nothing."""
    mesh, _, setup = bracket_models
    setup = setup.copy()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dyna_jax.model.structure"):
        setup.elements("plate", cells="bracket", integration="reduced")
        everything = setup.build()
    screws = np.concatenate([mesh.element_sets[f"SCREW_{k}"] for k in range(1, 5)])
    message, = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert message.startswith(f"elements 'plate': 16 hex20 cells in reduced integration have another cell across a "
                              f"facet in fewer than two of their three directions (a cell alone, a row or a column "
                              f"one cell across), e.g. cells {np.sort(screws)[:5].tolist()}")
    with pytest.raises(Exception, match="singular"):       # the result read: the host callback raises in time
        np.asarray(dj.linalg.factorize(everything.stiffness()).solve(everything.load()))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dyna_jax.model.structure"):
        setup.elements("plate", cells="bracket/plate", integration="reduced")
        setup.build()
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_the_stresses_the_energy_and_the_lifting_use_the_reduced_rule():
    """On 2 x 2 x 2 reduced hex20 with a linear field imposed on the boundary (by lifting): the solution is the
    linear field; the stresses are given at the 8 points of the reduced rule, constant and exact, and at the nodes;
    the Hessian of the strain energy is the stiffness."""
    mesh = moved(box(2, 2, 2), 0.05, 3).with_degree(2)
    A = np.array([[1e-3, 2e-4, 0.0], [0.0, -5e-4, 1e-4], [3e-4, 0.0, 2e-3]])
    exact = mesh.nodes @ A.T
    boundary = np.flatnonzero(np.any((mesh.nodes < 1e-9) | (mesh.nodes > 1 - 1e-9), axis=1))
    setup = Setup(mesh)
    setup.material("unit", E=1000.0, nu=0.3)
    setup.elements("all", integration="reduced")
    field = np.zeros((mesh.n_nodes, 3))
    field[boundary] = exact[boundary]
    setup.displacement("skin", nodes=boundary, x=field[:, 0], y=field[:, 1], z=field[:, 2])
    structure = setup.build()
    u = np.asarray(dj.analysis.static_analysis(structure).displacement)
    assert np.abs(u - exact).max() < 1e-13
    state = structure.stress_state(u)
    assert state.point_stress[0].shape == (8, 8, 3, 3)
    eps = 0.5 * (A + A.T)
    lam, mu = 1000.0 * 0.3 / (1.3 * 0.4), 1000.0 / 2.6
    sigma = lam * np.trace(eps) * np.eye(3) + 2 * mu * eps
    np.testing.assert_allclose(np.asarray(state.point_stress[0]), np.broadcast_to(sigma, (8, 8, 3, 3)), atol=1e-12)
    np.testing.assert_allclose(np.asarray(state.stress), np.broadcast_to(sigma, (mesh.n_nodes, 3, 3)), atol=1e-12)
    free = built(mesh, "reduced")
    expand = free.dofmap.expand
    H = jax.hessian(lambda u_f: free.strain_energy(expand(u_f).reshape(-1, 3)))(jnp.zeros(free.dofmap.n_free))
    np.testing.assert_allclose(np.asarray(H), free.stiffness().to_scipy().toarray(), atol=1e-13)


# ------------------------------------------------------------------------------------------- the declaration
def test_the_integration_is_normalized_written_and_read_back():
    """None is "full", written by `to_mapping` (an elements declaration always carries its formulation and its
    integration); "reduced" goes through JSON; a 3D model without elements line is in full integration; the log of
    the build counts the cells in reduced integration."""
    mesh = box(2, 2, 2).with_degree(2)
    setup = Setup(mesh)
    setup.material("unit", **UNIT)
    setup.elements("all")
    assert setup.to_mapping()["declarations"][1] == {"kind": "elements", "name": "all", "formulation": "solid",
                                                       "integration": "full", "values": {}}
    assert "elements 'all' (formulation='solid', integration='full')" in repr(setup)
    setup.elements("all", integration="reduced")
    mapping = json.loads(json.dumps(setup.to_mapping()))
    assert mapping["declarations"][1]["integration"] == "reduced"
    again = Setup.from_mapping(mapping, mesh)
    assert again.build().topology.references[0].n_points == 8
    default = Setup(mesh)
    default.material("unit", **UNIT)
    assert default.build().topology.references[0].n_points == 27


def test_reduced_integration_is_refused_where_it_has_no_rule(caplog):
    """Refused: an unknown value, hex8 and quad4 (with or beside hex20), a declaration of simplices only. Said at INFO
    level: the simplices of a declaration with hex20 keep their one rule. The log of the build."""
    hexes = box(2, 1, 1, 2.0, 1.0, 1.0)
    setup = Setup(hexes)
    with raises(ValueError, "elements 'all': integration= is one of ('full', 'reduced', 'bbar') (None: 'full'), "
                            "got 'half'"):
        setup.elements("all", integration="half")
    with raises(ValueError, "elements 'all': integration='reduced' on ['hex8'] cells, whose reduced rule (one point) "
                            "has spurious zero-energy modes that dyna_jax does not stabilize"):
        setup.elements("all", integration="reduced")
    with raises(ValueError, "elements 'all': integration='reduced' on ['quad4'] cells"):
        Setup(rectangle(2, 2)).elements("all", formulation="plane_strain", integration="reduced")
    with raises(ValueError, "elements 'all': integration='reduced' on ['tet10'] cells, which have one quadrature "
                            "rule; the reduced rule is that of the hex20 (2x2x2) and the quad8 (2x2)"):
        Setup(box(1, 1, 1, cell_type="tet4").with_degree(2)).elements("all", integration="reduced")
    # hex8 beside hex20 (apart: no edge shared), and hex20 beside tet10
    apart = lambda a, b: Mesh(np.vstack([a.nodes, b.nodes + [3.0, 0.0, 0.0]]),
                              {**a.cells, **{t: c + a.n_nodes for t, c in b.cells.items()}})
    with raises(ValueError, "elements 'all': integration='reduced' on ['hex8'] cells"):
        Setup(apart(box(1, 1, 1).with_degree(2), box(1, 1, 1))).elements("all", integration="reduced")
    mixed = apart(box(1, 1, 1).with_degree(2), box(1, 1, 1, cell_type="tet4").with_degree(2))
    setup = Setup(mixed)
    setup.material("unit", **UNIT)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        setup.elements("all", integration="reduced")
        structure = setup.build()
    assert ("elements 'all': its 6 tet10 cells keep their one quadrature rule (14 points); integration='reduced' is "
            "that of its hex20 and quad8 cells") in caplog.text
    assert "7 cells (1 hex20, 6 tet10, 1 in reduced integration); 1 material;" in caplog.text
    assert [ref.n_points for ref in structure.topology.references] == [8, 14]
    assert structure.full_dV[1] is None and structure.full_dV[0].shape == (1, 27)
    planar = rectangle(2, 1, 2.0, 1.0, tri_from_x=1.0).with_degree(2)
    setup = Setup(planar)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.elements("all", formulation="plane_stress", integration="reduced")
    assert "its 2 tri6 cells keep their one quadrature rule (7 points)" in caplog.text


def test_the_jacobians_are_checked_at_the_two_rules():
    """A hex20 whose middles 9 and 18 are moved: its Jacobian is positive at the 27 points of the full rule (the
    smallest 0.137) and negative at a point of the reduced rule (-0.027): built in full, refused in reduced with
    the cell named."""
    nodes = reference_element("hex20").nodes.copy()
    nodes[9] += [0.8, 1.5, 0.5]
    nodes[18] += [1.5, 0.8, -0.8]
    assert solid.jacobian_determinants(reference_element("hex20"), nodes[None]).min() > 0.1
    assert solid.jacobian_determinants(reference_element("hex20", order=2), nodes[None]).min() < -0.02
    cell = Mesh(np.vstack([nodes, [[5.0, 5.0, 5.0]]]), {"hex20": np.arange(20)[None]})
    for integration in ("full", "reduced"):
        setup = Setup(cell)
        setup.material("unit", **UNIT)
        setup.elements("cell", integration=integration)
        if integration == "full":
            setup.build()
            continue
        with raises(ValueError, "1 hex20 cells in reduced integration have a non-positive Jacobian at a point of the "
                                "reduced rule (8 points), positive at those of the full rule, e.g. cells [0]: too "
                                "distorted for the reduced rule; keep integration='full' on them"):
            setup.build()


def test_the_abaqus_reduced_types_point_to_the_reduced_integration():
    """The notes of C3D20R, CPE8R, CPS8R, CAX8R and their hybrid variants say integration="reduced"; no other type
    (C3D8R, CPE4R: hex8 and quad4, refused in reduced; S8R: a shell) does."""
    from dyna_jax.exchange._abaqus import _FORMULATION, ELEMENT_NOTES
    reduced = sorted(t for t, note in ELEMENT_NOTES.items() if 'integration="reduced" in Setup.elements' in note)
    assert reduced == ["C3D20R", "C3D20RH", "CAX8R", "CAX8RH", "CPE8R", "CPE8RH", "CPS8R"]
    assert ELEMENT_NOTES["CPE8R"].startswith(_FORMULATION + '; plane strain: declare formulation="plane_strain" '
                                             "in Setup.elements")


# ------------------------------------------------------------------------------------------- JAX
@pytest.mark.slow
def test_vmap_and_grad_through_a_reduced_block():
    """A cantilever of 4 x 2 x 2 reduced hex20 (a rectangular section): `jax.vmap` of the static analysis over E
    equals the loop; the derivative of the tip deflection with respect to E (exactly -w / E), to rho of the first
    frequency (exactly -f / (2 rho)) and to the coordinates (`with_nodes`, both rules) agree with central finite
    differences."""
    mesh = box(4, 2, 2, 4.0, 1.0, 0.6).with_degree(2)              # distinct bending modes
    setup = Setup(mesh)
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.elements("beam", integration="reduced")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1.0, total=True)
    structure = setup.build()
    tip = mesh.node_sets["x1"]
    static = dj.analysis.static_analysis

    def deflection(values, s=structure):
        return static(s, values).displacement[tip, 2].mean()

    moduli = jnp.array([150e3, 210e3, 280e3])
    mapped = jax.vmap(lambda E: deflection({"steel.E": E}))(moduli)
    np.testing.assert_allclose(np.asarray(mapped), [float(deflection({"steel.E": E})) for E in moduli], rtol=1e-10)
    w, dw = jax.value_and_grad(lambda E: deflection({"steel.E": E}))(210e3)
    assert float(dw) * 210e3 == pytest.approx(-float(w), rel=1e-10)

    def f1(values, s=structure):
        return dj.analysis.modal_analysis(s.stiffness(values), s.mass(values), 1).frequencies[0]

    f, df = jax.value_and_grad(lambda rho: f1({"steel.rho": rho}))(7.85e-9)
    assert float(df) * 7.85e-9 == pytest.approx(-0.5 * float(f), rel=1e-8)
    nodes = jnp.asarray(mesh.nodes)
    shape = lambda x: deflection(None, structure.with_nodes(x)) + 1e-3 * f1(None, structure.with_nodes(x))
    direction = np.random.default_rng(0).standard_normal(nodes.shape) * (mesh.nodes[:, :1] > 0)
    exact = float(jnp.vdot(jax.grad(shape)(nodes), direction))
    assert relative_error(exact, directional_fd(shape, nodes, direction, 1e-5)) < 1e-6


def test_two_builds_share_the_reference_elements_and_compile_nothing_again():
    """The reference elements are one per (type, rule) for every build: a second build of a model in reduced
    integration (a gravity and a pressure: the nodal volumes and the area vectors) compiles neither its geometry,
    nor its full dV, nor its loads, nor its stresses again."""
    from dyna_jax.model import stress
    mesh = box(2, 2, 2).with_degree(2)
    setup = Setup(mesh)
    setup.material("unit", E=1.0, nu=0.25, rho=1.0)
    setup.elements("all", integration="reduced")
    setup.displacement("base", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.gravity("weight", z=-1.0)
    setup.pressure("top", facets="z1", p=1.0)
    programs = (solid._block_geometry, _structure._full_weights, _structure._nodal_volumes, _structure._area_vectors,
                stress._points, stress._to_nodes)
    first = setup.build()
    u = jnp.asarray(mesh.nodes) * 1e-3
    first.stress_state(u)
    sizes = [p._cache_size() for p in programs]
    second = setup.build()
    second.stress_state(u)
    assert [p._cache_size() for p in programs] == sizes
    assert all(a is b for a, b in zip(first.topology.references + first.topology.full_references,
                                      second.topology.references + second.topology.full_references))
    assert _structure._reference("hex20", 2) is first.topology.references[0]
