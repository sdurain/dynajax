"""The rotational dofs (task T04.3, decision ``docs/decisions/2026-12-11-rotational-dofs.md``): nodes of 6 dofs (x, y,
z, rx, ry, rz), the rotational stiffness of the springs and the inertia of the point masses, moments, imposed rotations
and angular velocities, the results, `Select`, the scene and its double arrows.

The references are independent of the library: the closed forms of the torsion oscillator (omega^2 = k / J, two discs
on a shaft omega^2 = k (1/J1 + 1/J2), theta = M / k, theta(t) = theta0 cos(omega t) and omega0 / omega sin(omega t));
the elementary matrices of hytwin_solver (``springs3d``, PyTorch, ``tests/data/hytwin_rotational_reference.npz``
written by ``oracle/export_rotational_reference.py``); the same hex8 model without rotations (the block of its
translations); the critical step of the lumped model by ``scipy.linalg.eigh``. The test that a model without rotations
does not change was run against ``main`` extracted by ``git archive`` (hex8 with the three schemes, tet10 with
contact, quad4 plane strain and axisymmetric: K, M, lumped M, loads, static, modal and transient results equal bit for
bit; recorded in the decision): here its guards, the numbering and the pattern of a solid model."""
import re
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from dyna_jax.analysis import _explicit
from dyna_jax.assembly import COMPONENTS, Assembler, DofMap
from dyna_jax.doe import Select, run
from dyna_jax.elements import discrete
from dyna_jax.exchange import read_scene, write_scene
from dyna_jax.model import Mesh, Setup
from dyna_jax.view._look import ANNOTATION_COLORS, _look
from dyna_jax.view._staging import _View
from devices import gpu_equals_cpu
from helpers import STEEL

DATA = Path(__file__).parent / "data" / "hytwin_rotational_reference.npz"
HELD = dict(x=0.0, y=0.0, z=0.0)                    # the translations held: only the rotations are left


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def dense(A):
    return np.asarray(A.todense())


def discs(J=(0.01, 0.03), k=4.0e4, ground=1.0e5, held=("ry", "rz")):
    """Two discs A, B of inertias ``J`` about x (cells 0, 1) joined by a shaft of torsion stiffness ``k`` (cell 2), A
    tied to the ground by ``ground`` (cell 3; None: free), translations and the rotations ``held`` held, rx free."""
    mesh = Mesh(np.array([[0.0, 0, 0], [1.0, 0, 0]]),
                {"mass": [[0], [1]], "spring": [[0, 1]], "spring1": [[0]]} if ground else
                {"mass": [[0], [1]], "spring": [[0, 1]]},
                node_sets={"A": [0], "B": [1]},
                element_sets={"DISCS": [0, 1], "SHAFT": [2], **({"GROUND": [3]} if ground else {})})
    setup = Setup(mesh)
    setup.elements("shaft", cells="SHAFT", formulation="spring", rx=k)
    if ground:
        setup.elements("ground", cells="GROUND", formulation="spring", rx=ground)
    inertia = [*J, *([0.0] * (mesh.n_cells - 2))]               # one value per cell of the mesh
    setup.elements("discs", cells="DISCS", formulation="point_mass", mass=2.0, inertia_x=inertia)
    setup.displacement("hold", nodes=["A", "B"], **HELD, **{c: 0.0 for c in held})
    return setup


def oscillator(J=0.01, k=4.0e4):
    """A disc of inertia J on a spring to the ground of stiffness k (node 0, rx free): one rotational dof."""
    mesh = Mesh(np.array([[0.0, 0, 0]]), {"mass": [[0]], "spring1": [[0]]}, element_sets={"M": [0], "G": [1]})
    setup = Setup(mesh)
    setup.elements("ground", cells="G", formulation="spring", rx=k)
    setup.elements("disc", cells="M", formulation="point_mass", inertia_x=J)
    setup.displacement("hold", nodes=[0], **HELD, ry=0.0, rz=0.0)
    return setup


# ------------------------------------------------------------------------------------ 1: nothing changes
def test_a_model_without_rotations_keeps_its_numbering_and_its_pattern():
    """A hex8 model keeps 3 dofs per node (``dimension`` 3, the numbering 3 node + c, components x, y, z), its lumped
    masses [n_nodes, 3] are the repeated mass of each node (their sum is rho V, 1e-13: measured 4e-16), and the
    assembler built with ``components`` of all the dofs is the one built without (the same arrays, bit for bit); the
    comparison with ``main`` of K, M, loads, static, modal and transient results (hex8, tet10 with contact, quad4
    plane strain, axisymmetric) was bit for bit (decision)."""
    mesh = box(3, 2, 2, 3.0, 1.0, 1.0)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("fix", nodes="x0", **HELD)
    structure = setup.build()
    dofmap = structure.dofmap
    assert (dofmap.dofs_per_node, dofmap.dimension, dofmap.n_dofs) == (3, 3, 3 * mesh.n_nodes)
    assert list(COMPONENTS) == ["x", "y", "z", "rx", "ry", "rz"]
    lumped = np.asarray(structure._lumped(structure._params(None, "test")))
    assert lumped.shape == (mesh.n_nodes, 3) and np.all(lumped == lumped[:, :1])
    assert abs(lumped[:, 0].sum() - STEEL["rho"] * 3.0) <= 1e-13 * STEEL["rho"] * 3.0
    blocks = list(mesh.cells.values())
    plain = Assembler.build(blocks, dofmap)
    same = Assembler.build(blocks, dofmap, [(0, 1, 2)] * len(blocks))
    for a, b in ((plain.gather, same.gather), (plain.slots, same.slots), (plain.pattern.rows, same.pattern.rows),
                 (plain.pattern.cols, same.pattern.cols)):
        np.testing.assert_array_equal(a, b)
    with raises(ValueError, "components must be letters among 'xyz'"):
        DofMap.build(4, [([0], ("rx",))])
    with raises(ValueError, "dofs_per_node must be 2 (planar cells), 3 (solids) or 6"):
        DofMap.build(4, dofs_per_node=4)


def test_the_numbering_of_six_dofs_and_its_components():
    """``DofMap.build(n, fixed, dofs_per_node=6)``: 6 node + c, ``fixed`` of letters ("xyz", as before) or of names
    (("x", "rz")), ``free_dofs(nodes, "rx")`` by name, ``dimension`` 3, ``expand`` / ``restrict`` on [n_nodes, 6]
    (exact)."""
    dofmap = DofMap.build(3, [([0], "xyz"), ([1], ("x", "rz"))], dofs_per_node=6)
    assert (dofmap.dofs_per_node, dofmap.dimension, dofmap.n_dofs, dofmap.n_free) == (6, 3, 18, 18 - 3 - 2)
    assert dofmap.fixed.reshape(3, 6).tolist() == [[1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 1], [0] * 6]
    assert dofmap.free_dofs([2], "rx").tolist() == [int(dofmap.index[6 * 2 + 3])]
    with raises(ValueError, "some of these dofs are fixed"):
        dofmap.free_dofs([1], "rz")
    u = jnp.arange(float(dofmap.n_free))
    field = dofmap.expand(u)
    assert field.shape == (3, 6)
    np.testing.assert_array_equal(dofmap.restrict(field), u)
    with raises(ValueError, "components must be names among"):
        DofMap.build(3, [([0], ("w",))], dofs_per_node=6)


# ------------------------------------------------------------------------------------ 2: the torsion oscillator
def test_the_torsion_oscillators_vibrate_at_the_closed_forms():
    """Two discs on a shaft and the ground (J = 0.01 and 0.03, k = 4e4, kg = 1e5, 2 free dofs): the lowest eigenvalue of
    `modal_analysis` is that of the 2 x 2 matrix [[k + kg, -k], [-k, k]] / J (NumPy by hand) to 1e-12 (measured 1e-16);
    two free discs on the shaft alone (no ground, ``scipy.linalg.eigh``): the eigenvalues are 0 and k (1/J1 + 1/J2) to
    1e-12 of it (measured 2e-16); a disc alone on the ground: k / J to 1e-12 (the one dof of K and M, measured 0).
    The lumped mass is the same diagonal (the inertia on the rotation, none on the translations, which are held)."""
    J, k, kg = (0.01, 0.03), 4.0e4, 1.0e5
    structure = discs(J, k, kg).build()
    assert structure.dofmap.dofs_per_node == 6 and structure.dofmap.n_free == 2
    A = np.diag(1 / np.sqrt(J)) @ np.array([[k + kg, -k], [-k, k]]) @ np.diag(1 / np.sqrt(J))
    lam = np.linalg.eigvalsh(A)
    modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 1)
    assert abs(float(modes.eigenvalues[0]) - lam[0]) <= 1e-12 * lam[0]
    np.testing.assert_allclose(dense(structure.mass(lumped=True)), dense(structure.mass()), rtol=0, atol=0)
    free = discs(J, k, None, held=("ry", "rz")).build()
    values = scipy.linalg.eigh(dense(free.stiffness()), dense(free.mass()), eigvals_only=True)
    omega2 = k * (1 / J[0] + 1 / J[1])
    assert abs(values[1] - omega2) <= 1e-12 * omega2 and abs(values[0]) <= 1e-12 * omega2
    one = oscillator(0.01, 4.0e4).build()
    assert one.dofmap.n_free == 1
    ratio = float(one.stiffness().todense()[0, 0] / one.mass().todense()[0, 0])
    assert abs(ratio - 4.0e4 / 0.01) <= 1e-12 * ratio


def test_a_rotation_has_no_translation_mass_and_a_node_without_rotations_has_none():
    """The lumped masses of a model with rotations are [n_nodes, 6]: the translations the mass of the node, the
    rotations the inertias (exact); a node that no element turns has no rotation (absent: no unknown)."""
    setup = discs((0.01, 0.03), 4.0e4, 1.0e5)
    structure = setup.build()
    lumped = np.asarray(structure._lumped(structure._params(None, "test")))
    np.testing.assert_array_equal(lumped, [[2.0, 2.0, 2.0, 0.01, 0.0, 0.0], [2.0, 2.0, 2.0, 0.03, 0.0, 0.0]])
    mesh = Mesh(np.array([[0.0, 0, 0], [1.0, 0, 0]]), {"spring": [[0, 1]], "mass": [[0], [1]]},
                element_sets={"S": [0], "M": [1, 2]})
    mixed = Setup(mesh)
    mixed.elements("s", cells="S", formulation="spring", x=1.0, y=1.0, z=1.0, rx=2.0)
    mixed.elements("m", cells=[1], formulation="point_mass", mass=1.0)
    mixed.elements("m2", cells=[2], formulation="point_mass", mass=1.0, inertia_x=0.5)
    mixed.displacement("h", nodes=[0], **HELD, rx=0.0, ry=0.0, rz=0.0)
    mixed.displacement("h2", nodes=[1], ry=0.0, rz=0.0)
    built = mixed.build()
    assert built.dofmap.fixed.reshape(2, 6).tolist() == [[1] * 6, [0, 0, 0, 0, 1, 1]]   # both nodes turn (the spring)
    assert built.dofmap.n_free == 4


# ------------------------------------------------------------------------------------ 3: statics
def test_a_moment_turns_a_shaft_by_m_over_k_and_a_rotation_gives_k_theta():
    """A moment M = 10 on the end B of a shaft k = 4e4 whose end A is held in rotation: theta_B = M / k to 1e-12
    (measured 0), the reaction moment of A -M (``reactions[0, 3]``, 1e-12; measured 0) and none on the translations,
    the free rotations without reaction (zero on the nodes that are not held); an imposed rotation theta0 = 1e-3 at A
    (tied to the ground by kg = k, B on the shaft) gives the moment kg theta0 (1e-12; measured 0) and B follows A; a
    total moment is split over its nodes."""
    k, M = 4.0e4, 10.0
    setup = discs((0.01, 0.03), k, None, held=("ry", "rz"))
    setup.displacement("clamp", nodes="A", rx=0.0)
    setup.force("torque", nodes="B", rx=M)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    theta = np.asarray(result.displacement)
    assert theta.shape == (2, 6)
    assert abs(theta[1, 3] - M / k) <= 1e-12 * M / k and theta[0, 3] == 0.0
    reactions = np.asarray(result.reactions)
    assert abs(reactions[0, 3] + M) <= 1e-12 * M and reactions[1, 3] == 0.0 and not reactions[:, :3].any()
    np.testing.assert_array_equal(np.asarray(structure.load()), [M])
    shared = discs((0.01, 0.03), k, None)
    shared.displacement("clamp", nodes="A", rx=0.0)
    shared.force("total", nodes=["A", "B"], rx=M, total=True)
    again = dj.analysis.static_analysis(shared.build())
    assert abs(float(again.displacement[1, 3]) - 0.5 * M / k) <= 1e-12 * M / k      # the half goes to the held A
    imposed = discs((0.01, 0.03), k, k)
    imposed.displacement("turn", nodes="A", rx=1e-3)
    imposed_result = dj.analysis.static_analysis(imposed.build())
    assert abs(float(imposed_result.reactions[0, 3]) - 1e-3 * k) <= 1e-12 * k * 1e-3  # kg theta0
    assert abs(float(imposed_result.displacement[1, 3]) - 1e-3) <= 1e-12 * 1e-3             # B follows A: shaft at rest


# ------------------------------------------------------------------------------------ 4: hytwin_solver
def test_the_rotational_matrices_equal_those_of_hytwin_solver():
    """`elements.discrete.point_mass_matrix(m, 3, inertia)` [6, 6] and the rotational block of `spring_matrix` against
    ``springs3d.point_mass_matrices(mass, inertia=diag)`` and ``scalar_spring_matrices`` of hytwin_solver (PyTorch):
    4 masses and 5 springs, equal to 1e-14 of the largest entry (measured 0 for both)."""
    ref = np.load(DATA)
    mass = jax.vmap(lambda m, i: discrete.point_mass_matrix(m, 3, i))(jnp.asarray(ref["mass"]),
                                                                       jnp.asarray(ref["inertia"]))
    assert np.abs(mass - ref["point_mass"]).max() <= 1e-14 * np.abs(ref["point_mass"]).max()
    x = jnp.zeros((2, 3))

    def spring(k):
        return discrete.spring_matrix(x, None, jnp.zeros(3), jnp.stack([k, 0.0 * k, 0.0 * k]))[jnp.ix_(
            jnp.array([3, 9]), jnp.array([3, 9]))]

    scalar = jax.vmap(spring)(jnp.asarray(ref["k"]))
    assert np.abs(scalar - ref["scalar"]).max() <= 1e-14 * np.abs(ref["scalar"]).max()


# ------------------------------------------------------------------------------------ 5: a mixed model
def mixed(rotating=True):
    """A hex8 beam (3 x 1 x 1) whose end node 0 of the free face carries a point mass with an inertia and a rotational
    spring to the ground (``rotating``), or nothing (the same solids alone)."""
    mesh = box(3, 1, 1, 3.0, 1.0, 1.0)
    if rotating:
        mesh = mesh.with_cells("spring1", np.array([[int(mesh.node_sets["x1"][0])]]), element_set="TIE")
        mesh = mesh.with_cells("mass", np.array([[int(mesh.node_sets["x1"][0])]]), element_set="DISC")
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.assign("steel", cells=np.arange(3))
    setup.displacement("fix", nodes="x0", **HELD)
    if rotating:
        setup.elements("tie", cells="TIE", formulation="spring", rx=1.0e6, ry=2.0e6, rz=3.0e6)
        setup.elements("disc", cells="DISC", formulation="point_mass", inertia_x=0.1, inertia_y=0.2, inertia_z=0.3)
    return setup.build()


def test_a_mixed_model_has_the_stiffness_of_its_solids_and_no_coupling():
    """A hex8 beam, a node of its free face with a rotational spring (1e6, 2e6, 3e6) and an inertia (0.1, 0.2, 0.3): the
    block of K and M on the translations (the dofs of component < 3, the others dropped) equals K and M of the same beam
    alone to 1e-14 of the largest entry (measured 0: the same assembly); the pattern has the non-zeros of the solids
    plus the 3 of the rotations of the node (exact count: no rotation-translation term that nothing couples); K has the
    diagonal 1e6, 2e6, 3e6 on the rotations and M 0.1, 0.2, 0.3."""
    full, plain = mixed(True), mixed(False)
    free = np.asarray(full.dofmap.free)
    translations = free % 6 < 3
    K, K0 = dense(full.stiffness()), dense(plain.stiffness())
    M, M0 = dense(full.mass()), dense(plain.mass())
    assert np.abs(K[np.ix_(translations, translations)] - K0).max() <= 1e-14 * np.abs(K0).max()
    assert np.abs(M[np.ix_(translations, translations)] - M0).max() <= 1e-14 * np.abs(M0).max()
    assert full.stiffness().nnz == plain.stiffness().nnz + 3 and full.mass().nnz == plain.mass().nnz + 3
    np.testing.assert_array_equal(K[np.ix_(~translations, ~translations)], np.diag([1e6, 2e6, 3e6]))
    np.testing.assert_array_equal(M[np.ix_(~translations, ~translations)], np.diag([0.1, 0.2, 0.3]))
    assert not K[np.ix_(translations, ~translations)].any() and not M[np.ix_(translations, ~translations)].any()
    assert full.dofmap.n_free == plain.dofmap.n_free + 3
    stat = dj.analysis.static_analysis(full)
    assert np.asarray(stat.displacement).shape == (full.dofmap.n_nodes, 6)
    lam = dj.analysis.modal_analysis(full.stiffness(), full.mass(), 3).eigenvalues
    lam0 = dj.analysis.modal_analysis(plain.stiffness(), plain.mass(), 3).eigenvalues
    assert np.all(np.asarray(lam) > 0) and np.all(np.asarray(lam0) > 0)


def test_the_lumped_mixed_model_and_its_forces_by_the_cell_matrices():
    """The mixed beam under gravity and a transient step: the internal forces of the cell matrices and those of the
    energy are the same on the translations (1e-12 of the largest force, measured 1e-16) and zero on the rotations; the
    gravity loads no rotation (exact zero)."""
    structure = mixed(True)
    params = structure._params(None, "test")
    u = jnp.asarray(np.random.default_rng(0).normal(size=(structure.dofmap.n_nodes, 6))) * 1e-6
    by_energy = structure._internal_force(params, u)
    cells = structure._cell_matrices(params)
    by_cells = structure._internal_force(params, u, cells)
    assert np.abs(by_energy - by_cells).max() <= 1e-12 * np.abs(by_energy).max()
    assert by_energy.shape == (structure.dofmap.n_nodes, 6)


# ------------------------------------------------------------------------------------ 6: refusals
def test_the_refusals_have_their_messages():
    """Each refusal with its message: a rotation in a planar model, a rotation or a moment on a node that has none (the
    count and the nodes, the elements that give rotations), without any element that turns, a contact in a model with
    rotations, a `Select` of a rotation on a field of 3 components, the multigrid and a reduced model of a structure
    with rotations."""
    plane = box(2, 1, 1)
    solids = Setup(plane)
    solids.material("steel", **STEEL)
    solids.displacement("turn", nodes="x0", rx=0.0)
    with raises(ValueError, "displacement 'turn': rx= needs nodes with rotations, and no element of the model has any"):
        solids.build()
    quad = dj.model.Mesh(np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]), {"quad4": [[0, 1, 2, 3]]})
    planar = Setup(quad)
    with raises(ValueError, "rx= in a planar model: a planar model has no rotations"):
        planar.displacement("d", nodes=[0], rx=0.0)
    with raises(ValueError, "rz= in a planar model: a planar model has no rotations"):
        planar.force("f", nodes=[0], rz=1.0)
    with raises(ValueError, "rx= in a planar model: a planar model has no rotations"):
        planar.initial_velocity("v", nodes=[0], rx=1.0)
    two = discs((0.01, 0.03), 4.0e4, 1.0e5)
    two.force("bad", nodes="A", ry=1.0)
    bare = Setup(Mesh(np.array([[0.0, 0, 0], [1.0, 0, 0]]), {"spring": [[0, 1]], "mass": [[0], [1]]},
                      node_sets={"A": [0], "B": [1]}, element_sets={"S": [0], "M": [1, 2]}))
    bare.elements("s", cells="S", formulation="spring", x=1.0, rx=1.0)
    bare.elements("m", cells="M", formulation="point_mass", mass=1.0)
    bare.displacement("h", nodes=["A", "B"], **HELD, ry=0.0, rz=0.0)
    bare.build()                                                    # both nodes of the spring turn: fine
    lone = Mesh(np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]]),
                {"spring": [[0, 1]], "spring1": [[2]], "mass": [[0], [1], [2]]},
                node_sets={"A": [0], "B": [1], "C": [2]}, element_sets={"S": [0], "G": [1], "M": [2, 3, 4]})
    setup = Setup(lone)
    setup.elements("s", cells="S", formulation="spring", rx=1.0)
    setup.elements("g", cells="G", formulation="spring", x=1.0)
    setup.elements("m", cells="M", formulation="point_mass", mass=1.0)
    setup.force("torque", nodes=["A", "C"], rx=1.0)
    with raises(ValueError, "force 'torque': rx= on 1 of its 2 nodes that have no rotations, e.g. nodes [2]"):
        setup.build()
    moved = Setup(lone)
    moved.elements("s", cells="S", formulation="spring", rx=1.0)
    moved.elements("g", cells="G", formulation="spring", x=1.0)
    moved.elements("m", cells="M", formulation="point_mass", mass=1.0)
    moved.displacement("d", nodes="C", rx=0.0)
    with raises(ValueError, "the elements of the model that give them: ['s']"):
        moved.build()
    turned = Setup(box(2, 1, 1).with_cells("spring1", np.array([[0]]), element_set="TIE"))
    turned.material("steel", **STEEL)
    turned.assign("steel", cells=np.arange(2))
    turned.elements("tie", cells="TIE", formulation="spring", rx=1.0)
    turned.rigid("floor", point=(0.0, 0.0, -0.1), normal=(0.0, 0.0, 1.0))
    turned.contact("touch", slave="z0", master="floor")
    with raises(ValueError, "the model has rotational dofs (springs with rx=, ry=, rz=, masses with inertia_x=, "
                            "inertia_y=, inertia_z=, beams or shells) and the contacts ['touch']"):
        turned.build()
    field = np.zeros((4, 3))
    with raises(ValueError, "components=('rx',), but 'u' is a nodal field [..., n_nodes, 3] without rotations"):
        Select("u", components=("rx",))({"u": field})
    with raises(ValueError, "Select.components: distinct letters among 'xyz', a tuple of distinct names"):
        Select("u", components="rx")
    structure = oscillator().build()
    with raises(ValueError, "preconditioner='multigrid' reads the translations"):
        dj.analysis.static_analysis(structure, preconditioner="multigrid")
    with raises(ValueError, "this structure has rotational dofs"):
        dj.reduction.static_basis(structure, ["loads"])


# ------------------------------------------------------------------------------------ 7: transients
def free_oscillation(scheme, theta0=None, omega0=None, J=0.01, k=4.0e4, per_period=200, periods=10, **options):
    """The oscillator released from ``theta0`` (a start given) or thrown with ``omega0`` (its initial velocity):
    ``(t, theta, omega)`` over ``periods`` periods of ``per_period`` steps."""
    setup = oscillator(J, k)
    if omega0 is not None:
        setup.initial_velocity("spin", nodes=[0], rx=omega0)
    structure = setup.build()
    omega = np.sqrt(k / J)
    t = np.linspace(0.0, periods * 2 * np.pi / omega, periods * per_period + 1)
    start = None
    if theta0 is not None:
        field = np.zeros((1, 6))
        field[0, 3] = theta0
        start = {"displacement": field, "velocity": np.zeros((1, 6))}
    settings = dj.analysis.transient_settings(scheme=scheme, **options)
    result = dj.analysis.transient_analysis(structure, None, {"time": t}, start, settings=settings)
    return t, np.asarray(result.displacement[:, 0, 3]), omega


@pytest.mark.parametrize("scheme, options, tolerance", [("generalized-alpha", {"rho_inf": 1.0}, 2e-2),
                                                        ("central-difference", {}, 1e-2)])
def test_the_torsion_oscillator_in_time_against_the_cosine_and_the_sine(scheme, options, tolerance):
    """The disc released from theta0 = 1e-3 follows theta0 cos(omega t) over 10 periods (200 steps per period:
    generalized- alpha with rho_inf = 1 off by 2.0e-2 of theta0, central differences 1.0e-2: the phase error of the
    two schemes, (omega dt)^2 / 24 omega t and half of it; both halve by four when the step is halved, checked below
    at 400 steps), and thrown with omega0 = 2 rad/s it follows omega0 / omega sin(omega t) (the same errors, on omega0
    / omega)."""
    t, theta, omega = free_oscillation(scheme, theta0=1e-3, **options)
    assert np.abs(theta - 1e-3 * np.cos(omega * t)).max() <= tolerance * 1e-3
    t, theta, omega = free_oscillation(scheme, omega0=2.0, **options)
    assert np.abs(theta - 2.0 / omega * np.sin(omega * t)).max() <= tolerance * 2.0 / omega
    _, fine, _ = free_oscillation(scheme, theta0=1e-3, per_period=400, **options)
    error = np.abs(fine - 1e-3 * np.cos(omega * np.linspace(0.0, 10 * 2 * np.pi / omega, 4001))).max()
    assert error <= 0.3 * tolerance * 1e-3


def test_the_automatic_step_of_a_torsion_model_is_below_the_critical_step():
    """The two discs on a shaft and the ground: the automatic step of central differences is under the critical step
    2 / sqrt(lambda_max) of the lumped model (``scipy.linalg.eigh``): 0.86 of it (measured, its safety; the Weyl term of
    the springs covers the rotational ones); a rotation of a spring without inertia is refused at run time with its
    message, and held (a displacement) it runs."""
    structure = discs((0.01, 0.03), 4.0e4, 1.0e5).build()
    params = structure._params(None, "test")
    step = float(_explicit._stable_step(structure, params, lumped=True))
    critical = 2.0 / np.sqrt(scipy.linalg.eigh(dense(structure.stiffness()), dense(structure.mass(lumped=True)),
                                               eigvals_only=True)[-1])
    assert 0.3 * critical <= step <= critical
    light = Mesh(np.array([[0.0, 0, 0]]), {"mass": [[0]], "spring1": [[0]]}, element_sets={"M": [0], "G": [1]})
    massless = Setup(light)
    massless.elements("g", cells="G", formulation="spring", rx=1.0, ry=1.0)
    massless.elements("m", cells="M", formulation="point_mass", inertia_x=0.1)
    massless.displacement("h", nodes=[0], **HELD, rz=0.0)
    with pytest.raises(Exception, match="a free dof has no lumped mass"):
        dj.analysis.transient_analysis(massless.build(), None, {"time": np.linspace(0.0, 1.0, 3)},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))


# ------------------------------------------------------------------------------------ 8: batches, derivatives
def test_values_vmap_like_the_loop_and_the_derivatives_of_the_frequency():
    """``jax.vmap`` over ``"discs.inertia_x"`` equals the loop to 1e-12 (measured 0); the derivative of omega^2 = k / J
    in J is -k / J^2 and in k 1 / J, to 1e-10 (measured 1e-16); ``jax.jvp`` equals ``jax.grad`` (1e-12)."""
    structure = oscillator(0.01, 4.0e4).build()

    def omega2(values):
        K, M = structure.stiffness(values).todense(), structure.mass(values).todense()
        return (K / M)[0, 0]

    J, k = jnp.asarray(0.01), jnp.asarray(4.0e4)
    values = {"disc.inertia_x": J, "ground.rx": k}
    grads = jax.grad(omega2)(values)
    assert abs(float(grads["disc.inertia_x"]) + 4.0e4 / 0.01 ** 2) <= 1e-10 * 4.0e4 / 0.01 ** 2
    assert abs(float(grads["ground.rx"]) - 1 / 0.01) <= 1e-10 / 0.01
    _, tangent = jax.jvp(omega2, (values,), ({"disc.inertia_x": jnp.ones(()), "ground.rx": jnp.zeros(())},))
    assert abs(float(tangent) - float(grads["disc.inertia_x"])) <= 1e-12 * abs(float(tangent))
    inertias = jnp.asarray([0.01, 0.02, 0.05])
    batch = jax.vmap(lambda j: omega2({"disc.inertia_x": j}))(inertias)
    loop = jnp.stack([omega2({"disc.inertia_x": j}) for j in inertias])
    np.testing.assert_allclose(batch, loop, rtol=1e-12)
    np.testing.assert_allclose(batch, 4.0e4 / np.asarray(inertias), rtol=1e-12)


# ------------------------------------------------------------------------------------ 9: DOE and viewer
def test_select_reads_the_rotations_in_a_design_of_experiments():
    """``Select("displacement", components=("rx",))`` and ``("z", "rx")`` in `doe.run` over the inertia of a shaft in
    static: the rotation of B under a moment, M / k at every point (1e-12; measured 0), the pairs of components read in
    their order, and the mapping of the choice round-trips (a list back to a tuple); the letters "xyz" of a field of 6
    keep the three translations."""
    setup = discs((0.01, 0.03), 4.0e4, None)
    setup.displacement("clamp", nodes="A", rx=0.0)
    setup.force("torque", nodes="B", rx=10.0)
    structure = setup.build()

    def model(sample):
        result = dj.analysis.static_analysis(structure, {"discs.inertia_x": sample["J"]})
        return {"displacement": result.displacement, "reactions": result.reactions}

    out = run(model, {"J": np.array([0.01, 0.02, 0.03])}, outputs={
        "turn": Select("displacement", nodes=[1], components=("rx",)),
        "pair": Select("displacement", nodes=[1], components=("rx", "x")),
        "moment": Select("reactions", nodes=[0], components=("rx",)),
        "xyz": Select("displacement", nodes=[1], components="xyz")})
    np.testing.assert_allclose(out["turn"], 10.0 / 4.0e4, rtol=1e-12)
    assert np.asarray(out["pair"]).shape == (3, 1, 2) and np.all(np.asarray(out["pair"])[..., 1] == 0.0)
    np.testing.assert_allclose(out["moment"], -10.0, rtol=1e-12)
    assert np.asarray(out["xyz"]).shape == (3, 1, 3)
    select = Select("displacement", components=["z", "rx"])
    assert select.components == ("z", "rx") and Select.from_mapping(select.to_mapping()).components == select.components
    assert select.to_mapping()["components"] == ["z", "rx"]


def test_the_scene_of_a_model_with_rotations_and_its_double_arrows(tmp_path):
    """The scene of a static result with rotations: ``rotation`` and ``reaction_moments`` (the columns 3 to 5 of the
    displacement and the reactions, exact), ``moments`` (the declared moments), the translations in ``displacement``,
    ``reactions`` and ``loads`` (3 components), ``dimension`` 3 and the schema ``dyna_jax-scene/2``; the VTKHDF file
    round trips exactly; the arrows of ``moments`` are double (two arrows end to end, half again as many glyphs) and
    its legend mark ``double``; ``fixed`` holds the translations."""
    setup = discs((0.01, 0.03), 4.0e4, None)
    setup.displacement("clamp", nodes="A", rx=0.0)
    setup.force("torque", nodes="B", rx=10.0, ry=0.0)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    scene = dj.view.scene(structure, result)
    assert scene.meta["dimension"] == 3 and scene.fields["fixed"].values.shape[-1] == 3
    for name in ("displacement", "reactions"):
        assert scene.fields[name].values.shape[-1] == 3
    np.testing.assert_array_equal(scene.fields["rotation"].values[0], np.asarray(result.displacement)[:, 3:])
    np.testing.assert_array_equal(scene.fields["reaction_moments"].values[0], np.asarray(result.reactions)[:, 3:])
    np.testing.assert_array_equal(np.asarray(scene.fields["moments"].values).reshape(-1, 3)[1], [10.0, 0.0, 0.0])
    path = write_scene(scene, tmp_path / "scene.vtkhdf", precision="float64")
    back = read_scene(path)
    for name in ("rotation", "moments", "reaction_moments", "displacement"):
        np.testing.assert_array_equal(back.fields[name].values, scene.fields[name].values)
    view = _View(scene, _look(scene, {"arrows": ["moments", "reactions"]}))
    legend = dict((text.split(",")[0], mark) for text, _, mark in view.legend(0))
    assert legend["moments"] == "double" and legend["reactions"] == "arrow"
    glyphs = {item.name: item for item in view.primitives(0)}
    assert len(glyphs["arrows moments"].points) == 2 * 1 and ANNOTATION_COLORS["moments"] == view.look.arrows[0].color
    np.testing.assert_allclose(glyphs["arrows moments"].lengths[0], glyphs["arrows moments"].lengths[1])


@pytest.mark.render
def test_the_double_arrows_of_the_moments_are_drawn():
    """The double arrows of the moments in a plotter (pyvista: the actor of their arrows, 2 per moment, and their legend
    entry ending 'N m'-less, the largest moment 10) and in a figure (matplotlib: the legend of the panel holds the
    entry, its swatch the double arrow)."""
    from dyna_jax.view import _matplotlib as figures
    from test_render import drawn

    setup = discs((0.01, 0.03), 4.0e4, None)
    setup.displacement("clamp", nodes="A", rx=0.0)
    setup.force("torque", nodes="B", rx=10.0)
    structure = setup.build()
    scene = dj.view.scene(structure, dj.analysis.static_analysis(structure))
    view = _View(scene, _look(scene, {"arrows": "moments"}))
    fig, panel = figures._drawn_figure(view, 0, (3.5, None), 100, "auto")
    assert [t.get_text() for t in panel.legend.get_texts()] == [text for text, _, _ in view.legend(0)]
    assert view.legend(0)[-1][0].startswith("moments, largest 10") and view.legend(0)[-1][2] == "double"
    plotter, actors, _ = drawn(scene, arrows="moments")
    try:
        assert "arrows moments" in plotter.actors and plotter.actors["arrows moments"].mapper.dataset.n_points > 0
    finally:
        plotter.close()


# ------------------------------------------------------------------------------------ 10: the build time
@pytest.mark.slow
def test_the_build_of_a_mixed_model_costs_at_most_twice_the_same_without_rotations():
    """A box of 60 x 40 x 40 hex8 (96 000 cells) with 10 rotational springs: the CPU time of ``build()``
    (``time.process_time``) against the same model without rotations: at most 2 times, the median of three pairs built
    in turn; measured 1.57 to 1.64 (one pair 1.43 to 1.68, mean 1.59, 12 pairs at a load of 11 to 30; 1.43 to 1.80 by
    the review: T07.4, 13/12). Not the elapsed time, which the load of other checks moves: 1.61 to 1.89 on the same
    pairs, up to 2.20 (the decision of T04.3 gives 1.53 of it). The pattern has the non-zeros of the solids and those
    of the rotations alone."""
    mesh = box(60, 40, 40, 6.0, 4.0, 4.0)
    nodes = np.arange(10, dtype=np.int64)[:, None]

    def build(rotating):
        m = mesh.with_cells("spring1", nodes, element_set="TIES") if rotating else mesh
        setup = Setup(m)
        setup.material("steel", **STEEL)
        setup.assign("steel", cells=np.arange(96000))
        setup.displacement("fix", nodes="x0", **HELD)
        if rotating:
            setup.elements("ties", cells="TIES", formulation="spring", rx=1.0e6, ry=1.0e6, rz=1.0e6)
        start = time.process_time()
        structure = setup.build()
        return structure, time.process_time() - start

    build(False)
    ratios = []
    for _ in range(3):
        (plain, base), (turning, slow) = build(False), build(True)
        ratios.append(slow / base)
        print(f"build {base:.2f} s without rotations, {slow:.2f} s with 10 rotational springs ({slow / base:.2f}x)")
    assert np.median(ratios) <= 2.0, ratios
    assert turning.stiffness().nnz <= plain.stiffness().nnz + 10 * 3 + 100


# ------------------------------------------------------------------------------------ 11: the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu_on_the_oscillator_and_the_mixed_model():
    """K, M, the static and the modal analysis of the two discs and of the mixed beam on the GPU against the CPU: the
    values to 1e-12 (the matrices; the Jacobi of the GPU for the static at its tolerance, 1e-8)."""
    structure = discs((0.01, 0.03), 4.0e4, 1.0e5).build()
    gpu_equals_cpu(lambda: (structure.stiffness().values, structure.mass().values), rtol=1e-12)
    gpu_equals_cpu(lambda: dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 1).eigenvalues,
                   rtol=1e-8)
    beam = mixed(True)
    gpu_equals_cpu(lambda: (beam.stiffness().values, beam.mass().values), rtol=1e-12)
    gpu_equals_cpu(lambda: dj.analysis.static_analysis(beam).displacement, rtol=1e-6)


# ------------------------------------------------------------------------------------ the review of T04.3
def test_a_rotation_that_no_spring_stiffens_is_refused_at_the_build():
    """A point mass with an inertia on a node of a solid frees its three rotations, and a spring with ``rz=`` alone
    frees rx and ry: both are refused at the build (not at the solve, by "K is not positive definite"), naming the
    node and the rotations, and holding them (``rx=0``) makes the model build. A `DofMap` takes the name ``"rz"``
    alone as a component, `Select` refuses a norm that mixes metres and radians, and the lumped masses of the old
    shape [n_nodes] are refused by `_inertia`. Exact messages, nothing numerical."""
    mesh = box(2, 1, 1).with_cells("mass", np.array([[0]]), element_set="DISC")
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.assign("steel", cells=np.arange(2))
    setup.elements("disc", cells="DISC", formulation="point_mass", inertia_x=0.1)
    with raises(ValueError, "have a free rotation (rx/ry/rz) that no spring stiffens"):
        setup.build()
    setup.displacement("clamp", nodes=[0], rx=0.0, ry=0.0, rz=0.0)
    setup.build()
    one = Setup(box(2, 1, 1).with_cells("spring1", np.array([[0]]), element_set="TIE"))
    one.material("steel", **STEEL)
    one.assign("steel", cells=np.arange(2))
    one.elements("tie", cells="TIE", formulation="spring", rz=1.0e6)
    with raises(ValueError, "have a free rotation (rx/ry) that no spring stiffens"):
        one.build()
    one.displacement("clamp", nodes=[0], rx=0.0, ry=0.0)
    structure = one.build()
    dofmap = DofMap.build(2, [([0], "rz")], 6)
    assert dofmap.n_free == 11
    field = np.zeros((2, 6))
    with raises(ValueError, "would mix translations (length) and rotations (radians)"):
        Select("u", reduce="norm_max")({"u": field})
    with raises(ValueError, "would mix translations (length) and rotations (radians)"):
        Select("u", components=("z", "rx"), reduce="rms")({"u": field})
    assert Select("u", components=("rx", "rz"), reduce="max_abs")({"u": field}) == 0.0
    with raises(ValueError, "the lumped masses have shape (3,)"):
        structure._inertia({}, np.zeros((3, 6)), lumped=True, masses=np.zeros(3))
