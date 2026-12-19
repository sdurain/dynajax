"""The springs and point masses (task T04.2, decision ``docs/decisions/2026-12-11-springs-masses.md``):
``Setup.elements(..., formulation="spring" | "point_mass")``, `Mesh.with_cells`, `StressState.resultants`,
`elements.discrete`.

The references are independent of the library: the elementary matrices of hytwin_solver (PyTorch, ``springs3d``, read
from ``tests/data/hytwin_springs_reference.npz`` written by ``oracle/export_springs_reference.py``); the closed forms
omega^2 = k (1/m1 + 1/m2) of two masses and a spring, u0 cos(omega t) of a mass on a spring, and the Euler-Bernoulli
beam with a mass at its tip (1 + cos x cosh x + (M/m) x (cos x sinh x - sin x cosh x) = 0, x = beta L, omega = beta^2
sqrt(EI / (rho A))); the critical step of the lumped model by ``scipy.linalg.eigh``; the equilibrium of the weight on
elastic supports; finite differences of the shape derivative.
"""
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.optimize

import dyna_jax as dj
from box import box
from dyna_jax.analysis import _explicit
from dyna_jax.elements import discrete
from dyna_jax.model import Mesh, Setup
from helpers import stack

DATA = Path(__file__).parent / "data" / "hytwin_springs_reference.npz"
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def dense(A):
    return np.asarray(A.todense())


def pair(position=(1.0, 2.0, 2.0)):
    """Two nodes (the second at ``position``) and the spring between them: cell 0, the masses are cells 1 and 2."""
    mesh = Mesh(np.array([[0.0, 0.0, 0.0], position]), {"spring": np.array([[0, 1]])})
    return mesh.with_cells("mass", np.array([[0], [1]]), element_set="MASSES")


# --------------------------------------------------------------------------------- 1: the matrices against hytwin
def test_the_element_matrices_equal_those_of_hytwin_solver():
    """`elements.discrete.spring_matrix` (an inclined axial spring, [6, 6]; the stiffness along one axis, [2, 2] by
    its x component; the point mass, [3, 3]) against ``springs3d`` of hytwin_solver (PyTorch) on 5 random inclined
    springs and 4 masses: equal to 1e-14 of the largest entry (measured 1.6e-16 at most, 0 for the scalar springs and
    the masses)."""
    ref = np.load(DATA)
    x = ref["points"].reshape(-1, 2, 3)
    got = jax.vmap(discrete.spring_matrix)(jnp.asarray(x), jnp.asarray(ref["k"]), None)
    assert np.abs(got - ref["axial"]).max() <= 1e-14 * np.abs(ref["axial"]).max()
    scalar = jax.vmap(lambda k: discrete.spring_matrix(jnp.zeros((2, 1)), None, k[None]))(jnp.asarray(ref["k"]))
    assert np.abs(scalar - ref["scalar"]).max() <= 1e-14 * np.abs(ref["scalar"]).max()
    mass = jax.vmap(lambda m: discrete.point_mass_matrix(m, 3))(jnp.asarray(ref["mass"]))
    assert np.abs(mass - ref["point_mass"]).max() <= 1e-14 * np.abs(ref["point_mass"]).max()


# ------------------------------------------------------------------------- 2: two masses and an inclined spring
def two_masses(k=7.0, m=(2.0, 5.0)):
    setup = Setup(pair())
    setup.elements("link", cells=[0], formulation="spring", axial=k)
    setup.elements("body", cells="MASSES", formulation="point_mass", mass=[0.0, *m])
    return setup.build()


def test_two_masses_and_an_inclined_spring_vibrate_at_k_over_the_reduced_mass():
    """Two point masses (2 and 5) joined by a spring k = 7 along (1, 2, 2) / 3, nothing held: the one nonzero
    eigenvalue (``scipy.linalg.eigh`` of K and M) is k (1/m1 + 1/m2) to 1e-12 (measured 1.8e-16), the five others
    zero (below 1e-12 of it, measured 1.6e-16, and the five of `modal_analysis` too, 1.1e-17); the energy is
    k (du . n)^2 / 2 to 1e-14 (measured 2.3e-16); K is the Hessian of the energy to 1e-12 (measured 0)."""
    structure = two_masses()
    lam = scipy.linalg.eigh(dense(structure.stiffness()), dense(structure.mass()), eigvals_only=True)
    assert abs(lam[-1] - 7.0 * (1 / 2.0 + 1 / 5.0)) <= 1e-12 * lam[-1]
    assert np.abs(lam[:-1]).max() <= 1e-12 * lam[-1]
    modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 5)         # the five rigid modes
    assert np.abs(np.asarray(modes.eigenvalues)).max() <= 1e-12 * lam[-1]
    n = np.array([1.0, 2.0, 2.0]) / 3.0
    u = jax.random.normal(jax.random.PRNGKey(0), (2, 3))
    exact = 0.5 * 7.0 * float((u[1] - u[0]) @ n) ** 2
    assert abs(float(structure.strain_energy(u)) - exact) <= 1e-14 * exact
    hessian = jax.hessian(lambda f: structure.strain_energy(f.reshape(2, 3)))(u.reshape(-1))
    assert np.abs(hessian - dense(structure.stiffness())).max() <= 1e-12 * np.abs(hessian).max()
    assert np.abs(dense(structure.mass(lumped=True)) - dense(structure.mass())).max() == 0.0


# --------------------------------------------------------------------------------- 3: a spring of zero length
def test_springs_of_zero_length_between_two_blocks_carry_the_force():
    """Two hex8 blocks stacked, their four facing nodes joined by springs of zero length (x, y, z at k = 1e6), the
    lower one held, a force F = 10 on the top: the sum of `StressState.resultants` of the springs is F to 1e-10
    (measured 5.7e-12 relative), their lateral sum zero (the Poisson contraction gives each 2e-6), each jump of the
    nodes is its resultant over k to 1e-10 (measured 1.7e-16) and the mean jump F / (4 k) within 10 % (measured
    6e-12)."""
    lower, upper = box(1, 1, 1), box(1, 1, 1, origin=(0.0, 0.0, 1.0))
    mesh = stack(lower, upper)
    n = lower.n_nodes
    a, b = lower.node_sets["z1"], upper.node_sets["z0"] + n
    mesh = mesh.with_cells("spring", np.stack([a, b], axis=1), element_set="JOINTS")
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.assign("steel", cells=np.arange(2))
    setup.elements("joints", cells="JOINTS", formulation="spring", x=1e6, y=1e6, z=1e6)
    setup.displacement("clamp", mesh.node_sets["lower_z0"], x=0.0, y=0.0, z=0.0)
    setup.force("push", mesh.node_sets["upper_z1"], z=10.0, total=True)
    structure = setup.build()
    u = dj.analysis.static_analysis(structure).displacement
    state = structure.stress_state(u)
    r = np.asarray(state.resultants[-1])                              # the last block: the springs
    assert state.resultants[:-1] == (None,) * (len(state.resultants) - 1)
    assert abs(r[:, 2].sum() - 10.0) <= 1e-10 * 10.0 and np.abs(r[:, :2].sum(axis=0)).max() <= 1e-10 * 10.0
    jump = np.asarray(u[b] - u[a])
    assert np.abs(jump - r / 1e6).max() <= 1e-10 * np.abs(jump).max()
    assert abs(jump[:, 2].mean() - 10.0 / (4e6)) <= 0.1 * 10.0 / 4e6


# ------------------------------------------------------------------------------------ 4: elastic supports
def test_a_block_on_elastic_supports_under_its_weight():
    """A stiff hex8 block (E = 1e11) on nine springs to the ground (`spring1`, k = 5e5 along z, 1e5 along x and y) under
    gravity: the springs push with the weight rho V g to 1e-10 (measured 2.0e-11 relative: the tolerance of the
    solve) and the mean sink is W / (n k) to 1e-8 (measured 2.0e-11)."""
    mesh = box(2, 2, 1, 2.0, 2.0, 1.0)
    bottom = mesh.node_sets["z0"]
    mesh = mesh.with_cells("spring1", bottom[:, None], element_set="FEET")
    setup = Setup(mesh)
    setup.material("block", E=1e11, nu=0.3, rho=100.0)
    setup.assign("block", cells=np.arange(4))
    setup.elements("feet", cells="FEET", formulation="spring", x=1e5, y=1e5, z=5e5)
    setup.gravity("g", cells=np.arange(4), z=-9.81)
    structure = setup.build()
    u = dj.analysis.static_analysis(structure).displacement
    weight = 100.0 * 4.0 * 9.81
    r = np.asarray(structure.stress_state(u).resultants[-1])
    assert abs(r[:, 2].sum() - weight) <= 1e-10 * weight
    assert abs(np.asarray(u[bottom, 2]).mean() + weight / (9 * 5e5)) <= 1e-8 * weight / (9 * 5e5)


# ------------------------------------------------------------------------------ 5: a mass at the tip of a beam
def tip_mass_beam(ratio, n=16, length=2.0, h=0.1):
    """A hex20 cantilever of n x 2 x 2 cells (square section h) and, on the middle node of its end face, a point mass
    ``ratio`` times the beam's."""
    mesh = box(n, 2, 2, length, h, h).with_degree(2)
    tip, = mesh.nodes_where(lambda x, y, z: np.isclose(x, length) & np.isclose(y, h / 2) & np.isclose(z, h / 2))
    mesh = mesh.with_cells("mass", np.array([[tip]]), element_set="TIP")
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.assign("steel", cells=np.arange(4 * n))
    mass = ratio * STEEL["rho"] * length * h * h
    setup.elements("tip", cells="TIP", formulation="point_mass", mass=np.r_[np.zeros(mesh.n_cells - 1), mass])
    setup.displacement("clamp", mesh.node_sets["x0"], x=0.0, y=0.0, z=0.0)
    return setup.build(), mass


def test_a_cantilever_with_a_mass_at_its_tip_against_euler_bernoulli():
    """A hex20 cantilever (L / h = 20, 16 x 2 x 2 cells), a mass equal to its own on the middle node of the end face:
    the first frequency within 2 % of the Euler-Bernoulli root of 1 + cos x cosh x + (M/m) x (cos x sinh x - sin x
    cosh x) = 0 (measured 0.36 %); the lumped masses of the nodes sum to rho V + M to 1e-13 (measured 3.6e-16)."""
    ratio, length, h = 1.0, 2.0, 0.1
    structure, mass = tip_mass_beam(ratio)
    f = lambda x: 1 + np.cos(x) * np.cosh(x) + ratio * x * (np.cos(x) * np.sinh(x) - np.sin(x) * np.cosh(x))
    x = scipy.optimize.brentq(f, 0.3, 1.87)
    EI, rhoA = STEEL["E"] * h ** 4 / 12, STEEL["rho"] * h * h
    exact = (x / length) ** 2 * np.sqrt(EI / rhoA) / (2 * np.pi)
    modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 3)
    first = float(modes.frequencies[0])
    print(f"first frequency {first:.4f} Hz, Euler-Bernoulli {exact:.4f} Hz, error {first / exact - 1:.3%}")
    assert abs(first / exact - 1) <= 0.02
    total = float(structure._lumped(structure._params(None, "test"))[:, 0].sum())
    assert abs(total - (STEEL["rho"] * length * h * h + mass)) <= 1e-13 * total


# ------------------------------------------------------------------------------------------------- 6: gravity
def test_the_weight_of_a_point_mass_is_m_g_and_a_spring_has_none():
    """A mass of 3 under a gravity z = -9.81: its node carries -3 * 9.81 to 1e-14 (measured 0); a gravity on the
    cells of a spring alone is refused by the build."""
    mesh = Mesh(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), {"spring": np.array([[0, 1]])})
    mesh = mesh.with_cells("mass", np.array([[1]]), element_set="M")
    setup = Setup(mesh)
    setup.elements("link", cells=[0], formulation="spring", z=100.0)
    setup.elements("body", cells="M", formulation="point_mass", mass=np.array([0.0, 3.0]))
    setup.gravity("g", z=-9.81)
    setup.displacement("hold", [0], x=0.0, y=0.0, z=0.0)
    setup.displacement("slide", [1], x=0.0, y=0.0)
    structure = setup.build()
    assert abs(float(structure.load()[0]) + 3.0 * 9.81) <= 1e-14 * 3.0 * 9.81
    setup.gravity("g", cells=[0], z=-9.81)
    with raises(ValueError, "gravity 'g': its cells are springs alone, which have no weight"):
        setup.build()


# ----------------------------------------------------------------------------------------------- 7: transient
def mass_on_a_spring(k=400.0, m=4.0):
    mesh = Mesh(np.zeros((1, 3)), {"spring1": np.array([[0]])}).with_cells("mass", np.array([[0]]))
    setup = Setup(mesh)
    setup.elements("ground", cells=[0], formulation="spring", z=k)
    setup.elements("body", cells=[1], formulation="point_mass", mass=[0.0, m])
    setup.displacement("guide", [0], x=0.0, y=0.0)
    return setup.build(), np.sqrt(k / m)


@pytest.mark.parametrize("scheme, bound", [("generalized-alpha", 1e-3), ("central-difference", 1e-3)])
def test_a_mass_released_on_a_spring_follows_cos_omega_t(scheme, bound):
    """A mass released from u0 on a spring to the ground over 10 periods: the displacement against u0 cos(omega t),
    the largest error as a fraction of u0, with 4 steps per interval of T / 200 (a step of T / 800): below 1e-3,
    measured 4.7e-4 (generalized-alpha at rho_inf = 1, the trapezoidal rule, whose period is longer by (omega h)^2 /
    24) and 1.6e-4 (central differences, shorter by the same; with one step per interval, 7.6e-3 and 2.5e-3)."""
    structure, omega = mass_on_a_spring()
    T = 2 * np.pi / omega
    t = np.linspace(0.0, 10 * T, 2001)
    u0 = np.zeros((1, 3))
    u0[0, 2] = 0.01
    run = dj.analysis.transient_analysis(structure, None, {"time": t}, {"displacement": u0, "velocity": 0 * u0},
                                         settings=dj.analysis.transient_settings(scheme=scheme, substeps=4))
    error = np.abs(np.asarray(run.displacement[:, 0, 2]) - 0.01 * np.cos(omega * t)).max() / 0.01
    print(f"{scheme}: error {error:.2e} of u0")
    assert error <= bound


def test_the_stable_step_of_a_bar_on_springs_is_below_the_critical_step():
    """A hex8 bar of 4 cells joined to the ground by springs on its end nodes (k = 1e9 along x): the automatic step of
    central differences is under the critical step 2 / sqrt(lambda_max) of the lumped model (``scipy.linalg.eigh``):
    ratio 0.86 (measured, with its safety); a node of a spring without mass is refused at run time ("a free dof has
    no lumped mass")."""
    mesh = box(4, 1, 1, 0.4, 0.05, 0.08)
    ends = mesh.node_sets["x0"]
    mesh = mesh.with_cells("spring1", ends[:, None], element_set="ANCHOR")
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.assign("steel", cells=np.arange(4))
    setup.elements("anchor", cells="ANCHOR", formulation="spring", x=1e9)
    structure = setup.build()
    params = structure._params(None, "test")
    step = float(_explicit._stable_step(structure, params, lumped=True))
    K, M = dense(structure.stiffness()), dense(structure.mass(lumped=True))
    critical = 2.0 / np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True)[-1])
    print(f"stable step {step:.4e} s, critical {critical:.4e} s, ratio {step / critical:.3f}")
    assert 0.3 * critical <= step <= critical
    free = Mesh(np.array([[0.0, 0, 0], [1.0, 0, 0]]), {"spring": np.array([[0, 1]])}).with_cells(
        "mass", np.array([[0]]))
    s = Setup(free)
    s.elements("link", cells=[0], formulation="spring", x=10.0, y=10.0, z=10.0)
    s.elements("body", cells=[1], formulation="point_mass", mass=[0.0, 1.0])
    bare = s.build()
    with pytest.raises(Exception, match="a free dof has no lumped mass"):
        dj.analysis.transient_analysis(bare, None, {"time": np.linspace(0.0, 1.0, 3)},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))


# --------------------------------------------------------------------------------------- 8: batches, derivatives
def test_values_per_cell_vmap_like_the_loop_and_the_derivatives():
    """``jax.vmap`` over ``"link.axial"`` equals the loop to 1e-12 (measured 0); the derivative of omega^2 in k is
    (1/m1 + 1/m2) to 1e-10 (measured 6.3e-16) and in m1 is -k / m1^2 (omega^2 = k / mu, mu = m1 m2 / (m1 + m2)) to 1e-10
    (measured 7.6e-16); the shape derivative of the energy (the direction of the spring) against centred finite
    differences (step 1e-6) to 1e-6 (measured 1.1e-11)."""
    structure = two_masses()

    def omega2(values, s=structure):
        K, M = s.stiffness(values).todense(), s.mass(values).todense()          # M is diagonal here
        scale = 1.0 / jnp.sqrt(jnp.diag(M))
        return jnp.linalg.eigvalsh(scale[:, None] * K * scale[None, :])[-1]

    ks = jnp.array([3.0, 7.0, 11.0])
    batch = jax.vmap(lambda k: omega2({"link.axial": k}))(ks)
    loop = jnp.stack([omega2({"link.axial": k}) for k in ks])
    assert np.abs(batch - loop).max() <= 1e-12 * np.abs(loop).max()
    dk = jax.grad(lambda k: omega2({"link.axial": k}))(7.0)
    assert abs(dk - (1 / 2.0 + 1 / 5.0)) <= 1e-10 * (1 / 2.0 + 1 / 5.0)
    masses = jnp.array([0.0, 2.0, 5.0])
    dm = jax.grad(lambda m1: omega2({"body.mass": masses.at[1].set(m1)}))(2.0)
    assert abs(dm + 7.0 / 4.0) <= 1e-10 * 7.0 / 4.0
    u = jax.random.normal(jax.random.PRNGKey(3), (2, 3))

    def energy(x):
        return structure.with_nodes(x).strain_energy(u)

    x0 = jnp.asarray(structure.mesh.nodes)
    d = jax.random.normal(jax.random.PRNGKey(4), x0.shape)
    exact = float(jnp.vdot(jax.grad(energy)(x0), d))
    eps = 1e-6
    fd = float(energy(x0 + eps * d) - energy(x0 - eps * d)) / (2 * eps)
    assert abs(fd - exact) <= 1e-6 * abs(exact)


# ----------------------------------------------------------------------------------------------- 9: the setup
def test_the_refusals_the_round_trip_and_the_mesh_cells():
    """Every refusal with its message; ``to_mapping`` / ``from_mapping`` keep the declarations (equal mappings);
    `Mesh.with_cells` puts the cells at the end of their block, moves the next blocks with their sets and ids, and
    `Mesh.with_degree(2)` of a hex8 mesh with masses and springs keeps them."""
    mesh = box(2, 1, 1)
    n = mesh.n_nodes
    mesh = mesh.with_sets(element_sets={"ALL": np.arange(2)})
    spring = mesh.with_cells("spring1", np.array([[0], [1]]), element_set="FEET")
    mass = spring.with_cells("mass", np.array([[2]]), element_set="M")
    assert list(mass.cells) == ["hex8", "spring1", "mass"] and mass.element_sets["FEET"].tolist() == [2, 3]
    assert mass.element_sets["M"].tolist() == [4] and mass.element_sets["ALL"].tolist() == [0, 1]
    more = mass.with_cells("hex8", mesh.cells["hex8"][:1] + 0, element_set="NEW")      # a block before the others
    assert more.element_sets["NEW"].tolist() == [2] and more.element_sets["FEET"].tolist() == [3, 4]
    assert more.element_sets["M"].tolist() == [5]
    ids = Mesh(mesh.nodes, mesh.cells, cell_ids=np.array([10, 20])).with_cells("mass", np.array([[0]]))
    assert ids.cell_ids.tolist() == [10, 20, 21]
    with raises(ValueError, "with_cells: cell_type is one of"):
        mesh.with_cells("nothing", np.array([[0]]))
    with raises(ValueError, "with_cells: the connectivity of mass cells is an integer array [n, 1]"):
        mesh.with_cells("mass", np.array([[0, 1]]))
    with raises(ValueError, f"with_cells: node indices outside [0, {n})"):
        mesh.with_cells("mass", np.array([[n]]))
    quadratic = mass.with_degree(2)
    assert list(quadratic.cells) == ["hex20", "spring1", "mass"] and quadratic.cells["mass"].tolist() == [[2]]
    assert quadratic.with_degree(1).cells["spring1"].tolist() == [[0], [1]]

    setup = Setup(mass)
    setup.material("steel", **STEEL)
    setup.assign("steel", cells="ALL")
    with raises(ValueError, "springs or point masses (['spring1', 'mass'])"):
        setup.material("bad", **STEEL)
        setup.assign("bad", cells=[0, 2, 4])
    with raises(ValueError, "its cells mix springs or point masses ['spring1'] with continuous cells ['hex8']"):
        setup.elements("mixed", cells=[1, 2], formulation="spring", x=1.0)
    with pytest.raises(ValueError, match="formulation="):
        setup.elements("bad", cells=[2], formulation="solid", x=1.0)
    with raises(ValueError, "formulation='spring' takes ['spring', 'bush', 'spring1', 'bush1'] cells, not ['mass']"):
        setup.elements("bad", cells=[4], formulation="spring", x=1.0)
    with raises(ValueError, "formulation='point_mass' takes ['mass'] cells, not ['spring1']"):
        setup.elements("bad", cells=[2], formulation="point_mass", mass=1.0)
    with raises(ValueError, "integration= is for the continuous cells"):
        setup.elements("bad", cells=[2], formulation="spring", integration="reduced", x=1.0)
    with raises(TypeError, "give at least one of axial=, x=, y=, z="):
        setup.elements("bad", cells=[2], formulation="spring")
    with raises(TypeError, "takes ['mass', 'inertia_x', 'inertia_y', 'inertia_z'], not ['x']"):
        setup.elements("bad", cells=[4], formulation="point_mass", x=1.0)
    with raises(ValueError, "axial= needs two nodes"):
        setup.elements("bad", cells=[2], formulation="spring", axial=1.0)
    with raises(ValueError, "mass= is >= 0"):
        setup.elements("bad", cells=[4], formulation="point_mass", mass=-1.0)
    setup.elements("feet", cells="FEET", formulation="spring", x=1.0, z=3.0)
    with raises(ValueError, "are in the elements 'feet'"):
        setup.elements("again", cells=[2], formulation="spring", y=1.0)
    with raises(ValueError, "cells are in no elements declaration"):
        setup.build()
    setup.elements("point", cells="M", formulation="point_mass", mass=np.array([0, 0, 0, 0, 2.0]))
    names = [f"{d.name}.{k}" for d in setup._declarations.values() for k in d.values]
    assert "feet.x" in names and "feet.z" in names and "feet.y" not in names and "point.mass" in names
    again = Setup.from_mapping(setup.to_mapping(), mass)
    assert again.to_mapping() == setup.to_mapping()
    zero = Mesh(np.zeros((2, 3)), {"spring": np.array([[0, 1]])})
    with raises(ValueError, "axial= needs two nodes at distinct places"):
        Setup(zero).elements("z", formulation="spring", axial=1.0)
    plane = Mesh(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), {"quad4": np.array([[0, 1, 2, 3]])})
    flat = Setup(plane.with_cells("spring1", np.array([[0]])))
    with raises(ValueError, "z= in a planar model"):
        flat.elements("s", cells=[1], formulation="spring", z=1.0)


# ------------------------------------------------------------------------------------------- 10: a deck, whole
def cdb(tmp_path):
    """A CDB (SOLID185 cube, COMBIN14 from node 1 to node 9, MASS21 at node 7) written here, the way ANSYS writes it."""
    rows = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1], [0, 0, -1]]
    lines = ["/COM,ANSYS RELEASE 2024 R1", "/PREP7", "ET,1,185", "ET,2,14", "ET,3,21",
             f"NBLOCK,6,SOLID,{len(rows):10d},{len(rows):10d}", "(3i9,6e21.13e3)"]
    for i, (x, y, z) in enumerate(rows, 1):
        lines.append(f"{i:9d}{0:9d}{0:9d}{float(x):21.13E}{float(y):21.13E}{float(z):21.13E}" + 3 * f"{0.0:21.13E}")
    lines += ["N,R5.3,LOC,       -1,", "EBLOCK,19,SOLID,         3,         3", "(19i10)"]
    for num, itype, nodes in [(1, 1, list(range(1, 9))), (2, 2, [1, 9]), (3, 3, [7])]:
        values = [1, itype, 1, 0, 0, 0, 0, 0, len(nodes), 0, num] + nodes
        lines.append("".join(f"{v:10d}" for v in values))
    lines += ["        -1", "FINISH"]
    path = tmp_path / "frame.cdb"
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def test_a_deck_with_combin14_and_mass21_gives_the_frequencies_of_the_same_model_in_code(tmp_path):
    """A CDB written here (SOLID185, COMBIN14, MASS21), read by ``read_deck`` and declared by the sets ``"COMBIN14"``
    and ``"MASS21"``: its three highest eigenvalues of K and M equal to 1e-12 (the node numbers differ: measured
    4.4e-16) and its lumped masses sum alike to 1e-14, those of the model built by `Mesh.with_cells` from the same
    cube (which turns freely on its spring)."""
    deck = dj.exchange.read_deck(cdb(tmp_path), units="mm")
    mesh = Mesh.from_deck(deck)
    assert {"COMBIN14", "MASS21"} <= set(mesh.element_sets)

    def model(mesh, springs, masses):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.assign("steel", cells=np.arange(1))
        setup.elements("mounts", cells=springs, formulation="spring", z=2.0e3, x=500.0, y=500.0)
        setup.elements("motor", cells=masses, formulation="point_mass", mass=np.r_[0.0, 0.0, 0.012])
        setup.displacement("ground", [8], x=0.0, y=0.0, z=0.0)
        return setup.build()

    a = model(mesh, "COMBIN14", "MASS21")
    cube = box(1, 1, 1, origin=(0.0, 0.0, 0.0))
    nodes = np.vstack([cube.nodes, [[0.0, 0.0, -1.0]]])
    built = Mesh(nodes, cube.cells).with_cells("spring", np.array([[0, 8]]), element_set="S")
    built = built.with_cells("mass", np.array([[7]]), element_set="MS")        # the corner (1, 1, 1)
    b = model(built, "S", "MS")
    top = [np.sort(scipy.linalg.eigh(dense(m.stiffness()), dense(m.mass()), eigvals_only=True))[-3:] for m in (a, b)]
    assert np.abs(top[0] / top[1] - 1).max() <= 1e-12                       # the cube turns freely on its spring
    total = [float(m._lumped(m._params(None, "test"))[:, 0].sum()) for m in (a, b)]
    assert abs(total[0] / total[1] - 1) <= 1e-14


# --------------------------------------------------------------------------------------------- 11: the stresses
def test_the_springs_do_not_dilute_the_stress_average():
    """The stresses at the nodes of the continuous cells with springs and masses added equal those of the model
    without them under the same displacements to 1e-14 of the largest (measured 0): the springs and the masses do
    not count in the average of the nodes."""
    mesh = box(2, 1, 1)
    plain = Setup(mesh)
    plain.material("steel", **STEEL)
    plain.displacement("clamp", mesh.node_sets["x0"], x=0.0, y=0.0, z=0.0)
    loaded = mesh.with_cells("spring1", mesh.node_sets["x1"][:, None], element_set="FEET")
    loaded = loaded.with_cells("mass", mesh.node_sets["x1"][:1, None])
    full = Setup(loaded)
    full.material("steel", **STEEL)
    full.assign("steel", cells=np.arange(2))
    full.elements("feet", cells="FEET", formulation="spring", z=1e3)
    full.elements("m", cells=[loaded.n_cells - 1], formulation="point_mass",
                  mass=np.r_[np.zeros(loaded.n_cells - 1), 1.0])
    full.displacement("clamp", mesh.node_sets["x0"], x=0.0, y=0.0, z=0.0)
    u = jax.random.normal(jax.random.PRNGKey(5), (mesh.n_nodes, 3)) * 1e-5
    s0 = plain.build().stress_state(u)
    s1 = full.build().stress_state(u)
    assert np.abs(s1.stress - s0.stress).max() <= 1e-14 * np.abs(s0.stress).max()
    assert np.abs(s1.strain - s0.strain).max() <= 1e-14 * np.abs(s0.strain).max()


def test_a_model_of_springs_and_masses_alone_gives_its_resultants_and_a_mass_needs_a_stiffness_per_dof():
    """Review of T04.2. A model with no continuous cell has a stress state (zero nodal stress [n_nodes, 3, 3], the
    x force of the spring of direction (1, 2, 2) / 3 for k = 7 and a move of 1 along x: 7 / 9 N, exact to 1e-12).
    A node with a mass and a free dof along which no spring
    acts (a spring with ``x`` alone, in 3D) is refused at the build by the message that names the directions; with
    ``x``, ``y`` and ``z``, or with the free dofs held, or when the node is a slave of a relation, it is built."""
    structure = two_masses(k=7.0)
    u = jnp.zeros((2, 3)).at[1, 0].set(1.0)
    state = structure.stress_state(u)
    assert state.stress.shape == (2, 3, 3) and float(jnp.abs(state.stress).max()) == 0.0
    assert abs(abs(float(state.resultants[0][0, 0])) - 7.0 / 9.0) <= 1e-12
    free = Mesh(np.array([[0.0, 0, 0], [1.0, 0, 0]]), {"spring": np.array([[0, 1]])}).with_cells(
        "mass", np.array([[1]]))
    s = Setup(free)
    s.elements("link", cells=[0], formulation="spring", x=10.0)
    s.elements("body", cells=[1], formulation="point_mass", mass=[0.0, 1.0])
    s.displacement("ground", [0], x=0.0, y=0.0, z=0.0)
    with raises(ValueError, "a free dof that no cell and no spring stiffens"):
        s.build()
    s.displacement("guide", [1], y=0.0, z=0.0)
    assert s.build().stiffness().values.shape[0] > 0


# ---------------------------------------------------------------------------- 12: without a discrete cell, same
def test_a_model_without_springs_is_unchanged():
    """With no spring and no mass, the topology has no discrete block and K, M, the load and the stresses are those
    of the unchanged code: the structure of a beam equals a copy built again, bit for bit, and its pytree has no
    discrete leaf."""
    mesh = box(3, 1, 1)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", mesh.node_sets["x0"], x=0.0, y=0.0, z=0.0)
    setup.gravity("g", z=-9.81)
    a, b = setup.build(), setup.build()
    assert a.topology.discrete == () and a.discrete_nodes == ()
    assert np.array_equal(a.stiffness().values, b.stiffness().values) and np.array_equal(a.load(), b.load())
    assert np.array_equal(a.mass().values, b.mass().values)


# ----------------------------------------------------------------------------------------------- 13: the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu_on_a_model_with_springs_and_masses():
    """K, M and the modal analysis of a hex8 model with springs and masses on the GPU equal those of the CPU to 1e-12
    (the timing of 10 000 springs is in the decision)."""
    from devices import gpu_equals_cpu
    mesh = box(2, 1, 1)
    mesh = mesh.with_cells("spring1", mesh.node_sets["x1"][:, None], element_set="S")
    mesh = mesh.with_cells("mass", mesh.node_sets["x1"][:1, None], element_set="M")
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.assign("steel", cells=np.arange(2))
    setup.elements("s", cells="S", formulation="spring", x=1e3, y=1e3, z=1e3)
    setup.elements("m", cells="M", formulation="point_mass", mass=np.r_[np.zeros(mesh.n_cells - 1), 2.0])
    setup.displacement("clamp", mesh.node_sets["x0"], x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    def modes(k):
        return dj.analysis.modal_analysis(structure.stiffness({"s.x": k}), structure.mass(), 4).eigenvalues

    gpu_equals_cpu(modes, 1e3, rtol=1e-12)


# ----------------------------------------------------------------------------------------------- 14: the viewer
def test_the_scene_of_springs_and_masses_distinguishes_their_types():
    """The scene of a model with a spring and two masses keeps their cells (the springs as segments, the masses as
    points, by `exchange.scene`) and its field ``cell_type`` names them, ``("spring", "mass")``, one entry per cell
    (exact). No image is drawn here: the drawing of a vertex and of a line is that of the other cell types."""
    scene = dj.view.scene(two_masses())
    field = scene.fields["cell_type"]
    assert list(scene.cells) == ["spring", "mass"] and tuple(field.categories) == ("spring", "mass")
    assert np.asarray(field.values).tolist() == [0, 1, 1]
