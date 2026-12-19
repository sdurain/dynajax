"""The drive of a contact (`model.Setup.contact(..., friction=, drive=)`): the matter of the master moving along its
mesh at the velocity V, in a static and a transient analysis (step S of the plan ``docs/plans/2026-11-27-pin-disc.md``;
decision ``docs/decisions/2026-11-27-pin-disc.md``).

The references are independent of the library:

* steady sliding: every closed pair carries mu N along the drive projected on the master, PV / |PV|, so that the
  tangential force of the contact is mu P along it, whatever the penalty and the method (the law by hand);
* a block pressed on a belt, the start of a transient analysis from its static equilibrium: it stays there (the
  static is an equilibrium of the transient), the friction dissipated equal to the work of the belt, mu P V t;
* a mass on a spring on a belt, at constant mu: the uniform motion of the bottom of a strip of quad4 (its top held,
  its bottom held along the normal, so that N is constant), stuck until k x = mu N, then x = mu N / k + V / omega
  sin(omega (t - t_s)), omega^2 = k / m from K and M of the strip;
* a mode-coupling instability (the mechanism of the squeal): a small block pressed on a belt, the tangent of its
  steady sliding assembled by hand in NumPy (K + sum k n n^T + mu k s n^T, k written by hand), its growth rate by
  ``scipy.linalg.eig``, against the envelope of the transient from the static;
* central finite differences for the derivatives in the drive and in mu, the loop for ``jax.vmap`` (those of the
  transient analysis a slow test, ``--slow``).
"""
import re

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla

import dyna_jax as dj
from box import box, rectangle
from helpers import stack

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest): the exact cases hold to 1e-12
pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU, MU, C = 1000.0, 0.3, 0.3, 10.0
STATUS = {name: k for k, name in enumerate(dj.model.contact.STATUSES)}


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def planar_belt(*, drive=(2.0, 0.0), method="penalty", friction=MU, rho=1e-6, nx=8, ny=4, width=1.0, height=0.5,
                penalty=None, kick=None):
    """``(mesh, structure)``: a block ``width`` x ``height`` of nx x ny quad4 (plane strain, E, nu, ``rho``) pressed by
    1e-3 by its top ("press", x held) onto the rigid belt y = 0 ("belt"), its bottom the slave of "touch" with
    ``friction`` and ``drive``; ``kick`` [n_nodes, 2], an initial velocity of every node ("kick")."""
    mesh = rectangle(nx, ny, width, height)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=rho)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    if kick is not None:
        setup.initial_velocity("kick", nodes=np.arange(mesh.n_nodes), x=kick[:, 0], y=kick[:, 1])
    setup.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="belt", friction=friction, drive=drive, method=method, penalty=penalty)
    return mesh, setup.build()


def solid_belt(drive=(1.0, 2.0, 0.0), quadratic=False):
    """``(mesh, structure)``: a hex8 block 1 x 0.6 x 0.4 of 4 x 3 x 2 cells (hex20 with ``quadratic``) pressed by 1e-3
    by its top ("press", x and y held) onto the rigid belt z = 0, its bottom the slave of "touch" (mu, ``drive``)."""
    mesh = box(4, 3, 2, 1.0, 0.6, 0.4)
    mesh = mesh.with_degree(2) if quadratic else mesh
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("belt", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="belt", friction=MU, drive=drive)
    return mesh, setup.build()


def totals(structure, state):
    """(P, Q): the normal force of the contact on the slave nodes and its tangential force [d - 1]."""
    force = np.asarray(state.force)[..., structure.contact_nodes, :]
    return force[..., -1].sum(axis=-1), force[..., :-1].sum(axis=-2)


# ------------------------------------------------------------------------------------------ the declaration
def test_the_declaration_of_a_drive():
    """``drive=`` is the named value ``"<contact>.drive"``, a vector [d] or one per node [n_nodes, d] (the place
    ``"node_vector"``), in the values and on a path; refused without friction, in large sliding and in other shapes;
    written and read back by ``to_mapping`` and ``from_mapping``."""
    mesh, structure = planar_belt()
    assert structure.values["touch.drive"].shape == (2,)
    field = np.stack([np.ones(mesh.n_nodes), mesh.nodes[:, 0]], axis=1)
    _, fielded = planar_belt(drive=field)
    np.testing.assert_array_equal(np.asarray(fielded.values["touch.drive"]), field)
    with raises(ValueError, f"contact 'touch': drive= is a vector [2] or one vector per node [{mesh.n_nodes}, 2], got "
                            "shape [3]"):
        planar_belt(drive=(1.0, 0.0, 0.0))
    with raises(ValueError, "contact 'touch': drive= needs friction="):
        planar_belt(friction=None)
    setup = dj.model.Setup(stack(rectangle(4, 1, 1.0, 0.2, origin=(0.0, -0.2)), rectangle(4, 2, 1.0, 0.5)))
    with raises(ValueError, "contact 'touch': drive= in large sliding is not in dyna_jax (the decision "
                            "docs/decisions/2026-11-27-pin-disc.md defers it)"):
        setup.contact("touch", slave="upper_y0", master="lower_y1", friction=MU, sliding="large", drive=(1.0, 0.0))
    with raises(ValueError, f"static_analysis: the value 'touch.drive' is a vector [2] or one vector per node "
                            f"[{mesh.n_nodes}, 2], got shape [{mesh.n_nodes}]"):
        dj.analysis.static_analysis(structure, {"touch.drive": np.ones(mesh.n_nodes)})
    with raises(ValueError, "static_analysis: the value 'touch.drive' of the path is, at each increment, a vector [2] "
                            "or one vector per node"):
        dj.analysis.static_analysis(structure, None, {"touch.drive": np.ones((2, 3))})
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="belt", friction=MU, drive=field)
    mapping = setup.to_mapping()
    assert mapping["declarations"][-1]["values"]["drive"] == field.tolist()
    again = dj.model.Setup.from_mapping(mapping, mesh).build()
    np.testing.assert_array_equal(np.asarray(again.values["touch.drive"]), field)


# ------------------------------------------------------------------------------------------- steady sliding
@pytest.mark.parametrize("method", ("penalty", "augmented", "lagrange"))
def test_a_block_on_a_belt_slides_steadily(method):
    """A block pressed on a belt that runs along +x (one increment from rest): every pair slides along the belt, its
    traction mu times its pressure, so that the tangential force of the contact on the block is mu P along +x, and
    the reaction of the top the opposite, to the round-off (1e-12), whatever the method (the augmented Lagrangian and
    the Lagrange multipliers exact, the penalty penetrating); the belt run backwards drags it backwards; a belt at
    rest (V = 0) leaves Coulomb's law (the block pressed alone: no tangential force on the whole, by symmetry);
    ``Structure.contact_state`` of the displacement slides steadily as the result (the penalty: the same state)."""
    mesh, structure = planar_belt(method=method)
    top = mesh.node_sets["y1"]
    for sign in (1.0, -1.0):
        values = {"touch.drive": jnp.array([2.0 * sign, 0.0])}
        result = dj.analysis.static_analysis(structure, values, tol=1e-12)
        state = result.contact
        if method == "penalty":
            again = structure.contact_state(result.displacement, values)
            np.testing.assert_array_equal(np.asarray(again.status), np.asarray(state.status))
            for name in ("force", "traction"):
                a, b = np.asarray(getattr(again, name)), np.asarray(getattr(state, name))
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * np.abs(b).max())
        P, Q = totals(structure, state)
        np.testing.assert_allclose(Q[0], sign * MU * P, rtol=1e-12)
        np.testing.assert_array_equal(np.asarray(state.status), STATUS["sliding"])
        np.testing.assert_allclose(np.asarray(state.traction[:, 0]), sign * MU * np.asarray(state.pressure),
                                   rtol=1e-12)
        np.testing.assert_array_equal(np.asarray(state.traction[:, 1]), 0.0)
        reaction = np.asarray(result.reactions)[top].sum(axis=0)
        np.testing.assert_allclose(reaction[0] / reaction[1], sign * MU, rtol=1e-9)
        depth = -float(jnp.min(state.gap))
        assert depth < (1e-6 if method == "lagrange" else 1e-3)
    rest = dj.analysis.static_analysis(structure, {"touch.drive": jnp.zeros(2)}, tol=1e-12).contact
    P, Q = totals(structure, rest)
    assert abs(Q[0]) < 1e-12 * P


def test_a_deformable_belt():
    """A block pressed on a meshed belt (a deformable master, its meshes not coincident) whose matter runs along +x:
    the force of the contact on the block mu P along +x (1e-12), the master taking the opposite (their sum zero)."""
    mesh = stack(rectangle(5, 2, 1.4, 0.4, origin=(-0.2, -0.4)), rectangle(8, 4, 1.0, 0.5))
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", friction=MU, drive=(5.0, 0.0))
    structure = setup.build()
    state = dj.analysis.static_analysis(structure, tol=1e-12).contact
    force = np.asarray(state.force)
    slave = structure.contact_nodes
    np.testing.assert_allclose(force[slave, 0].sum(), MU * force[slave, 1].sum(), rtol=1e-12)
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-12 * np.abs(force).max())
    np.testing.assert_array_equal(np.asarray(state.status), STATUS["sliding"])


@pytest.mark.slow
def test_an_oblique_belt_a_normal_drive_and_a_turning_disc_in_3d():
    """In 3D, on the rigid plane z = 0: a belt along (1, 2, 0) drags every pair along (1, 2, 0) / sqrt(5), |t| = mu N
    (1e-12), so that the tangential force of the contact is mu P along it; a drive (1, 2, 3) gives the same (its normal
    part projected out, 1e-12); a drive along the normal leaves Coulomb's law (the block pressed alone: the
    equilibrium without a drive, 1e-12); a field, the plane turning about an axis beside the block (V = omega (y -
    y_c, -(x - x_c), 0)): each pair along its own V (1e-12); a load path that turns the belt: each increment along
    its own direction."""
    mesh, structure = solid_belt()
    direction = np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)
    oblique = dj.analysis.static_analysis(structure, tol=1e-12)
    P, Q = totals(structure, oblique.contact)
    np.testing.assert_allclose(Q, MU * P * direction[:2], rtol=1e-12)
    force = np.asarray(oblique.contact.force)[structure.contact_nodes]
    np.testing.assert_allclose(force[:, :2], MU * force[:, 2:] * direction[:2], rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(oblique.contact.status), STATUS["sliding"])
    normal = dj.analysis.static_analysis(structure, {"touch.drive": jnp.array([1.0, 2.0, 3.0])}, tol=1e-12)
    np.testing.assert_allclose(normal.displacement, oblique.displacement, rtol=0, atol=1e-12 * 1e-3)
    along = dj.analysis.static_analysis(structure, {"touch.drive": jnp.array([0.0, 0.0, 4.0])}, tol=1e-12)
    still = dj.analysis.static_analysis(solid_belt(drive=None)[1], tol=1e-12)
    np.testing.assert_allclose(along.displacement, still.displacement, rtol=0, atol=1e-12 * 1e-3)
    np.testing.assert_array_equal(np.asarray(along.contact.status), np.asarray(still.contact.status))
    centre, omega = np.array([-1.0, 0.3]), 3.0
    x = mesh.nodes
    field = omega * np.stack([x[:, 1] - centre[1], -(x[:, 0] - centre[0]), np.zeros(mesh.n_nodes)], axis=1)
    turning = dj.analysis.static_analysis(structure, {"touch.drive": jnp.asarray(field)}, tol=1e-12).contact
    own = field[structure.contact_nodes] / np.linalg.norm(field[structure.contact_nodes], axis=1)[:, None]
    force = np.asarray(turning.force)[structure.contact_nodes]
    np.testing.assert_allclose(force[:, :2], MU * force[:, 2:] * own[:, :2], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(turning.traction), MU * np.asarray(turning.pressure)[:, None] * own,
                               rtol=1e-12, atol=1e-15)
    belts = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    turned = dj.analysis.static_analysis(structure, None, {"touch.drive": belts}, tol=1e-12)
    P, Q = totals(structure, turned.contact)
    np.testing.assert_allclose(Q, MU * P[:, None] * np.eye(3)[:2, :2], rtol=0, atol=1e-12 * P.max())


def test_a_belt_under_quadratic_facets():
    """The oblique belt under a hex20 block, its pairs the means of the points of its quadratic facets (the drive
    projected by the mean of their projectors): every pair slides along the belt, the traction field mu times the
    pressure field along it and the tangential force of the contact mu P along it (1e-12)."""
    mesh, structure = solid_belt(quadratic=True)
    direction = np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)
    state = dj.analysis.static_analysis(structure, tol=1e-12).contact
    P, Q = totals(structure, state)
    np.testing.assert_allclose(Q, MU * P * direction[:2], rtol=1e-12)
    closed = np.asarray(state.gap) < 0.0
    assert closed.mean() > 0.8
    np.testing.assert_array_equal(np.asarray(state.status), np.where(closed, STATUS["sliding"], STATUS["open"]))
    np.testing.assert_allclose(np.asarray(state.traction), MU * np.asarray(state.pressure)[:, None] * direction,
                               rtol=1e-12, atol=1e-15 * float(jnp.max(state.pressure)))


# ---------------------------------------------------------------------------------- the transient analysis
@pytest.mark.parametrize("method", (pytest.param("penalty", marks=pytest.mark.slow),
                                    pytest.param("augmented", marks=pytest.mark.slow), "lagrange"))
def test_the_static_on_a_belt_starts_a_transient_that_stays(method):
    """The block pressed on its belt (V = 2 along +x), its static equilibrium the start of a transient analysis of 10
    steps: it stays (1e-12 of the largest displacement; the augmented Lagrangian at contact_tol 1e-12: 1e-11), every
    pair sliding at every instant after the start, the friction dissipated equal to the work of the belt and to mu P V
    t (1e-12; the augmented Lagrangian 1e-9), the numerical rest of the balance zero (1e-12 of them); in central
    differences (the penalty) likewise; a belt that speeds up along the path (V from 1 to 3): mu P times the integral of
    V, the trapezoidal rule exact on the path."""
    mesh, structure = planar_belt(method=method)
    contact_tol = 1e-12 if method == "augmented" else dj.analysis.static.CONTACT_TOL
    static = dj.analysis.static_analysis(structure, tol=1e-12, contact_tol=contact_tol)
    P, _ = totals(structure, static.contact)
    size = float(jnp.max(jnp.abs(static.displacement)))
    t = jnp.linspace(0.0, 1e-4, 11)
    schemes = ("generalized-alpha", "central-difference") if method == "penalty" else ("generalized-alpha",)
    for scheme in schemes:
        settings = dj.analysis.transient_settings(scheme=scheme, mass="lumped", tol=1e-12, contact_tol=contact_tol)
        result = dj.analysis.transient_analysis(structure, None, {"time": t}, static, settings=settings)
        assert result.status == dfx.RESULTS.successful
        deviation = float(jnp.max(jnp.abs(result.displacement - static.displacement)))
        assert deviation < (1e-11 if method == "augmented" else 1e-12) * size
        np.testing.assert_array_equal(np.asarray(result.contact.status[1:]), STATUS["sliding"])
        energy = {key: np.asarray(value) for key, value in result.energy.items()}
        rtol = 1e-9 if method == "augmented" else 1e-12
        np.testing.assert_allclose(energy["friction"], MU * P * 2.0 * np.asarray(t), rtol=rtol, atol=1e-30)
        np.testing.assert_allclose(energy["drive"], energy["friction"], rtol=rtol, atol=1e-30)
        assert np.max(np.abs(energy["numerical"])) < 1e-12 * energy["drive"][-1]
    if method != "penalty":
        return
    speeds = jnp.stack([1.0 + 2.0 * t / t[-1], jnp.zeros_like(t)], axis=1)
    faster = dj.analysis.transient_analysis(structure, None, {"time": t, "touch.drive": speeds}, static,
                                            settings=dj.analysis.transient_settings(tol=1e-12))
    assert float(jnp.max(jnp.abs(faster.displacement - static.displacement))) < 1e-12 * size
    integral = np.asarray(t) + np.asarray(t) ** 2 / float(t[-1])                      # int (1 + 2 t / T) dt
    np.testing.assert_allclose(np.asarray(faster.energy["drive"]), MU * P * integral, rtol=1e-12, atol=1e-30)


# ------------------------------------------------------------------------------- a mass on a spring on a belt
SPEED, DEPTH, STIFF = 2.0, 1e-6, 1e5


def spring_on_a_belt():
    """``(mesh, structure)``: a strip of 4 quad4 1 x 1 (plane strain, E, nu, rho = 1), its top held ("wall"), its bottom
    held along y ("seat"), the slave of "touch" on the belt y = 0 with the penetration ``DEPTH`` (a given gap), the
    penalty ``STIFF`` (k_c = STIFF E w / h, h = 1, w = 1/2 at the ends and 1 inside: N = k_c DEPTH constant on each
    node, 4 STIFF E DEPTH in all), mu and the drive (SPEED, 0); its bottom starts with the belt (an initial velocity
    SPEED along x). Its free dofs, the x of its bottom nodes, move together: K e, M e and the weights of the pairs are
    proportional (each cell gives its two bottom nodes the same share), so that it is a mass m on a spring k, the sums
    of M and K. (One cell alone, its two free dofs, broke lineax's BiCGStab: its half step exact, 0 / 0.)"""
    mesh = rectangle(4, 1, 4.0, 1.0)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=1.0)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("wall", nodes="y1", x=0.0, y=0.0)
    setup.displacement("seat", nodes="y0", y=0.0)
    setup.initial_velocity("start", nodes="y0", x=SPEED)
    setup.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="belt", friction=MU, drive=(SPEED, 0.0), penalty=STIFF, gap=-DEPTH)
    return mesh, setup.build()


def oscillation(t, x, v, omega, centre, start):
    """(amplitude, periods) of the slip after ``start``: sqrt((x - c)^2 + (v / omega)^2) at each instant, and the
    spacings of the upward crossings of c (interpolated linearly)."""
    t = np.asarray(t)
    slip = t > start
    amplitude = np.sqrt((x[slip] - centre) ** 2 + (v[slip] / omega) ** 2)
    y = x - centre
    k = np.flatnonzero((y[:-1] < 0.0) & (y[1:] >= 0.0) & slip[:-1])
    crossings = t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k])
    return amplitude, np.diff(crossings)


@pytest.mark.slow
def test_a_mass_on_a_spring_on_a_belt():
    """The mass on its spring carried by the belt (constant mu, N held): it sticks, x = V t (to the compliance of the
    penalty, k / k_c = 3.8e-6: 1e-4), until k x = mu N at t_s = mu N / (k V), then oscillates about mu N / k with the
    amplitude V / omega and the period 2 pi / omega (omega^2 = k / m, from K and M of the strip). Generalized-alpha
    (consistent mass) at 50 and 100 steps per period: the errors of the amplitude and of the period below 0.3 (omega
    h)^2 and divided by at least 3 when h is halved (O(h^2); measured 3.5e-3 and 4.6e-4, 2.0e-3 and 4.9e-4); central
    differences (lumped mass) at their stable step, 1780 per period: 2e-5 on the amplitude (measured 1.1e-5) and 1e-5
    on the period (5e-7). Two windows, the second with its times from its start,
    equal one run (1e-12): the restart takes the instant of the anchors of the drive at its first instant."""
    mesh, structure = spring_on_a_belt()
    bottom = mesh.node_sets["y0"]
    K = np.asarray(structure.stiffness().todense())
    N = STIFF * E * DEPTH * 4.0                           # the weights of the pairs sum to 4, h = 1
    centre = MU * N / K.sum()
    errors = []
    for lumped, scheme, per_period in ((False, "generalized-alpha", 50), (False, "generalized-alpha", 100),
                                       (True, "central-difference", None)):
        M = np.asarray(structure.mass(lumped=lumped).todense())
        omega = np.sqrt(K.sum() / M.sum())
        period = 2 * np.pi / omega
        start = centre / SPEED
        h = period / (per_period or 50)
        n = int(round((start + 3.5 * period) / h))
        t = jnp.arange(n + 1) * h
        settings = dj.analysis.transient_settings(scheme=scheme, mass="lumped" if lumped else None, tol=1e-12)
        result = dj.analysis.transient_analysis(structure, None, {"time": t}, None, settings=settings)
        assert result.status == dfx.RESULTS.successful
        x, v = (np.asarray(field[:, bottom, 0]) for field in (result.displacement, result.velocity))
        np.testing.assert_allclose(x, np.broadcast_to(x[:, :1], x.shape), rtol=0, atol=1e-12)
        x, v = x[:, 0], v[:, 0]
        stuck = np.asarray(t) < 0.9 * start
        np.testing.assert_allclose(x[stuck], SPEED * np.asarray(t)[stuck], rtol=0, atol=1e-4 * centre)
        amplitude, periods = oscillation(t, x, v, omega, centre, 1.2 * start)
        error = (np.max(np.abs(amplitude * omega / SPEED - 1.0)), np.max(np.abs(periods / period - 1.0)))
        assert periods.size >= 2
        if per_period is None:
            assert error[0] < 2e-5 and error[1] < 1e-5
            continue
        bound = 0.3 * (omega * h) ** 2
        assert error[0] < bound and error[1] < bound
        errors.append(error)
        if per_period == 50:
            half = n // 2
            first = dj.analysis.transient_analysis(structure, None, {"time": t[:half + 1]}, None, settings=settings)
            state = jax.tree.map(lambda a: a[-1], first.state)
            second = dj.analysis.transient_analysis(structure, None, {"time": t[half:] - t[half]}, state,
                                                    settings=settings)
            np.testing.assert_allclose(np.asarray(second.displacement), np.asarray(result.displacement[half:]),
                                       rtol=0, atol=1e-12 * centre)
    assert errors[0][0] > 3 * errors[1][0] and errors[0][1] > 3 * errors[1][1]


# ---------------------------------------------------------------------------- a mode-coupling instability
@pytest.mark.slow
def test_a_mode_coupling_instability_against_eig():
    """A square of 2 x 2 quad4 (plane strain, its top pressed by 1e-3) on a belt (mu 0.2, V 1e3 along +x): its
    steady sliding linearized by hand, M a + (K + sum k n n^T + mu k s n^T) u = 0 over the bottom nodes (k = c E w / h,
    w h / 2 or h), has one pair of complex modes that grows (the coupling of a tangential and a normal mode: at 3.74
    times the first frequency, sigma / omega 0.033), by ``scipy.linalg.eig`` of its first-order form. The transient
    from the static, kicked by 1e-8 along the velocity of that mode (generalized-alpha, rho_inf 0.5, 50 steps per
    period, 8 / sigma), every pair sliding: the envelope of the motion of a bottom corner (its peaks after 2 / sigma,
    a growth by about 400) grows at sigma within 2 % (measured -0.6 %)."""
    mu, speed = 0.2, 1e3
    mesh, structure = planar_belt(drive=(speed, 0.0), friction=mu, rho=1e-9, nx=2, ny=2, width=1.0, height=1.0)
    static = dj.analysis.static_analysis(structure, tol=1e-12)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    dofmap = structure.dofmap
    K, M = (np.asarray(m.todense()) for m in (structure.stiffness(), structure.mass()))
    bottom = mesh.node_sets["y0"]
    cell = 0.5
    k = C * E / cell * np.where(np.isin(mesh.nodes[bottom, 0], (0.0, 1.0)), cell / 2, cell)
    tangent = K.copy()
    for node, stiffness in zip(bottom, k):
        x, y = dofmap.index[2 * node], dofmap.index[2 * node + 1]
        tangent[y, y] += stiffness                       # k n n^T, n = (0, 1)
        tangent[x, y] += mu * stiffness                  # mu k s n^T, s = (1, 0): t = mu N along the belt
    n = K.shape[0]
    first = np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(M, tangent), np.zeros((n, n))]])
    lam, vectors = sla.eig(first)
    growing = lam.real > 1e-6 * np.abs(lam).max()
    assert growing.sum() == 2                            # one complex pair
    j = np.argmax(lam.real)
    sigma, omega = lam[j].real, abs(lam[j].imag)
    mode = vectors[:, j] / vectors[:n, j][np.argmax(np.abs(vectors[:n, j]))]
    kick = np.asarray(dofmap.expand(np.real(mode[n:]))) * 1e-8
    _, kicked = planar_belt(drive=(speed, 0.0), friction=mu, rho=1e-9, nx=2, ny=2, width=1.0, height=1.0, kick=kick)
    h = 2 * np.pi / omega / 50
    t = jnp.arange(int(round(8.0 / sigma / h)) + 1) * h
    result = dj.analysis.transient_analysis(kicked, None, {"time": t}, static,
                                            settings=dj.analysis.transient_settings(tol=1e-12))
    assert result.status == dfx.RESULTS.successful
    np.testing.assert_array_equal(np.asarray(result.contact.status[1:]), STATUS["sliding"])
    assert float(jnp.max(jnp.abs(result.velocity))) < 0.5 * speed
    signal = np.abs(np.asarray(result.displacement[:, bottom[0], 0] - static.displacement[bottom[0], 0]))
    peaks = np.flatnonzero((signal[1:-1] > signal[:-2]) & (signal[1:-1] >= signal[2:])) + 1
    late = peaks[np.asarray(t)[peaks] > 2.0 / sigma]
    assert signal[late[-1]] / signal[late[0]] > 100.0
    rate = np.polyfit(np.asarray(t)[late], np.log(signal[late]), 1)[0]
    assert abs(rate / sigma - 1.0) < 0.02


# ---------------------------------------------------------------------------------------- the derivatives
@pytest.mark.slow
def test_the_static_derivatives_and_batches_of_the_drive_and_of_mu():
    """The static force of the belt on the 3D block (the reaction of its top along x) in the angle of the belt and in
    mu: ``jax.grad`` against central differences (1e-8); ``jax.vmap`` over three drives and mus equal to the loop
    (1e-12)."""
    mesh, structure = solid_belt()
    top = mesh.node_sets["z1"]

    def pull(angle, mu):
        drive = jnp.stack([jnp.cos(angle), jnp.sin(angle), 0.0])
        result = dj.analysis.static_analysis(structure, {"touch.drive": drive, "touch.friction": mu}, tol=1e-12)
        return -result.reactions[top, 0].sum()

    angle, mu = 0.3, MU
    gradient = jax.grad(pull, argnums=(0, 1))(angle, mu)
    for k, (eps, value) in enumerate(((1e-6, angle), (1e-6, mu))):
        shifted = [(angle, mu), (angle, mu)]
        shifted[0] = tuple(a + eps if i == k else a for i, a in enumerate((angle, mu)))
        shifted[1] = tuple(a - eps if i == k else a for i, a in enumerate((angle, mu)))
        differences = (pull(*shifted[0]) - pull(*shifted[1])) / (2 * eps)
        assert abs(float(gradient[k] / differences) - 1.0) < 1e-8
    angles, mus = jnp.array([0.0, 0.4, 1.2]), jnp.array([0.1, 0.3, 0.5])
    batch = jax.vmap(pull)(angles, mus)
    np.testing.assert_allclose(np.asarray(batch), [float(pull(a, m)) for a, m in zip(angles, mus)], rtol=1e-12)


@pytest.mark.slow
def test_the_transient_derivatives_and_batches_of_the_drive_and_of_mu():
    """The transient of the mass on its spring (25 steps of generalized-alpha, the slip at its end): the displacement
    in the speed of the belt and in mu against central differences (1e-6), ``"forward"`` equal to the gradient (1e-8:
    the tolerance of the iterative solves of the implicit derivatives, measured 3.9e-9 in the speed), and ``jax.vmap``
    over two speeds equal to the loop (1e-11: the round-off of these steps, the penalty 1e5 times E; measured 2.4e-12
    at the end with the exact solves of task T01.7, 3.5e-13 with BiCGStab before, whose other instants reached
    2.7e-12)."""
    mesh, structure = spring_on_a_belt()
    node = mesh.node_sets["y0"][0]
    M = np.asarray(structure.mass().todense())
    period = 2 * np.pi / np.sqrt(np.asarray(structure.stiffness().todense()).sum() / M.sum())
    t = jnp.arange(26) * period / 25

    def travel(speed, mu, derivatives="reverse"):
        values = {"touch.drive": jnp.stack([speed, 0.0]), "touch.friction": mu, "start.x": speed}
        result = dj.analysis.transient_analysis(structure, values, {"time": t}, None,
                                                settings=dj.analysis.transient_settings(tol=1e-12,
                                                                                        derivatives=derivatives))
        return result.displacement[-1, node, 0]

    gradient = jax.grad(travel, argnums=(0, 1))(SPEED, MU)
    for k, (eps, value) in enumerate(((1e-5 * SPEED, SPEED), (1e-5 * MU, MU))):
        plus = travel(*(v + eps if i == k else v for i, v in enumerate((SPEED, MU))))
        minus = travel(*(v - eps if i == k else v for i, v in enumerate((SPEED, MU))))
        assert abs(float(gradient[k] / ((plus - minus) / (2 * eps))) - 1.0) < 1e-6
        forward = jax.jvp(lambda a: travel(*(a if i == k else v for i, v in enumerate((SPEED, MU))), "forward"),
                          (jnp.asarray(value),), (jnp.asarray(1.0),))[1]
        assert abs(float(forward / gradient[k]) - 1.0) < 1e-8
    speeds = jnp.array([1.5, 2.5])
    batch = jax.vmap(lambda s: travel(s, MU))(speeds)
    np.testing.assert_allclose(np.asarray(batch), [float(travel(s, MU)) for s in speeds], rtol=1e-11)
