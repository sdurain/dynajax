"""A rigid master that turns (task T05.6, plan ``to_do/05_liaisons``; decision
``docs/decisions/2026-12-13-rigid-rotation.md``).

``Setup.rigid(..., angle=, rotation_axis=)`` turns a rigid about an axis through its point: the contact sees the turned
plane or cylinder, the friction the motion of its matter, d(X) = p - p0 + (R R0^T - I)(X - p0).

The references are independent of the library:

* the rotations of this file, written in NumPy by the dyadic form cos I + sin [a] + (1 - cos) a a^T;
* the same model whose rigid is declared turned (its normal or its axis), without an angle;
* the same slaves moved in the frame of a rigid at rest: what a frame sees does not depend on its motion;
* the velocity of the matter under a slave held while the rigid spins, w x (x - p), its part along the master;
* the ordinary differential equation of a mass dragged by a turntable, by ``scipy.integrate.solve_ivp``;
* central finite differences for the derivatives, the loop for ``jax.vmap``.
"""
import re

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import dyna_jax as dj
from box import box, rectangle
from devices import gpu_equals_cpu
from dyna_jax.view import _scene
from helpers import reduction

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest), but the test of the GPU
on_the_cpu = pytest.mark.usefixtures("on_the_cpu")
E, NU = 1000.0, 0.3
OPEN, STUCK, SLIDING = dj.model.OPEN, dj.model.STUCK, dj.model.SLIDING
#: the oblique case: a plane of normal NORMAL through POINT, beside the slave, turned about AXIS from DECLARED
AXIS, NORMAL, POINT, DECLARED = np.array([0.3, -1.0, 0.7]), np.array([0.2, -0.1, 1.0]), np.array([3.0, -2.0, 1.5]), 0.4


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def worst(got, expected, scale=None) -> float:
    """The largest difference over ``scale`` (None: the largest value of the expected)."""
    got, expected = np.asarray(got), np.asarray(expected)
    assert got.shape == expected.shape
    return float(np.max(np.abs(got - expected)) / (np.max(np.abs(expected)) if scale is None else scale))


def unit(v):
    return np.asarray(v) / np.linalg.norm(v, axis=-1, keepdims=True)


def turn(angle, axis=None) -> np.ndarray:
    """The rotation of ``angle`` about ``axis`` [3] (right-hand rule), or in plane [2, 2], in NumPy."""
    c, s = np.cos(angle), np.sin(angle)
    if axis is None:
        return np.array([[c, -s], [s, c]])
    x, y, z = a = unit(np.asarray(axis, float))
    return c * np.eye(3) + s * np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) + (1 - c) * np.outer(a, a)


def plate(rigid, contact, *, planar=False, quadratic=False, press=-1e-3, sideways=0.0, rho=None, E=E, nu=NU,
          origin=None, more=None):
    """``(mesh, structure)``: a plate 1 x 0.8 x 0.4 of 3 x 2 x 2 hex8 (hex20 with ``quadratic``; in plane 1 x 0.4 of 4 x
    2 quad4, plane strain) from ``origin`` (the origin), its top ("press") moved by ``press`` along z (y in plane) and
    ``sideways`` along x, its bottom the slave of "touch" (``contact``: its keywords) against the rigid "r" (``rigid``:
    its keywords); ``more(setup, mesh)`` declares the rest. ``press`` and ``sideways`` are numbers or fields of the
    nodes: a path takes one value per node where the field is declared."""
    if planar:
        mesh, top, bottom = rectangle(4, 2, 1.0, 0.4, origin=origin or (0.0, 0.0)), "y1", "y0"
    else:
        mesh, top, bottom = box(3, 2, 2, 1.0, 0.8, 0.4, origin=origin or (0.0, 0.0, 0.0)), "z1", "z0"
    mesh = mesh.with_degree(2) if quadratic else mesh
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=nu, rho=rho)
    if planar:
        setup.elements("bodies", formulation="plane_strain")
    moved = {"x": sideways, "y": press} if planar else {"x": sideways, "y": 0.0, "z": press}
    setup.displacement("press", nodes=top, **moved)
    setup.rigid("r", **rigid)
    setup.contact("touch", slave=bottom, master="r", **contact)
    if more is not None:
        more(setup, mesh)
    return mesh, setup.build()


def same_contact(got, expected, rtol):
    """The statuses of two `ContactState` equal, their gaps within ``rtol`` of the pressing (1e-3), their normal,
    tangential and nodal forces within ``rtol`` of the largest normal force."""
    np.testing.assert_array_equal(np.asarray(got.status), np.asarray(expected.status))
    assert worst(got.gap, expected.gap, 1e-3) < rtol
    for name in ("normal", "tangential", "force"):
        assert worst(getattr(got, name), getattr(expected, name), np.max(expected.normal)) < rtol, name


# ------------------------------------------------------------------------------------------ the declaration
@on_the_cpu
def test_the_declaration_of_a_rotation():
    """``angle=`` and ``rotation_axis=`` are the named values ``"<rigid>.angle"`` (a number) and
    ``"<rigid>.rotation_axis"`` (a vector [3]; none in plane), absent without an angle (the values of a rigid as
    before); refused with what to do: an axis without an angle, an angle without an axis in 3D, an axis null or unknown,
    an angle not finite, an axis in plane, an angle in an axisymmetric model, large sliding against a rigid; a null axis
    and a vector of angles refused as values and on a path, as a null normal; an angle as a function of time; the
    mapping goes and comes back, the keywords in it only when they are given; the summary says the angle and the axis;
    ``with_nodes`` keeps them."""
    flat = {"point": (0.0, 0.0, 0.0), "normal": (0.0, 0.0, 1.0)}
    _, still = plate(flat, {"friction": 0.3})
    assert {k for k in still.values if k.startswith("r.")} == {"r.point", "r.normal"}
    mesh, turning = plate({**flat, "angle": 0.1, "rotation_axis": (0.0, 2.0, 0.0)}, {"friction": 0.3})
    assert {k for k in turning.values if k.startswith("r.")} == {"r.point", "r.normal", "r.angle", "r.rotation_axis"}
    assert turning.values["r.angle"].shape == () and turning.values["r.rotation_axis"].shape == (3,)
    assert "turned by 0.1 rad about (0, 2, 0) through its point" in str(turning)
    assert "turned by" not in str(still)
    _, named = plate({**flat, "angle": 0.1, "rotation_axis": "y"}, {"friction": 0.3})
    np.testing.assert_array_equal(np.asarray(named.values["r.rotation_axis"]), [0.0, 1.0, 0.0])
    line = {"point": (0.0, 0.0), "normal": (0.0, 1.0), "angle": -0.1}
    for given in (line, {**line, "rotation_axis": "z"}):
        _, planar = plate(given, {"friction": 0.3}, planar=True)
        assert {k for k in planar.values if k.startswith("r.")} == {"r.point", "r.normal", "r.angle"}
    assert "turned by -0.1 rad about z through its point" in str(planar)

    setup = dj.model.Setup(mesh)
    for error, text, given in (
            (TypeError, "rigid 'r': rotation_axis= is the axis of the rotation of angle=: give angle= with it",
             {"rotation_axis": "z"}),
            (TypeError, "rigid 'r': angle= in 3D needs rotation_axis=, one of ['x', 'y', 'z'] or a vector [3]",
             {"angle": 0.1}),
            (ValueError, "rigid 'r': rotation_axis= is a nonzero vector, got [0.0, 0.0, 0.0]",
             {"angle": 0.1, "rotation_axis": (0.0, 0.0, 0.0)}),
            (ValueError, "rigid 'r': rotation_axis= is one of ['x', 'y', 'z'] or a vector [3], got 'w'",
             {"angle": 0.1, "rotation_axis": "w"}),
            (ValueError, "rigid 'r': angle=", {"angle": np.nan, "rotation_axis": "z"}),
            (ValueError, "rigid 'r': angle=", {"angle": np.array([0.1, 0.2]), "rotation_axis": "z"})):
        with raises(error, text):
            setup.rigid("r", **flat, **given)
    setup = dj.model.Setup(rectangle(2, 2))
    with raises(ValueError, "rigid 'r': in a planar model a rigid turns about z, the normal of the plane: leave "
                            "rotation_axis= out (or 'z'), got (0.0, 0.0, 1.0)"):
        setup.rigid("r", **line, rotation_axis=(0.0, 0.0, 1.0))
    setup.material("m", E=E, nu=NU)
    setup.elements("e", formulation="axisymmetric")
    setup.displacement("press", nodes="y1", y=-1e-3)
    setup.rigid("r", **line)
    setup.contact("touch", slave="y0", master="r")
    with raises(ValueError, "rigid 'r': angle= in an axisymmetric model, whose plane"):
        setup.build()
    with raises(ValueError, "sliding='large'"):
        plate({**flat, "angle": 0.1, "rotation_axis": "z"}, {"friction": 0.3, "sliding": "large"})

    null = jnp.zeros(3)
    with raises(ValueError, "static_analysis: the value 'r.rotation_axis'"):
        dj.analysis.static_analysis(turning, {"r.rotation_axis": null})
    with raises(ValueError, "static_analysis: the value 'r.rotation_axis' of the path"):
        dj.analysis.static_analysis(turning, None, {"r.rotation_axis": jnp.stack([jnp.ones(3), null])})
    with raises(ValueError, "static_analysis: the value 'r.angle'"):
        dj.analysis.static_analysis(turning, {"r.angle": jnp.zeros(3)})
    with raises(ValueError, "r.angle"):
        dj.analysis.static_analysis(still, {"r.angle": 0.1})                          # a rigid without an angle
    with raises(ValueError, "the values of the path ['r.angle'] are given as functions of time"):
        dj.analysis.transient_analysis(turning, None, {"time": 1e-3 * np.arange(3), "r.angle": lambda t: 2.0 * t})

    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("still", **flat)
    setup.rigid("r", **flat, angle=0.1, rotation_axis=AXIS)
    setup.contact("touch", slave="z0", master="r", friction=0.3, gap=0.0)
    mapping = setup.to_mapping()
    written = {d["name"]: d["values"] for d in mapping["declarations"]}
    assert set(written["still"]) == {"point", "normal"}
    assert set(written["r"]) == {"point", "normal", "angle", "rotation_axis"}
    again = dj.model.Setup.from_mapping(mapping, mesh)
    assert again.to_mapping() == mapping
    u = jnp.asarray(1e-3 * np.random.default_rng(0).normal(size=mesh.nodes.shape))
    structure, again = setup.build(), again.build()
    force = np.asarray(structure.contact_state(u).force)
    for other in (again, structure.with_nodes(mesh.nodes)):
        np.testing.assert_array_equal(np.asarray(other.contact_state(u).force), force)


# ------------------------------------------------------------------------------- the turned geometry, frictionless
@on_the_cpu
@pytest.mark.parametrize("method", ("penalty", "lagrange", pytest.param("augmented", marks=pytest.mark.slow)))
def test_a_turned_rigid_is_the_rigid_declared_turned(method):
    """Frictionless, a plate pressed on a plane turned by its angle (0.004 about an oblique axis through a point beside
    the plate's middle; a part of the plate touches): the displacements, the gaps and the forces of the plane declared
    with the turned normal R n (R in NumPy), within 1e-13 (measured 2.5e-14); the angle declared, or given as a value
    over a declared -0.2 (the normal declared turned back by it); with a given gap (0.0), g0 is the gap at the declared
    angle: a plane declared at 0.002 and turned to 0.004 is the plane declared with R(0.002) n and given the normal
    R(0.004) n (1e-12, measured 1.5e-14). The same in plane strain (about z, counterclockwise) and for a cylinder, its
    axis turned by 1.2."""
    def solve(structure, values=None):
        return dj.analysis.static_analysis(structure, values, tol=1e-13)

    def check(got, expected, rtol=1e-13):
        assert worst(got.displacement, expected.displacement) < rtol
        same_contact(got.contact, expected.contact, rtol)
        status = np.asarray(expected.contact.status)
        assert (status == OPEN).any() and (status != OPEN).any()

    point, n, depth = np.array([0.7, 0.5, -0.0013]), np.array([0.0, 0.0, 1.0]), {"press": -3e-3}
    contact, given = {"method": method}, {"method": method, "gap": 0.0}
    expected = solve(plate({"point": point, "normal": turn(0.004, AXIS) @ n}, contact, **depth)[1])
    _, turned = plate({"point": point, "normal": n, "angle": 0.004, "rotation_axis": AXIS}, contact, **depth)
    check(solve(turned), expected)
    back = turn(0.2, AXIS) @ n
    _, turned = plate({"point": point, "normal": back, "angle": -0.2, "rotation_axis": AXIS}, contact, **depth)
    check(solve(turned, {"r.normal": n, "r.angle": 0.004}), expected)

    _, turned = plate({"point": point, "normal": n, "angle": 0.002, "rotation_axis": AXIS}, given, press=-5e-4)
    _, reference = plate({"point": point, "normal": turn(0.002, AXIS) @ n}, given, press=-5e-4)
    check(solve(turned, {"r.angle": 0.004}), solve(reference, {"r.normal": turn(0.004, AXIS) @ n}), 1e-12)

    point, n, planar = np.array([0.6, -0.0025]), np.array([0.0, 1.0]), {"press": -3e-3, "planar": True}
    _, turned = plate({"point": point, "normal": n, "angle": 0.004}, contact, **planar)
    check(solve(turned), solve(plate({"point": point, "normal": turn(0.004) @ n}, contact, **planar)[1]))

    roller = {"shape": "cylinder", "point": (0.4, 0.4, -20.003), "axis": (0.1, 1.0, 0.0), "radius": 20.0}
    spindle = (0.002, 0.001, 1.0)
    _, turned = plate({**roller, "angle": 1.2, "rotation_axis": spindle}, contact, press=-6e-3)
    axis = turn(1.2, spindle) @ np.array([0.1, 1.0, 0.0])
    check(solve(turned), solve(plate({**roller, "axis": axis}, contact, press=-6e-3)[1]))


# --------------------------------------------------------------------------- the motion of the matter, friction
def imposed(shape, *, cell="hex8", turned=True, angle=DECLARED, axis=AXIS, point=POINT, normal=NORMAL, along=None,
            radius=2.0, gap=0.0, friction=0.3):
    """``(mesh, structure)``: a brick 1 x 0.8 x 0.4 of 2 x 2 x 1 hex8 (hex20; ``"quad4"``: 1 x 0.8 of 2 x 2, plane
    strain) whose bottom, the slave of "touch", is held by imposed displacements ("slave"), against the rigid "r" of
    ``shape`` that turns from ``angle`` about ``axis`` (``turned`` False: it does not)."""
    planar = cell == "quad4"
    mesh = rectangle(2, 2, 1.0, 0.8) if planar else box(2, 2, 1, 1.0, 0.8, 0.4)
    mesh = mesh.with_degree(2) if cell == "hex20" else mesh
    setup = dj.model.Setup(mesh)
    setup.material("m", E=E, nu=NU)
    if planar:
        setup.elements("e", formulation="plane_strain")
    bottom = "y0" if planar else "z0"
    zero = np.zeros(mesh.n_nodes)
    setup.displacement("slave", nodes=bottom, **{c: zero for c in ("xy" if planar else "xyz")})
    motion = {"angle": angle} if turned else {}
    if turned and not planar:
        motion["rotation_axis"] = axis
    values = {"plane": {"normal": normal}, "sphere": {"radius": radius}, "cylinder": {"axis": along, "radius": radius}}
    setup.rigid("r", shape=shape, point=point, **values[shape], **motion)
    setup.contact("touch", slave=bottom, master="r", friction=friction, gap=gap)
    return mesh, setup.build()


def held(structure, u, path):
    """The static path of the slaves imposed at ``u`` [n_inc, n_nodes, d], with the values ``path``."""
    moved = {f"slave.{c}": u[..., j] for j, c in enumerate("xyz"[:u.shape[-1]])}
    return dj.analysis.static_analysis(structure, None, {**moved, **path}).contact


@on_the_cpu
@pytest.mark.parametrize("cell", ("hex8", pytest.param("quad4", marks=pytest.mark.slow),
                                  pytest.param("hex20", marks=pytest.mark.slow)))
def test_what_the_contact_sees_does_not_depend_on_the_motion_of_the_frame(cell):
    """A plane that turns by 2.5 rad in 7 increments about an oblique axis (from the declared angle 0.4), its point
    (3, -2, 1.5) moving too, under slaves imposed at the places that follow it with small motions of their own (random,
    pressing 2e-3), a random gap given per slave node, mu 0.3: the gaps, the forces, the statuses and the slips of the
    same slaves moved on the plane at rest at its declared orientation, turned with the plane, within 1e-11 (measured
    5.5e-12; the round-off of the rigid motions, 5 long, over the slips, 1e-3): open, stuck and sliding pairs."""
    planar = cell == "quad4"
    axis, normal, point = (None, NORMAL[1:], POINT[:2]) if planar else (AXIS, NORMAL, POINT)
    rng = np.random.default_rng(3)
    n, d = 7, 2 if planar else 3
    angle = DECLARED + np.linspace(0.0, 2.5, n + 1)[1:]
    places = point + np.cumsum(0.3 * rng.normal(size=(n, d)), axis=0)
    R0 = turn(DECLARED, axis)
    n0 = unit(R0 @ normal)
    gap = 5e-4 * rng.normal(size={"hex8": 9, "quad4": 3, "hex20": 21}[cell])
    mesh, turning = imposed("plane", cell=cell, point=point, normal=normal, gap=gap)
    _, still = imposed("plane", cell=cell, point=point, normal=n0, gap=gap, turned=False)
    X = mesh.nodes[:, :d]
    own = np.cumsum(1e-3 * rng.normal(size=(n, *X.shape)), axis=0) - 2e-3 * n0
    Q = np.stack([turn(a, axis) @ R0.T for a in angle])
    u = np.stack([places[k] + (X + own[k] - point) @ Q[k].T - X for k in range(n)])
    got, expected = held(turning, u, {"r.angle": angle, "r.point": places}), held(still, own, {})
    np.testing.assert_array_equal(np.asarray(got.status), np.asarray(expected.status))
    assert set(np.unique(np.asarray(expected.status))) == {OPEN, STUCK, SLIDING}
    for name in ("gap", "normal"):
        assert worst(getattr(got, name), getattr(expected, name)) < 1e-11, name
    for name in ("tangential", "slip", "force", "traction"):
        assert worst(getattr(got, name), np.einsum("kij,kpj->kpi", Q, np.asarray(getattr(expected, name)))) < 1e-11


@on_the_cpu
@pytest.mark.parametrize("shape, axis, radius", (("plane", NORMAL, None), ("cylinder", (0.3, 1.0, 0.0), 2.0),
                                                 ("cylinder", (0.0, 0.0, 1.0), 200.0), ("sphere", (0.4, 1.0, 0.8), 2.0),
                                                 pytest.param("hex20 sphere", (0.4, 1.0, 0.8), 20.0,
                                                              marks=pytest.mark.slow)))
def test_a_rigid_spins_under_held_slaves(shape, axis, radius):
    """A plane that spins about its normal, a cylinder about its axis or about another one, a sphere about an oblique
    axis, by 40 rad in 400 increments under slaves held at a penetration of 1e-3: at every increment each closed pair
    slides with |t| = mu N (1e-12), along the velocity w x (X - p) of the matter under it (its part along the master;
    the friction drags the slave with the matter), to the half angle of the increment, 0.05 rad, that the chord leads
    it by: the cosine above cos(0.05) - 3e-4 = 0.99845 (measured 0.99867 at the least), after 40 rad as after 3. The
    torque of the plane about its axis is that of mu N at each node, sum mu N |r|, within 0.2 % (measured 0.13 %)."""
    mu, along = 0.3, np.array([0.3, 1.0, 0.0])
    point = np.array([0.3, -2.0, 0.0]) if shape == "plane" else np.array([0.3, 0.45, -radius])
    cell, shape = ("hex20", "sphere") if shape == "hex20 sphere" else ("hex8", shape)
    mesh, structure = imposed(shape, cell=cell, axis=axis, point=point, along=along, radius=radius, gap=-1e-3,
                              friction=mu)
    angle = DECLARED + np.linspace(0.0, 40.0, 401)[1:]
    state = held(structure, np.zeros((400, mesh.n_nodes, 3)), {"r.angle": angle})
    t, N = np.asarray(state.tangential), np.asarray(state.normal)
    X, w = mesh.nodes[structure.contact_nodes], unit(np.asarray(axis, float))
    arm = X - point
    velocity = np.cross(w, arm)
    least, closed_pairs = 1.0, 0
    for k in range(400):
        if shape == "plane":
            normal = np.broadcast_to(unit(turn(angle[k], axis) @ NORMAL), X.shape)
        elif shape == "sphere":
            normal = unit(arm)
        else:
            a = turn(angle[k], axis) @ unit(along)
            normal = unit(arm - (arm @ a)[:, None] * a)
        closed = N[k] > 0.0
        closed_pairs += closed.sum()
        np.testing.assert_array_equal(np.asarray(state.status[k]), np.where(closed, SLIDING, OPEN))
        np.testing.assert_allclose(np.linalg.norm(t[k], axis=-1), mu * N[k], rtol=1e-12, atol=1e-15)
        matter = velocity - np.sum(velocity * normal, -1, keepdims=True) * normal
        if closed.any():
            least = min(least, np.sum(unit(t[k][closed]) * unit(matter[closed]), -1).min())
    assert closed_pairs > 400
    assert worst(least, 1.0) < 1.0 - np.cos(0.05) + 3e-4
    if shape == "plane":
        assert worst(np.sum(np.cross(arm, t) @ w, -1), mu * N @ np.linalg.norm(velocity, axis=-1)) < 2e-3


@on_the_cpu
@pytest.mark.parametrize("shape, cell", (("cylinder", "hex8"), ("sphere", "hex8"),
                                         pytest.param("sphere", "hex20", marks=pytest.mark.slow)))
def test_the_friction_of_a_soft_contact_does_not_wear_off(shape, cell):
    """A cylinder that spins about its axis, a sphere about an oblique one, 2 of radius, by 40 rad in 1000 increments
    under slaves held at a penetration delta of 0.1, mu 1: the elastic slip mu delta is 5 % of the radius, more than an
    increment (the pairs stick in the first ones). After 2 rad the friction is stationary to the end, within 1e-9
    (measured 1.0e-11): the slip of the matter that turns keeps no part along the normal (kept, it took the anchors to
    the axis: the friction reversed after 20 rad). It is mu N along the velocity w x (X - p + mu delta t / |t|) of the
    matter at the anchor, which the elastic slip takes ahead of the slave, half an increment later (the chord): the
    cosine 1 within 1e-12 (measured 3.3e-16; not on the quadratic facets, each pair the mean of its points)."""
    mu, axis, along = 1.0, {"cylinder": (0.3, 1.0, 0.0), "sphere": (0.4, 1.0, 0.8)}[shape], (0.3, 1.0, 0.0)
    point = np.array([0.3, 0.45, -2.0])
    mesh, structure = imposed(shape, cell=cell, axis=axis, point=point, along=along, gap=-0.1, friction=mu)
    state = held(structure, np.zeros((1000, mesh.n_nodes, 3)), {"r.angle": DECLARED + 0.04 * np.arange(1, 1001)})
    t, N = np.asarray(state.tangential), np.asarray(state.normal)
    assert (N > 0.0).all()
    np.testing.assert_array_equal(np.asarray(state.status[50:]), SLIDING)
    assert worst(t[50:], np.broadcast_to(t[-1], t[50:].shape)) < 1e-9
    np.testing.assert_allclose(np.linalg.norm(t[-1], axis=-1), mu * N[-1], rtol=1e-12)
    if cell == "hex8":
        arm = mesh.nodes[structure.contact_nodes] - point
        a = unit(along) if shape == "cylinder" else np.zeros(3)
        normal = unit(arm - (arm @ a)[:, None] * a)
        anchor = arm - mu * np.asarray(state.gap[-1])[:, None] * unit(t[-1])
        velocity = np.cross(unit(axis), anchor) @ turn(0.02, axis).T
        velocity = velocity - np.sum(velocity * normal, -1, keepdims=True) * normal
        assert worst(np.sum(unit(t[-1]) * unit(velocity), -1), np.ones(len(arm))) < 1e-12


@on_the_cpu
@pytest.mark.parametrize("method", ("lagrange", "augmented"))
def test_a_stuck_slave_follows_the_matter_at_any_angle(method):
    """A plate pressed on a table, mu 1e6 (it sticks), its top moved with the table: the table turns by 2 rad in 5
    increments from a declared angle of 0.4 about its normal, its point (far from the plate) moving by (0.5, 0.2, 0) at
    once. The bottom follows its matter, u = p - p0 + (R R0^T - I)(X - p0), z but for the pressing: to the exactness of
    the constraints, within 1e-10 of the largest displacement (about 5; measured lagrange 2.7e-16, augmented 7.0e-15 at
    contact_tol 1e-12), every pair stuck. (nu = 0 and a pressing of 1, in this linear model: the strain of the small
    rotations, 1 - cos(2), stays in the plane and opens no pair.)"""
    point = np.array([3.0, -2.0, 0.0])
    mesh, structure = plate({"point": point, "normal": (0.0, 0.0, 1.0), "angle": DECLARED, "rotation_axis": "z"},
                            {"method": method, "friction": 1e6}, nu=0.0)
    X = mesh.nodes
    angle = DECLARED + np.linspace(0.0, 2.0, 6)[1:]
    places = point + np.linspace(0.0, 1.0, 6)[1:, None] * np.array([0.5, 0.2, 0.0])
    Q = np.stack([turn(a - DECLARED, (0.0, 0.0, 1.0)) for a in angle])
    follows = np.stack([places[k] + (X - point) @ Q[k].T - X for k in range(5)])
    path = {"press.x": follows[..., 0], "press.y": follows[..., 1], "press.z": np.full((5, X.shape[0]), -1.0),
            "r.angle": angle, "r.point": places}
    result = dj.analysis.static_analysis(structure, None, path, tol=1e-13, contact_tol=1e-12)
    np.testing.assert_array_equal(np.asarray(result.contact.status), STUCK)
    bottom = mesh.node_sets["z0"]
    assert worst(np.asarray(result.displacement)[:, bottom], follows[:, bottom]) < 1e-10


@on_the_cpu
@pytest.mark.parametrize("shape", ("plane", "sphere"))
def test_a_small_rotation_in_place_drags_the_slave(shape):
    """A plate pressed by 1e-3 on a table (mu = 1, method ``"lagrange"``) whose table turns by 1e-3 about its normal
    through the centre of the plate, its top carried along: the bottom follows, u = (R - I)(X - p) along the table,
    within 1e-10 of the largest (6e-4; measured 3.0e-16). On a sphere of radius 50 turned by 1e-3 about the vertical
    axis through its centre, below the plate: the stuck nodes follow it along the sphere, and the gap of the geometry is
    the one without the rotation (1e-14: measured 0). With the penalty the bottom follows to the elastic slip t / k of
    its pairs (below)."""
    centre = np.array([0.5, 0.4, 0.0])
    rigid = {"point": centre, "normal": (0.0, 0.0, 1.0)} if shape == "plane" else \
        {"shape": "sphere", "point": centre - [0.0, 0.0, 50.0], "radius": 50.0}
    rigid.update(angle=0.0, rotation_axis="z")
    theta = 1e-3
    for method in ("lagrange", "penalty"):
        mesh, structure = plate(rigid, {"method": method, "friction": 1.0, "gap": 0.0}, rho=None)
        X, bottom, n = mesh.nodes, mesh.node_sets["z0"], mesh.n_nodes
        follows = (X - centre) @ (turn(theta, (0.0, 0.0, 1.0)) - np.eye(3)).T
        pressed = {"press.x": np.zeros(n), "press.y": np.zeros(n), "press.z": np.full(n, -1e-3)}
        turned = {"press.x": follows[:, 0], "press.y": follows[:, 1], "press.z": np.full(n, -1e-3)}
        path = {key: np.stack([pressed[key], turned[key]]) for key in pressed}
        result = dj.analysis.static_analysis(structure, None, {**path, "r.angle": np.array([0.0, theta])}, tol=1e-13)
        u, state = np.asarray(result.displacement), result.contact
        assert (np.asarray(state.status) == STUCK).all()
        arm = X[bottom] - np.asarray(rigid["point"])
        normal = np.broadcast_to([0.0, 0.0, 1.0], arm.shape) if shape == "plane" else unit(arm)
        moved = u[1][bottom] - u[0][bottom] - follows[bottom]
        if method == "penalty":                            # the elastic slip of the pairs, t / k, k = N / penetration
            elastic = np.asarray(state.tangential) * (-np.asarray(state.gap) / np.asarray(state.normal))[..., None]
            moved = moved + elastic[1] - elastic[0]
        moved = moved - np.sum(moved * normal, -1, keepdims=True) * normal
        assert worst(moved, 0.0 * moved, np.abs(follows).max()) < 1e-10
        bare = structure.contact_state(np.zeros_like(X), {"r.angle": 0.0}).gap
        assert worst(structure.contact_state(np.zeros_like(X), {"r.angle": theta}).gap, bare, 1.0) < 1e-14


@on_the_cpu
def test_the_friction_opposes_the_slip_over_the_matter():
    """The plate of 3 x 2 x 2 hex8 pressed on a table (mu 0.3, the penalty), its top held, the table turned by 0.05 in
    10 increments about an oblique axis close to its normal, beside the plate: at each increment the tangential force of
    every sliding pair is opposed to its slip over the matter computed in NumPy, r = u - d(X) its motion relative to it,
    d(X) = (R - I)(X - p), less the place where the pair stood on the matter at the end of the previous increment: the
    cosine 1 within 1e-10 once its elastic slip is taken out (measured 2.2e-16), |t| = mu N (1e-10), and below it where
    a pair sticks. The reactions of the top balance the forces and the moments of the contact (1e-9 of the largest;
    measured 1.0e-14)."""
    mu, point, axis = 0.3, np.array([0.3, 0.4, 0.0]), np.array([0.002, -0.001, 1.0])
    mesh, structure = plate({"point": point, "normal": (0.0, 0.0, 1.0), "angle": 0.0, "rotation_axis": axis},
                            {"friction": mu})
    angle = np.linspace(0.0, 0.05, 11)[1:]
    result = dj.analysis.static_analysis(structure, None, {"r.angle": angle}, tol=1e-13)
    state, bottom = result.contact, structure.contact_nodes
    X, u = mesh.nodes[bottom], np.asarray(result.displacement)[:, bottom]
    t, N, status = np.asarray(state.tangential), np.asarray(state.normal), np.asarray(state.status)
    assert (status != OPEN).all() and (status == STUCK).any() and (status[-1] == SLIDING).sum() > 8
    np.testing.assert_allclose(np.linalg.norm(t, axis=-1)[status == SLIDING], mu * N[status == SLIDING], rtol=1e-10)
    assert (np.linalg.norm(t, axis=-1)[status == STUCK] < mu * N[status == STUCK]).all()
    k = N / np.maximum(-np.asarray(state.gap), 1e-300)
    least = 1.0
    for j in range(1, 10):
        n = turn(angle[j], axis)[:, 2]
        on_matter = [(X + u[i] - point) @ turn(angle[i], axis) for i in (j - 1, j)]               # in its frame
        anchors = [on_matter[0] + (t[j - 1] / k[j - 1][:, None]) @ turn(angle[j - 1], axis), on_matter[1]]
        slip = (anchors[1] - anchors[0]) @ turn(angle[j], axis).T               # from the anchor of the last increment
        slip = slip - (slip @ n)[:, None] * n
        sliding = status[j] == SLIDING
        least = min(least, -np.sum(unit(slip[sliding]) * unit(t[j][sliding]), -1).max())
    assert worst(least, 1.0) < 1e-10
    force = np.asarray(result.contact.force) + np.asarray(result.reactions)
    for balance in (force, np.cross(mesh.nodes - point, force)):
        assert worst(balance.sum(axis=1), np.zeros((10, 3)), N[-1].sum()) < 1e-9


# ---------------------------------------------------------------------------------------- the transient analysis
def carried_block(contact, *, depth=0.0, rho=1.0, g=10.0, together=False, start=None, **rigid):
    """``(mesh, structure, mass)``: a block 0.4 x 0.3 x 0.2 of 2 x 2 x 1 hex8 at the origin, under its weight
    ("weight"), on the table z = 0 ("r": ``rigid``) with the given gap ``-depth``; ``together``: every node moves as the
    first one (``Setup.constraint``: a rigid body that translates), otherwise damped ("loss"); ``start``: its initial
    velocity [n_nodes, 3]."""
    mesh = box(2, 2, 1, 0.4, 0.3, 0.2)
    setup = dj.model.Setup(mesh)
    setup.material("m", E=E, nu=NU, rho=rho)
    setup.gravity("weight", z=-g)
    if together:
        for c in "xyz":
            setup.constraint(c, [(np.arange(1, mesh.n_nodes), c, 1.0), ([0], c, -1.0)])
    else:
        setup.damping(stiffness=1e-2)
    if start is not None:
        setup.initial_velocity("start", nodes=np.arange(mesh.n_nodes), **{c: start[:, j] for j, c in enumerate("xyz")})
    setup.rigid("r", **{"normal": (0.0, 0.0, 1.0), "rotation_axis": "z", "angle": 0.0, **rigid})
    setup.contact("touch", slave="z0", master="r", gap=-depth, **contact)
    return mesh, setup.build(), rho * 0.4 * 0.3 * 0.2


@on_the_cpu
@pytest.mark.parametrize("scheme", ("generalized-alpha", "central-difference"))
def test_a_mass_dragged_by_a_turntable_follows_its_equation(scheme):
    """A block that only translates, under its weight on a turntable (2 rad/s about a vertical axis 1.5 m beside it,
    declared at 0.4, 3 rad in 1.5 s), mu 0.3, the penalty: the friction cannot hold it on its circle (omega^2 r = 6 >
    mu g = 3), it slides all along and leaves by 2.8 m. Its displacement, against m u'' = sum_i mu N_i v_i / |v_i|, v_i
    = omega e_z x (X_i + u - p) - u' the velocity of the matter relative to the node i, N_i its share of the weight
    (`scipy.integrate.solve_ivp`, 1e-11): generalized-alpha of 300 steps within 5e-3 of the largest (measured 2.7e-3,
    and 1.4e-3 with 600: the chord of the increments, of first order), central differences of 3000 steps within 5e-4
    (2.7e-4). The energy dissipated by the friction, the integral of mu N_i |v_i|, and the work of the table, that of mu
    N_i v_i / |v_i| . omega e_z x (X_i + u - p), the opposite of ``"numerical"``, within the same of the largest work
    (measured 7.4e-4 and 2.8e-3; 8.3e-5 and 2.0e-4)."""
    mu, omega, g, p, duration = 0.3, 2.0, 10.0, np.array([-1.5, 0.4, 0.0]), 1.5
    weight = 0.4 * 0.3 * 0.2 * g
    mesh, structure, mass = carried_block({"friction": mu}, depth=1e-4, together=True, point=p, angle=DECLARED)
    state = structure.contact_state(np.zeros_like(mesh.nodes))
    values = {"touch.penalty": structure.values["touch.penalty"] * weight / state.normal.sum()}        # N = the weight
    share = np.asarray(state.normal / state.normal.sum())
    X = mesh.nodes[structure.contact_nodes]
    steps = 3000 if scheme == "central-difference" else 300
    t = np.linspace(0.0, duration, steps + 1)

    def rates(_, y):
        u, v = np.append(y[:2], 0.0), np.append(y[2:4], 0.0)
        matter = omega * np.cross([0.0, 0.0, 1.0], X + u - p)
        relative = matter - v
        speed = np.linalg.norm(relative, axis=-1, keepdims=True)
        force = mu * weight * share[:, None] * relative / speed
        return np.concatenate([v[:2], force.sum(0)[:2] / mass, [np.sum(mu * weight * share * speed[:, 0])],
                               [np.sum(force * matter)]])

    ode = solve_ivp(rates, (0.0, duration), np.zeros(6), t_eval=t, rtol=1e-11, atol=1e-13)
    settings = dj.analysis.transient_settings(scheme=scheme, tol=1e-11, **(
        {"mass": "lumped"} if scheme == "central-difference" else {}))
    result = dj.analysis.transient_analysis(structure, values, {"time": t, "r.angle": DECLARED + omega * t},
                                            settings=settings)
    assert result.status == dfx.RESULTS.successful
    assert (np.asarray(result.contact.status)[1:] == SLIDING).all()
    u = np.asarray(result.displacement)
    assert np.ptp(u, axis=1).max() < 1e-12
    largest = np.abs(ode.y[:2]).max()
    assert largest > 1.0
    tolerance = 5e-4 if scheme == "central-difference" else 5e-3
    assert worst(u[:, 0, :2], ode.y[:2].T, largest) < tolerance
    assert worst(result.energy["friction"], ode.y[4], ode.y[5].max()) < tolerance
    assert worst(-np.asarray(result.energy["numerical"]), ode.y[5], ode.y[5].max()) < tolerance


@on_the_cpu
@pytest.mark.parametrize("method", ("lagrange", pytest.param("penalty", marks=pytest.mark.slow),
                                    pytest.param("augmented", marks=pytest.mark.slow)))
def test_a_turntable_carries_a_block(method):
    """A free block on a turntable of 0.1 rad/s about a vertical axis beside it, declared at 0.4, its weight growing
    from zero over 0.2 s (200 steps of generalized-alpha), started at the velocity of the table, mu 1: it sticks (its
    centripetal force 5e-4 of its weight) and its bottom follows the matter, u = (R(omega t) - I)(X - p) along the
    table, within 1e-9 of the largest (1e-2; measured lagrange 1.1e-14, augmented 5.4e-10, its contact_tol, and penalty
    1.1e-14 once the elastic slip t / k of its pairs is taken out)."""
    omega, p, duration = 0.1, np.array([-0.3, 0.5, 0.0]), 0.2
    nodes = box(2, 2, 1, 0.4, 0.3, 0.2).nodes
    start = omega * np.cross([0.0, 0.0, 1.0], nodes - p)
    mesh, structure, _ = carried_block({"friction": 1.0, "method": method}, start=start, point=p, angle=DECLARED)
    t = np.linspace(0.0, duration, 201)
    path = {"time": t, "r.angle": DECLARED + omega * t, "weight.z": -10.0 * t / duration}
    result = dj.analysis.transient_analysis(structure, None, path,
                                            settings=dj.analysis.transient_settings(tol=1e-13, contact_tol=1e-12))
    assert result.status == dfx.RESULTS.successful
    state, bottom = result.contact, structure.contact_nodes
    assert (np.asarray(state.status)[1:] == STUCK).all()
    X = nodes[bottom]
    follows = np.stack([(X - p) @ (turn(omega * s, (0.0, 0.0, 1.0)) - np.eye(3)).T for s in t])
    moved = np.asarray(result.displacement)[:, bottom]
    if method == "penalty":
        k = np.asarray(state.normal[-1] / -state.gap[-1])
        moved = moved + np.asarray(state.tangential) / k[None, :, None]
    assert worst(moved[..., :2], follows[..., :2]) < 1e-9


@on_the_cpu
@pytest.mark.parametrize("method", ("penalty", pytest.param("lagrange", marks=pytest.mark.slow),
                                    pytest.param("augmented", marks=pytest.mark.slow)))
def test_a_transient_starts_from_a_static_at_another_angle(method):
    """A plate held by its top, a table that turns under it by 1.2 rad (about its normal, 0.6 m beside it) and rises by
    1e-3 from the declared angle 0.4, in 24 static increments, mu 0.3: the transient that starts from the increment 12
    and stays at its angle stays there (the displacements within 1e-10 of the static, its forces 1e-9; measured
    1.1e-12 and 6.9e-12, augmented 3.2e-11 and 5.3e-11); the one that goes on with the table, its inertia negligible
    (rho 1e-12), gives the increments 13 to 24 (1e-8, measured 3.1e-11); restarted at its middle (`TransientState`),
    it is the same run (1e-12, measured 0)."""
    point = np.array([-0.6, 0.2, 0.0])
    mesh, structure = plate({"point": point, "normal": (0.0, 0.0, 1.0), "angle": DECLARED, "rotation_axis": "z"},
                            {"method": method, "friction": 0.3}, rho=1e-12)
    angle = DECLARED + np.linspace(0.0, 1.2, 25)
    rise = point + np.linspace(0.0, 1e-3, 25)[:, None] * np.array([0.0, 0.0, 1.0])
    tight = {"tol": 1e-12, "contact_tol": 1e-12}

    def static(n):
        return dj.analysis.static_analysis(structure, None, {"r.angle": angle[1:n], "r.point": rise[1:n]}, **tight)

    half, whole = static(13), static(25)
    last = jax.tree.map(lambda a: a[-1], (half.displacement, half.contact))
    settings = dj.analysis.transient_settings(**tight)

    def transient(t, angles, points, start):
        return dj.analysis.transient_analysis(structure, None, {"time": t, "r.angle": angles, "r.point": points}, start,
                                              settings=settings)

    t = np.arange(13) * 1e-3
    stays = transient(t[:4], np.full(4, angle[12]), np.broadcast_to(rise[12], (4, 3)), half)
    for k in range(4):
        assert worst(stays.displacement[k], last[0]) < 1e-10
        assert worst(stays.contact.tangential[k], last[1].tangential) < 1e-9
    on = transient(t, angle[12:], rise[12:], half)
    assert (np.asarray(on.contact.status)[-1] == SLIDING).any()
    assert worst(on.displacement[1:], whole.displacement[12:]) < 1e-8
    again = transient(t[6:] - t[6], angle[18:], rise[18:], jax.tree.map(lambda a: a[6], on.state))
    assert worst(again.displacement, on.displacement[6:]) < 1e-12


@pytest.mark.slow
@on_the_cpu
def test_a_drive_and_a_rotation_add():
    """A plate held by its top on a table that spins at 3 rad/s about its normal, beside it (mu 0.3, the penalty, 60
    steps of 1 ms from rest, inertia negligible): by its angle alone, by the drive ``"rotation"`` of the contact alone
    (the matter turning under a table at rest: the reference, `tests/test_contact_rotation.py`), or the angle at 5 rad/s
    against the drive at -2: the same displacements within the chord of a step, half of 3 to 5 mrad (5e-3 of the
    largest tangential displacement; measured 1.4e-3 and 3.4e-3). On a table tilted by its angle, declared, with a
    constant drive oblique to it: the static steady sliding of the table declared with the turned normal (the drive
    stays in the global axes), within 1e-12 (measured 1.2e-13)."""
    point = np.array([-0.4, 0.2, 0.0])
    table = {"point": point, "normal": (0.0, 0.0, 1.0)}
    turning = {"friction": 0.3, "gap": 0.0, "drive": "rotation", "axis": "z", "centre": point}
    t = np.arange(61) * 1e-3
    lateral = []
    for rate, omega in ((0.0, 3.0), (3.0, 0.0), (5.0, -2.0)):
        _, structure = plate({**table, "angle": DECLARED, "rotation_axis": "z"}, {**turning, "omega": omega}, rho=1e-12)
        result = dj.analysis.transient_analysis(structure, None, {"time": t, "r.angle": DECLARED + rate * t},
                                                settings=dj.analysis.transient_settings(tol=1e-12))
        assert result.status == dfx.RESULTS.successful
        lateral.append(np.asarray(result.displacement)[1:, :, :2])
    assert (np.asarray(result.contact.status)[-1] == SLIDING).all()
    for other in lateral[1:]:
        assert worst(other, lateral[0]) < 5e-3

    contact = {"friction": 0.3, "drive": (1.0, 2.0, 0.5)}
    n, low = np.array([0.0, 0.0, 1.0]), np.array([0.7, 0.5, -0.0013])
    _, turned = plate({"point": low, "normal": n, "angle": 0.004, "rotation_axis": AXIS}, contact, press=-3e-3)
    _, declared = plate({"point": low, "normal": turn(0.004, AXIS) @ n}, contact, press=-3e-3)
    got, expected = (dj.analysis.static_analysis(s, tol=1e-13) for s in (turned, declared))
    assert (np.asarray(expected.contact.status) == SLIDING).any()
    assert worst(got.displacement, expected.displacement) < 1e-12
    same_contact(got.contact, expected.contact, 1e-12)


# ---------------------------------------------------------------------- the other methods, analyses and outputs
@on_the_cpu
@pytest.mark.parametrize("method", ("penalty", pytest.param("augmented", marks=pytest.mark.slow),
                                    pytest.param("lagrange", marks=pytest.mark.slow)))
def test_the_same_motion_declared_about_another_point(method):
    """A rigid motion is a rotation about any of its points and the translation of that point: a tilted table that turns
    by 0.6 rad about an oblique axis close to its normal, in 12 increments, mu 0.3, declared by the point P, and the
    same one declared by the point P' 2 m away in its plane, whose path is P + R (P' - P): the same displacements,
    forces and statuses under a plate held by its top, for each method, within 1e-9 (measured 4.6e-14), stuck and
    sliding pairs."""
    axis, tilt = np.array([0.002, -0.004, 1.0]), np.array([0.002, 0.001, 1.0])
    first = np.array([0.4, 0.3, -0.001])
    along = unit(np.cross(tilt, [0.3, 1.0, 0.0]))
    second = first + 2.0 * along
    angle = 0.6 * np.linspace(0.0, 1.0, 13)[1:] ** 3
    moved = np.stack([first + turn(a, axis) @ (second - first) for a in angle])
    results = []
    for point, path in ((first, {}), (second, {"r.point": moved})):
        _, structure = plate({"point": point, "normal": tilt, "angle": 0.0, "rotation_axis": axis},
                             {"method": method, "friction": 0.3, "gap": -1e-4}, press=-1e-3)
        results.append(dj.analysis.static_analysis(structure, None, {"r.angle": angle, **path}, tol=1e-12,
                                                   contact_tol=1e-11))
    got, expected = results
    assert set(np.unique(np.asarray(expected.contact.status))) >= {STUCK, SLIDING}
    assert worst(got.displacement, expected.displacement) < 1e-9
    same_contact(got.contact, expected.contact, 1e-8)


@pytest.mark.slow
@on_the_cpu
def test_the_reduced_model_turns_with_the_rigid():
    """The reduced model of a plate on a table that spins and tilts under it (mu 0.3, the penalty, a complete basis):
    the static path of 6 increments (0.3 rad) and the transient of 10 steps that goes on from it are those of the full
    model, the displacements at its kept nodes within 1e-9 of the largest, the forces of the pairs within 1e-8 (measured
    1.9e-11 and 6.7e-12), and their statuses, but at the start of the transient: the pairs that slid in the last
    increment of the static are there on the disc mu N, stuck or sliding by round-off."""
    axis = np.array([0.002, -0.004, 1.0])
    mesh, structure = plate({"point": (-0.3, 0.2, 0.0), "normal": (0.0, 0.0, 1.0), "angle": DECLARED,
                             "rotation_axis": axis}, {"friction": 0.3, "gap": -1e-4}, rho=1e-6)
    reduced = reduction(structure, complete=True)
    angle = DECLARED + np.linspace(0.0, 0.3, 7)[1:]
    t = np.arange(11) * 1e-3
    settings = dj.analysis.transient_settings(tol=1e-12)
    runs = []
    for model in (structure, reduced):
        static = dj.analysis.static_analysis(model, None, {"r.angle": angle}, tol=1e-12)
        moving = dj.analysis.transient_analysis(model, None, {"time": t, "r.angle": angle[-1] + 40.0 * t}, static,
                                                settings=settings)
        runs.append((static, moving))
    for first, full, small in zip((0, 1), *runs):
        np.testing.assert_array_equal(np.asarray(small.contact.status[first:]), np.asarray(full.contact.status[first:]))
        assert worst(small.displacement, np.asarray(full.displacement)[:, np.asarray(reduced.nodes)]) < 1e-9
        for name in ("normal", "tangential"):
            assert worst(getattr(small.contact, name), getattr(full.contact, name)) < 1e-8
    assert (np.asarray(full.contact.status)[-1] == SLIDING).any()


@on_the_cpu
def test_the_linearized_system_of_a_tilted_table():
    """`analysis.linearize` about the steady sliding of a plate on a belt (mu 0.3, a drive) whose table is tilted by its
    angle, declared or at the end of a path: the stiffness K_T of the table declared with the turned normal, within
    1e-12 of its largest entry (measured 1.4e-17), so that its complex modes are the same."""
    n, point = np.array([0.0, 0.0, 1.0]), np.array([0.7, 0.5, -0.0013])
    contact = {"friction": 0.3, "drive": (1.0, 2.0, 0.0)}
    _, declared = plate({"point": point, "normal": turn(0.004, AXIS) @ n}, contact, press=-3e-3, rho=1e-6)
    expected = dj.analysis.linearize(declared, dj.analysis.static_analysis(declared, tol=1e-13))
    assert not expected.symmetric
    for angle, path in ((0.004, None), (0.0, {"r.angle": np.array([0.001, 0.004])})):
        _, turned = plate({"point": point, "normal": n, "angle": angle, "rotation_axis": AXIS}, contact, press=-3e-3,
                          rho=1e-6)
        got = dj.analysis.linearize(turned, dj.analysis.static_analysis(turned, None, path, tol=1e-13))
        assert worst(got.stiffness.values, expected.stiffness.values) < 1e-12


@on_the_cpu
def test_the_derivatives_and_the_batches_of_the_rotation():
    """The reaction of the top of a plate (a fixed combination of its components) on a table tilted and spun by 0.1 rad
    in 3 increments, mu 0.3 (stuck, sliding and open pairs), in its angle, its axis, its point and its normal:
    ``jax.grad`` against central differences (1e-7 of the largest; measured 6.1e-11), ``jax.jvp`` equal to it (1e-12;
    measured 3.8e-16), ``jax.vmap`` over four angles equal to the loop (1e-13; measured 1.2e-15), under ``jax.jit`` the
    same; ``jax.eval_shape`` gives the shapes of the result and ``repr`` its text."""
    _, structure = plate({"point": (0.4, 0.3, -0.0005), "normal": (0.0, 0.0, 1.0), "angle": 0.0,
                          "rotation_axis": (0.01, -0.02, 1.0)}, {"friction": 0.3})
    weights = jnp.asarray(np.random.default_rng(1).normal(size=structure.contact_state(
        np.zeros((structure.dofmap.n_nodes, 3))).force.shape))

    def solve(values):
        given = {k: v for k, v in values.items() if k != "r.angle"}
        path = {"r.angle": values["r.angle"] * jnp.array([3e-3, 0.5, 1.0])}
        return dj.analysis.static_analysis(structure, given, path, tol=1e-13)

    def pull(values):
        return jnp.vdot(weights, solve(values).reactions[-1])

    at = {"r.angle": jnp.asarray(0.1), "r.rotation_axis": jnp.array([0.01, -0.02, 1.0]),
          "r.point": jnp.array([0.4, 0.3, -0.0005]), "r.normal": jnp.array([0.0, 0.0, 1.0])}
    result = solve(at)
    assert set(np.unique(np.asarray(result.contact.status))) == {OPEN, STUCK, SLIDING}
    assert "StaticResult" in repr(result)
    gradient = jax.grad(pull)(at)
    flat, tree = jax.tree.flatten(at)
    cotangents = jax.tree.leaves(gradient)
    for i, leaf in enumerate(flat):
        for j in range(leaf.size):
            step = np.zeros(leaf.shape)
            step[np.unravel_index(j, leaf.shape)] = 1.0
            moved = [[a + s * 1e-6 * step if k == i else a for k, a in enumerate(flat)] for s in (1.0, -1.0)]
            shifted = [pull(jax.tree.unflatten(tree, leaves)) for leaves in moved]
            entry = float(np.sum(np.asarray(cotangents[i]) * step))
            assert worst(entry, float(shifted[0] - shifted[1]) / 2e-6, float(jnp.max(jnp.abs(cotangents[i])))) < 1e-7
    tangent = jax.tree.map(lambda a: jnp.asarray(np.random.default_rng(2).normal(size=a.shape)), at)
    forward = jax.jvp(pull, (at,), (tangent,))[1]
    reverse = sum(float(jnp.vdot(a, b)) for a, b in zip(jax.tree.leaves(tangent), cotangents))
    assert worst(forward, reverse) < 1e-12
    angles = jnp.array([0.02, 0.05, 0.1, -0.1])
    loop = np.array([float(pull({**at, "r.angle": a})) for a in angles])
    assert worst(jax.vmap(lambda a: pull({**at, "r.angle": a}))(angles), loop) < 1e-13
    assert worst(jax.jit(pull)(at), loop[2], abs(loop).max()) < 1e-12
    shapes = jax.eval_shape(solve, at)
    assert jax.tree.map(lambda a: a.shape, shapes.contact) == jax.tree.map(lambda a: a.shape, result.contact)


@pytest.mark.slow
@on_the_cpu
def test_the_transient_derivatives_in_the_speed_and_the_axis():
    """The last displacement of a corner of a plate dragged by a table in 8 steps (mu 0.3, its inertia at work), in the
    speed of the table and in its axis: ``jax.grad`` against central differences (1e-6 of the largest; measured
    9.6e-10), the forward mode (``derivatives="forward"``) equal to it (1e-9; measured 1.8e-14), ``jax.vmap`` over two
    speeds equal to the loop (1e-12; measured 7.9e-15)."""
    _, structure = plate({"point": (-0.4, 0.2, 0.0), "normal": (0.0, 0.0, 1.0), "angle": DECLARED,
                          "rotation_axis": "z"}, {"friction": 0.3, "gap": -1e-4}, rho=1e-3)
    t = jnp.arange(9) * 1e-3
    base = jnp.array([20.0, 0.001, 0.002, 1.0])

    def corner(x, derivatives="reverse"):
        result = dj.analysis.transient_analysis(
            structure, {"r.rotation_axis": x[1:]}, {"time": t, "r.angle": DECLARED + x[0] * t},
            settings=dj.analysis.transient_settings(tol=1e-13, derivatives=derivatives))
        return result.displacement[-1, 0, 0]

    gradient = jax.grad(corner)(base)
    scale = float(jnp.max(jnp.abs(gradient)))
    forward = []
    for j, step in enumerate((1e-4, 1e-6, 1e-6, 1e-6)):
        e = jnp.eye(4)[j]
        difference = (corner(base + step * e) - corner(base - step * e)) / (2 * step)
        assert worst(gradient[j], difference, scale) < 1e-6
        forward.append(float(jax.jvp(lambda x: corner(x, "forward"), (base,), (e,))[1]))
    assert worst(forward, gradient) < 1e-9
    speeds = jnp.array([10.0, 30.0])
    at = lambda s: corner(base.at[0].set(s))
    assert worst(jax.vmap(at)(speeds), [float(at(s)) for s in speeds]) < 1e-12


@on_the_cpu
def test_the_scene_shows_the_turned_rigid():
    """The scene of a view (`view._scene`) draws a rigid at its turned orientation: the unit normal of a plane declared
    at an angle, then at each step of a path of its angle, R n (1e-14, measured 1.2e-16); the axis of a cylinder
    likewise."""
    mesh, structure = plate({"point": (0.4, 0.3, -0.2), "normal": (0.0, 0.1, 1.0), "angle": 0.1, "rotation_axis": AXIS},
                            {"friction": 0.3})
    angles = np.array([0.1, 0.2, -0.3])
    contact, = _scene._contacts(structure, ({}, {"r.angle": angles}))
    assert worst(contact["master"]["normal"], turn(0.1, AXIS) @ unit([0.0, 0.1, 1.0])) < 1e-14
    for angle, step in zip(angles, contact["master"]["steps"]):
        assert worst(step["normal"], turn(angle, AXIS) @ unit([0.0, 0.1, 1.0])) < 1e-14
        np.testing.assert_array_equal(step["point"], [0.4, 0.3, -0.2])
    _, structure = plate({"shape": "cylinder", "point": (0.4, 0.4, -3.0), "axis": "y", "radius": 2.0, "angle": 0.1,
                          "rotation_axis": "z"}, {})
    contact, = _scene._contacts(structure)
    assert worst(contact["master"]["axis"], np.array([-np.sin(0.1), np.cos(0.1), 0.0])) < 1e-14


@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """A plate pressed on a table tilted and spun by 0.1 rad in 4 increments (mu 0.3, the penalty, the block Jacobi
    preconditioner) on the GPU and on the CPU: the displacements and the forces of the pairs within 1e-8 of the largest
    (measured 1.6e-15). Times (V100S; the CPU shared, load 25): first call 18.2 s on the GPU, 7.0 s on the CPU, then
    0.128 s and 0.083 s (36 nodes: too small for the GPU to win)."""
    _, structure = plate({"point": (0.4, 0.3, -0.0005), "normal": (0.0, 0.0, 1.0), "angle": 0.0,
                          "rotation_axis": (0.01, -0.02, 1.0)}, {"friction": 0.3})

    def run(angles):
        result = dj.analysis.static_analysis(structure, None, {"r.angle": angles}, tol=1e-12, preconditioner="jacobi")
        return (result.displacement / 1e-3, result.contact.normal / jnp.max(result.contact.normal),
                result.contact.tangential / jnp.max(result.contact.normal))

    times = gpu_equals_cpu(run, jnp.linspace(0.0, 0.1, 5)[1:], rtol=0.0, atol=1e-8)
    print({name: (round(run.first_s, 2), round(run.warm_s, 3)) for name, run in times.items()})
    differences = [worst(a, b, 1.0) for a, b in zip(times["gpu"].result, times["cpu"].result)]
    print(f"GPU - CPU: {max(differences):.1e}")


# ---------------------------------------------------------------------------------- what the analyses say of a rotation
@pytest.fixture
def said(caplog):
    """``said(run, word)``: the WARNINGs of dyna_jax during ``run()`` that hold ``word``."""
    def messages(run, word="the rigid 'r'"):
        caplog.clear()
        with caplog.at_level("WARNING", logger="dyna_jax"):
            run()
        return [r.getMessage() for r in caplog.records if word in r.getMessage()]
    return messages


def table(rotation_axis="z", angle=DECLARED):
    """The keywords of a horizontal plane that turns about a vertical axis beside the plate."""
    return {"point": (-0.3, 0.2, 0.0), "normal": (0.0, 0.0, 1.0), "angle": angle, "rotation_axis": rotation_axis}


@on_the_cpu
def test_a_coarse_increment_is_said(said):
    """A path that turns a rigid by more than 0.2 rad in an increment under a contact with friction: a WARNING that
    names the rigid, the angle and the entry of the path (the first one from the declared angle), in the static analysis
    of a structure and of its reduced model, in plane too; a whole turn is counted, an axis that changes too. Its
    advice: more increments, or where only the first one is too large the declared angle. None at 0.2 rad, without
    friction, with mu = 0, nor under ``jax.jit``, ``jax.vmap`` and ``jax.grad`` (the values are unknown)."""
    _, structure = plate(table(), {"friction": 0.3}, rho=1e-9)
    _, planar = plate({"point": (0.5, -1e-3), "normal": (0.0, 1.0), "angle": 0.0}, {"friction": 0.3}, planar=True)
    static, more, declare = dj.analysis.static_analysis, "take more increments", "Setup.rigid(angle=, rotation_axis=)"
    message, = said(lambda: static(structure, None, {"r.angle": DECLARED + np.array([0.1, 0.2, 0.7])}))
    assert message.startswith("static_analysis: the rigid 'r' turns by 0.5 rad in one increment (to the entry 2 of the "
                              "path, 'r.angle') under the contact 'touch': ")
    assert "(25 % of the force across it)" in message and more in message and declare not in message
    message, = said(lambda: static(structure, {"r.angle": DECLARED - 0.3}))
    assert "turns by 0.3 rad in one increment (to the entry 0" in message
    assert "from the declared angle 0.4 by more increments" in message and declare in message and more not in message
    message, = said(lambda: static(reduction(structure), None, {"r.angle": DECLARED + np.array([0.1, 0.4])}))
    assert "turns by 0.3 rad in one increment (to the entry 1" in message
    message, = said(lambda: static(planar, {"r.angle": -0.25}))
    assert "turns by 0.25 rad in one increment (to the entry 0" in message
    message, = said(lambda: static(structure, None, {"r.angle": DECLARED + np.array([0.1, 0.1 + 2.0 * np.pi])}))
    assert "turns by 6.28 rad in one increment (to the entry 1" in message and "(100 % of the force" in message
    axes = np.array([[0.0, 0.0, 2.0], [np.sin(0.8), 0.0, np.cos(0.8)]])        # the angle between R(z) and R(axes[1])
    half = np.cos(0.5 * DECLARED) ** 2 + np.sin(0.5 * DECLARED) ** 2 * np.cos(0.8)
    message, = said(lambda: static(structure, None, {"r.rotation_axis": axes, "r.angle": np.full(2, DECLARED)}))
    assert f"turns by {2.0 * np.arccos(half):.3g} rad in one increment (to the entry 1" in message
    _, smooth = plate(table(), {})
    _, slippery = plate(table(), {"friction": 0.0})
    assert not said(lambda: static(structure, None, {"r.angle": DECLARED + np.array([0.2, 0.39])}))
    assert not said(lambda: static(smooth, {"r.angle": DECLARED + 1.0}))
    assert not said(lambda: static(slippery, {"r.angle": DECLARED + 1.0}))

    def solve(angle):
        return static(structure, {"r.angle": angle}).displacement

    assert not said(lambda: jax.jit(solve)(DECLARED + 1.0))
    assert not said(lambda: jax.vmap(solve)(DECLARED + jnp.array([1.0, 2.0])))
    assert not said(lambda: jax.grad(lambda angle: solve(angle)[0, 0])(DECLARED + 1.0))


@pytest.mark.slow
@on_the_cpu
def test_a_coarse_step_is_said(said):
    """In a transient analysis, the angle of a step (with ``substeps``), the first one from the orientation at which the
    pairs are anchored: the declared one from rest or from displacements, that of the last increment of a static; the
    advice is then the declared angle of the rigid, or the orientation of the static. With central differences the steps
    that the analysis made between two instants: 0.3 rad in 1e-9 s, one step each, are said, over 1e-5 s of 30 steps or
    more (0.01 rad each) not. None without friction, with mu = 0, nor under ``jax.jit``."""
    _, structure = plate(table(), {"friction": 0.3}, rho=1e-9)
    static, transient, settings = dj.analysis.static_analysis, dj.analysis.transient_analysis, \
        dj.analysis.transient_settings
    t, declare = np.array([0.0, 1e-3, 2e-3]), "declare the rigid at the first orientation of the path"
    message, = said(lambda: transient(structure, None, {"time": t, "r.angle": DECLARED + np.array([0.0, 0.1, 1.3])},
                                      settings=settings(substeps=4)))
    assert message.startswith("transient_analysis: the rigid 'r' turns by 0.3 rad in one increment (to the entry 2")
    assert "take more increments" in message
    at_rest = {name: np.zeros(structure.mesh.nodes.shape) for name in ("displacement", "velocity")}
    path = {"time": t, "r.angle": DECLARED + np.array([0.15, 0.3, 0.45])}                  # 0.15 rad between entries
    first = "turns by 0.3 rad in one increment (the first step, from the angle 0.4 of its start, 'r.angle')"
    for start in (None, at_rest):
        message, = said(lambda: transient(structure, None, path, start))
        assert message.startswith("transient_analysis: the rigid 'r' " + first) and declare in message
    turned = static(structure, None, {"r.angle": DECLARED + np.array([0.1, 0.15])})
    assert not said(lambda: transient(structure, None, path, turned))
    message, = said(lambda: transient(structure, None, {**path, "r.angle": path["r.angle"] + 0.1}, turned))
    assert "turns by 0.25 rad in one increment (the first step, from the angle 0.55 of its start" in message
    assert "begin the path at the orientation of the static" in message and "take more" not in message

    explicit = settings(scheme="central-difference")
    times = 1e-9 * np.arange(4)
    message, = said(lambda: transient(structure, None, {"time": times, "r.angle": np.full(4, DECLARED + 0.3)},
                                      settings=explicit))
    assert first in message and declare in message
    message, = said(lambda: transient(structure, {"r.angle": DECLARED + 0.3}, {"time": times}, settings=explicit))
    assert first in message                                                             # the angle not on the path
    assert not said(lambda: transient(structure, None, {"time": times}, settings=explicit))
    coarse = DECLARED + 0.3 * np.arange(4)
    message, = said(lambda: transient(structure, None, {"time": times, "r.angle": coarse}, settings=explicit))
    assert message.startswith("transient_analysis: the rigid 'r' turns by 0.3 rad in one increment (")
    assert "take more increments" in message
    runs = []
    assert not said(lambda: runs.append(transient(structure, None, {"time": 1e4 * times, "r.angle": coarse},
                                                  settings=explicit)))
    assert np.asarray(runs[0].steps)[1:].min() >= 30
    assert not said(lambda: jax.jit(lambda a: transient(structure, None, {"time": times, "r.angle": a},
                                                        settings=explicit).displacement)(coarse))
    for friction in ({}, {"friction": 0.0}):
        _, smooth = plate(table(), friction, rho=1e-9)
        for chosen in (explicit, settings()):
            assert not said(lambda: transient(smooth, None, {"time": times, "r.angle": coarse}, settings=chosen))


# ---------------------------------------------------------------- a pair that sticks to a curved rigid that turns
RADIUS = 0.1


def fed(shape, *, rotation_axis="y", mu=1e6, omega=None, start=None):
    """``(mesh, structure)``: a block 0.02 x 0.02 x 0.02 (one hex8) whose bottom only translates (``Setup.constraint``),
    one node of it (the node 0, at the origin) in contact (the Lagrange multipliers) with the rigid "r" below: a
    ``shape`` of radius 0.1 centred at (0, 0, -0.1) (the cylinder of axis y), or the plane z = 0 turning about a point
    of it 0.1 beside the node, turned from 0 about ``rotation_axis``; ``omega``: its matter turns by
    ``drive="rotation"`` instead of an angle. Its top is held, pressed by 1e-5 (a spring against the bottom); with
    ``start`` the whole block is a free mass of this initial velocity along x, under its weight, which pulls it back too
    ("weight": z -10, x -1)."""
    size = 0.02
    mesh = box(1, 1, 1, size, size, size)
    setup = dj.model.Setup(mesh)
    setup.material("m", E=1e6, nu=0.0, rho=1000.0)
    tied = np.arange(1, 8) if start is not None else np.setdiff1d(mesh.node_sets["z0"], [0])
    for c in "xyz":
        setup.constraint(c, [(tied, c, 1.0), ([0], c, -1.0)])
    if start is None:
        setup.displacement("hold", nodes="z1", x=0.0, y=0.0, z=-1e-5)
    else:
        setup.gravity("weight", x=-1.0, z=-10.0)
        setup.initial_velocity("start", nodes=np.arange(8), x=start)
    rigid = {"plane": {"point": (-RADIUS, 0.0, 0.0), "normal": (0.0, 0.0, 1.0)},
             "cylinder": {"point": (0.0, 0.0, -RADIUS), "axis": "y", "radius": RADIUS},
             "sphere": {"point": (0.0, 0.0, -RADIUS), "radius": RADIUS}}[shape]
    turned = {"angle": 0.0, "rotation_axis": rotation_axis} if omega is None else {}
    setup.rigid("r", shape=shape, **rigid, **turned)
    drive = {} if omega is None else {"drive": "rotation", "omega": omega, "axis": rotation_axis,
                                      "centre": rigid["point"]}
    setup.contact("touch", slave="z0", master="r", friction=mu, method="lagrange", gap=np.r_[0.0, np.ones(7)], **drive)
    return mesh, setup.build()


def slid(a):
    """What a stuck slave of `fed` moves by while the cylinder or the sphere turns under it by ``a`` about y."""
    return RADIUS * np.sin(a)


@on_the_cpu
def test_a_pair_stuck_on_a_roller_lags_and_it_is_said(said):
    """A block pressed on a roller or a ball (radius 0.1) that turns under it by 2.5 rad in 25 increments, one pair, the
    Lagrange multipliers, mu 1e6: it sticks, and the contact, in small sliding, takes it along its tangent plane by R
    sin(a), not by the arc R a: within 1e-12 of R (measured 1.3e-15), the limit of ``Setup.rigid``. A WARNING says it
    beyond 0.245 rad, where the lag 1 - sin(a) / a is 1 % (within 3e-5), with ``drive="rotation"`` as the advice: at
    the end of an analysis of one value too, of the reduced model. None at 0.244 rad; where the surface does not turn
    under the pair, which follows the matter (1e-12, measured 3.1e-15): a plane (2.5 rad), a ball that spins about the
    normal, a cylinder that tilts along its generator (1 rad); for pairs that slide; with mu = 0; nor under
    ``jax.jit``."""
    static, word = dj.analysis.static_analysis, "stick to the rigid"
    angle = 0.1 * np.arange(1, 26)
    for shape in ("cylinder", "sphere"):
        _, structure = fed(shape)
        runs = []
        message, = said(lambda: runs.append(static(structure, None, {"r.angle": angle}, tol=1e-13)), word)
        assert message.startswith(f"static_analysis: 1 pairs of the contact 'touch' stick to the rigid {shape} 'r', "
                                  "which has turned under them by up to 2.5 rad since they stuck (the entry 24 of the "
                                  "path, 'r.angle')") and "drive='rotation'" in message and "(76 % less" in message
        status, u = np.asarray(runs[0].contact.status), np.asarray(runs[0].displacement)
        assert (status[:, 0] == STUCK).all()
        assert worst(u[:, 0, 0], slid(angle), RADIUS) < 1e-12
        assert not said(lambda: static(structure, None, {"r.angle": np.array([0.15, 0.244])}), word)
        message, = said(lambda: static(structure, None, {"r.angle": np.array([0.15, 0.246])}), word)
        assert "by up to 0.246 rad" in message and "(1 % less" in message
        message, = said(lambda: static(structure, {"r.angle": 0.3}), word)
        assert "(the end, 'r.angle')" in message
        assert not said(lambda: jax.jit(lambda a: static(structure, None, {"r.angle": a}).displacement)(angle), word)
    assert abs(1.0 - np.sin(0.245) / 0.245 - 0.01) < 3e-5
    for shape, axis, n in (("plane", "z", 25), ("sphere", "z", 25), ("cylinder", "x", 10)):
        mesh, flat = fed(shape, rotation_axis=axis)
        runs = []
        assert not said(lambda: runs.append(static(flat, None, {"r.angle": angle[:n]}, tol=1e-13)), word)
        assert (np.asarray(runs[0].contact.status)[:, 0] == STUCK).all()
        arm, axis = -np.asarray(flat.values["r.point"]), np.eye(3)["xyz".index(axis)]
        follows = np.stack([(turn(a, axis) - np.eye(3)) @ arm for a in angle[:n]])
        assert worst(np.asarray(runs[0].displacement)[:, 0], follows, RADIUS) < 1e-12
    _, slippery = fed("cylinder", mu=0.0)
    assert not said(lambda: static(slippery, None, {"r.angle": angle}), word)
    roller = {"shape": "cylinder", "point": (0.5, 0.0, -2.0), "axis": "y", "radius": 2.0, "angle": 0.0,
              "rotation_axis": "y"}
    path = {"r.angle": 0.1 * np.arange(1, 5)}
    _, dragged = plate(roller, {"friction": 0.3, "gap": 0.0})
    assert not said(lambda: static(dragged, None, path), word)
    _, glued = plate(roller, {"friction": 1e6, "gap": 0.0}, rho=1e-9)
    message, = said(lambda: static(reduction(glued), None, path), word)
    assert message.startswith("static_analysis: ") and "by up to 0.4 rad" in message


@pytest.mark.slow
@on_the_cpu
def test_a_roller_feeds_a_mass_by_its_drive_not_by_its_angle(said):
    """A free mass (one pair, the Lagrange multipliers, mu 0.5) on a roller of radius 0.1 at 5 rad/s, started at the
    velocity of its matter, its weight (and a pull back of a tenth of it) growing from zero over 0.02 s, 800 steps of 1
    ms (4 rad). Under the angle of the roller it goes by R sin(theta) (1e-8 of R, measured 2.9e-10) and comes back, its
    pair stuck: the WARNING of ``transient_analysis``, with ``observe`` as well (the last instant, where theta is 4
    rad), not over the first 0.2 rad. Under ``drive="rotation"`` it goes by R theta, the rolling (1e-8, measured 0),
    without a WARNING."""
    omega, word = 5.0, "stick to the rigid"
    t = 1e-3 * np.arange(801)
    weight = {"time": t, "weight.z": -10.0 * np.minimum(t / 0.02, 1.0), "weight.x": -np.minimum(t / 0.02, 1.0)}
    transient = dj.analysis.transient_analysis
    _, turning = fed("cylinder", mu=0.5, start=omega * RADIUS)
    _, driven = fed("cylinder", mu=0.5, start=omega * RADIUS, omega=omega)
    runs = []
    message, = said(lambda: runs.append(transient(turning, None, {**weight, "r.angle": omega * t})), word)
    assert message.startswith("transient_analysis: 1 pairs") and "drive='rotation'" in message
    assert not said(lambda: runs.append(transient(driven, None, weight)))
    by_angle, by_drive = (np.asarray(r.displacement)[:, 0, 0] for r in runs)
    for run in runs:
        assert (np.asarray(run.contact.status)[1:, 0] == STUCK).all()
    assert worst(by_angle, slid(omega * t), RADIUS) < 1e-8
    assert worst(by_drive, RADIUS * omega * t, RADIUS) < 1e-8
    message, = said(lambda: transient(turning, None, {**weight, "r.angle": omega * t},
                                      observe={"x": lambda r: r.displacement[0, 0]}), word)
    assert message.startswith("transient_analysis: 1 pairs")
    first = {key: value[:41] for key, value in {**weight, "r.angle": omega * t}.items()}
    assert not said(lambda: transient(turning, None, first), word)


# ------------------------------------------------------------------------- a restart, the linearization, the advice
@pytest.mark.slow
@on_the_cpu
def test_a_restart_at_another_angle_is_said(said):
    """A transient that goes on from a `TransientState` whose path begins at another angle than that of the state: a
    WARNING with the jump (1 rad, the angle read from the rotation that the state keeps), for the structure with both
    schemes and for its reduced model, also when the angle comes from the values; none when the path begins where the
    state is, a whole turn further (the same orientation), without friction, with mu = 0, nor under ``jax.jit``. The
    state of an earlier instant of the path holds its own angle."""
    transient, word = dj.analysis.transient_analysis, "from its orientation in the TransientState start"
    t = 1e-3 * np.arange(11)
    path = {"time": t, "r.angle": DECLARED + 100.0 * t}                                                        # 1 rad
    _, structure = plate(table(), {"friction": 0.3}, rho=1e-9)
    central = dj.analysis.transient_settings(scheme="central-difference")
    for model, settings in ((structure, None), (structure, central), (reduction(structure), None)):
        short = {"time": 1e-2 * t, "r.angle": path["r.angle"]} if settings is central else path
        result = transient(model, None, short, settings=settings)
        last, middle = (jax.tree.map(lambda a: a[k], result.state) for k in (-1, 5))
        assert worst(last.history["contact_turn"], turn(1.0, (0.0, 0.0, 1.0))[None], 1.0) < 1e-14
        message, = said(lambda: transient(model, None, short, last, settings=settings), word)
        assert message.startswith("transient_analysis: the rigid 'r' is 1 rad from its orientation")
        assert "begin the path at the angle of the state" in message
        message, = said(lambda: transient(model, None, short, middle, settings=settings), word)
        assert "is 0.5 rad from its orientation" in message
        for further in (1.0, 1.0 + 2.0 * np.pi):
            assert not said(lambda: transient(model, None, {**short, "r.angle": short["r.angle"] + further}, last,
                                              settings=settings), word)
    message, = said(lambda: transient(structure, None, {"time": t}, last_of(structure, path)), word)
    assert "is 1 rad from" in message
    assert not said(lambda: jax.jit(lambda a, start: transient(structure, None, {"time": t, "r.angle": a}, start)
                                    .displacement)(path["r.angle"], last_of(structure, path)), word)
    for friction in ({}, {"friction": 0.0}):
        _, smooth = plate(table(), friction, rho=1e-9)
        assert not said(lambda: transient(smooth, None, path, last_of(smooth, path)), word)


def last_of(structure, path):
    """The `TransientState` at the last instant of ``path``."""
    return jax.tree.map(lambda a: a[-1], dj.analysis.transient_analysis(structure, None, path).state)


@on_the_cpu
def test_pairs_that_slide_under_the_angle_are_linearized_stuck_and_it_is_said(said):
    """`analysis.linearize` about a plate that a table drags by its angle (0.05 rad in 5 increments, mu 0.3, every pair
    sliding), full and reduced: its pairs are linearized stuck, K_T symmetric, that of the same plate at rest on the
    table (1e-12 of the largest entry, measured 0), with a WARNING whose advice, ``drive="rotation"``, gives the same
    friction (the chord: 1e-2 of the largest, measured 6.1e-3) and another K_T (more than half of its largest entry
    away: measured 0.89). None with the drive, for a table that stops (its last increment at the angle of the one
    before), for pairs that stick, nor with mu = 0."""
    static, linearize, word = dj.analysis.static_analysis, dj.analysis.linearize, "slide under the rotation"
    _, structure = plate(table(), {"friction": 0.3}, rho=1e-6)
    sliding = {"r.angle": DECLARED + 0.01 * np.arange(1, 6)}
    systems = []
    for model in (structure, reduction(structure)):
        turned = static(model, None, sliding)
        assert (np.asarray(turned.contact.status)[-1] == SLIDING).all()
        message, = said(lambda: systems.append(linearize(model, turned)), word)
        assert message.startswith("linearize: 12 pairs of the contact 'touch' slide under the rotation of the rigid 'r'"
                                  " ('r.angle', 0.01 rad in the last increment)") and "drive='rotation'" in message
    stopped = static(structure, None, {"r.angle": np.append(sliding["r.angle"], sliding["r.angle"][-1])})
    assert not said(lambda: linearize(structure, stopped), word)
    at_rest = static(structure)
    assert not said(lambda: linearize(structure, at_rest), word)
    expected = linearize(structure, at_rest)
    assert systems[0].symmetric and worst(systems[0].stiffness.values, expected.stiffness.values) < 1e-12
    still = {key: value for key, value in table().items() if key not in ("angle", "rotation_axis")}
    _, driven = plate(still, {"friction": 0.3, "drive": "rotation", "omega": 1.0, "axis": "z",
                              "centre": table()["point"]}, rho=1e-6)
    steady = static(driven)
    last = jax.tree.map(lambda a: a[-1], static(structure, None, sliding).contact)
    assert worst(last.tangential, steady.contact.tangential) < 1e-2
    assert not said(lambda: systems.append(linearize(driven, steady)), word)
    assert not systems[-1].symmetric
    assert worst(expected.stiffness.todense(), systems[-1].stiffness.todense()) > 0.5
    _, slippery = plate(table(), {"friction": 0.0}, rho=1e-6)
    assert not said(lambda: linearize(slippery, static(slippery, None, sliding)), word)
