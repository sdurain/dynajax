"""The augmented Lagrangian in the implicit transient: the contact forces of a step are those of the exact contact to
``contact_tol``, whatever the penalty and the time step (decision ``docs/decisions/2026-12-14-augmented-transient.md``).

Before, the updates stopped on the penetration alone (|g| <= contact_tol h): a position off by g in a step is a force
off by about g m / (beta dt^2), so that a body at rest on a rising plane bounced by 0.1 m (237 times its weight) with a
penalty divided by 10, and with the default one at smaller steps. The references are independent of the augmented
Lagrangian: the rigid mass (at rest on a plane that rises, pushed by a plane that accelerates), the Lagrange
multipliers (a semi-smooth Newton on a bordered system), the balance of the momentum, a dense inverse, finite
differences.
"""
import re

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
import transient_contact_2d as tc
from box import box, rectangle
from disc import combine
from dyna_jax.analysis import static
from dyna_jax.model import contact
from helpers import reduction, stack
from test_contact_rigid_motion import DECLARED, SLIDING, STUCK, carried_block, turn
from test_frames import back, pair
from test_transient_contact import bar, pressed, sliding_block

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: The square of the moving plane: its side (m), the gravity, its mass (kg, unit thickness).
SIDE, G = 0.02, 10.0
MASS = 1000.0 * SIDE ** 2
#: The default penalty of `Setup.contact`, then softer ones.
PENALTIES = jnp.asarray([10.0, 1.0, 0.1, 0.01])


def square(method="augmented"):
    """A square of one quad4 that only translates (its nodes tied), posed by one node on a rigid plane y = 0 ("plane")
    and rising with it at 0.3 m/s: a point mass on a plane."""
    setup = dj.model.Setup(rectangle(1, 1, SIDE, SIDE))
    setup.material("body", E=1e6, nu=0.3, rho=1000.0)
    setup.elements("cells", formulation="plane_strain")
    for c in "xy":
        setup.constraint(c, [(np.arange(1, 4), c, 1.0), ([0], c, -1.0)])
    setup.gravity("weight", y=-G)
    setup.initial_velocity("rise", nodes=np.arange(4), x=0.0, y=0.3)
    setup.rigid("plane", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="plane", method=method, gap=np.array([0.0, 1.0, 1.0, 1.0]))
    return setup.build()


def moved(structure, dt, values=None, *, n=40, acceleration=0.0, **settings):
    """``(N / (m g) [n + 1], the distance to the plane [n + 1], the result)`` of ``n`` steps of ``dt`` of the `square`
    on its plane at 0.3 t + acceleration t^2 / 2."""
    t = dt * jnp.arange(n + 1)
    y = 0.3 * t + 0.5 * acceleration * t ** 2
    result = dj.analysis.transient_analysis(
        structure, values, {"time": t, "plane.point": jnp.stack([jnp.zeros_like(t), y], axis=-1)},
        settings=dj.analysis.transient_settings(tol=1e-11, **settings))
    return result.contact.normal.max(1) / (MASS * G), result.displacement[:, 0, 1] - y, result


# ------------------------------------------------------------------------------------------------ the point mass
def test_a_body_at_rest_on_a_rising_plane():
    """The square rises with its plane at a constant speed: an equilibrium, N = m g (the rigid mass), that the Lagrange
    multipliers give from the first steps on (the transient of generalized-alpha from a force absent of a0). At the
    default ``contact_tol`` (1e-4), penalties 10 to 0.01 (``jax.vmap``) and steps of 1 ms to 10 us give it: the force of
    every step within 1e-4 of that of the Lagrange multipliers (measured 1.4e-5, the same for every penalty and step),
    N = m g at the end within 1e-4 (measured 2.7e-6), the body on its plane (1e-11 m; measured 4.9e-12). Before, the
    force was off by up to 8.5 m g at 1 ms and 82 m g at 0.1 ms. An update of the multipliers divides their error by
    100: at most 5.5 Newton steps a step (measured 5.0)."""
    structure, exact = square(), square("lagrange")
    run = jax.jit(jax.vmap(lambda c, dt: moved(structure, dt, {"touch.penalty": c}), in_axes=(0, None)))
    lagrange = jax.jit(lambda dt: moved(exact, dt)[0])
    for dt in (1e-3, 1e-4, 1e-5):
        force, distance, result = run(PENALTIES, dt)
        reference = lagrange(dt)
        assert np.all(np.asarray(result.status == dfx.RESULTS.successful))
        assert float(jnp.max(jnp.abs(force - reference)[:, 1:])) < 1e-4
        assert float(jnp.max(jnp.abs(force[:, -1] - 1.0))) < 1e-4
        assert float(jnp.max(jnp.abs(distance[:, 1:]))) < 1e-11
        assert float(jnp.max(jnp.mean(result.iterations[:, 1:], axis=1))) < 5.5


def test_a_body_pushed_by_an_accelerating_plane():
    """The plane accelerates at 25 m/s^2: N = m (g + a) at the end (the rigid mass; every instant of a uniformly
    accelerated motion is exact in Newmark's relations), within ``contact_tol`` at 1e-4 and 1e-6, for a penalty of
    0.01 and steps of 1 ms and 10 us (measured 1.1e-9 at most)."""
    structure = square()
    for tol in (1e-4, 1e-6):
        force = jax.jit(lambda dt: moved(structure, dt, {"touch.penalty": 0.01}, acceleration=25.0, contact_tol=tol)[0])
        for dt in (1e-3, 1e-5):
            assert abs(float(force(dt)[-1]) / 3.5 - 1.0) < tol, (dt, tol)


def test_multipliers_that_do_not_settle_are_said():
    """Updates beyond ``max_steps`` are a failure of the step, never a result: the message names the test of the forces
    and what to raise (not the penalty, raised by the step itself) with ``throw=True``; with ``throw=False`` the
    status is ``nonlinear_max_steps_reached``, and NaN from that instant on. The same for a reduced model."""
    structure = square()
    reduced = reduction(pressed(None, "augmented"), keep="all", complete=True)
    path = {"time": 1e-6 * jnp.arange(4.0)}
    message = ("the multipliers of the contacts of method 'augmented' did not bring the contact forces within "
               "contact_tol=1e-12 of the largest one (and the penetration below contact_tol times h) within "
               "max_steps=2 updates: raise contact_tol or max_steps")
    settings = dict(contact_tol=1e-12, max_steps=2)
    with pytest.raises(Exception, match=re.escape("transient_analysis (the equilibrium of a time step): " + message)):
        jax.block_until_ready(moved(structure, 1e-3, n=3, **settings)[0])
    result = moved(structure, 1e-3, n=3, throw=False, **settings)[2]
    assert result.status == dfx.RESULTS.nonlinear_max_steps_reached
    assert np.all(np.isnan(np.asarray(result.displacement[-1])))
    with pytest.raises(Exception, match=re.escape("a time step): " + message)):
        jax.block_until_ready(dj.analysis.transient_analysis(
            reduced, None, path, settings=dj.analysis.transient_settings(**settings)).displacement)


@pytest.mark.slow
def test_derivatives_batches_and_shapes():
    """``jax.grad`` of the last force N of the square: dN/dg_y = -m (the rigid mass) to 1e-6 (measured 7.8e-10) and no
    derivative by the penalty (below 1e-6 N for a penalty 10 times larger, measured 4.7e-8: the exact contact);
    ``jax.vmap`` over penalties equal to the loop (1e-11, measured 6.7e-16), ``jax.jit`` to the plain call (1e-9,
    measured 1.8e-10: the round-off of the positions, 1e-17 m, times the stiffness of the mass in a step of 0.1 ms), and
    ``jax.eval_shape`` gives the shapes."""
    structure = square()

    def last(values):
        return moved(structure, 1e-4, values)[0][-1] * MASS * G

    values = {"weight.y": -G, "touch.penalty": 0.1}
    grad = jax.grad(last)(values)
    assert abs(float(grad["weight.y"]) / MASS + 1.0) < 1e-6
    assert abs(float(grad["touch.penalty"])) < 1e-6
    batch = jax.vmap(lambda c: last({"weight.y": -G, "touch.penalty": c}))(PENALTIES)
    loop = jnp.stack([last({"weight.y": -G, "touch.penalty": c}) for c in PENALTIES])
    np.testing.assert_allclose(np.asarray(batch), np.asarray(loop), rtol=1e-11)
    np.testing.assert_allclose(float(jax.jit(last)(values)), float(last(values)), rtol=1e-9)
    assert jax.eval_shape(last, values).shape == ()


# --------------------------------------------------------------------------------------- the stiffness of a step
@pytest.mark.parametrize("relations", [False, True])
def test_the_compliance_of_a_step_bounds_the_exact_one(relations):
    """`static._compliance`, the diagonal C of T D^-1 T^T, against T B^-1 T^T (a dense inverse), B = K + c M on the
    free dofs from the static (c = 0) to a small step. Without relations it is a lower bound in the order of symmetric
    matrices: the smallest eigenvalue of the difference above -1e-12 of its largest entry. With a relation between two
    dofs it is one entry by entry only (the same tolerance): not in that order, the smallest eigenvalue below -0.01 of
    the largest entry (measured -0.046 at c = 0, -0.40 where the lumped mass rules), which
    `test_a_rigid_column_on_two_feet` sees. And it is not a poor one: the stiffness 1 / C_ii at most 25 times the exact
    one at c = 0 (measured 20) and 1.01 where the lumped mass rules."""
    mesh = rectangle(4, 2, 1.0, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("body", E=1000.0, nu=0.3, rho=1e-9)
    setup.elements("cells", formulation="plane_strain")
    setup.displacement("held", nodes="y1", x=0.0, y=0.0)
    if relations:
        setup.constraint("tie", [(mesh.node_sets["x1"][:1], "x", 1.0), (mesh.node_sets["x0"][:1], "x", -0.5)])
    structure = setup.build()
    dofmap = structure.dofmap
    K, M = structure.stiffness(), structure.mass(lumped=True)
    T = np.asarray(jax.vmap(dofmap.expand)(jnp.eye(dofmap.n_free))).reshape(dofmap.n_free, -1).T
    ratio = float(jnp.max(K.diagonal()) / jnp.max(M.diagonal()))
    for c, worst in ((0.0, 25.0), (ratio, 5.0), (1e4 * ratio, 1.01)):
        B = K.with_values(K.values + c * M.values)
        absolute = B.with_values(jnp.abs(K.values) + c * jnp.abs(M.values))
        bound = np.asarray(static._compliance(dofmap, B, absolute)).reshape(-1)
        exact = T @ np.linalg.inv(np.asarray(B.todense())) @ T.T
        largest = np.diag(exact).max()
        assert (np.diag(exact) - bound).min() > -1e-12 * largest
        smallest = np.linalg.eigvalsh(exact - np.diag(bound)).min()
        assert smallest < -0.01 * largest if relations else smallest > -1e-12 * largest
        free = bound > 0.0
        assert np.max(np.diag(exact)[free] / bound[free]) < worst


# ------------------------------------------------------------------------------- relations between the nodes in contact
def column(method, width=0.02, height=1.0):
    """``(structure, its weight)``: a rigid column on the two nodes of its base ("feet"): every node of 1 x 8 quad4
    follows two of its left side by relations, two translations and a small rotation in all. Under its weight and a
    couple of a quarter of it times its width, on a rigid plane ("plane"), rising with it at 0.3 m/s: the feet carry a
    quarter and three quarters of the weight."""
    mesh = rectangle(1, 8, width, height)
    X = np.asarray(mesh.nodes)
    foot, top = (int(np.flatnonzero((X[:, 0] == 0.0) & (X[:, 1] == y))[0]) for y in (0.0, height))
    setup = dj.model.Setup(mesh)
    setup.material("body", E=1e9, nu=0.3, rho=1000.0)
    setup.elements("cells", formulation="plane_strain")
    for i, (x, y) in enumerate(X[:, :2] / height):
        if i not in (foot, top):
            ends = [([j], "x", -w) for j, w in ((foot, 1.0 - y), (top, y)) if w]
            setup.constraint(f"x{i}", [([i], "x", 1.0), *ends])
        if i != foot:                                              # the rotation (x_foot - x_top) / height
            turn = [([top], "x", x), ([foot], "x", -x)] if x else []
            setup.constraint(f"y{i}", [([i], "y", 1.0), ([foot], "y", -1.0)] + turn)
    weight = 1000.0 * width * height * G
    setup.gravity("weight", y=-G)
    setup.force("push", nodes=[top], x=0.25 * weight * width / height, total=True)
    setup.force("pull", nodes=[foot], x=-0.25 * weight * width / height, total=True)
    setup.initial_velocity("rise", nodes=np.arange(len(X)), x=0.0, y=0.3)
    setup.rigid("plane", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("feet", slave="y0", master="plane", method=method)
    return setup.build(), weight


def warned(caplog, run) -> list:
    """The WARNINGs of the analysis ``run()`` on the nodes tied together."""
    caplog.clear()
    with caplog.at_level("WARNING", logger="dyna_jax"):
        run()
    return [r.getMessage() for r in caplog.records if "relations between displacements" in r.getMessage()]


def test_the_relations_that_are_said(caplog, monkeypatch):
    """Two blocks side by side on one plane, held at their far sides, a bond of the faces that meet (a node of each on
    the plane) or a constraint between these two nodes: a time step bounds the resistance of the two pairs as a whole
    (`model.contact._coupled`, task T08.9), no WARNING for the structure; one, logged once by a transient analysis of
    two steps, for its reduced model (its step keeps the diagonal), for a group beyond `TIED_ROWS` rows, for a
    slave node tied to a master node, and for the points of a hex20 block with the hex8 block tied to it (both named).
    None without relation, for a constraint between nodes that are not in contact,
    for a support in a frame (its relation ties the components of one node), for the penalty, nor at ``contact_tol``
    1e-8."""
    def blocks(link=None, method="augmented"):
        mesh = combine({"A": rectangle(2, 2, 1.0, 1.0), "B": rectangle(2, 2, 1.0, 1.0, origin=(1.0, 0.0))})
        setup = dj.model.Setup(mesh)
        setup.material("polymer", E=1000.0, nu=0.3, rho=1e-9)
        setup.elements("cells", formulation="plane_strain")
        setup.gravity("weight", y=-1e9)
        setup.displacement("right", "B.x1", x=0.0, y=0.0)
        if link == "frame":
            setup.frame("guide", axes=[[0.8, 0.6], [-0.6, 0.8]])
            setup.displacement("left", "A.x0", x=0.0, frame="guide")
        else:
            setup.displacement("left", "A.x0", x=0.0, y=0.0)
        if link == "bond":
            setup.bond("glue", slave="A.x1", master="B.x0")
        elif link in ("y0", "y1"):
            one, other = (np.intersect1d(mesh.node_sets[f"{body}.{side}"], mesh.node_sets[f"{body}.{link}"])
                          for body, side in (("A", "x1"), ("B", "x0")))
            setup.constraint("tie", [(one, "y", 1.0), (other, "y", -1.0)])
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
        for body in "AB":
            setup.contact(f"touch {body}", slave=f"{body}.y0", master="floor", method=method)
        return setup.build()

    tied = blocks("y0")
    for structure, count in ((tied, 0), (reduction(tied, keep="all", complete=True), 1)):
        assert len(warned(caplog, lambda: dj.analysis.transient_analysis(structure, None,
                                                                         {"time": 1e-6 * np.arange(3)}))) == count
    assert contact._tied(blocks("bond"), 1e-4) is None
    assert "['touch A', 'touch B']" in contact._tied(blocks("bond"), 1e-4, bounded=False)
    assert contact._tied(tied, 1e-8, bounded=False) is None
    assert all(contact._tied(s, 1e-4, bounded=False) is None for s in (blocks(), blocks("y1"), blocks("frame"),
                                                                       blocks("y0", "penalty")))
    monkeypatch.setattr(contact, "TIED_ROWS", 1)
    assert "['touch A', 'touch B']" in contact._tied(tied, 1e-4)
    monkeypatch.undo()
    mesh = combine({"A": rectangle(2, 2, 1.0, 1.0), "B": rectangle(2, 2, 1.0, 1.0, origin=(1.0, 0.0))})
    setup = dj.model.Setup(mesh)                        # the corners of the faces that meet, slave and master, tied
    setup.material("polymer", E=1000.0, nu=0.3, rho=1e-9)
    setup.elements("cells", formulation="plane_strain")
    setup.displacement("right", "B.x1", x=0.0, y=0.0)
    setup.displacement("left", "A.x0", x=0.0, y=0.0)
    one, other = (np.intersect1d(mesh.node_sets[f"{body}.{side}"], mesh.node_sets[f"{body}.y1"])
                  for body, side in (("A", "x1"), ("B", "x0")))
    setup.constraint("tie", [(one, "y", 1.0), (other, "y", -1.0)])
    setup.contact("side", slave="A.x1", master="B.x0", method="augmented")
    assert "['side']" in contact._tied(setup.build(), 1e-4)
    mesh = combine({"A": box(2, 2, 2).with_degree(2), "B": box(2, 2, 2, origin=(1.0, 0.0, 0.0))})
    setup = dj.model.Setup(mesh)                        # a hex20 block (points) and a hex8 one, a corner of each tied
    setup.material("polymer", E=1000.0, nu=0.3, rho=1e-9)
    setup.elements("cells")
    setup.displacement("right", "B.x1", x=0.0, y=0.0, z=0.0)
    setup.displacement("left", "A.x0", x=0.0, y=0.0, z=0.0)
    one, other = (np.intersect1d(np.intersect1d(mesh.node_sets[f"{body}.{side}"], mesh.node_sets[f"{body}.z0"]),
                                 mesh.node_sets[f"{body}.y0"]) for body, side in (("A", "x1"), ("B", "x0")))
    setup.constraint("tie", [(one, "z", 1.0), (other, "z", -1.0)])
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    for body in "AB":
        setup.contact(f"touch {body}", slave=f"{body}.z0", master="floor", method="augmented")
    assert "['touch A', 'touch B']" in contact._tied(setup.build(), 1e-4)


@pytest.mark.slow
def test_a_support_in_a_frame():
    """A block thrown on a rigid plane with friction 0.3, one side sliding in a guide, a node of it on the plane: the
    model in global axes, and the same one turned by 0.4 rad, its guide in a frame (``frame=``, a relation between the
    components of each node). 30 steps of 1 us and 0.1 us, penalties 10 and 0.1 (``jax.vmap``): both give the contact
    forces and the displacements of the Lagrange multipliers in global axes, turned, to 2e-4 of the largest (measured
    7.0e-5 in global axes, 3.8e-6 in the frame: their bounds of the resistance are not the same)."""
    R = np.array([[np.cos(0.4), -np.sin(0.4)], [np.sin(0.4), np.cos(0.4)]])

    def thrown_in_a_guide(method):
        def declare(setup, turn, **framed):
            setup.material("polymer", E=1000.0, nu=0.3, rho=1e-9)
            setup.elements("cells", formulation="plane_strain")
            setup.displacement("guide", "x0", x=0.0, **framed)
            setup.gravity("weight", **dict(zip("xy", turn @ [-2e8, -1e9])))
            setup.rigid("floor", point=(0.0, 0.0), normal=tuple(turn @ [0.0, 1.0]))
            setup.contact("touch", slave="y0", master="floor", friction=0.3, method=method)
        return pair(rectangle(4, 3, 1.0, 0.6), declare, R)

    structures, (exact, _) = thrown_in_a_guide("augmented"), thrown_in_a_guide("lagrange")
    for dt in (1e-6, 1e-7):
        path = {"time": dt * np.arange(31)}
        reference = dj.analysis.transient_analysis(exact, None, path)
        for structure, axes in zip(structures, (np.eye(2), R)):
            run = jax.vmap(lambda c: dj.analysis.transient_analysis(structure, {"touch.penalty": c}, path))(
                jnp.asarray([10.0, 0.1]))
            for found, expected in ((run.contact.force, reference.contact.force),
                                    (run.displacement, reference.displacement)):
                assert np.abs(back(found, axes) - expected).max() < 2e-4 * np.abs(expected).max(), (dt, axes)


# ---------------------------------------------------------------------------------- against the Lagrange multipliers
def thrown(method, cell="quad4", deformable=False, friction=0.3):
    """A block 1 x 0.5 mm (6 x 3 cells, E = 1000 MPa) thrown down at 1 m/s and sideways ("throw") on a rigid plane, or
    on an elastic base held at its bottom (the contact "touch"), under a strong gravity."""
    def quads(mesh):
        return mesh.with_degree(2) if cell == "quad8" else mesh
    block = quads(rectangle(6, 3, 1.0, 0.5))
    mesh = stack(quads(rectangle(8, 2, 1.6, 0.3, origin=(-0.3, -0.3))), block) if deformable else block
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3, rho=1e-9)
    setup.elements("cells", formulation="plane_strain")
    setup.gravity("weight", y=-1e9)
    setup.initial_velocity("throw", nodes=np.flatnonzero(np.asarray(mesh.nodes)[:, 1] > -1e-9) if not deformable else
                           np.asarray(mesh.node_sets["upper_y1"]), x=300.0, y=-1000.0)
    if deformable:
        setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
        setup.contact("touch", slave="upper_y0", master="lower_y1", method=method, friction=friction)
    else:
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
        setup.contact("touch", slave="y0", master="floor", method=method, friction=friction)
    return setup.build()


@pytest.mark.slow
@pytest.mark.parametrize("cell, deformable", [("quad4", False), ("quad8", False), ("quad4", True)])
def test_thrown_blocks_against_the_lagrange_multipliers(cell, deformable):
    """A block thrown on a rigid plane or on an elastic base, 30 steps, its pairs open, stuck and sliding: friction 0.3
    and 0.8, pushed at 300 and 3000 mm/s, steps of 1 us and 0.1 us (the explicit stable step is about 0.1 us),
    penalties 10 and 0.1 (``jax.vmap``, 16 cases): the contact forces of every step and the displacements equal those
    of the Lagrange multipliers to 3e-3 of the largest ones, 30 times ``contact_tol``: the error of a step starts the
    next one (measured 9e-4 and 2e-4 on the rigid plane with quad4, 2e-5 and 4e-6 with quad8, 7e-5 and 3e-5 on the
    base). Before, 0.03 to 0.9 of the force."""
    structure, exact = thrown("augmented", cell, deformable), thrown("lagrange", cell, deformable)
    grid = np.array([(mu, push, dt) for mu in (0.3, 0.8) for push in (300.0, 3000.0) for dt in (1e-6, 1e-7)])
    steps = jnp.arange(31.0)

    def run(structure, mu, push, dt, values):
        result = dj.analysis.transient_analysis(structure, {"touch.friction": mu, "throw.x": push, **values},
                                                {"time": dt * steps})
        return result.contact.force, result.displacement

    references = [run(exact, *case, {}) for case in grid]
    for c in (10.0, 0.1):
        found = jax.vmap(lambda *x: run(structure, *x, {"touch.penalty": c}))(*jnp.asarray(grid).T)
        for k, case in enumerate(grid):
            for a, b in zip(found, references[k]):
                assert float(jnp.max(jnp.abs(a[k] - b)) / jnp.max(jnp.abs(b))) < 3e-3, (c, case)


@pytest.mark.slow
def test_large_sliding_with_soft_penalties():
    """The block sliding on the plate of `sliding_block` with friction, 100 steps of 0.2 ms, in large sliding: the same
    contact forces and displacements for penalties 10 and 0.1 (1e-4 of the largest ones, ``contact_tol``; measured
    8.8e-8 for the forces), and the travel of the rigid block, g (sin 30 - 0.2 cos 30) t^2 / 2, to 1e-5 (measured
    4.4e-7)."""
    mesh, structure = sliding_block("large", method="augmented")
    path, settings = {"time": 2e-4 * jnp.arange(101.0)}, dj.analysis.transient_settings(mass="lumped")
    stiff, soft = (dj.analysis.transient_analysis(structure, {"touch.penalty": c}, path, settings=settings)
                   for c in (10.0, 0.1))
    for a, b in ((soft.contact.force, stiff.contact.force), (soft.displacement, stiff.displacement)):
        assert float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b))) < 1e-4
    travel = 0.5 * tc.G * (np.sin(np.pi / 6.0) - 0.2 * np.cos(np.pi / 6.0)) * 0.02 ** 2
    assert abs(float(jnp.mean(soft.displacement[-1, mesh.node_sets["BLOCK"], 0])) / travel - 1.0) < 1e-5


@pytest.mark.slow
@pytest.mark.parametrize("friction, omega", [(1.0, 0.1), (0.3, 5.0)])
def test_a_rigid_that_turns_under_a_block(friction, omega):
    """The turntable of T05.6 (``Setup.rigid(..., angle=)``) turning under a free block whose weight grows from zero,
    200 steps of 0.1 ms, at the default ``contact_tol`` and penalties 10 and 0.1 (``jax.vmap``): started at the speed of
    the table (mu 1, 0.1 rad/s) it sticks and its bottom follows the matter of the table, u = (R(omega t) - I)(X - p),
    to 1e-5 (measured 6.4e-8); started at rest (mu 0.3, 5 rad/s) every pair slides. Both have the contact forces of the
    Lagrange multipliers to 1e-4 of the largest (measured 2.1e-6 and 1.4e-6), and a restart from the state of the
    middle, the table turned (``"contact_turn"``), gives the same run (1e-9, measured 1.6e-11). Before, the block left
    the table: 22 to 185 times the largest force."""
    point, dt = np.array([-0.3, 0.5, 0.0]), 1e-4
    X = box(2, 2, 1, 0.4, 0.3, 0.2).nodes
    start = omega * np.cross([0.0, 0.0, 1.0], X - point) if friction == 1.0 else None
    structure, exact = (carried_block({"friction": friction, "method": method}, start=start, point=point,
                                      angle=DECLARED)[1] for method in ("augmented", "lagrange"))
    t = dt * np.arange(201)
    path = {"time": t, "r.angle": DECLARED + omega * t, "weight.z": -10.0 * t / t[-1]}
    reference = dj.analysis.transient_analysis(exact, None, path).contact
    largest = float(jnp.max(jnp.abs(reference.force)))
    run = jax.vmap(lambda c: dj.analysis.transient_analysis(structure, {"touch.penalty": c}, path))(
        jnp.asarray([10.0, 0.1]))
    assert float(jnp.max(jnp.abs(run.contact.force - reference.force))) < 1e-4 * largest
    status = np.asarray(run.contact.status)[:, 1:]
    assert (status == (STUCK if friction == 1.0 else SLIDING)).all()
    if friction == 1.0:
        bottom = structure.contact_nodes
        follows = np.stack([(X[bottom] - point) @ (turn(omega * s, (0.0, 0.0, 1.0)) - np.eye(3)).T for s in t])
        off = np.abs(np.asarray(run.displacement)[:, :, bottom] - follows)[..., :2]
        assert off.max() < 1e-5 * np.abs(follows).max()
    middle = jax.tree.map(lambda a: a[1, 100], run.state)
    again = dj.analysis.transient_analysis(structure, {"touch.penalty": 0.1}, {k: x[100:] for k, x in path.items()},
                                           middle)
    assert float(jnp.max(jnp.abs(again.contact.force - run.contact.force[1, 100:]))) < 1e-9 * largest


@pytest.mark.slow
def test_the_impact_of_a_bar():
    """The elastic bar thrown against a rigid plane (800 steps of half the explicit stable step; its two pairs close and
    open in turn at each step until the wave leaves, which multiplies any difference by about 1.3 a step: the Lagrange
    multipliers from a start moved by 2e-11 mm differ by 0.18 of the largest force at step 42): at ``contact_tol`` 1e-6
    the forces of every step are those of the Lagrange multipliers to 1e-6 (measured 7e-9 at penalty 10), for penalties
    10 and 0.1; at the default one the rebound is theirs to 1e-5 (measured 7e-7), 0.9886 of the speed of the impact.
    Before, 0.98 of the force and 1e-3 to 8e-3 of the rebound."""
    c = np.sqrt(210e3 / 7.85e-9)
    path = {"time": 0.5 / c * np.arange(801)}
    structure, exact = bar(method="augmented"), dj.analysis.transient_analysis(bar(method="lagrange"), None, path)

    def run(penalty, tol):
        return dj.analysis.transient_analysis(structure, {"hit.penalty": penalty}, path,
                                              settings=dj.analysis.transient_settings(contact_tol=tol))

    largest = float(jnp.max(jnp.abs(exact.contact.force)))
    rebound = float(jnp.mean(exact.velocity[-1, :, 0]))
    assert abs(rebound / 988.63 - 1.0) < 1e-4
    for penalty in (10.0, 0.1):
        fine, default = run(penalty, 1e-6), run(penalty, 1e-4)
        assert float(jnp.max(jnp.abs(fine.contact.force - exact.contact.force))) < 1e-6 * largest
        assert abs(float(jnp.mean(default.velocity[-1, :, 0])) / rebound - 1.0) < 1e-5


@pytest.mark.slow
@pytest.mark.parametrize("friction", [None, 0.3])
def test_static_starts_restarts_and_reduced_models(friction):
    """The pressed block (its static equilibrium to ``contact_tol`` 1e-8 the start), penalties 10 and 0.1, steps of 1 us
    and 10 ns (a tenth of the explicit stable step): the contact forces stay those of the static to 1e-3 of the largest
    (measured 5.7e-4 at 10 ns, 2.6e-6 at 1 us), and a restart from the state of an instant gives the same run (1e-10,
    measured 2e-13: the history holds the multipliers of the declared penalty). From rest, pressed at once, the
    structure and its reduced model on a complete basis give the forces of the Lagrange multipliers to 1e-3 (measured
    5.6e-5 and 2.8e-4)."""
    structure, exact = pressed(friction, "augmented"), pressed(friction, "lagrange")
    reduced = reduction(structure, keep="all", complete=True)
    n = 20

    def off(result, reference):
        return float(jnp.max(jnp.abs(result - reference)) / jnp.max(jnp.abs(reference)))

    for dt in (1e-6, 1e-8):
        t = dt * jnp.arange(n + 1.0)
        reference = dj.analysis.transient_analysis(exact, None, {"time": t}).contact.force
        for penalty in (10.0, 0.1):
            values = {"touch.penalty": penalty}
            posed = dj.analysis.static_analysis(structure, values, contact_tol=1e-8, max_steps=200)
            run = dj.analysis.transient_analysis(structure, values, {"time": t}, posed)
            assert off(run.contact.force[1:], posed.contact.force) < 1e-3
            middle = jax.tree.map(lambda a: a[n // 2], run.state)
            again = dj.analysis.transient_analysis(structure, values, {"time": t[n // 2:]}, middle)
            assert off(again.contact.force, run.contact.force[n // 2:]) < 1e-10
            for model in (structure, reduced):
                force = dj.analysis.transient_analysis(model, values, {"time": t}).contact.force
                assert off(force, reference) < 1e-3


@pytest.mark.slow
@pytest.mark.parametrize("deformable", [False, True])
def test_the_gradient_through_the_steps(deformable):
    """``jax.grad`` through 12 steps of the thrown block (pairs open, stuck and sliding; the updates of the multipliers
    differentiated at their fixed point, with the penalty of the step) against central finite differences, by E, the
    friction, the speed and the declared penalty, at ``tol`` 1e-12 and ``contact_tol`` 1e-9: to 1e-6 (measured 1.4e-7),
    and for the penalty, whose derivative is none, 1e-8 (measured 3.6e-9; the value observed is 3.8 and 6.2). The body
    in flight between two contacts has every pair open: before, BiCGStab divided 0 by 0 there, one gradient out of
    three."""
    structure = thrown("augmented", deformable=deformable)
    settings = dj.analysis.transient_settings(tol=1e-12, contact_tol=1e-9)

    def observed(values):
        result = dj.analysis.transient_analysis(structure, values, {"time": 1e-6 * jnp.arange(13.0)}, settings=settings)
        return result.contact.normal.sum() + 1e3 * result.displacement[-1, :, 0].mean()

    values = {"polymer.E": 1000.0, "touch.friction": 0.3, "throw.y": -1000.0, "touch.penalty": 1.0}
    gradient = jax.grad(observed)(values)
    for key, x in values.items():
        h = 1e-5 * abs(x)
        difference = (observed({**values, key: x + h}) - observed({**values, key: x - h})) / (2.0 * h)
        assert abs(float(gradient[key] - difference)) * abs(x) < 1e-6 * abs(float(gradient[key] * x)) + 1e-8, key
