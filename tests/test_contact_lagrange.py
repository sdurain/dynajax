"""Lagrange multipliers of the contact (`model.Setup.contact(..., method="lagrange")`): the forces of the pairs unknowns
of the equilibrium with the displacements, solved by a semi-smooth Newton on the bordered system, factorized on the host
(step L of the plan ``docs/plans/2026-11-24-contact.md``; decision
``docs/decisions/2026-11-25-lagrange-multipliers.md``).

The references are independent of the solver: a block pressed on a rigid line or plane lies on it exactly, so that its
contact forces are the reactions of the same block held at its bottom by a displacement, solved without contact,
whatever the penalty (only the scale of the complementarity functions); coincident blocks carry the uniform pressure of
their compliances in series; the augmented Lagrangian of step A at a tight contact_tol, an independent implementation
of the exact contact (an outer fixed point of the multipliers around the penalty); Hertz, Cattaneo and Mindlin; the
homogeneity in E; finite differences. The penetration of the closed pairs is zero to the round-off.
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from helpers import POLYMER, contact_cap, hertz, hertz_model, penetration, pressed_block, stack
from dyna_jax.model import contact as model

#: on the CPU (the oracles' digits are those of the factorization), also with DYNA_JAX_GPU=1 (conftest), but for the
#: tests marked gpu; the GPU, through the host, in ``test_devices.py``
pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU = POLYMER["E"], POLYMER["nu"]
STATUS = {name: k for k, name in enumerate(model.STATUSES)}
#: the penalties swept by ``jax.vmap``: they scale the complementarity functions, not the solution
PENALTIES = jnp.array([0.1, 1.0, 10.0, 100.0])


def setup_of(mesh, hypothesis="plane_strain"):
    """The setup of ``mesh``: the material "polymer", the elements "bodies" of a planar mesh (``hypothesis`` None: a
    solid mesh)."""
    setup = dj.model.Setup(mesh)
    setup.material("polymer", **POLYMER)
    if hypothesis is not None:
        setup.elements("bodies", formulation=hypothesis)
    return setup


# ------------------------------------------------------------------------------------------- the declaration
def test_the_declaration_and_its_refusals():
    """``method="lagrange"``, with and without friction: the hook `_EXACT`, written by ``to_mapping`` and read back, its
    penalty 1 by default (`LAGRANGE_PENALTY`; 10 for the other methods); refused with ``sliding="large"`` at the
    declaration (take "augmented"), beside a contact of method "augmented" or in large sliding by the build (one
    bordered system for every contact of the structure)."""
    mesh, structure, _ = pressed_block(method="lagrange")
    assert model._hook(structure) is model._EXACT
    assert model._hook(pressed_block(friction=0.3, method="lagrange")[1]) is model._EXACT
    assert float(structure.values["touch.penalty"]) == model.LAGRANGE_PENALTY == 1.0
    assert float(pressed_block(method="augmented")[1].values["touch.penalty"]) == model.PENALTY == 10.0
    setup = setup_of(mesh)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="y0", master="floor", method="lagrange", friction=0.2)
    mapping = setup.to_mapping()
    contact, = [d for d in mapping["declarations"] if d["kind"] == "contact"]
    assert contact["method"] == "lagrange"
    again = dj.model.Setup.from_mapping(mapping, mesh)
    assert again.to_mapping() == mapping
    assert again.build().topology.contacts[0].method == "lagrange"
    assert "method='lagrange'" in repr(setup)

    three = stack(stack(rectangle(4, 2, 0.5, 0.25), rectangle(4, 2, 0.5, 0.25, origin=(0.0, 0.5))),
                  rectangle(4, 2, 0.5, 0.25, origin=(0.0, 1.0)))
    with pytest.raises(ValueError, match="method='lagrange' is in small sliding.*take method='augmented'"):
        setup_of(three).contact("touch", slave="lower_upper_y0", master="lower_lower_y1", method="lagrange",
                                sliding="large")
    for keyword, value in (("method", "augmented"), ("sliding", "large")):
        setup = setup_of(three)
        setup.displacement("base", nodes="lower_lower_y0", x=0.0, y=0.0)
        setup.displacement("middle", nodes="lower_upper_x0", x=0.0, y=0.0)
        setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
        setup.contact("touch", slave="lower_upper_y0", master="lower_lower_y1", method="lagrange")
        setup.contact("other", slave="upper_y0", master="lower_upper_y1", **{keyword: value})
        with pytest.raises(ValueError, match=f"contact 'other': {keyword}='{value}' beside the contact 'touch' of "
                                             "method 'lagrange'"):
            setup.build()


def test_the_refusals_of_the_analysis():
    """The bordered system is factorized on the host at every Newton step: ``preconditioner="jacobi"`` (the path of the
    GPU) has nothing to precondition and is refused, with what to take instead. On the GPU the factorization runs on
    the host with a WARNING (decision ``2026-11-28-device-choice.md``: ``test_devices.py``)."""
    _, structure, _ = pressed_block(method="lagrange")
    with pytest.raises(ValueError, match="^static_analysis: the contact 'touch' is of method 'lagrange': "
                                         "preconditioner='jacobi' is refused.*take 'auto' or 'factorization'"):
        dj.analysis.static_analysis(structure, preconditioner="jacobi")


# ------------------------------------------------------------------------------------------- exact contact
@pytest.mark.parametrize("cell, friction, hypothesis", [
    ("quad4", None, "plane_strain"), ("quad4", 10.0, "plane_strain"), ("tri3", None, "plane_stress"),
    ("quad8", 10.0, "plane_strain"), ("quad8", None, "axisymmetric"), ("hex8", 10.0, None), ("hex20", None, None)])
def test_a_pressed_block_lies_on_its_master_exactly_whatever_the_penalty(cell, friction, hypothesis):
    """The block pressed on the rigid line (plane), for penalties 0.1 to 100 (``jax.vmap``): its contact forces are the
    reactions of the block held at its bottom by a displacement (along the normal; every component where the friction,
    mu = 10, sticks every pair), its displacements and the reactions of its top those of that block, to 1e-12
    (measured 1.7e-13 at most, quad8); the penetration is zero to the round-off (below 1e-15 h; measured 3.7e-16 at
    most), every pair closed (and stuck with friction), the same for every penalty to 1e-12 (8e-15), in 2
    factorizations (2 Newton steps; with
    friction, the 2 linear solves of its predictor, every pair stuck: the solution). quad8 in axisymmetry has a pair of
    no weight (the corner on the axis: no multiplier), hex20 pairs at the points of quadratic faces."""
    mesh, structure, bottom = pressed_block(cell, friction, hypothesis, method="lagrange")
    reference = dj.analysis.static_analysis(pressed_block(cell, friction, hypothesis, held=True)[1])
    slave = structure.contact_nodes

    def one(c):
        result = dj.analysis.static_analysis(structure, {"touch.penalty": c})
        return result.displacement, result.reactions, result.contact, result.iterations

    u, reactions, state, steps = jax.vmap(one)(PENALTIES)
    scale = np.abs(np.asarray(reference.reactions)).max()
    expected = np.asarray(reference.reactions)[slave]                # forces on the body, both
    np.testing.assert_allclose(np.asarray(state.force)[:, slave], np.broadcast_to(expected, (4,) + expected.shape),
                               rtol=0, atol=1e-12 * scale)
    top = np.setdiff1d(np.flatnonzero(np.asarray(structure.topology.prescribed).reshape(mesh.n_nodes, -1).any(1)),
                       bottom)
    np.testing.assert_allclose(np.asarray(reactions)[:, top], np.broadcast_to(np.asarray(reference.reactions)[top],
                               (4,) + (top.size, u.shape[-1])), rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(np.asarray(u), np.broadcast_to(np.asarray(reference.displacement), u.shape), rtol=0,
                               atol=1e-12 * np.abs(np.asarray(reference.displacement)).max())
    assert penetration(structure, state).max() < 1e-15
    carrying = np.asarray(state.pressure) > 0
    np.testing.assert_array_equal(np.asarray(state.status)[carrying], STATUS["stuck" if friction else "sliding"])
    assert carrying.sum(axis=1).min() >= slave.size - (1 if hypothesis == "axisymmetric" else 0)
    np.testing.assert_array_equal(np.asarray(steps), 2)
    np.testing.assert_array_equal(np.asarray(state.energy), 0.0)


@pytest.mark.parametrize("lower, upper, n_lower, n_upper, degree", [
    ("hex8", "hex8", 4, 4, 1), pytest.param("hex8", "hex8", 4, 4, 2, marks=pytest.mark.slow),
    pytest.param("tet4", "tet4", 4, 4, 2, marks=pytest.mark.slow), ("hex8", "hex8", 3, 7, 1),
    pytest.param("tet4", "hex8", 3, 7, 1, marks=pytest.mark.slow),
    pytest.param("hex8", "hex8", 3, 4, 2, marks=pytest.mark.slow)])
def test_two_blocks_against_the_augmented_lagrangian(lower, upper, n_lower, n_upper, degree):
    """A block (slave, on top, H1 = 1) pressed by 1e-3 on a block three times stiffer (master, H2 = 2), on their
    symmetry planes: with coincident nodes (hex8; hex20 and tet10, the pairs at the points of quadratic faces) the
    pressure is that of their compliances in series, p = delta / (H1 / E1 + H2 / E2), at every slave node to 1e-10
    (measured 1.2e-14 on hex8, 9.8e-13 on hex20 and tet10); not coincident (7 or 4 slave cells across on 3), the force
    through the contact equals both reactions and the contact forces sum to zero to 1e-12 (2.3e-14); the penetration
    is zero (below 1e-15 h); and the reactions are those of the augmented Lagrangian at contact_tol 1e-10 to 1e-9
    (measured 2.7e-12 at most; 7e-8 on non-coincident quadratic faces, where its updates converge slowly: 1e-6
    there); 2 Newton steps each."""
    delta = 1e-3

    def two_blocks(method):
        lower_mesh = box(n_lower, n_lower, 3, 1.0, 1.0, 2.0, origin=(0.0, 0.0, -2.0), cell_type=lower)
        mesh = stack(lower_mesh.with_degree(degree), box(n_upper, n_upper, 4, cell_type=upper).with_degree(degree))
        setup = setup_of(mesh, None)
        setup.displacement("sx", nodes=["lower_x0", "upper_x0"], x=0.0)
        setup.displacement("sy", nodes=["lower_y0", "upper_y0"], y=0.0)
        setup.displacement("base", nodes="lower_z0", z=0.0)
        setup.displacement("press", nodes="upper_z1", z=-delta)
        setup.contact("touch", slave="upper_z0", master="lower_z1", method=method)
        n_cells = sum(c.shape[0] for c in lower_mesh.cells.values())
        return mesh, setup.build(), {"polymer.E": jnp.where(jnp.arange(mesh.n_cells) < n_cells, 3.0 * E, E)}

    mesh, structure, values = two_blocks("lagrange")
    result = dj.analysis.static_analysis(structure, values, tol=1e-12)
    sets, state = mesh.node_sets, result.contact
    top = -float(jnp.sum(result.reactions[sets["upper_z1"], 2]))
    np.testing.assert_allclose(float(jnp.sum(result.reactions[sets["lower_z0"], 2])), top, rtol=1e-12)
    np.testing.assert_allclose(float(jnp.sum(state.force[sets["upper_z0"], 2])), top, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(jnp.sum(state.force, axis=0)), 0.0, atol=1e-12 * top)
    assert penetration(structure, state) < 1e-15
    if n_lower == n_upper:
        np.testing.assert_allclose(np.asarray(state.pressure), delta / (1.0 / E + 2.0 / (3.0 * E)), rtol=1e-10)
    _, augmented, _ = two_blocks("augmented")
    other = dj.analysis.static_analysis(augmented, values, tol=1e-12, contact_tol=1e-10, max_steps=500)
    scale = np.abs(np.asarray(other.reactions)).max()
    np.testing.assert_allclose(np.asarray(result.reactions), np.asarray(other.reactions), rtol=0,
                               atol=(1e-6 if degree == 2 and n_lower != n_upper else 1e-9) * scale)


@pytest.mark.parametrize("case", ("cylinder", pytest.param("block", marks=pytest.mark.slow)))
def test_hertz_and_the_augmented_lagrangian(case):
    """Hertz's cylinder pressed by 5e-3 (quad4 at h = b / 10) on a rigid plane and on a block of the same material: b
    and p0 from the moments of the contact forces within 1 % of Hertz at the measured P (measured +0.15 % and -0.19
    %), the penetration zero to the round-off (below 1e-14 h; measured 7e-19 and 9e-17), P the same for penalties 1,
    10 and 100 to 1e-12 (measured 1.4e-14 and 7e-14) and as the augmented Lagrangian at contact_tol 1e-8 to 1e-10
    (9e-13 and 6.2e-12), in 6 and 7 Newton steps."""
    mesh, structure = hertz_model(case, "lagrange")
    nodes = structure.contact_nodes
    x = np.asarray(mesh.nodes[nodes, 0])

    def solved(c):
        result = dj.analysis.static_analysis(structure, {"touch.penalty": c})
        F = result.contact.force[nodes, 1]
        return 2 * jnp.sum(F), jnp.sqrt(4 * jnp.sum(F * x ** 2) / jnp.sum(F)), result.contact, result.iterations

    P, b, state, steps = solved(1.0)
    b_h, p0_h = hertz(float(P), case)
    assert abs(float(b) / b_h - 1) < 0.01
    assert abs(4 * float(P) / 2 / (np.pi * float(b)) / p0_h - 1) < 0.01
    assert penetration(structure, state) < 1e-14
    assert int(steps) <= 7
    loads = jax.vmap(lambda c: solved(c)[0])(jnp.array([1.0, 10.0, 100.0]))
    np.testing.assert_allclose(np.asarray(loads), float(P), rtol=1e-12)
    augmented = hertz_model(case, "augmented")[1]
    force = dj.analysis.static_analysis(augmented, contact_tol=1e-8).contact.force[nodes, 1]
    np.testing.assert_allclose(2 * float(jnp.sum(force)), float(P), rtol=1e-10)


# ----------------------------------------------------------------------------------------------- friction
@pytest.mark.slow
def test_a_frictional_path_is_that_of_the_augmented_lagrangian_whatever_the_penalty():
    """The block of 8 x 4 quad4 pressed by 1e-3 on the rigid line, then dragged by 4e-4 and 8e-4 (mu = 0.3: pairs
    stuck and sliding), then back to 2e-4 (the slip reverses): the same reactions, slips and statuses for penalties 1,
    10 and 100 to 1e-12 (measured 9.9e-16 and 5e-15), and those of the augmented Lagrangian at contact_tol 1e-10 to
    1e-9 and 1e-7 (6.3e-11 and 2.5e-9, in 14 to 28 Newton steps per increment); every sliding pair carries mu times its
    pressure (1e-12), every closed pair has no penetration (1e-15 h; 6.9e-19). From the stuck trial, 2 to 4
    factorizations per increment whatever the penalty (its
    Newton steps from the start, where the pairs that slid lie on the rim of their disc, cycled between sliding
    forward and back where the slip reverses: 150 steps at c = 100)."""
    mesh = rectangle(8, 4, 1.0, 0.5)
    drags = np.array([0.0, 4e-4, 8e-4, 2e-4])
    path = {"press.x": drags, "press.y": np.full(4, -1e-3)}
    runs = {}
    for method, c in (("lagrange", 1.0), ("lagrange", 10.0), ("lagrange", 100.0), ("augmented", 10.0)):
        setup = setup_of(mesh)
        setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
        setup.contact("touch", slave="y0", master="floor", penalty=c, friction=0.3, method=method)
        runs[method, c] = (setup.build(), dj.analysis.static_analysis(setup.build(), None, path, contact_tol=1e-10))
    structure, a = runs["lagrange", 1.0]
    scale = np.abs(np.asarray(a.reactions)).max()
    slips = np.abs(np.asarray(a.contact.slip)).max()
    for key, (_, b) in runs.items():
        tight = key[0] == "lagrange"
        np.testing.assert_allclose(np.asarray(b.reactions), np.asarray(a.reactions), rtol=0,
                                   atol=(1e-12 if tight else 1e-9) * scale)
        np.testing.assert_allclose(np.asarray(b.contact.slip), np.asarray(a.contact.slip), rtol=0,
                                   atol=(1e-12 if tight else 1e-7) * slips)
        np.testing.assert_array_equal(np.asarray(b.contact.status), np.asarray(a.contact.status))
        if tight:
            assert np.asarray(b.iterations).max() <= 4
    status = np.asarray(a.contact.status)
    assert {STATUS["stuck"], STATUS["sliding"]} <= set(status[1:].ravel().tolist())
    sliding = status == STATUS["sliding"]
    traction = np.linalg.norm(np.asarray(a.contact.traction), axis=-1)
    np.testing.assert_allclose(traction[sliding], 0.3 * np.asarray(a.contact.pressure)[sliding], rtol=1e-12)
    assert penetration(structure, a.contact).max() < 1e-15


def test_cattaneo_mindlin_with_lagrange_multipliers():
    """Cattaneo and Mindlin's partial slip (the ``block`` case of `test_hertz.py` whole, quad4 at h = b / 10, mu =
    0.5): pressed by 5e-3, then dragged by 0.5e-3 to 3e-3 on a path. The stick zone |x| < c has c / a = sqrt(1 - Q /
    mu P) (Johnson, 1985, section 7.1) within 5 % at every drag (measured -0.35 % to -2.09 % for Q / mu P from 0.13 to
    0.747, as the augmented Lagrangian: the error is that of the mesh), P constant to 1e-5 (1.8e-6), no pair sliding
    while pressed, the stuck pairs inside 1.05 c and the sliding ones outside 0.95 c, the penetration zero (1e-14 h;
    1.7e-16); 3 to 6 factorizations per increment (6526 nodes: 5 s, against 70 s for the augmented Lagrangian)."""
    mu = 0.5
    mesh, structure = hertz_model("block", "lagrange", friction=mu, whole=True)
    drags = np.concatenate([[0.0], 5e-4 * np.arange(1, 7)])
    path = {"press.x": drags, "press.y": np.full(drags.size, -5e-3)}
    history = dj.analysis.static_analysis(structure, None, path)
    slave = structure.contact_nodes
    x = mesh.nodes[slave, 0]
    force = np.asarray(history.contact.force)[:, slave]
    N, T = force[..., 1], -force[..., 0]
    P, Q = N.sum(axis=1), T.sum(axis=1)
    status = np.asarray(history.contact.status)
    np.testing.assert_allclose(P, P[0], rtol=1e-5)
    assert not (status[0] == STATUS["sliding"]).any()
    assert penetration(structure, history.contact).max() < 1e-14
    assert np.asarray(history.iterations).max() <= 6
    a = np.sqrt(4 * np.sum(N * x ** 2, axis=1) / P)
    ratio = Q / (mu * P)
    assert 0.7 < ratio[-1] < 0.8
    for k in range(1, drags.size):
        D = mu * N[k] - T[k]
        c = np.sqrt(4 * np.sum(D * x ** 2) / D.sum())
        assert abs(c / a[k] / np.sqrt(1 - ratio[k]) - 1) < 0.05, (k, ratio[k], c / a[k])
        stuck, sliding = status[k] == STATUS["stuck"], status[k] == STATUS["sliding"]
        assert np.all(np.abs(x[stuck]) < 1.05 * c) and np.all(np.abs(x[sliding]) > 0.95 * c)


@pytest.mark.slow
def test_a_slave_node_held_across_its_slip():
    """The half of Hertz's block case with friction (mu = 0.5), pressed: the slave and master nodes on the axis of
    symmetry are held along x, so the slip of the pair on the axis is held by the displacements, its multiplier along
    it zero (`UNMOVED`; without it, the bordered matrix is singular): no traction on the axis, and the reactions those
    of the augmented Lagrangian at contact_tol 1e-10 to 1e-8 (measured 1.1e-11), the closed pairs stuck (the disc and
    the block of one material: no slip under a normal load)."""
    mesh, structure = hertz_model("block", "lagrange", friction=0.5)
    result = dj.analysis.static_analysis(structure)
    other = dj.analysis.static_analysis(hertz_model("block", "augmented", friction=0.5)[1], contact_tol=1e-10,
                                        max_steps=200)
    scale = np.abs(np.asarray(other.reactions)).max()
    np.testing.assert_allclose(np.asarray(result.reactions), np.asarray(other.reactions), rtol=0, atol=1e-8 * scale)
    status = np.asarray(result.contact.status)
    np.testing.assert_array_equal(status[np.asarray(result.contact.pressure) > 0], STATUS["stuck"])
    on_axis = np.isclose(mesh.nodes[structure.contact_nodes, 0], 0.0)
    assert on_axis.sum() == 1
    np.testing.assert_array_equal(np.asarray(result.contact.traction)[on_axis], 0.0)


def test_a_pair_held_into_its_master_is_refused():
    """The corner of the pressed block held by a displacement along the normal of the rigid line, into it: no free dof
    moves the gap of its pair, which then has no multiplier, while its law gives it a force (it penetrates): the
    analysis raises, with what to do. A penalty contact of the same bordered system keeps the force of its law there
    (its multipliers are determined), as in the structure of the penalty alone (to 1e-12)."""

    def built(method):
        mesh = rectangle(8, 4, 1.0, 0.5)
        corner = int(np.flatnonzero((mesh.nodes[:, 0] == 0.0) & (mesh.nodes[:, 1] == 0.0))[0])
        setup = setup_of(mesh)
        setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
        setup.displacement("pin", nodes=[corner], y=-1e-4)
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
        setup.contact("touch", slave="y0", master="floor", method=method)
        return setup

    with pytest.raises(RuntimeError, match="held by the displacements along its normal or its slip"):
        np.asarray(dj.analysis.static_analysis(built("lagrange").build()).displacement)
    mixed = built("penalty")
    mixed.rigid("wall", point=(-1.0, 0.0), normal=(1.0, 0.0))
    mixed.contact("side", slave="x0", master="wall", method="lagrange", gap=1.0)
    plain = built("penalty").build()
    reactions = np.asarray(dj.analysis.static_analysis(mixed.build()).reactions)
    expected = np.asarray(dj.analysis.static_analysis(plain).reactions)
    np.testing.assert_allclose(reactions, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


# ----------------------------------------------------------------------------------------------- derivatives
@pytest.mark.slow
def test_the_derivatives_against_finite_differences(caplog):
    """The load N of the cap of the prototypes (its top driven by 4e-3, 5 pairs closed): its derivatives in E, nu and
    the drive (values) equal central differences at the same closed pairs to 1e-7 (``jax.lax.custom_root``, the tangent
    solve on the bordered matrix; measured 1.7e-9, 2.0e-9, 4.0e-9), its derivative in the penalty is zero (1e-12 N),
    jacfwd = jacrev to 1e-12 (5e-16), the second derivative in nu by reverse over reverse equals the differences of the
    gradient to 1e-6 (1.4e-9), E dN/dE = N to 1e-12 (2e-16: the exact contact is homogeneous in E), ``jax.vmap`` over
    the drive equals the loop to 1e-12 (5.6e-15) and new values compile nothing."""
    mesh, structure = contact_cap("lagrange")
    top = mesh.node_sets["y1"]

    def run(p):
        values = {"polymer.E": p[0], "polymer.nu": p[1], "drive.y": p[2], "touch.penalty": p[3]}
        return dj.analysis.static_analysis(structure, values)

    def load(p):
        return -jnp.sum(run(p).reactions[top, 1])

    p = jnp.array([E, NU, -4e-3, 1.0])
    closed = np.asarray(run(p).contact.pressure) > 0
    assert 5 <= closed.sum() < closed.size
    gradient = np.asarray(jax.grad(load)(p))
    for i, step in enumerate((1e-3, 1e-6, 1e-9)):
        e = jnp.zeros(4).at[i].set(step)
        for sign in (1, -1):
            np.testing.assert_array_equal(np.asarray(run(p + sign * e).contact.pressure) > 0, closed)
        fd = (float(load(p + e)) - float(load(p - e))) / (2 * step)
        np.testing.assert_allclose(gradient[i], fd, rtol=1e-7)
    assert abs(gradient[3]) < 1e-12 * float(load(p))
    np.testing.assert_allclose(np.asarray(jax.jacfwd(load)(p)), gradient, rtol=1e-12, atol=1e-12 * float(load(p)))
    np.testing.assert_allclose(E * gradient[0], float(load(p)), rtol=1e-12)
    in_nu = jax.grad(lambda nu: load(p.at[1].set(nu)))
    second = float(jax.grad(in_nu)(NU))
    np.testing.assert_allclose(second, (float(in_nu(NU + 1e-5)) - float(in_nu(NU - 1e-5))) / 2e-5, rtol=1e-6)
    drives = jnp.array([-2e-3, -4e-3, -8e-3])
    over = jax.vmap(lambda d: load(p.at[2].set(d)))
    np.testing.assert_allclose(over(drives), [float(load(p.at[2].set(d))) for d in drives], rtol=1e-12)
    caplog.clear()
    with jax.log_compiles(), caplog.at_level(logging.DEBUG, logger="jax"):
        over(drives * 1.1)
        load(p * 1.01)
    assert sum("Compiling jit(_equilibrium)" in record.getMessage() for record in caplog.records) == 0


@pytest.mark.slow
def test_the_derivatives_with_friction_along_a_path():
    """The cap pressed, then dragged by 5e-4 and 1e-3 (mu = 0.3, pairs stuck and sliding at the end): the derivatives
    of the tangential reaction of its top at the end in mu, E (values), the drag (the path) and the penalty equal
    central differences at the same statuses to 1e-7 (measured 4.1e-10, 4.9e-9, 6.6e-10; zero in the penalty, 1e-12),
    jacfwd = jacrev to 1e-12 (5e-16), the second derivative in mu by forward over reverse and by reverse over reverse
    equals the differences of the gradient to 1e-6 (2.1e-9 both), ``jax.vmap`` over mu equals the loop to 1e-12
    (1e-14)."""
    mesh, structure = contact_cap("lagrange", friction=0.3)
    top = mesh.node_sets["y1"]

    @jax.jit
    def run(p):
        path = {"drive.x": p[2] * jnp.array([0.0, 0.5, 1.0]), "drive.y": jnp.full(3, -4e-3)}
        values = {"touch.friction": p[0], "polymer.E": p[1], "touch.penalty": p[3]}
        result = dj.analysis.static_analysis(structure, values, path)
        return jnp.sum(result.reactions[-1, top, 0]), result.contact.status[-1]

    def reaction(p):
        return run(p)[0]

    p = jnp.array([0.3, E, 1e-3, 1.0])
    status = np.asarray(run(p)[1])
    assert {STATUS["stuck"], STATUS["sliding"]} <= set(status.tolist())
    gradient = np.asarray(jax.grad(reaction)(p))
    for i, step in enumerate((1e-4, 1e-3, 1e-8)):
        e = jnp.zeros(4).at[i].set(step)
        (plus, at_plus), (minus, at_minus) = run(p + e), run(p - e)
        np.testing.assert_array_equal(np.asarray(at_plus), status)
        np.testing.assert_array_equal(np.asarray(at_minus), status)
        np.testing.assert_allclose(gradient[i], (float(plus) - float(minus)) / (2 * step), rtol=1e-7)
    value = float(reaction(p))
    assert abs(gradient[3]) < 1e-12 * abs(value)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(reaction)(p)), gradient, rtol=1e-12, atol=1e-12 * abs(value))
    in_mu = jax.grad(lambda mu: reaction(p.at[0].set(mu)))
    differences = (float(in_mu(0.3 + 1e-4)) - float(in_mu(0.3 - 1e-4))) / 2e-4
    np.testing.assert_allclose(float(jax.jacfwd(in_mu)(0.3)), differences, rtol=1e-6)
    np.testing.assert_allclose(float(jax.grad(in_mu)(0.3)), differences, rtol=1e-6)
    mus = jnp.array([0.1, 0.3, 0.5])
    over = jax.vmap(lambda mu: reaction(p.at[0].set(mu)))
    np.testing.assert_allclose(over(mus), [float(reaction(p.at[0].set(mu))) for mu in mus], rtol=1e-12)


# ----------------------------------------------------------------------------------------------- the rest
def test_a_path_carries_the_multipliers():
    """The cap pressed along a path (a quarter, half, the whole drive, then the whole again): each increment equals the
    analysis without path at its values to 1e-12 (measured 1e-14), and the last, the same as the previous, starts at
    its equilibrium (the multipliers of the previous increment): no factorization (2, 1, 2 and 0)."""
    mesh, structure = contact_cap("lagrange")
    drives = -4e-3 * np.array([0.25, 0.5, 1.0, 1.0])
    history = dj.analysis.static_analysis(structure, None, {"drive.y": drives})
    for k, drive in enumerate(drives):
        alone = dj.analysis.static_analysis(structure, {"drive.y": drive})
        scale = np.abs(np.asarray(alone.reactions)).max()
        np.testing.assert_allclose(np.asarray(history.reactions[k]), np.asarray(alone.reactions), rtol=0,
                                   atol=1e-12 * scale)
        np.testing.assert_allclose(np.asarray(history.contact.pressure[k]), np.asarray(alone.contact.pressure),
                                   rtol=0, atol=1e-12 * np.asarray(alone.contact.pressure).max())
    assert int(history.iterations[-1]) == 0


@pytest.mark.parametrize("friction", (None, 0.3))
def test_a_lagrange_contact_beside_a_penalty_contact(friction):
    """Two blocks side by side on the rigid line, each pressed and dragged, one by a contact of method "penalty", the
    other "lagrange": both in the bordered system (the penalty contact's multipliers the forces of its law), each block
    as in the structure where both contacts are of its method, to 1e-12 (measured 3e-16 and 0); the energy that of the
    penalty contact alone, sum (N^2 + |t|^2) / (2 k) over its pairs (the Lagrange one has no spring)."""
    mesh = stack(rectangle(4, 2, 0.5, 0.25), rectangle(4, 2, 0.5, 0.25, origin=(1.0, 0.0)))

    def built(methods):
        setup = setup_of(mesh)
        setup.displacement("left", nodes="lower_y1", x=2e-4, y=-1e-3)
        setup.displacement("right", nodes="upper_y1", x=3e-4, y=-2e-3)
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
        setup.contact("a", slave="lower_y0", master="floor", method=methods[0], friction=friction)
        setup.contact("b", slave="upper_y0", master="floor", method=methods[1], friction=friction)
        return setup.build()

    structure = built(("penalty", "lagrange"))
    mixed, penalty, lagrange = (dj.analysis.static_analysis(s) for s in (structure, built(("penalty", "penalty")),
                                                                        built(("lagrange", "lagrange"))))
    right = mesh.node_sets["upper_y0"].min()                          # the first node of the right block
    scale = np.abs(np.asarray(penalty.reactions)).max()
    np.testing.assert_allclose(np.asarray(mixed.reactions)[:right], np.asarray(penalty.reactions)[:right], rtol=0,
                               atol=1e-12 * scale)
    np.testing.assert_allclose(np.asarray(mixed.reactions)[right:], np.asarray(lagrange.reactions)[right:], rtol=0,
                               atol=1e-12 * scale)
    pairs = structure.topology.contacts[0].slave.size
    weight = np.asarray(model._stiffnesses(structure, structure.values)[0] /
                        model._penalties(structure, structure.values)[0])
    N = np.asarray(mixed.contact.pressure)[:pairs] * weight
    T = np.linalg.norm(np.asarray(mixed.contact.traction)[:pairs], axis=-1) * weight
    k = np.asarray(model._stiffnesses(structure, structure.values)[0])
    np.testing.assert_allclose(float(mixed.contact.energy), np.sum((N ** 2 + T ** 2) / (2 * k)), rtol=1e-12)


@pytest.mark.parametrize("friction", (None, 10.0))
def test_the_contact_state_of_a_lagrange_equilibrium(friction):
    """On the pressed block: the pressure is the normal multiplier over the weight of the pair (the contact forces of
    the slave nodes w times it along the normal, the weights those of `model.contact`), the traction the tangential
    one, the energy zero, the gaps zero to the round-off; ``Structure.contact_state`` of the displacement has no
    history (the multipliers at rest: the law of the penalty at the displacement, whose pressures kappa <-g> are zero
    there to the round-off). The energy is a float zero, differentiable. The scene of the result carries the pressures
    of the equilibrium."""
    mesh, structure, _ = pressed_block(friction=friction, method="lagrange")
    result = dj.analysis.static_analysis(structure)
    state = result.contact
    slave = structure.contact_nodes
    k = np.asarray(model._stiffnesses(structure, structure.values)[0])
    kappa = np.asarray(model._penalties(structure, structure.values)[0])
    N = np.asarray(state.force)[slave, 1]
    np.testing.assert_allclose(N, np.asarray(state.pressure) * k / kappa, rtol=1e-12)
    T = np.asarray(state.force)[slave, 0]
    np.testing.assert_allclose(T, np.asarray(state.traction)[:, 0] * k / kappa, rtol=0, atol=1e-12 * np.abs(N).max())
    assert float(state.energy) == 0.0 and state.energy.dtype == jnp.float64
    assert np.abs(np.asarray(state.gap)).max() < 1e-15 * np.asarray(structure.contact_geometry[0].length).min()
    again = structure.contact_state(result.displacement)
    np.testing.assert_array_equal(np.asarray(again.gap), np.asarray(state.gap))
    assert np.abs(np.asarray(again.pressure)).max() < 1e-12 * np.asarray(state.pressure).max()
    assert float(again.energy) == 0.0 and again.energy.dtype == jnp.float64
    np.testing.assert_array_equal(jax.grad(lambda u: structure.contact_state(u).energy)(result.displacement), 0.0)
    scene = dj.view.scene(structure, result)
    pressure = np.asarray(scene.fields["contact_pressure"].values)[0]
    np.testing.assert_array_equal(pressure[slave], np.asarray(state.pressure))
