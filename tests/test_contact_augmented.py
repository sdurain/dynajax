"""The augmented Lagrangian of the contact (`model.Setup.contact(..., method="augmented")`), its multipliers updated by
`analysis.static_analysis` until the penetration is below ``contact_tol`` (step A of the plan
``docs/plans/2026-11-24-contact.md``; decision ``docs/decisions/2026-11-25-augmented-lagrangian.md``).

The references are independent of the solver: a block pressed on a rigid line or plane lies on it exactly, so that
its contact forces are the reactions of the same block whose bottom a displacement holds (along the normal without
friction; every component when the friction sticks every pair: the tangential multipliers make the stick exact),
solved without contact, whatever the penalty; the penetration of every closed pair below ``contact_tol`` times h;
the same results for penalties from 1 to 1000 to the tolerance (the penalty alone moves them by its penetration);
Hertz (a cylinder on a rigid plane and on a block of the same material) and Cattaneo and Mindlin (the ``block`` case
of `test_hertz.py`, whole) at the default penalty, the moderate one; Coulomb's law pair by pair in large sliding;
the homogeneity of the contact in E; finite differences.
"""
import gc
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle
from helpers import contact_cap, hertz, hertz_model, penetration, pressed_block, stack
from dyna_jax.analysis import static
from dyna_jax.model import contact as model

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest), but for the tests marked gpu: the exact cases
#: hold to 1e-8, which Jacobi, taken by ``auto`` on the GPU, does not reach (its Newton stops at tol)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU = 1000.0, 0.3
STATUS = {name: k for k, name in enumerate(model.STATUSES)}
#: the penalties swept by ``jax.vmap``: the augmented results do not depend on them
PENALTIES = jnp.array([1.0, 10.0, 100.0, 1000.0])


def setup_of(mesh, hypothesis="plane_strain"):
    """The setup of ``mesh``: the material "polymer" (E, nu), the elements "bodies" of a planar mesh (``hypothesis``
    None: a solid mesh)."""
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    if hypothesis is not None:
        setup.elements("bodies", formulation=hypothesis)
    return setup


# ------------------------------------------------------------------------------------------- the declaration
def test_the_declaration_of_the_method_and_contact_tol(caplog):
    """``method=`` is "penalty" (the default, not written by ``to_mapping``: the mappings of the penalty as before) or
    "augmented", a descriptor written and read back, with every friction and sliding (the hook of the structure has
    the multipliers: `_AUGMENTED` without friction nor large sliding, an energy; `_AUGMENTED_PAIRS` otherwise);
    refused unknown or not a string. ``contact_tol`` is a number in (0, 1); without a contact of method "augmented"
    a new one compiles nothing again."""
    mesh, structure, _ = pressed_block(method="augmented")
    assert structure.topology.contacts[0].method == "augmented"
    assert model._hook(structure) is model._AUGMENTED
    assert model._hook(pressed_block(friction=0.3, method="augmented")[1]) is model._AUGMENTED_PAIRS
    assert model._hook(pressed_block(method="penalty")[1]) is model._PENALTY
    setup = setup_of(mesh)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    for wrong in ("exact", "Augmented", 1, None):
        with pytest.raises(ValueError, match=r"method= is one of \['penalty', 'augmented', 'lagrange'\]"):
            setup.contact("touch", slave="y0", master="floor", method=wrong)
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    for method in ("penalty", "augmented"):
        setup.contact("touch", slave="y0", master="floor", method=method, friction=0.2)
        mapping = setup.to_mapping()
        contact, = [d for d in mapping["declarations"] if d["kind"] == "contact"]
        assert contact.get("method") == (None if method == "penalty" else method)
        again = dj.model.Setup.from_mapping(mapping, mesh)
        assert again.to_mapping() == mapping
        assert again.build().topology.contacts[0].method == method
    assert "method='augmented'" in repr(setup)                 # the last one declared
    for wrong in (0.0, 1.0, -1e-3, "1e-3", True):
        with pytest.raises(ValueError, match="contact_tol must be a number in"):
            dj.analysis.static_analysis(structure, contact_tol=wrong)
    plain = pressed_block(method="penalty")[1]
    dj.analysis.static_analysis(plain)
    caplog.clear()
    with jax.log_compiles(), caplog.at_level(logging.DEBUG, logger="jax"):
        dj.analysis.static_analysis(plain, contact_tol=1e-6)
    assert sum("Compiling jit(_equilibrium)" in record.getMessage() for record in caplog.records) == 0


# ------------------------------------------------------------------------------------------- exact contact
@pytest.mark.parametrize("cell, friction, hypothesis", [
    ("quad4", None, "plane_strain"), pytest.param("quad4", 10.0, "plane_strain", marks=pytest.mark.slow),
    ("tri3", None, "plane_stress"), pytest.param("quad8", 10.0, "plane_strain", marks=pytest.mark.slow),
    ("quad8", None, "axisymmetric"), pytest.param("hex8", 10.0, None, marks=pytest.mark.slow),
    pytest.param("hex20", None, None, marks=pytest.mark.slow)])
def test_a_pressed_block_lies_on_its_master_exactly_whatever_the_penalty(cell, friction, hypothesis):
    """The block pressed on the rigid line (plane), at contact_tol 1e-12, for penalties 1 to 1000 (``jax.vmap``): its
    contact forces are the reactions of the block held at its bottom by a displacement (along the normal; every
    component where the friction, mu = 10, sticks every pair), its displacements and the reactions of its top those of
    that block, to 1e-8 (the error follows contact_tol: on quad4 with friction at c = 1, 2.1e-6, 3.2e-8 and 2.9e-10
    for 1e-8, 1e-10 and 1e-12); the penetration below 1e-12 h; every pair closed (and stuck with friction). The
    penalty alone is off by more than 1e-4 at c = 10 (its penetration). quad8 in axisymmetry has a pair of no weight
    (the corner on the axis), hex20 pairs at the points of quadratic faces (the positive basis; not with friction:
    held at its bottom, the hex20 block has reactions that the positive basis carries with negative coefficients near
    the edges, a tension that the contact does not give, where 18 of its 51 pairs open)."""
    mesh, structure, bottom = pressed_block(cell, friction, hypothesis, method="augmented")
    reference = dj.analysis.static_analysis(pressed_block(cell, friction, hypothesis, held=True)[1])
    slave = structure.contact_nodes

    def one(c):
        result = dj.analysis.static_analysis(structure, {"touch.penalty": c}, contact_tol=1e-12, max_steps=200)
        return result.displacement, result.reactions, result.contact

    u, reactions, state = jax.vmap(one)(PENALTIES)
    scale = np.abs(np.asarray(reference.reactions)).max()
    expected = np.asarray(reference.reactions)[slave]                # forces on the body, both
    np.testing.assert_allclose(np.asarray(state.force)[:, slave], np.broadcast_to(expected, (4,) + expected.shape),
                               rtol=0, atol=1e-8 * scale)
    top = np.setdiff1d(np.flatnonzero(np.asarray(structure.topology.prescribed).reshape(mesh.n_nodes, -1).any(1)),
                       bottom)
    np.testing.assert_allclose(np.asarray(reactions)[:, top], np.broadcast_to(np.asarray(reference.reactions)[top],
                               (4,) + (top.size, u.shape[-1])), rtol=0, atol=1e-8 * scale)
    np.testing.assert_allclose(np.asarray(u), np.broadcast_to(np.asarray(reference.displacement), u.shape), rtol=0,
                               atol=1e-8 * np.abs(np.asarray(reference.displacement)).max())
    assert penetration(structure, state).max() < 1e-12
    carrying = np.asarray(state.pressure) > 0
    status = np.asarray(state.status)
    np.testing.assert_array_equal(status[carrying], STATUS["stuck" if friction is not None else "sliding"])
    assert carrying.sum(axis=1).min() >= slave.size - (1 if hypothesis == "axisymmetric" else 0)
    plain = dj.analysis.static_analysis(pressed_block(cell, friction, hypothesis, method="penalty")[1])
    assert np.abs(np.asarray(plain.contact.force)[slave] - expected).max() > 1e-4 * np.abs(expected).max()


# ------------------------------------------------------------------------------------------------- Hertz
@pytest.mark.parametrize("case", ("cylinder", "block"))
@pytest.mark.slow
def test_hertz_at_the_default_penalty_whatever_the_penalty(case):
    """Hertz's cylinder pressed by 5e-3 (b / R about 0.05, quad4 at h = b / 10, the default penalty c = 10): b and p0
    from the moments of the contact forces within 1 % of Hertz at the measured P (measured 0.15 % and 0.19 %; the
    penalty alone at c = 10, 0.6 %), the penetration below the default contact_tol (1e-3) times h (measured 7e-7);
    at contact_tol 1e-6, P the same for penalties 1, 10 and 100 to 1e-6 (``jax.vmap``; measured 3.2e-10 and 6.5e-9),
    where the penalty alone moves it by 2e-3 from c = 10 to c = 100; at the default contact_tol, P within 1e-5 of the
    tight one at c = 10 (measured 4.5e-7 and 1.3e-7)."""
    mesh, structure = hertz_model(case, "augmented")
    nodes = structure.contact_nodes
    x = np.asarray(mesh.nodes[nodes, 0])

    def solved(c, contact_tol=static.CONTACT_TOL):
        result = dj.analysis.static_analysis(structure, {"touch.penalty": c}, contact_tol=contact_tol)
        F = result.contact.force[nodes, 1]
        return 2 * jnp.sum(F), jnp.sqrt(4 * jnp.sum(F * x ** 2) / jnp.sum(F)), result.contact

    P, b, state = solved(10.0)
    b_h, p0_h = hertz(float(P), case)
    assert abs(float(b) / b_h - 1) < 0.01
    assert abs(4 * float(P) / 2 / (np.pi * float(b)) / p0_h - 1) < 0.01
    assert penetration(structure, state) < static.CONTACT_TOL
    tight = jax.vmap(lambda c: solved(c, 1e-6)[0])(jnp.array([1.0, 10.0, 100.0]))
    np.testing.assert_allclose(np.asarray(tight), float(tight[1]), rtol=1e-6)
    np.testing.assert_allclose(float(P), float(tight[1]), rtol=1e-5)


# ----------------------------------------------------------------------------------------------- friction
@pytest.mark.slow
def test_cattaneo_mindlin_with_the_augmented_lagrangian():
    """Cattaneo and Mindlin's partial slip (the ``block`` case of `test_hertz.py` whole, quad4 at h = b / 10, mu =
    0.5, the default penalty c = 10): pressed by 5e-3, then dragged by 0.5e-3 to 3e-3 on a path. The stuck pairs stick
    exactly (the tangential multipliers), so that the stick zone |x| < c has c / a = sqrt(1 - Q / mu P) (Johnson,
    1985, section 7.1) within 5 % at every drag (measured -0.35 % to -2.09 % for Q / mu P from 0.13 to 0.747, as the
    penalty at c = 100 in `test_contact_friction.py`: the error is that of the mesh), P constant to 1e-5 (1.7e-6; the
    materials are the same), the penetration below contact_tol h (5e-7), no pair sliding while pressed, the stuck pairs
    inside 1.05 c and the sliding ones outside 0.95 c; c and a from the moments of the deficit mu N - |T| and of N, as
    in `test_contact_friction.py`."""
    mu = 0.5
    mesh, structure = hertz_model("block", "augmented", friction=mu, whole=True)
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
    assert penetration(structure, history.contact).max() < static.CONTACT_TOL
    a = np.sqrt(4 * np.sum(N * x ** 2, axis=1) / P)
    ratio = Q / (mu * P)
    assert 0.7 < ratio[-1] < 0.8
    for k in range(1, drags.size):
        D = mu * N[k] - T[k]
        c = np.sqrt(4 * np.sum(D * x ** 2) / D.sum())
        assert abs(c / a[k] / np.sqrt(1 - ratio[k]) - 1) < 0.05, (k, ratio[k], c / a[k])
        stuck, sliding = status[k] == STATUS["stuck"], status[k] == STATUS["sliding"]
        assert np.all(np.abs(x[stuck]) < 1.05 * c) and np.all(np.abs(x[sliding]) > 0.95 * c)


# ----------------------------------------------------------------------------------------------- the cap
@pytest.mark.slow
def test_the_derivatives_against_finite_differences(caplog):
    """The load N of the cap (its top driven by 4e-3, 7 pairs closed) at contact_tol 1e-10: its derivatives in E, nu
    and the drive (values) equal central differences at the same closed pairs to 1e-6 (the implicit adjoint of the
    equilibrium inside that of the fixed point of the multipliers; measured 1.5e-9, 2.3e-9 and 5.7e-9); jacfwd = jacrev
    to 1e-10 (2.7e-13); the second derivative in nu by reverse over reverse equals the differences of the gradient to
    1e-5 (1.3e-9); E dN/dE = N to 1e-8 (7.5e-15: the exact contact is homogeneous in E, the penalty and the
    multipliers scale with it); ``jax.vmap`` over the drive equals the loop to 1e-12 (5.3e-15), and new values compile
    nothing."""
    mesh, structure = contact_cap("augmented")
    top = mesh.node_sets["y1"]

    def run(p):
        values = {"polymer.E": p[0], "polymer.nu": p[1], "drive.y": p[2]}
        return dj.analysis.static_analysis(structure, values, contact_tol=1e-10)

    def load(p):
        return -jnp.sum(run(p).reactions[top, 1])

    p = jnp.array([E, NU, -4e-3])
    closed = np.asarray(run(p).contact.pressure) > 0
    assert 5 <= closed.sum() < closed.size
    gradient = np.asarray(jax.grad(load)(p))
    for i, step in enumerate((1e-3, 1e-6, 1e-9)):
        e = jnp.zeros(3).at[i].set(step)
        for sign in (1, -1):
            np.testing.assert_array_equal(np.asarray(run(p + sign * e).contact.pressure) > 0, closed)
        fd = (float(load(p + e)) - float(load(p - e))) / (2 * step)
        np.testing.assert_allclose(gradient[i], fd, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(load)(p)), gradient, rtol=1e-10)
    np.testing.assert_allclose(E * gradient[0], float(load(p)), rtol=1e-8)
    in_nu = jax.grad(lambda nu: load(p.at[1].set(nu)))
    second = float(jax.grad(in_nu)(NU))
    np.testing.assert_allclose(second, (float(in_nu(NU + 1e-5)) - float(in_nu(NU - 1e-5))) / 2e-5, rtol=1e-5)
    drives = jnp.array([-2e-3, -4e-3, -8e-3])
    over = jax.vmap(lambda d: load(p.at[2].set(d)))
    np.testing.assert_allclose(over(drives), [float(load(p.at[2].set(d))) for d in drives], rtol=1e-12)
    caplog.clear()
    with jax.log_compiles(), caplog.at_level(logging.DEBUG, logger="jax"):
        over(drives * 1.1)
        load(p * 1.01)
    assert sum("Compiling jit(_equilibrium)" in record.getMessage() for record in caplog.records) == 0


def test_a_path_carries_the_multipliers():
    """The cap pressed along a path (a quarter, half, the whole drive, then the whole again): the frictionless contact
    has no history, so each increment equals the analysis without path at its values to 1e-8 (contact_tol 1e-10;
    measured 7.9e-13);
    the multipliers of an increment start the next one, so that the last, the same as the previous, takes one update
    (its Newton steps fewer than those of the first increment)."""
    mesh, structure = contact_cap("augmented")
    drives = -4e-3 * np.array([0.25, 0.5, 1.0, 1.0])
    history = dj.analysis.static_analysis(structure, None, {"drive.y": drives}, contact_tol=1e-10)
    for k, drive in enumerate(drives):
        alone = dj.analysis.static_analysis(structure, {"drive.y": drive}, contact_tol=1e-10)
        scale = np.abs(np.asarray(alone.reactions)).max()
        np.testing.assert_allclose(np.asarray(history.reactions[k]), np.asarray(alone.reactions), rtol=0,
                                   atol=1e-8 * scale)
        np.testing.assert_allclose(np.asarray(history.contact.pressure[k]), np.asarray(alone.contact.pressure),
                                   rtol=0, atol=1e-8 * np.asarray(alone.contact.pressure).max())
    steps = np.asarray(history.iterations)
    assert steps[-1] < steps[0], steps


@pytest.mark.slow
def test_a_frictional_path_does_not_depend_on_the_penalty():
    """The block of 8 x 4 quad4 pressed by 1e-3 on the rigid line, then dragged by 4e-4 and 8e-4 (mu = 0.3: pairs
    stuck and sliding), then back to 2e-4: the history of the friction (its plastic slips carried from an increment
    to the next with the tangential multipliers) is the same for penalties 10 and 100 to 1e-6 at contact_tol 1e-9 (the
    reactions, the slips; the same statuses; measured 9.8e-10 and 7.5e-8), where the penalty alone moves the reactions
    by more than 1e-3; every sliding pair carries mu times its normal force (1e-12)."""
    mesh = rectangle(8, 4, 1.0, 0.5)
    drags = np.array([0.0, 4e-4, 8e-4, 2e-4])
    path = {"press.x": drags, "press.y": np.full(4, -1e-3)}
    runs = {}
    for method in ("augmented", "penalty"):
        for c in (10.0, 100.0):
            setup = setup_of(mesh)
            setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
            setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
            setup.contact("touch", slave="y0", master="floor", penalty=c, friction=0.3, method=method)
            runs[method, c] = dj.analysis.static_analysis(setup.build(), None, path, contact_tol=1e-9)
    a, b = runs["augmented", 10.0], runs["augmented", 100.0]
    scale = np.abs(np.asarray(a.reactions)).max()
    np.testing.assert_allclose(np.asarray(a.reactions), np.asarray(b.reactions), rtol=0, atol=1e-6 * scale)
    np.testing.assert_allclose(np.asarray(a.contact.slip), np.asarray(b.contact.slip), rtol=0,
                               atol=1e-6 * np.abs(np.asarray(a.contact.slip)).max())
    np.testing.assert_array_equal(np.asarray(a.contact.status), np.asarray(b.contact.status))
    status = np.asarray(a.contact.status)
    assert {STATUS["stuck"], STATUS["sliding"]} <= set(status[1:].ravel().tolist())
    plain = np.abs(np.asarray(runs["penalty", 10.0].reactions) - np.asarray(runs["penalty", 100.0].reactions))
    assert plain.max() > 1e-3 * scale
    sliding = status == STATUS["sliding"]
    traction = np.linalg.norm(np.asarray(a.contact.traction), axis=-1)
    np.testing.assert_allclose(traction[sliding], 0.3 * np.asarray(a.contact.pressure)[sliding], rtol=1e-12)


@pytest.mark.slow
def test_the_derivatives_with_friction_along_a_path():
    """The cap pressed, then dragged by 5e-4 and 1e-3 (mu = 0.3, pairs stuck and sliding at the end; contact_tol
    tightened to 1e-9): the derivatives of the tangential reaction of its top at the end in mu, E (values) and the drag
    (the path) equal central differences at the same statuses to 1e-6 (the implicit adjoints of BiCGStab; measured
    2.5e-9, 3.6e-9 and 1.7e-10); jacfwd = jacrev to 1e-8 (1.2e-12); the second derivative in mu by forward over reverse
    equals the differences of the gradient to 1e-5 (1.9e-6)."""
    mesh, structure = contact_cap("augmented", friction=0.3)
    top = mesh.node_sets["y1"]

    @jax.jit
    def run(p):
        path = {"drive.x": p[2] * jnp.array([0.0, 0.5, 1.0]), "drive.y": jnp.full(3, -4e-3)}
        result = dj.analysis.static_analysis(structure, {"touch.friction": p[0], "polymer.E": p[1]}, path, tol=1e-11,
                                             contact_tol=1e-9)
        return jnp.sum(result.reactions[-1, top, 0]), result.contact.status[-1]

    def reaction(p):
        return run(p)[0]

    p = jnp.array([0.3, E, 1e-3])
    status = np.asarray(run(p)[1])
    assert {STATUS["stuck"], STATUS["sliding"]} <= set(status.tolist())
    gradient = np.asarray(jax.grad(reaction)(p))
    for i, step in enumerate((1e-4, 1e-3, 1e-8)):
        e = jnp.zeros(3).at[i].set(step)
        (plus, at_plus), (minus, at_minus) = run(p + e), run(p - e)
        np.testing.assert_array_equal(np.asarray(at_plus), status)
        np.testing.assert_array_equal(np.asarray(at_minus), status)
        np.testing.assert_allclose(gradient[i], (float(plus) - float(minus)) / (2 * step), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(reaction)(p)), gradient, rtol=1e-8)
    in_mu = jax.grad(lambda mu: reaction(p.at[0].set(mu)))
    second = float(jax.jacfwd(in_mu)(0.3))
    np.testing.assert_allclose(second, (float(in_mu(0.3 + 1e-4)) - float(in_mu(0.3 - 1e-4))) / 2e-4, rtol=1e-5)


# ----------------------------------------------------------------------------------------------- the state
@pytest.mark.parametrize("friction", (None, 10.0))
def test_the_contact_state_of_an_augmented_equilibrium(friction):
    """On the pressed block: the pressure is the normal force of the law over the weight of the pair, <L - k g> / w
    (the contact forces of the slave nodes w times it along the normal, the weights those of `model.contact`), the
    energy that of the law, sum N^2 / (2 k) (and the tangential forces, with friction), the gaps about zero (below
    contact_tol h); ``Structure.contact_state`` of the displacement has no history: the multipliers at rest, the law
    of the penalty at that displacement (its pressures kappa <-g> of the gaps alone, below 1e-2 of the augmented
    ones). The scene of the result carries the pressures of the augmented equilibrium."""
    mesh, structure, _ = pressed_block(friction=friction, method="augmented")
    result = dj.analysis.static_analysis(structure)
    state = result.contact
    slave = structure.contact_nodes
    params = structure.values
    k = np.asarray(model._stiffnesses(structure, params)[0])
    kappa = np.asarray(model._penalties(structure, params)[0])
    N = np.asarray(state.force)[slave, 1]
    np.testing.assert_allclose(N, np.asarray(state.pressure) * k / kappa, rtol=1e-12)
    T = np.asarray(state.force)[slave, 0]
    np.testing.assert_allclose(T, np.asarray(state.traction)[:, 0] * k / kappa, rtol=0, atol=1e-12 * np.abs(N).max())
    np.testing.assert_allclose(float(state.energy), np.sum((N ** 2 + T ** 2) / (2 * k)), rtol=1e-12)
    assert penetration(structure, state) < static.CONTACT_TOL
    again = structure.contact_state(result.displacement)
    np.testing.assert_array_equal(np.asarray(again.gap), np.asarray(state.gap))
    np.testing.assert_allclose(np.asarray(again.pressure), kappa * np.maximum(-np.asarray(state.gap), 0.0), rtol=1e-12)
    assert np.abs(np.asarray(again.pressure)).max() < 1e-2 * np.asarray(state.pressure).max()
    scene = dj.view.scene(structure, result)
    pressure = np.asarray(scene.fields["contact_pressure"].values)[0]
    np.testing.assert_array_equal(pressure[slave], np.asarray(state.pressure))


# ----------------------------------------------------------------------------------------------- large sliding
def sliding_block(friction=0.3, penalty=10.0):
    """``(mesh, structure)``: the block of `test_contact_sliding.py` (1 x 0.5, 8 x 4 quad4) on its base (100 x 4 quad4
    of 0.05 from x = -1), plane strain, the contact "touch" in large sliding of method "augmented"; the base held at
    its bottom, the top of the block driven by "press"."""
    lower = rectangle(100, 4, 5.0, 0.4, origin=(-1.0, -0.4))
    upper = rectangle(8, 4, 1.0, 0.5)
    mesh = stack(lower, upper)
    setup = setup_of(mesh)
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", friction=friction, sliding="large", penalty=penalty,
                  method="augmented")
    return mesh, setup.build()


@pytest.fixture
def released():
    """The compiled programs released before and after the test (large sliding: see `test_contact_sliding.py`)."""
    jax.clear_caches()
    gc.collect()
    yield
    jax.clear_caches()
    gc.collect()


@pytest.fixture
def unwritten():
    """The programs of the test not written to JAX's persistent compilation cache (still read from it): writing its
    adjoint program aborts the process in ``executable.serialize()`` (XLA: "LLVM compilation error: Cannot allocate
    memory"; main ``63005e6`` too, with an empty cache), after which pytest-xdist waits without end. JAX writes only
    the programs that took at least ``jax_persistent_cache_min_compile_time_secs`` to compile, read at each write."""
    floor = jax.config.jax_persistent_cache_min_compile_time_secs
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float("inf"))
    yield
    jax.config.update("jax_persistent_cache_min_compile_time_secs", floor)


@pytest.mark.usefixtures("released")
@pytest.mark.slow
def test_a_block_slides_with_the_augmented_lagrangian():
    """The block pressed by 1e-3 on its base, then dragged by half a facet per increment over two facets (mu = 0.3, the
    default penalty and contact_tol): at every increment the penetration of every closed pair below contact_tol h,
    the forces balanced to 1e-9 (the contact forces on the block and the reactions of its top, those on both bodies);
    once dragged, every closed pair slides, its traction mu times its pressure (1e-12: "force = mu N"), Q = mu P to
    1e-3."""
    mesh, structure = sliding_block()
    drags = np.concatenate([[0.0], 0.025 * np.arange(1, 5)])
    path = {"press.x": drags, "press.y": np.full(drags.size, -1e-3)}
    result = dj.analysis.static_analysis(structure, None, path)
    state = result.contact
    slave = structure.contact_nodes
    force = np.asarray(state.force)
    assert penetration(structure, state).max() < static.CONTACT_TOL
    reactions = np.asarray(result.reactions)
    top, base = mesh.node_sets["upper_y1"], mesh.node_sets["lower_y0"]
    scale = np.abs(force[:, slave].sum(axis=1)).max()
    assert np.abs(force[:, slave].sum(axis=1) + reactions[:, top].sum(axis=1)).max() < 1e-9 * scale
    assert np.abs(force.sum(axis=1)).max() < 1e-9 * scale
    assert np.abs(reactions[:, top].sum(axis=1) + reactions[:, base].sum(axis=1)).max() < 1e-9 * scale
    P, Q = force[:, slave, 1].sum(axis=1), -force[:, slave, 0].sum(axis=1)
    status, pressure = np.asarray(state.status)[2:], np.asarray(state.pressure)[2:]
    closed = pressure > 0
    np.testing.assert_array_equal(status[closed], STATUS["sliding"])
    traction = np.linalg.norm(np.asarray(state.traction)[2:], axis=-1)
    np.testing.assert_allclose(traction[closed], 0.3 * pressure[closed], rtol=1e-12)
    np.testing.assert_allclose(Q[2:] / P[2:], 0.3, rtol=1e-3)



@pytest.mark.slow
@pytest.mark.usefixtures("released", "unwritten")
def test_the_derivatives_in_large_sliding():
    """The block pressed, then dragged by a quarter and half a facet (mu = 0.3, every closed pair sliding at the end;
    contact_tol 1e-9): the derivatives of the tangential reaction of its top at the end in mu, E (values) and the drag
    (the path) equal central differences at the same statuses to 1e-6 (the implicit adjoint of the multipliers by
    BiCGStab, around the equilibrium of large sliding; measured 1.3e-9, 2.5e-8 and 2.9e-8; 8 min)."""
    mesh, structure = sliding_block()
    top = mesh.node_sets["upper_y1"]

    @jax.jit
    def run(p):
        path = {"press.x": p[2] * jnp.array([0.0, 0.5, 1.0]), "press.y": jnp.full(3, -1e-3)}
        result = dj.analysis.static_analysis(structure, {"touch.friction": p[0], "polymer.E": p[1]}, path, tol=1e-11,
                                             contact_tol=1e-9)
        return jnp.sum(result.reactions[-1, top, 0]), result.contact.status[-1]

    p = jnp.array([0.3, E, 0.025])
    status = np.asarray(run(p)[1])
    assert STATUS["sliding"] in set(status.tolist())
    gradient = np.asarray(jax.grad(lambda q: run(q)[0])(p))
    for i, step in enumerate((1e-4, 1e-3, 1e-6)):
        e = jnp.zeros(3).at[i].set(step)
        (plus, at_plus), (minus, at_minus) = run(p + e), run(p - e)
        np.testing.assert_array_equal(np.asarray(at_plus), status)
        np.testing.assert_array_equal(np.asarray(at_minus), status)
        np.testing.assert_allclose(gradient[i], (float(plus) - float(minus)) / (2 * step), rtol=1e-6)


# ----------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
@pytest.mark.parametrize("friction", (None, 0.3))
def test_the_gpu_equals_the_cpu(friction):
    """The cap (dragged by 1e-3 with friction: pairs stuck and sliding) on the GPU (``preconditioner="auto"``: Jacobi,
    the conjugate gradient or BiCGStab, and the outer adjoint without the host) and on the CPU (the factorization):
    the reactions within 1e-6 of each other at tol 1e-8, the derivative of the load in E within 1e-5."""
    mesh, structure = contact_cap("augmented", friction=friction)
    top = mesh.node_sets["y1"]

    def load(E_):
        values = {"polymer.E": E_, "drive.x": 0.0 if friction is None else 1e-3}
        return -jnp.sum(dj.analysis.static_analysis(structure, values, tol=1e-8).reactions[top, 1])

    gpu = jax.devices("gpu")[0]
    with jax.default_device(gpu):
        on_gpu = jax.value_and_grad(load)(jax.device_put(E, gpu))
    with jax.default_device(jax.devices("cpu")[0]):
        on_cpu = jax.value_and_grad(load)(E)
    np.testing.assert_allclose(float(on_gpu[0]), float(on_cpu[0]), rtol=1e-6)
    np.testing.assert_allclose(float(on_gpu[1]), float(on_cpu[1]), rtol=1e-5)
