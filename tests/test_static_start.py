"""A static analysis that starts from a state (task T02.6, decision
``docs/decisions/2026-12-14-static-from-a-state.md``): ``static_analysis(structure, values, path, start)``, ``start``
the `TransientState` of an instant or a `StaticResult`.

The references: the equilibrium of a block that has slid, its springs written here and solved by SciPy with the anchors
that the transient left; the rest at which the transient itself ends when its loads are held (damped); a path in one
piece against the same path cut in two, for every method of contact and every kind of structure; the equilibrium from
rest where there is no history; central finite differences for the derivatives across the transient and the static; the
loop for ``jax.vmap``.
"""
import logging
import pickle
import re
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box, rectangle
from devices import gpu_equals_cpu
from dyna_jax.model import SLIDING, STUCK, Setup
from helpers import reduction, relative_error as relative, stack

static_analysis, transient_analysis = dj.analysis.static_analysis, dj.analysis.transient_analysis
transient_settings = dj.analysis.transient_settings
LOGGER = "dyna_jax.analysis.static"
E, NU, MU, CELL = 1000.0, 0.3, 0.3, 0.125
#: the push of the transient (its largest, at half its time) and the one left at its end, beyond and below mu N
PUSH, LEFT = 1.5, 0.8
TIME = np.linspace(0.0, 1.0, 101)


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def pushed(method="penalty", friction=MU, rho=1.0):
    """A block 1 x 0.5 of 8 x 4 quad4 (plane strain), damped, pressed by 1e-3 by its top ("press", its x held) onto the
    rigid line y = 0, the contact "touch" of its bottom, and pushed sideways by the force "push" on its side x1."""
    setup = Setup(rectangle(8, 4, 1.0, 0.5))
    setup.material("m", E=E, nu=NU, rho=rho)
    setup.elements("b", formulation="plane_strain")
    setup.damping(stiffness=2e-2)
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.force("push", nodes="x1", x=0.0, total=True)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", friction=friction, method=method)
    return setup.build()


def push(time, largest=PUSH):
    """The force of the transient at ``time``: to ``largest`` at 0.5, then back to `LEFT` at 1."""
    return jnp.where(time < 0.5, -largest * time / 0.5, -largest + (largest - LEFT) * (time - 0.5) / 0.5)


def last(result, k=-1):
    """The `TransientState` of the instant k."""
    return jax.tree.map(lambda a: a[k], result.state)


def part(path, where):
    return {key: value[where] for key, value in path.items()}


@pytest.fixture(scope="module")
def slid():
    """``(structure, motion)``: the block pressed (a static), then pushed beyond mu N and left at the push `LEFT`."""
    structure = pushed()
    motion = transient_analysis(structure, None, {"time": TIME, "push.x": push(TIME)}, static_analysis(structure))
    return structure, motion


# ---------------------------------------------------------------------------------------------- from a transient state
def by_hand(structure, slips, force, press=-1e-3):
    """``(u [n, 2], N, T)`` of `pushed` under the push ``force``, its pairs anchored at ``slips`` [p], written with the
    stiffness of the block alone: each pair i has a spring of stiffness k_i = 10 E w_i / h along the normal (w_i its
    length, h the cell: the default penalty of the library), N_i = -k_i u_y, and along the tangent T_i = -k_i (u_x -
    s_i) where it sticks, else mu N_i against its slip. A dense matrix, not symmetric where pairs slide, by SciPy; the
    pairs that slide found by trying again until no status changes."""
    x, n = np.asarray(structure.mesh.nodes), structure.mesh.n_nodes
    stiffness = np.asarray(jax.hessian(structure.strain_energy)(jnp.zeros((n, 2)))).reshape(2 * n, 2 * n)
    bottom, top, side = (np.asarray(structure.mesh.node_sets[name]) for name in ("y0", "y1", "x1"))
    k = 10.0 * E / CELL * np.where(np.isin(x[bottom, 0], (0.0, 1.0)), 0.5 * CELL, CELL)
    imposed = np.zeros(2 * n)
    imposed[2 * top + 1] = press
    held = np.concatenate([2 * top, 2 * top + 1])
    free = np.setdiff1d(np.arange(2 * n), held)
    sliding = np.zeros(bottom.size)                                          # the sign of T where a pair slides
    for _ in range(20):
        A, b = stiffness.copy(), np.zeros(2 * n)
        b[2 * side] = force / side.size
        A[2 * bottom + 1, 2 * bottom + 1] += k
        A[2 * bottom, 2 * bottom + 1] += sliding * MU * k
        A[2 * bottom, 2 * bottom] += np.where(sliding == 0.0, k, 0.0)
        b[2 * bottom] += np.where(sliding == 0.0, k * slips, 0.0)
        u = imposed.copy()
        u[free] = scipy.linalg.solve(A[np.ix_(free, free)], b[free] - A[np.ix_(free, held)] @ imposed[held])
        u = u.reshape(n, 2)
        N, trial = -k * u[bottom, 1], -k * (u[bottom, 0] - slips)
        found = np.where(np.abs(trial) > MU * N, np.sign(trial), 0.0)
        if np.array_equal(found, sliding):
            return u, N, np.where(sliding == 0.0, trial, sliding * MU * N)
        sliding = found
    raise AssertionError("the pairs that slide do not settle")


def test_a_block_that_slid_keeps_its_slips(slid):
    """The equilibrium of the block under the push left at the end of the transient, from its state: the displacements,
    the normal forces and the friction of the solution by hand (`by_hand`, the anchors those of the state) within 1e-12
    (measured 4.3e-16, 1.0e-15 and 3.3e-15); one pair slides back, eight stick; the one from rest is another one, 40 %
    of the largest displacement away."""
    structure, motion = slid
    state, values = last(motion), {"push.x": -LEFT}
    result = static_analysis(structure, values, None, state)
    u, N, T = by_hand(structure, np.asarray(state.history["contact"][0])[:, 0], -LEFT)
    assert relative(result.displacement, u) < 1e-12
    assert relative(result.contact.normal, N) < 1e-12
    assert relative(result.contact.tangential[:, 0], T) < 1e-12
    np.testing.assert_array_equal(np.asarray(result.contact.status), [STUCK] * 8 + [SLIDING])
    assert 0.3 < relative(static_analysis(structure, values).displacement, u) < 0.5


def test_the_transient_comes_to_rest_at_the_static_from_its_state(slid):
    """The transient goes on from the middle of its way back (no pair slides then), its push held, damped, for 4 times
    its duration: it ends at the static analysis from that state, within 1e-9 of the largest displacement (measured
    6.5e-16); the static from rest is 9 % away."""
    structure, motion = slid
    state, force = last(motion, 60), float(push(TIME)[60])
    held = {"time": np.linspace(0.0, 4.0, 161), "push.x": np.full(161, force)}
    result = static_analysis(structure, {"push.x": force}, None, state)
    ended = transient_analysis(structure, None, held, state)
    assert relative(ended.displacement[-1], result.displacement) < 1e-9
    assert relative(static_analysis(structure, {"push.x": force}).displacement, result.displacement) > 0.05


@pytest.mark.parametrize("method", ["penalty", pytest.param("augmented", marks=pytest.mark.slow), "lagrange"])
def test_without_a_history_the_start_changes_the_newton_alone(method):
    """The same block without friction: the static from a state of its transient is the one from rest, in fewer steps:
    within 1e-12 for the penalty and the multipliers of Lagrange (measured 4.3e-16), and within the tolerance of the
    multipliers for the augmented Lagrangian (``contact_tol=1e-8``: 1e-6, measured 7.8e-9). The velocities, the
    accelerations and the forces of the state are not read: multiplied by 1e6, the same result bit for bit. The state
    that ``observe`` keeps (the last one, not stacked) gives it too (1e-12, measured 0)."""
    structure = pushed(method, None)
    options = {"contact_tol": 1e-8} if method == "augmented" else {}
    path, values = {"time": TIME[:21], "push.x": -4.0 * TIME[:21]}, {"push.x": -LEFT}
    pressed = static_analysis(structure, **options)
    motion = transient_analysis(structure, None, path, pressed)
    state = last(motion)
    rest, result = (static_analysis(structure, values, None, start, **options) for start in (None, state))
    assert relative(result.displacement, rest.displacement) < (1e-6 if options else 1e-12)
    assert int(result.iterations) < int(rest.iterations)
    other = state._replace(**{name: 1e6 * getattr(state, name) for name in ("velocity", "acceleration", "forces")})
    np.testing.assert_array_equal(static_analysis(structure, values, None, other, **options).displacement,
                                  result.displacement)
    seen = transient_analysis(structure, None, path, pressed, observe={"u": lambda r: r.displacement[0, 0]})
    assert relative(static_analysis(structure, values, None, seen.state, **options).displacement,
                    result.displacement) < 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("scheme", ["central-difference", "Kvaerno5"])
def test_the_states_of_the_other_schemes(scheme):
    """A state of central differences and of a solver of Diffrax, whose history holds no contact (the frictionless
    penalty has no state): the static from it is the one from rest (1e-12, measured 7.6e-16)."""
    structure = pushed(friction=None)
    settings = transient_settings(scheme=scheme, **({"rtol": 1e-6, "atol": 1e-9} if scheme == "Kvaerno5" else {}))
    time = np.linspace(0.0, 0.02, 401)
    motion = transient_analysis(structure, None, {"time": time, "push.x": -LEFT * time / 0.02}, settings=settings)
    values = {"push.x": -LEFT}
    assert relative(static_analysis(structure, values, None, last(motion)).displacement,
                    static_analysis(structure, values).displacement) < 1e-12


def sliding_block():
    """A block 0.4 x 0.2 of 4 x 2 quad4 ("upper") on a base 1.2 x 0.1 of 12 x 1 quad4 from x = -0.1 ("lower"), plane
    strain, its top driven ("press"), its bottom the slave of "touch" in large sliding on the top of the base."""
    mesh = stack(rectangle(12, 1, 1.2, 0.1, origin=(-0.1, -0.1)), rectangle(4, 2, 0.4, 0.2))
    setup = Setup(mesh)
    setup.material("m", E=E, nu=NU, rho=1.0)
    setup.elements("b", formulation="plane_strain")
    setup.damping(stiffness=2e-2)
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", friction=MU, sliding="large")
    return setup.build()


@pytest.mark.slow
def test_a_start_in_large_sliding_searches_its_candidates():
    """A block dragged over 3 facets of its master by a transient in large sliding, then by half a facet more in two
    increments of static analysis from its state: the equilibrium that a path of static analysis reaches by the same
    last increments, in full sliding (within 1e-6 of the largest elastic displacement, measured 2.1e-8: the sliding
    forgets how the block came there), and the second half of that path from its first half, bit for bit. The candidate
    facets are searched at the displacements of the state: from rest, one increment to there leaves those found at the
    declared positions, and raises."""
    structure, far = sliding_block(), 0.3
    further = jnp.array([far + 0.025, far + 0.05])
    path = {"press.x": jnp.concatenate([jnp.zeros(1), jnp.linspace(0.0, far, 9), further])}
    whole = static_analysis(structure, None, path)
    first = static_analysis(structure, None, part(path, slice(None, 6)))
    second = static_analysis(structure, None, part(path, slice(6, None)), first)
    np.testing.assert_array_equal(second.displacement, whole.displacement[6:])
    np.testing.assert_array_equal(second.contact.slip, whole.contact.slip[6:])
    time = np.linspace(0.0, 1.0, 31)
    motion = transient_analysis(structure, None, {"time": time, "press.x": far * time}, static_analysis(structure))
    result = static_analysis(structure, None, {"press.x": further}, last(motion))
    np.testing.assert_array_equal(np.asarray(result.contact.status[-1]), [SLIDING] * 5)
    elastic = np.abs(np.asarray(whole.displacement[-1])[structure.mesh.node_sets["upper_y0"], 0] - further[-1]).max()
    assert np.abs(np.asarray(result.displacement[-1] - whole.displacement[-1])).max() < 1e-6 * elastic
    with pytest.raises(Exception, match=re.escape("none of its candidate facets shares")):
        jax.block_until_ready(static_analysis(structure, {"press.x": far}).displacement)


def turntable(method="penalty"):
    """A block 0.6 x 0.6 x 0.4 of 3 x 3 x 2 hex8, damped, its top held and pressed by 1e-3 ("press"), on the plane z = 0
    ("table") that turns about the vertical through (0.3, 0.1), with friction."""
    setup = Setup(box(3, 3, 2, 0.6, 0.6, 0.4))
    setup.material("m", E=E, nu=NU, rho=1.0)
    setup.damping(stiffness=2e-2)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("table", point=(0.3, 0.1, 0.0), normal=(0.0, 0.0, 1.0), rotation_axis="z", angle=0.0)
    setup.contact("touch", slave="z0", master="table", friction=MU, method=method)
    return setup.build()


@pytest.mark.slow
def test_a_start_on_a_rigid_that_has_turned(caplog):
    """The table turned by a transient to 0.006 and back to 0.0049 rad, pairs sliding on it: the static at that angle
    from its state is where the transient comes to rest, the angle held, damped, in 3 times its duration (1e-9,
    measured 1.2e-14: the slips and the orientations of the pairs are those of the matter of the table), and 58 % away
    from the static from rest. A static whose angle is not given says that the table goes back, and one that turns it
    by 0.295 rad at once that the friction is along the chord; one at the angle of the state says nothing."""
    structure, time = turntable(), np.linspace(0.0, 1.0, 61)
    angle = 0.006 * np.sin(2.2 * time)
    state = last(transient_analysis(structure, None, {"time": time, "table.angle": angle}))
    there = {"table.angle": angle[-1]}
    with caplog.at_level(logging.WARNING, LOGGER):
        result = static_analysis(structure, there, None, state)
        assert not caplog.messages
        static_analysis(structure, None, None, state)
        static_analysis(structure, {"table.angle": 0.3}, None, state)
    assert len(caplog.messages) == 2
    assert "'table.angle' is not given: the rigid 'table' goes back" in caplog.messages[0]
    assert "by 0.00485 rad in the first increment" in caplog.messages[0]
    assert "the rigid 'table' turns by 0.295 rad in the first increment" in caplog.messages[1]
    held = transient_analysis(structure, None, {"time": 3.0 * time, "table.angle": np.full(61, angle[-1])}, state)
    assert relative(held.displacement[-1], result.displacement) < 1e-9
    assert relative(static_analysis(structure, there).displacement, result.displacement) > 0.3


@pytest.mark.slow
def test_every_rigid_whose_angle_is_forgotten_is_named(caplog):
    """A block held on a side between two rigids that a transient has turned, its floor (two contacts) and its lid: the
    static that gives neither angle names each of them once; the one that gives the first names the other."""
    setup = Setup(box(2, 2, 1, 0.4, 0.4, 0.2))
    setup.material("m", E=E, nu=NU, rho=1.0)
    setup.displacement("hold", nodes="x0", x=0.0, y=0.0, z=0.0)
    for name, height, normal in (("table", 0.0, 1.0), ("lid", 0.2, -1.0)):
        setup.rigid(name, point=(0.2, 0.2, height), normal=(0.0, 0.0, normal), rotation_axis="z", angle=0.0)
    for name, side, rigid in (("under", "z0", "table"), ("again", "z0", "table"), ("above", "z1", "lid")):
        setup.contact(name, slave=side, master=rigid, friction=MU, gap=-1e-4)
    structure, time = setup.build(), np.linspace(0.0, 0.1, 5)
    state = last(transient_analysis(structure, None, {"time": time, "table.angle": 0.1 * time,
                                                      "lid.angle": -0.2 * time}))
    for given, named in ((None, ("table.angle", "lid.angle")), ({"table.angle": 0.01}, ("lid.angle",))):
        caplog.clear()
        with caplog.at_level(logging.WARNING, LOGGER):
            static_analysis(structure, given, None, state)
        assert [text.split("'")[1] for text in caplog.messages] == list(named)


@pytest.mark.slow
def test_a_transient_from_one_increment_of_a_static_path_that_turns():
    """A transient analysis started from the last increment taken out of a static path that turns the table (its angle
    without the axis of the increments: an IndexError before this task) is the one started from the path, bit for bit,
    and stays there (1e-9 of the largest displacement, measured 8.2e-14)."""
    structure, time = turntable(), np.linspace(0.0, 0.1, 5)
    path = static_analysis(structure, None, {"table.angle": np.linspace(0.0, 0.004, 4)})
    one = jax.tree.map(lambda a: a[-1], path)
    held = {"time": time, "table.angle": np.full(5, 0.004)}
    from_path, from_one = (transient_analysis(structure, None, held, start) for start in (path, one))
    np.testing.assert_array_equal(from_one.displacement, from_path.displacement)
    assert relative(from_one.displacement[-1], one.displacement) < 1e-9


# --------------------------------------------------------------------------------------- a path cut in two, every model
def cut(structure, path, at, tol=1e-12, **options):
    """Checks that ``path`` from the increment ``at`` on, from the result of the path before it, gives the increments of
    the path in one piece: the displacements, the reactions, the contact and the state within ``tol`` of the largest
    of each, the same numbers of Newton steps; from the one increment ``at`` - 1 taken out of the result
    and through a pickle of NumPy arrays too. Returns ``(the path in one piece, the largest difference)``."""
    path = {key: jnp.asarray(value) for key, value in path.items()}
    whole = static_analysis(structure, None, path, **options)
    first = static_analysis(structure, None, part(path, slice(None, at)), **options)
    taken = pickle.loads(pickle.dumps(jax.tree.map(lambda a: np.asarray(a[at - 1]), first)))
    worst = 0.0
    for start in (first, taken):
        second = static_analysis(structure, None, part(path, slice(at, None)), start, **options)
        np.testing.assert_array_equal(second.iterations, whole.iterations[at:])
        for name in ("displacement", "reactions", "contact", "state"):
            got, expected = (jax.tree.leaves(x) for x in (getattr(second, name), getattr(whole, name)))
            assert len(got) == len(expected)
            for a, b in zip(got, (np.asarray(b)[at:] for b in expected)):
                worst = max(worst, np.abs(np.asarray(a) - b).max(initial=0.0) / (np.abs(b).max(initial=0.0) or 1.0))
    assert worst < tol
    return whole, worst


#: pressed more and more, and driven along x, then back: the pairs slide, stick and slide back
DRIVEN = {"press.y": -1e-3 * np.linspace(0.3, 1.0, 10), "press.x": 4e-3 * np.sin(np.linspace(0.0, 5.0, 10))}


@pytest.mark.parametrize("method", ["penalty", "lagrange", pytest.param("augmented", marks=pytest.mark.slow)])
def test_a_path_with_friction_cut_in_two(method):
    """The block pressed and driven along x then back (its pairs slide, stick, slide the other way), for every method
    of contact: the second part from the first is that of the path in one piece, within 1e-11 (measured 0, from the
    path and from its last increment taken alone; 1e-15 of another path of the prototypes)."""
    whole, _ = cut(pushed(method), DRIVEN, 4, 1e-11)
    status = np.asarray(whole.contact.status)
    assert ((status == STUCK).any(1) & (status == SLIDING).any(1)).any()


def supported(mesh, formulation, **elements):
    """A setup of ``mesh`` held on its side x0 ("foot": every displacement and rotation), its material "m"."""
    setup = Setup(mesh)
    setup.material("m", E=E, nu=NU, rho=1.0)
    setup.elements("b", **({} if formulation is None else {"formulation": formulation}), **elements)
    return setup


def shell():
    """A plate of 4 x 4 shells clamped on one side, with a relation between two nodes of its free side."""
    setup = supported(rectangle(4, 4), "shell", thickness=0.05)
    setup.displacement("foot", nodes="x0", x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
    setup.force("tip", nodes="x1", z=0.0)
    corners = rectangle(4, 4).node_sets["x1"]
    setup.constraint("tie", [([corners[0]], "z", 1.0), ([corners[-1]], "z", -1.0)], value=0.0)
    return setup.build(), {"tip.z": np.linspace(-0.01, -0.1, 5), "tie.value": np.linspace(0.0, 0.02, 5)}


def drive():
    """The block of `pushed` on a floor whose matter runs."""
    setup = Setup(rectangle(8, 4, 1.0, 0.5))
    setup.material("m", E=E, nu=NU)
    setup.elements("b", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", friction=MU, drive=(2.0, 0.0))
    return setup.build(), {"press.y": -1e-3 * np.linspace(0.5, 1.0, 5)}


@pytest.mark.slow
@pytest.mark.parametrize("model", [
    shell, drive, lambda: (turntable(), {"table.angle": np.array([0.0, 0.002, 0.004, 0.006, 0.0045, 0.002])})],
    ids=["shells with a relation", "drive", "rigid that turns"])
def test_a_path_of_every_model_cut_in_two(model):
    """A path cut in two against the same in one piece: shells with a relation whose second member moves, a contact
    with a drive, a rigid that turns under friction: the same increments within 1e-10 (measured 0)."""
    structure, path = model()
    cut(structure, path, 3, 1e-10)


@pytest.mark.slow
def test_a_reduced_model_starts_from_its_states(caplog):
    """The reduced model of `pushed` on a complete basis: its path with friction cut in two (bit for bit), and its
    static from the state of its transient against that of the structure from the state of its own (the same slips:
    within 1e-8 of the largest displacement, measured 2.6e-15). A static of the one is refused by the other."""
    structure = pushed()
    reduced = reduction(structure, complete=True)
    path = {key: jnp.asarray(value) for key, value in DRIVEN.items()}
    whole = static_analysis(reduced, None, path)
    second = static_analysis(reduced, None, part(path, slice(4, None)),
                             static_analysis(reduced, None, part(path, slice(None, 4))))
    np.testing.assert_array_equal(second.displacement, whole.displacement[4:])
    results = []
    for model in (structure, reduced):
        motion = transient_analysis(model, None, {"time": TIME, "push.x": push(TIME)}, static_analysis(model))
        results.append(static_analysis(model, {"push.x": -LEFT}, None, last(motion)).displacement)
    assert relative(results[1], results[0][reduced.nodes]) < 1e-8
    caplog.clear()
    time = np.linspace(0.0, 0.1, 5)
    moved = transient_analysis(reduced, None, {"time": time, "press.x": 1e-2 * time}, static_analysis(reduced))
    for start in (last(moved), static_analysis(reduced, {"press.x": 1e-3})):
        static_analysis(reduced, None, None, start)
        assert "the values 'press.x' (0.001 -> 0) of the start are not given" in caplog.messages[-1]
    with raises(ValueError, "a reduced model starts from a static of the reduced"):
        static_analysis(reduced, None, None, static_analysis(structure))
    with raises(ValueError, "this StaticResult is that of a reduced model"):
        static_analysis(structure, None, None, whole)


# ------------------------------------------------------------------------------------------------------ the precision
def test_a_start_far_from_the_equilibrium_keeps_the_tolerance():
    """The unit of the displacements is that of the start, a million times the equilibrium here: the step test alone
    would stop anywhere, the residual one holds. Within 1e-9 of the equilibrium from rest without contact and with a
    contact (measured 3.8e-16); every load taken away, the body goes back to zero (1e-12 of where it was, measured
    1.2e-45)."""
    setup = Setup(rectangle(4, 2, 1.0, 0.5))
    setup.material("m", E=E, nu=NU)
    setup.elements("b", formulation="plane_strain")
    setup.displacement("foot", nodes="y0", x=0.0, y=0.0)
    setup.force("tip", nodes="y1", x=1.0, y=0.5)
    for structure, factor in ((setup.build(), 1e6), (pushed(friction=None), 1e6)):
        rest = static_analysis(structure)
        far = rest._replace(displacement=factor * rest.displacement)
        assert relative(static_analysis(structure, None, None, far).displacement, rest.displacement) < 1e-9
        unloaded = {key: 0.0 for key in ("tip.x", "tip.y", "press.y") if key in structure.values}
        back = static_analysis(structure, unloaded, None, rest)
        assert float(jnp.abs(back.displacement).max()) < 1e-12 * float(jnp.abs(rest.displacement).max())


# ----------------------------------------------------------------------------------------- the derivatives, the batches
@pytest.mark.slow
def test_the_derivative_across_the_transient_and_the_static(slid):
    """d u / d PUSH of the final displacement of the block that slid, the push of the transient alone: through the slips
    that it leaves. In forward mode (``transient_settings(derivatives="forward")``) against central finite differences
    (1e-6, measured 2.9e-12), in reverse mode against the forward one (1e-10, measured 2.7e-14)."""
    structure, _ = slid
    pressed, weights = static_analysis(structure), np.random.default_rng(0).normal(size=(45, 2))

    def settled(largest, derivatives="reverse"):
        motion = transient_analysis(structure, None, {"time": TIME, "push.x": push(TIME, largest)}, pressed,
                                    settings=transient_settings(derivatives=derivatives))
        return static_analysis(structure, {"push.x": -LEFT}, None, last(motion)).displacement

    forward = jax.jacfwd(partial(settled, derivatives="forward"))(PUSH)
    assert float(jnp.abs(forward).max()) > 1e-4
    assert relative(forward, (settled(PUSH + 1e-4) - settled(PUSH - 1e-4)) / 2e-4) < 1e-6
    reverse = jax.grad(lambda a: jnp.sum(weights * settled(a)))(PUSH)
    np.testing.assert_allclose(float(reverse), float(jnp.sum(weights * forward)), rtol=1e-10)


def test_the_derivative_in_the_state_of_a_start(slid):
    """The equilibrium depends on the slips of the start, its derivative in them that of central finite differences
    (1e-6 along a random direction, measured 6.8e-12), not on its displacements (zero, exactly)."""
    structure, motion = slid
    state = last(motion)

    def settled(u, slips):
        start = state._replace(displacement=u, history={**state.history, "contact": slips})
        return jnp.sum(static_analysis(structure, {"push.x": -LEFT}, None, start).displacement**2)

    u, (slips,) = state.displacement, state.history["contact"]
    of_u, (of_slips,) = jax.grad(settled, argnums=(0, 1))(u, (slips,))
    assert not np.any(np.asarray(of_u))
    way = np.random.default_rng(1).normal(size=slips.shape) * float(jnp.abs(slips).max())
    up, down = (settled(u, (slips + h * way,)) for h in (1e-4, -1e-4))
    np.testing.assert_allclose(float(jnp.sum(of_slips * way)), float(up - down) / 2e-4, rtol=1e-6)


def test_jit_vmap_eval_shape_and_repr(slid):
    """Three instants of the transient as starts by ``jax.vmap(static_analysis, in_axes=(None, None, None, 0))``: the
    loop, within 1e-13 (measured 2.2e-16); under ``jax.jit`` bit for bit; ``jax.eval_shape`` and ``repr``; a start not
    finite in one case raises for the batch; a batch of results is refused as a start, and mapped again gives itself
    (1e-12, measured 4.3e-16)."""
    structure, motion = slid
    values, instants = {"push.x": -LEFT}, jnp.array([40, 60, 100])
    starts = jax.tree.map(lambda a: a[instants], motion.state)
    mapped = jax.vmap(static_analysis, in_axes=(None, None, None, 0))(structure, values, None, starts)
    for i, k in enumerate(instants):
        one = static_analysis(structure, values, None, last(motion, k))
        assert relative(mapped.displacement[i], one.displacement) < 1e-13
    np.testing.assert_array_equal(jax.jit(static_analysis)(structure, values, None, last(motion, 100)).displacement,
                                  one.displacement)
    shapes = jax.eval_shape(static_analysis, structure, values, None, last(motion))
    assert shapes.displacement.shape == (45, 2) and "ShapeDtypeStruct" in repr(shapes)
    assert "StaticResult" in repr(one)
    with raises(ValueError, "this StaticResult holds cases of a jax.vmap (no load path): map the analysis over them, "
                            "jax.vmap(static_analysis, in_axes=(None, None, None, 0))"):
        static_analysis(structure, values, None, mapped)
    again = jax.vmap(static_analysis, in_axes=(None, None, None, 0))(structure, values, None, mapped)
    assert relative(again.displacement, mapped.displacement) < 1e-12
    broken = starts._replace(displacement=starts.displacement.at[1, 0, 0].set(jnp.nan))
    with pytest.raises(Exception, match=re.escape("static_analysis: the start is not finite (NaN)")):
        jax.block_until_ready(jax.vmap(static_analysis, in_axes=(None, None, None, 0))(
            structure, values, None, broken).displacement)


# ------------------------------------------------------------------------------------------ the messages, the refusals
def test_the_messages_of_a_start(slid, caplog):
    """The INFO message names the start (its line, task MD7); a value that the start had and that the analysis is not
    given goes back to the declared one, and a WARNING says it: of a static result, every value; of a state, its
    imposed displacements and the second members of its relations (it keeps no load)."""
    structure, motion = slid
    with caplog.at_level(logging.INFO, LOGGER):
        moved = static_analysis(structure, {"press.x": 1e-3, "push.x": -0.1})
        static_analysis(structure, {"push.x": -0.1}, None, moved)
        static_analysis(structure, {"press.x": 1e-3, "push.x": -0.1}, None, moved)
        static_analysis(structure, None, None, last(motion))
    infos = [r.getMessage() for r in caplog.records
             if r.levelno == logging.INFO and not r.name.endswith(".end")]       # the end lines: `test_log.py`
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert ["from a" in text for text in infos] == [False, True, True, True]
    assert "from a static equilibrium" in infos[1] and "from a state of a transient analysis" in infos[3]
    assert len(warnings) == 1
    assert "the values 'press.x' (0.001 -> 0) of the start are not given: they go back to the declared" in warnings[0]
    caplog.clear()
    time = np.linspace(0.0, 0.1, 5)
    driven = transient_analysis(structure, None, {"time": time, "press.x": 1e-2 * time}, moved)
    static_analysis(structure, None, None, last(driven))
    assert "the state of a transient analysis keeps no other value of its path" in caplog.messages[-1]
    plate = supported(rectangle(2, 2), "shell", thickness=0.05)
    plate.displacement("foot", nodes="x0", x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
    low, middle, high = rectangle(2, 2).node_sets["x1"]
    plate.constraint("twist", [([low], "z", 1.0), ([high], "z", -2.0)], value=0.0)
    plate.constraint("tie", [([middle], "z", 2.0), ([low], "z", 1.0)], value=0.0)
    structure = plate.build()
    state = last(transient_analysis(structure, None, {"time": time, "tie.value": 0.2 * time}))
    for given, named in ((None, 1), ({"tie.value": 0.02}, 0)):
        caplog.clear()
        static_analysis(structure, given, None, state)
        assert [text.split(" of the start")[0] for text in caplog.messages] == \
            ["static_analysis: the values 'tie.value' (0.02 -> 0)"] * named


def test_a_field_where_a_vector_is_declared_is_a_value_like_another(caplog):
    """The velocity of a drive declared as a vector, given as one vector per node to the start (or to the last increment
    of its path), not given again: the WARNING names it, as any value that goes back to the declared one (a refusal
    before the correction), and the equilibrium is the one under the declared vector from the same start (1e-12,
    measured 0)."""
    structure, _ = drive()
    field = np.tile([-1.0, 0.0], (structure.mesh.n_nodes, 1))
    for start in (static_analysis(structure, {"touch.drive": field}),
                  static_analysis(structure, None, {"touch.drive": np.stack([field, field])})):
        caplog.clear()
        back = static_analysis(structure, None, None, start)
        assert [text.split(" of the start")[0] for text in caplog.messages] == \
            ["static_analysis: the values 'touch.drive' (-1 -> 2)"]
        again = static_analysis(structure, {"touch.drive": np.array([2.0, 0.0])}, None, start)
        assert len(caplog.messages) == 1 and relative(back.displacement, again.displacement) < 1e-12


def test_the_refusals_of_a_start(slid):
    """What is not a start, said before any computation: data, a whole transient, a state stacked per instant, another
    structure, a contact that the other has not, a result not finite; the matrix model."""
    structure, motion = slid
    state, pressed, free = last(motion), static_analysis(structure), pushed(friction=None)
    other = Setup(rectangle(8, 4, 1.0, 0.5))
    other.material("m", E=E, nu=NU)
    other.elements("b", formulation="plane_strain")
    other.displacement("foot", nodes="y0", x=0.0, y=0.0)
    bare = other.build()
    small = Setup(rectangle(2, 2))
    small.material("m", E=E, nu=NU)
    small.elements("b", formulation="plane_strain")
    small.displacement("foot", nodes="y0", x=0.0, y=0.0)
    model = dj.model.MatrixModel(np.eye(2), np.eye(2), loads={"f": np.ones(2)})
    nan = pressed._replace(displacement=pressed.displacement.at[0, 0].set(jnp.nan))
    for error, text, analysed, start in (
            (ValueError, "start is None, a StaticResult or the TransientState of an instant: a start given as data has "
                         "no history", structure, {"displacement": state.displacement}),
            (TypeError, "got a TransientResult: give one instant of its state", structure, motion),
            (TypeError, "got ndarray", structure, np.zeros((45, 2))),
            (ValueError, "this TransientState is stacked per instant", structure, motion.state),
            (ValueError, "the displacement of the StaticResult start is", small.build(), static_analysis(bare)),
            (ValueError, "the start is not finite (NaN)", structure, nan),
            (ValueError, "the StaticResult start has the state of a contact, and this structure has none", bare,
             pressed),
            (ValueError, "the TransientState start has the state of a contact, and this structure has none", bare,
             state),
            (ValueError, "has no contact state", structure, static_analysis(bare)),
            (ValueError, "the contact state of the StaticResult start is not one of this structure", free, pressed),
            (ValueError, "the contact state of the TransientState start is not one of this structure", free, state),
            (ValueError, "the equilibrium of a MatrixModel, K u = f, is that of its loads", model, pressed)):
        with raises(error, text):
            static_analysis(analysed, None, None, start)


# ------------------------------------------------------------------------------------------------ GPU equals CPU
@pytest.mark.gpu
def test_a_start_on_the_gpu_equals_the_cpu(slid):
    """The block that slid, its static from the state of the transient: by ``preconditioner="jacobi"`` on the GPU
    against the factorization of the CPU, within 1e-8 of the largest displacement (measured 4.8e-12). Times, first /
    compiled: 3.7 / 0.013 s on the CPU (loaded at 15 of its 40 cores), 15.4 / 0.027 s on the V100S, idle."""
    structure, motion = slid
    state = last(motion)

    def settled(force, start):
        choice = "jacobi" if isinstance(force, jax.Array) and next(iter(force.devices())).platform == "gpu" else \
            "factorization"
        u = static_analysis(structure, {"push.x": force}, None, start, preconditioner=choice).displacement
        return u / jnp.abs(u).max()

    gpu_equals_cpu(settled, jnp.asarray(-LEFT), state, rtol=0.0, atol=1e-8)
