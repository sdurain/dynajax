"""The equilibrium of an increment taken out of `analysis.static_analysis` (step E of the plan
``docs/plans/2026-11-26-time-integration.md``, decision ``docs/decisions/2026-11-26-time-integration.md``):
`analysis.static._balanced` with an affine term (the inertia and the damping of an implicit step), its failures
returned as a status instead of raised, and ``StaticResult.state`` stacked by increment.

The references are independent of the solver: the direct solve ``factorize(K + c M).solve(f + g)``; the equations
written out at the solution with the contact forces of the hook; the increments of a path solved again from the state
that the result keeps.
"""
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
import pytest

import dyna_jax as dj
from box import rectangle
from dyna_jax.analysis import static
from dyna_jax.model import contact as model_contact
from helpers import clamped_beam, pressed_block, stack

#: on the CPU (the factorization, and Lagrange multipliers) also with DYNA_JAX_GPU=1 (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
STATUS = {name: k for k, name in enumerate(static._FAILURES)}


def problem(structure, values=None, kind="factorization"):
    """The arguments of `static._balanced` for ``structure`` at its values (``values`` in place), from rest: a dict,
    built as `static._equilibrium` and `static._increment` build them."""
    params = structure._merged(values, "test")[0]
    hook = model_contact._hook(structure)
    K = structure.assembler.assemble(structure._element_stiffness(params))
    exact = hook is not None and hook.bordered is not None
    lifted = structure._lifting(params)
    b = structure.dofmap.restrict(jax.grad(structure._energy, argnums=1)(params, lifted) - structure._external(params))
    state = hook.rest(structure, params) if hook is not None else None
    return {"structure": structure, "params": params, "K": K, "b": b, "lifted": lifted,
            "start": (jnp.zeros(structure.dofmap.n_free), state, jnp.zeros(())),
            "precondition": None if exact else static._preconditioner(kind, K, None)[0],
            "absolute": K.with_values(jnp.abs(K.values)), "hook": hook}


def balanced(p, *, tol=1e-10, max_steps=50, contact_tol=static.CONTACT_TOL, affine=None):
    """`static._balanced` of the problem ``p`` (`problem`): ``(u_f, _Balanced)``."""
    return static._balanced(p["structure"], p["params"], p["K"], p["b"], p["lifted"], p["start"],
                            precondition=p["precondition"], absolute=p["absolute"], hook=p["hook"], tol=tol,
                            max_steps=max_steps, contact_tol=contact_tol, backend=None, affine=affine)


# -------------------------------------------------------------------------------------------- the affine term
@pytest.fixture(scope="module")
def beam():
    """The hex8 cantilever of the helpers (216 free dofs, steel) under its tip load: its problem, K, M (consistent),
    f, and the ratio of the largest diagonal entries of K and M (c M equals K in size at that c)."""
    mesh, structure = clamped_beam()
    p = problem(structure)
    M = structure.mass()
    return p, p["K"], M, structure.load(), float(jnp.max(p["K"].diagonal()) / jnp.max(M.diagonal()))


@pytest.mark.parametrize("size", [1e-2, 1.0, 1e4])
def test_the_affine_term_is_the_direct_solve_of_k_plus_cm(beam, size):
    """With the affine term (c M, g) the equilibrium is (K + c M) u = f + g, solved directly by the factorization of
    K + c M, to 1e-12 of its largest displacement, in 2 Newton steps (the predictor and one step: linear) when the
    conjugate gradient is preconditioned by that factorization; with the preconditioner of K alone (the static's) the
    same solution, the conjugate gradient doing the rest. c M from a hundredth of K to 1e4 times it (the inertia of
    small time steps); g = c M u0 (an inertia towards a displacement u0 of the size of the static deflection)."""
    p, K, M, f, ratio = beam
    c = size * ratio
    step = K.with_values(K.values + c * M.values)
    static_deflection = dj.linalg.factorize(K).solve(f)
    u0 = jnp.asarray(np.random.default_rng(0).uniform(-1.0, 1.0, f.size)) * jnp.max(jnp.abs(static_deflection))
    g = M @ (c * u0)
    direct = dj.linalg.factorize(step).solve(f + g)
    scale = float(jnp.max(jnp.abs(direct)))
    affine = static._Affine(M.with_values(c * M.values), g)
    u_f, solved = balanced({**p, "precondition": dj.linalg.factorize(step).solve}, affine=affine)
    assert int(solved.status) == 0 and int(solved.iterations) == 2 and solved.state is None
    np.testing.assert_allclose(u_f, direct, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(float(solved.largest), scale, rtol=1e-9)      # that of the predictor, exact here
    u_f, solved = balanced(p, affine=affine)                                # preconditioned by K alone
    assert int(solved.status) == 0
    np.testing.assert_allclose(u_f, direct, rtol=0, atol=1e-10 * scale)


def test_the_forces_of_the_affine_term_set_the_scale_of_the_residual(beam):
    """c M 1e8 times K (a very small time step), g = c M u0, from u0 (the prediction of the step): the residual
    (K + c M) u - f - g sits at the round-off of c M u, 2e-8 times the internal forces and the loads; f_ref includes
    the forces of the term at the predictor, so that the equilibrium converges (to 1e-10 of u against the direct
    solve); the same equations with c M put in K (the term unseen) stop at max_steps, their residual relative to the
    other forces alone, and say it by their status ("Newton"), raising nothing."""
    p, K, M, f, ratio = beam
    c = 1e8 * ratio
    step = K.with_values(K.values + c * M.values)
    u0 = 0.5 * dj.linalg.factorize(K).solve(f)
    g = M @ (c * u0)
    direct = dj.linalg.factorize(step).solve(f + g)
    started = {**p, "precondition": dj.linalg.factorize(step).solve, "start": (u0, None, jnp.zeros(()))}
    u_f, solved = balanced(started, affine=static._Affine(M.with_values(c * M.values), g))
    assert int(solved.status) == 0 and int(solved.iterations) <= 3
    np.testing.assert_allclose(u_f, direct, rtol=0, atol=1e-10 * float(jnp.max(jnp.abs(direct))))
    folded = {**started, "K": step, "b": p["b"] - g, "absolute": step.with_values(jnp.abs(step.values))}
    _, solved = balanced(folded)
    assert int(solved.status) == STATUS["Newton"] and int(solved.iterations) == 51


@pytest.mark.slow
def test_an_affine_term_beside_every_method_of_contact():
    """A block pressed then dragged on a rigid line with friction (mu 0.3), the affine term c I on the free dofs (a
    lumped inertia of the size of K) towards a displacement u0: for the penalty, the augmented Lagrangian and Lagrange
    multipliers, the equations written out at the solution, (K + c I) u_f + b - g - (the contact forces of the hook,
    given the state of the solution), vanish to 1e-9 of their largest force; the augmented Lagrangian (contact_tol
    1e-10) and Lagrange multipliers, both the exact contact, agree to 1e-8 of the displacement."""
    solutions = {}
    for method in ("penalty", "augmented", "lagrange"):
        mesh, structure, _ = pressed_block("quad4", friction=0.3, method=method)
        p = problem(structure, {"press.x": 2e-4})
        K = p["K"]
        rows, cols = K.pattern.rows, K.pattern.cols
        c = float(jnp.max(K.diagonal()))
        lumped = K.with_values(jnp.where(rows == cols, c, 0.0))
        u0 = jnp.full(K.n, -2e-4)
        g = lumped @ u0
        if p["precondition"] is not None:
            p["precondition"] = dj.linalg.factorize(K.with_values(K.values + lumped.values)).solve
        u_f, solved = balanced(p, affine=static._Affine(lumped, g), contact_tol=1e-10)
        assert int(solved.status) == 0
        u = structure.dofmap.expand(u_f) + p["lifted"]
        forces = structure.dofmap.restrict(p["hook"].forces(structure, p["params"], u, solved.state))
        terms = (K @ u_f, lumped @ u_f, p["b"], g, forces)
        residual = terms[0] + terms[1] + terms[2] - terms[3] - terms[4]
        largest = max(float(jnp.max(jnp.abs(t))) for t in terms)
        assert float(jnp.max(jnp.abs(residual))) < 1e-9 * largest, method
        assert float(jnp.max(jnp.abs(forces))) > 1e-3 * largest            # the contact carries the block
        solutions[method] = np.asarray(u)
    scale = np.abs(solutions["lagrange"]).max()
    np.testing.assert_allclose(solutions["augmented"], solutions["lagrange"], rtol=0, atol=1e-8 * scale)


def test_the_operator_of_the_affine_term_is_on_the_pattern_of_k(beam):
    p, K, M, f, ratio = beam
    diagonal = dj.linalg.SparseMatrix(M.diagonal(), dj.linalg.SparsePattern.from_coordinates(
        np.arange(K.n), np.arange(K.n), K.n)[0])
    with pytest.raises(ValueError, match="on the pattern of K"):
        balanced(p, affine=static._Affine(diagonal, jnp.zeros(K.n)))


# ------------------------------------------------------------------------------- the failures, a status
def unheld():
    """The cantilever of `clamped_beam` without its displacement: its tip load, nothing prescribed (K singular)."""
    mesh, _ = clamped_beam()
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    return setup.build()


def pinned_into_its_master():
    """The pressed block of Lagrange multipliers whose corner a displacement pushes into the rigid line (the case of
    `test_contact_lagrange.test_a_pair_held_into_its_master_is_refused`)."""
    mesh = rectangle(8, 4, 1.0, 0.5)
    corner = int(np.flatnonzero((mesh.nodes[:, 0] == 0.0) & (mesh.nodes[:, 1] == 0.0))[0])
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.displacement("pin", nodes=[corner], y=-1e-4)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", method="lagrange")
    return setup.build()


@pytest.mark.slow
def test_the_equilibrium_returns_its_failures_without_raising(beam):
    """Each failure of the equilibrium is its status, nothing raised (`static_analysis` raises it, with the messages
    of the module: `tests/test_static_analysis.py`, `tests/test_contact_lagrange.py`): no root within max_steps (tol
    below the round-off), the conjugate gradient at its limit (Jacobi on a structure that nothing holds), loads that
    are not finite, the damped Newton of the friction (BiCGStab) at max_steps, a pair of Lagrange multipliers held into
    its master. The displacements are those where the solvers stopped."""
    p = beam[0]
    u_f, solved = balanced(p, tol=1e-15, max_steps=3)
    assert int(solved.status) == STATUS["Newton"] and np.all(np.isfinite(np.asarray(u_f)))
    u_f, solved = balanced(problem(unheld(), kind="jacobi"))
    assert int(solved.status) == STATUS["conjugate gradient"] and int(solved.iterations) == 1     # no Newton step
    assert np.all(np.isnan(np.asarray(u_f)))                                # the solves after a failure: NaN
    _, solved = balanced({**p, "b": p["b"].at[0].set(jnp.nan)})
    assert int(solved.status) == STATUS["not finite"]
    mesh, structure, _ = pressed_block("quad4", friction=0.3)
    _, solved = balanced(problem(structure, {"press.x": 2e-4}), max_steps=1)
    assert int(solved.status) == STATUS["Newton"]
    _, solved = balanced(problem(pinned_into_its_master()))
    assert int(solved.status) == STATUS["held"]


def test_the_failures_of_the_augmented_lagrangian_are_a_status():
    """The fixed point of the multipliers (`static._multiplied`): beyond max_steps updates, the status
    ``"multipliers"``, which `static_analysis` raises with `static._MULTIPLIERS`; an equilibrium of an update that
    fails stops the updates, its own status first (the Newton at max_steps), on the multipliers of that equilibrium
    (here those of the start, zero), and the equilibrium at them is not solved again (its solves given NaN)."""
    mesh, structure, _ = pressed_block("quad4", method="augmented")
    p = problem(structure)
    _, solved = balanced(p, max_steps=2, contact_tol=1e-14)
    assert int(solved.status) == STATUS["multipliers"]
    with pytest.raises(Exception, match="did not bring the penetration below contact_tol=1e-14 times h within "
                                        "max_steps=2 updates"):
        np.asarray(dj.analysis.static_analysis(structure, max_steps=2, contact_tol=1e-14).displacement)
    u_f, solved = balanced(p, tol=1e-18, max_steps=3)
    # the updates stopped at the first (1 + 3 Newton steps), then the equilibrium at its multipliers, not solved (1)
    assert int(solved.status) == STATUS["Newton"] and int(solved.iterations) == 5
    np.testing.assert_array_equal(solved.state.multipliers[0].normal, 0.0)
    assert np.all(np.isnan(np.asarray(u_f)))


@pytest.mark.slow
def test_a_failed_update_in_large_sliding_is_a_status_not_a_stranded_pair():
    """The augmented Lagrangian in large sliding (a block pressed on a base, then dragged by three facets in one
    increment, which strands its pairs: `tests/test_contact_sliding.py`): an equilibrium of an update that fails (tol
    below the round-off) gives its status, "Newton", the check of the hook not looking at its displacements (it
    raised the stranded pair before the fix); an equilibrium that succeeds there is still checked, and raises."""
    lower = rectangle(100, 4, 5.0, 0.4, origin=(-1.0, -0.4))
    upper = rectangle(8, 4, 1.0, 0.5)
    setup = dj.model.Setup(stack(lower, upper))
    setup.material("polymer", E=1000.0, nu=0.3)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", friction=0.3, sliding="large", method="augmented")
    structure = setup.build()
    pressed = dj.analysis.static_analysis(structure)
    p = problem(structure, {"press.x": 3 * 0.05})
    p["start"] = (structure.dofmap.restrict(pressed.displacement), pressed.state,
                  jnp.max(jnp.abs(pressed.displacement)))
    _, solved = balanced(p, tol=1e-18, max_steps=3)
    assert int(solved.status) == STATUS["Newton"]
    with pytest.raises(Exception, match="increase the number of increments"):
        np.asarray(balanced(p)[0])


def test_the_wrappers_return_their_failures_when_they_do_not_throw():
    """The CG wrapper at its limit and the BiCGStab wrapper on a singular matrix (the cases of
    `tests/test_static_analysis.py` and `tests/test_contact_friction.py`, which raise) return their failure with
    ``throw=False``, in lineax's terms (``max_steps_reached``; ``breakdown``, ``max_steps_reached``, ``nonfinite_input``
    or ``stagnation``), which `static._status` names (their messages those that the wrappers raise)."""
    n = 3
    unknowns = jax.ShapeDtypeStruct((n,), jnp.float64)
    identity = lx.FunctionLinearOperator(lambda r: r, unknowns, tags=static._SPD)
    diagonal = lx.FunctionLinearOperator(lambda z: jnp.array([1.0, 2.0, 3.0]) * z, unknowns, tags=static._SPD)
    solver = static._PreconditionedCG(1e-12, 0.0, 1, identity, diagonal, throw=False)
    solution = lx.linear_solve(diagonal, jnp.ones(n), solver, throw=False)
    assert solution.result == lx.RESULTS.max_steps_reached
    assert int(static._status(optx.RESULTS.promote(solution.result), True)) == STATUS["conjugate gradient"]
    n = 30
    rng = np.random.default_rng(0)
    singular = lx.MatrixLinearOperator(jnp.asarray(np.diag(np.r_[np.ones(n - 1), 0.0]) + np.triu(np.ones((n, n)), 1)))
    unknowns = jax.ShapeDtypeStruct((n,), jnp.float64)
    identity = lx.FunctionLinearOperator(lambda r: r, unknowns, tags=static._SPD)
    solver = static._PreconditionedBiCGStab(1e-12, 0.0, 10 * n, identity, identity, throw=False)
    solution = lx.linear_solve(singular, jnp.asarray(rng.normal(size=n)), solver, throw=False)
    status = int(static._status(optx.RESULTS.promote(solution.result), False))
    assert status in [STATUS[f"BiCGStab {name}"] for name in static._BICGSTAB_FAILURES]
    messages = static._messages(50, 1e-4, False)
    assert len(messages) == len(static._FAILURES) and messages[0] == ""
    assert messages[status].startswith("static_analysis: a BiCGStab solve (a tangent that is not symmetric: ")
    assert messages[STATUS["conjugate gradient"]] == static._CG_LIMIT


# ----------------------------------------------------------------------------------------------- the state
def path_of_a_drag():
    """Pressed by half then all of 1e-3, then dragged by 2e-4 and 4e-4 (`pressed_block`, its top "press")."""
    return {"press.x": jnp.array([0.0, 0.0, 2e-4, 4e-4]), "press.y": jnp.array([-5e-4, -1e-3, -1e-3, -1e-3])}


@pytest.mark.parametrize("method", ["penalty", pytest.param("augmented", marks=pytest.mark.slow), "lagrange"])
def test_the_state_is_stacked_by_increment_and_restarts_the_path(method):
    """``StaticResult.state`` along a path of 4 increments (a block pressed and dragged with friction mu 0.3): every
    array of it has the leading axis of the increments, so that ``jax.tree.map(lambda a: a[i], result)`` is the
    increment i with its state; its plastic slips are those of ``ContactState.slip`` (the update of the hook against
    the contact state, two computations); and each increment solved again by `static._increment` from the
    displacements and the state that the result keeps of the previous one equals the increment of the path, to 1e-9 of
    the displacement (the unit u_ref of the restart taken from the displacements alone)."""
    mesh, structure, _ = pressed_block("quad4", friction=0.3, method=method)
    path = path_of_a_drag()
    history = dj.analysis.static_analysis(structure, None, path, tol=1e-12, contact_tol=1e-10)
    n = path["press.x"].shape[0]
    leaves = jax.tree.leaves(history.state)
    assert leaves and all(np.shape(leaf)[0] == n for leaf in leaves)
    pairs, multipliers = model_contact._split(history.state)
    slips = np.asarray(pairs[0])
    np.testing.assert_allclose(slips, np.asarray(history.contact.slip), rtol=0, atol=1e-14)
    assert np.abs(slips[-1]).max() > 1e-6                                    # the drag slid pairs
    if method != "penalty":
        assert np.asarray(multipliers[0].normal).shape == (n, structure.contact_nodes.size)
    p = problem(structure)
    dofmap = structure.dofmap
    restart = jax.jit(lambda carry, step: static._increment(
        structure, p["params"], p["K"], p["absolute"], p["precondition"], carry, step, hook=p["hook"], tol=1e-12,
        max_steps=50, contact_tol=1e-10)[1])
    for i in range(n - 1):
        one = jax.tree.map(lambda a: a[i], history)
        for got, expected in zip(jax.tree.leaves(one.state), leaves):
            np.testing.assert_array_equal(got, np.asarray(expected)[i])
        largest = jnp.max(jnp.abs(history.displacement[:i + 1]))
        carry = (dofmap.restrict(one.displacement), one.state, largest)
        again = restart(carry, {key: value[i + 1] for key, value in path.items()})
        scale = float(jnp.max(jnp.abs(history.displacement[i + 1])))
        np.testing.assert_allclose(again.displacement, history.displacement[i + 1], rtol=0, atol=1e-9 * scale)
        for got, expected in zip(jax.tree.leaves(again.state), leaves):
            np.testing.assert_allclose(got, np.asarray(expected)[i + 1], rtol=0,
                                       atol=1e-8 * max(np.abs(np.asarray(expected)).max(), 1e-30))


@pytest.mark.slow
def test_the_state_without_path_under_vmap_and_without_contact(beam):
    """Without path the state has no axis of increments (the plastic slips [p, d] of the pressed block); under
    ``jax.vmap`` on one path a leading axis of cases before that of the increments; ``()`` for the frictionless
    penalty, which has none; None without contact."""
    mesh, structure, _ = pressed_block("quad4", friction=0.3)
    p = structure.contact_nodes.size
    one = dj.analysis.static_analysis(structure, {"press.x": 2e-4})
    assert [np.shape(leaf) for leaf in jax.tree.leaves(one.state)] == [(p, 2)]
    on_path = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0, None))
    cases = on_path(structure, {"touch.friction": jnp.array([0.2, 0.4])}, path_of_a_drag())
    assert [np.shape(leaf) for leaf in jax.tree.leaves(cases.state)] == [(2, 4, p, 2)]
    single = dj.analysis.static_analysis(structure, {"touch.friction": 0.4}, path_of_a_drag())
    np.testing.assert_allclose(cases.state[0][1], single.state[0], rtol=0, atol=1e-12)
    mesh, frictionless, _ = pressed_block("quad4")
    assert dj.analysis.static_analysis(frictionless).state == ()
    assert dj.analysis.static_analysis(beam[0]["structure"]).state is None
