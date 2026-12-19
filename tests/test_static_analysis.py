"""`analysis.static_analysis`: the equilibrium of a structure by Newton-CG (optimistix, lineax), with imposed
displacements, reactions, derivatives, batches and devices.

The references are independent of the solver: the direct solve ``factorize(K).solve(f)``, the exact uniaxial
bar (constant stress, which hex8 represents exactly), displacements in 1/E, the global balance of forces and
moments, SciPy's L-BFGS-B on the potential energy, finite differences.
"""
import logging
from functools import partial

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.optimize
import scipy.sparse.linalg

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import static
from dyna_jax.model import contact as model_contact
from helpers import STEEL, clamped_beam, directional_fd

STATIC = "dyna_jax.analysis.static"
PRECONDITIONERS = ("factorization", "jacobi")
L, A, DELTA = 2.0, 0.1, 1e-3


@pytest.fixture(scope="module")
def beam():
    """The hex8 cantilever of the helpers (216 free dofs) under its total tip load of 1 kN along -z (the force
    "tip"), and that load on the free dofs."""
    mesh, structure = clamped_beam()
    return mesh, structure, structure.load()


@pytest.fixture(scope="module")
def bar():
    """A hex8 bar of steel on rollers at x = 0 (u_x on the face, u_y on y = 0, u_z on z = 0), u_x imposed on x = L
    (the displacement "stretch", DELTA as declared)."""
    mesh = box(4, 1, 1, L, A, A)
    s, x0 = mesh.node_sets, mesh.node_sets["x0"]
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("face", nodes="x0", x=0.0)
    setup.displacement("edge_y", nodes=np.intersect1d(x0, s["y0"]), y=0.0)
    setup.displacement("edge_z", nodes=np.intersect1d(x0, s["z0"]), z=0.0)
    setup.displacement("stretch", nodes="x1", x=DELTA)
    return mesh, setup.build()


def pull(mesh, structure, delta, values=None, **settings):
    """The axial reaction on x = L of the bar stretched by ``delta``, with the named ``values`` (optional)."""
    result = dj.analysis.static_analysis(structure, {**(values or {}), "stretch.x": delta}, **settings)
    return jnp.sum(result.reactions[mesh.node_sets["x1"], 0])


def balance(mesh, structure, result, loads, other=0.0):
    """Sum of the forces and of their moments about the origin, reactions + loads (+ other nodal forces)."""
    forces = result.reactions + structure.dofmap.expand(loads) + other
    return np.asarray(forces.sum(axis=0)), np.asarray(jnp.cross(jnp.asarray(mesh.nodes), forces).sum(axis=0))


# ------------------------------------------------------------------------------- linear equilibrium
def test_a_linear_equilibrium_is_the_direct_solve_in_two_steps(beam):
    """Without contact R is linear: the predictor solves it, one Newton step confirms (2 steps), and the
    displacement is factorize(K).solve(f) to round-off. The reactions balance the load, in force and in moment,
    and vanish on the free dofs. The load of the force "tip" is -1000 / n on the z dof of each of the n nodes of
    x = L, built here independently of `Structure.load`."""
    mesh, structure, f = beam
    tip = mesh.node_sets["x1"]
    by_hand = np.zeros((mesh.n_nodes, 3))
    by_hand[tip, 2] = -1000.0 / tip.size
    np.testing.assert_array_equal(np.asarray(f), np.asarray(structure.dofmap.restrict(jnp.asarray(by_hand))))
    result = dj.analysis.static_analysis(structure, preconditioner="factorization")
    direct = structure.dofmap.expand(dj.linalg.factorize(structure.stiffness()).solve(f))
    np.testing.assert_allclose(result.displacement, direct, rtol=0, atol=1e-12 * float(jnp.max(jnp.abs(direct))))
    assert int(result.iterations) == 2
    assert result.contact is None
    assert not np.any(np.asarray(result.reactions)[~structure.dofmap.fixed.reshape(-1, 3)])
    force, moment = balance(mesh, structure, result, f)
    np.testing.assert_allclose(force, 0.0, atol=1e-9 * 1000.0)
    np.testing.assert_allclose(moment, 0.0, atol=1e-9 * 1000.0 * 0.6)


def test_jacobi_equals_the_factorization(beam):
    """The pure-JAX path (Jacobi-preconditioned CG) gives the displacements and their derivatives of the
    factorized one to 1e-8, also in 2 Newton steps."""
    mesh, structure, f = beam
    tip = mesh.node_sets["x1"][0]

    def tip_deflection(E, preconditioner):
        result = dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner=preconditioner)
        return result.displacement[tip, 2], result

    field = jnp.full(structure.n_cells, STEEL["E"])
    (u_f, by_f), g_f = jax.value_and_grad(tip_deflection, has_aux=True)(field, "factorization")
    (u_j, by_j), g_j = jax.value_and_grad(tip_deflection, has_aux=True)(field, "jacobi")
    scale = float(jnp.max(jnp.abs(by_f.displacement)))
    np.testing.assert_allclose(by_j.displacement, by_f.displacement, rtol=0, atol=1e-8 * scale)
    np.testing.assert_allclose(g_j, g_f, rtol=0, atol=1e-8 * float(jnp.max(jnp.abs(g_f))))
    assert int(by_j.iterations) == 2


def test_the_scaled_problem_follows_the_units_and_the_load_level(beam):
    """Newton and CG work on y = u / u_ref and R / f_ref: the same cantilever in mm-t-MPa, or under loads
    1e-12 and 1e12 times larger (the value "tip.z"), gives the same solution in its units, in 2 steps."""
    mesh, structure, f = beam
    reference = dj.analysis.static_analysis(structure)
    setup = dj.model.Setup(dj.model.Mesh(mesh.nodes * 1e3, mesh.cells, mesh.node_sets))
    setup.material("steel", E=STEEL["E"] * 1e-6, nu=STEEL["nu"], rho=STEEL["rho"] * 1e-12)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    in_mm = dj.analysis.static_analysis(setup.build())
    scale = float(jnp.max(jnp.abs(reference.displacement)))
    np.testing.assert_allclose(in_mm.displacement, 1e3 * reference.displacement, rtol=0, atol=1e-10 * 1e3 * scale)
    for factor in (1e-12, 1e12):
        scaled = dj.analysis.static_analysis(structure, {"tip.z": factor * -1000.0})
        np.testing.assert_allclose(scaled.displacement, factor * reference.displacement, rtol=0,
                                   atol=1e-10 * factor * scale)
        assert int(scaled.iterations) == 2
    assert int(in_mm.iterations) == 2


# ------------------------------------------------------- the exact solves by the factorization (task P11)
@pytest.fixture
def host_calls(monkeypatch, on_the_cpu):
    """The host calls of the factorizations and of the solves of `linalg.factorization` (``_factorize_host`` and
    ``_solve_host`` replaced by counters, which the callbacks call where they run), on the CPU, the programs compiled
    again around the test (``jax.clear_caches``): ``{"factorize": int, "solve": int}``."""
    from dyna_jax.linalg import factorization

    calls = {"factorize": 0, "solve": 0}
    solve, factorize = factorization._solve_host, factorization._factorize_host

    def counted_solve(*args):
        calls["solve"] += 1
        return solve(*args)

    def counted_factorize(*args):
        calls["factorize"] += 1
        return factorize(*args)

    monkeypatch.setattr(factorization, "_solve_host", counted_solve)
    monkeypatch.setattr(factorization, "_factorize_host", counted_factorize)
    jax.clear_caches()
    yield calls
    jax.clear_caches()


def by_the_conjugate_gradient(monkeypatch):
    """The conjugate gradient preconditioned by the factorization for every equilibrium (the path of main before task
    P11): `static._preconditioner` says that its factorization is not the inverse of K (``inverse`` False), the
    programs compiled again."""
    preconditioner = static._preconditioner
    monkeypatch.setattr(static, "_preconditioner", lambda *args, **kwargs: (preconditioner(*args, **kwargs)[0], False))
    jax.clear_caches()


def relative(a, b):
    """max |a - b| / max |b| over the leaves of two pytrees."""
    return max(float(jnp.max(jnp.abs(x - y)) / jnp.max(jnp.abs(y)))
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def test_a_linear_equilibrium_makes_two_host_solves_and_its_gradient_three(beam, host_calls):
    """Without contact, with linear laws and the factorization, every linear solve of the equilibrium is one host solve
    whose residual is checked (`static._FactorizedSolve`): the analysis makes 1 factorization and 2 solves (the
    predictor, the Newton step that confirms it; 6 with the conjugate gradient of one iteration before task P11), its
    jax.value_and_grad 3 (the adjoint; 9 before), the Newton steps still 2. Under jax.vmap of 4 cases over E, the same
    numbers of host calls (one call for the batch, ``vmap_method="expand_dims"``; the refinement runs for none), and the
    cases equal a loop to 1e-12 (measured 1.4e-13, value and gradient); jax.jacfwd in E per cell too (its 36 tangents
    solved in one call: remedy R3 of the task, already there)."""
    mesh, structure, f = beam
    tip = mesh.node_sets["x1"][0]

    def deflection(E):
        result = dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner="factorization")
        return result.displacement[tip, 2], result.iterations

    u, steps = jax.block_until_ready(deflection(STEEL["E"]))
    assert host_calls == {"factorize": 1, "solve": 2} and int(steps) == 2
    host_calls.update(factorize=0, solve=0)
    jax.block_until_ready(jax.value_and_grad(deflection, has_aux=True)(STEEL["E"]))
    assert host_calls == {"factorize": 1, "solve": 3}
    moduli = STEEL["E"] * jnp.array([0.5, 1.0, 1.5, 2.0])
    host_calls.update(factorize=0, solve=0)
    (by_vmap, steps), grads = jax.block_until_ready(jax.vmap(jax.value_and_grad(deflection, has_aux=True))(moduli))
    assert host_calls == {"factorize": 1, "solve": 3}
    np.testing.assert_array_equal(steps, 2)
    host_calls.update(factorize=0, solve=0)                   # 36 tangents of E per cell: one call for them all
    jax.block_until_ready(jax.jacfwd(lambda E: deflection(E)[0])(jnp.full(structure.n_cells, STEEL["E"])))
    assert host_calls == {"factorize": 1, "solve": 3}
    gaps = []
    for E, value, grad in zip(moduli, by_vmap, grads):
        (one, _), one_grad = jax.value_and_grad(deflection, has_aux=True)(E)
        gaps += [abs(float(value) / float(one) - 1.0), abs(float(grad) / float(one_grad) - 1.0)]
    print(f"vmap against the loop: {max(gaps):.1e}")
    assert max(gaps) <= 1e-12


def _plate(cell, hypothesis, rng):
    """A clamped planar rectangle 2 x 1 (``cell`` quad4 or tri3, 12 x 6 cells; in axisymmetry r from 1 to 3) of steel,
    E per cell (random, 0.5 to 1.5 times steel's), under a load on its edge x = L (``tip``, total) and an imposed
    displacement of its corner there (``corner``)."""
    axisymmetric = hypothesis == "axisymmetric"
    mesh = rectangle(12, 6, 2.0, 1.0, origin=(1.0, 0.0) if axisymmetric else (0.0, 0.0), cell_type=cell)
    corner = np.intersect1d(mesh.node_sets["x1"], mesh.node_sets["y1"])
    setup = dj.model.Setup(mesh.with_sets(node_sets={"CORNER": corner}))
    setup.material("steel", **{**STEEL, "E": STEEL["E"] * rng.uniform(0.5, 1.5, mesh.n_cells)})
    setup.elements("plate", formulation=hypothesis, **({} if axisymmetric else {"thickness": 0.01}))
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.displacement("corner", nodes="CORNER", x=1e-4)
    setup.force("tip", nodes="x1", y=-1e5, total=True)
    return setup.build()


@pytest.mark.parametrize("case", ["hex8", "quad4 plane_stress", "tri3 axisymmetric", "path"])
def test_the_exact_solves_equal_the_conjugate_gradient_of_main(beam, monkeypatch, on_the_cpu, case):
    """The exact solves by the factorization against the conjugate gradient it preconditions (forced, the path of main):
    the displacements, the reactions and the gradient of a work in E (every cell) within 1e-12 of their largest value,
    in the same Newton steps: the hex8 cantilever; a quad4 plate in plane stress and a tri3 tube in axisymmetry, E per
    cell, a load and an imposed displacement; the cantilever along a load path of 3 increments (the ``scan`` of the
    increments; the gradient in its load). Measured 6.4e-14 to 2.1e-13 (the conjugate gradient of one iteration returns
    alpha P b, alpha = 1 to round-off; the exact solve P b)."""
    rng = np.random.default_rng(7)
    if case in ("hex8", "path"):
        mesh, structure, _ = beam
    else:
        structure = _plate(*case.split(" ", 1), rng)
    work = rng.standard_normal(structure.dofmap.n_nodes * structure.dofmap.dofs_per_node)
    path = {"tip.z": -1000.0 * jnp.array([0.25, 0.5, 1.0])} if case == "path" else None

    def analysis(E):
        values = {"steel.E": E} if path is None else {}
        result = dj.analysis.static_analysis(structure, values, None if path is None else
                                             {"tip.z": path["tip.z"] * E / STEEL["E"]})
        return jnp.vdot(work, result.displacement[..., :].reshape(-1, work.size)[-1]), result

    E = STEEL["E"] if case == "path" else jnp.asarray(STEEL["E"] * rng.uniform(0.8, 1.2, structure.n_cells))
    exact = jax.value_and_grad(analysis, has_aux=True)(E)
    by_the_conjugate_gradient(monkeypatch)
    krylov = jax.value_and_grad(analysis, has_aux=True)(E)
    (_, result), grad = exact
    (_, reference), reference_grad = krylov
    np.testing.assert_array_equal(result.iterations, reference.iterations)
    gap = relative((result.displacement, result.reactions, grad),
                   (reference.displacement, reference.reactions, reference_grad))
    print(f"{case}: {gap:.1e}")
    assert gap <= 1e-12


def test_a_perturbed_factorization_is_refined_and_a_wrong_one_fails(beam, host_calls, monkeypatch):
    """The exact solve checks its residual: with the factorized values times 1 + 1e-6 (P = K^-1 / (1 + 1e-6)), the
    predictor misses its bound (1e-6 of b against 1e-11) and is refined once (3 host solves instead of 2), and the
    displacements are those of the direct solve to 1e-12 (measured 9e-14); times 1.5, each refinement divides the
    residual by 3 only: after `static.REFINEMENTS` refinements it is 5.6e-6 of b, and the analysis raises its message
    (the status ``"factorization residual"``)."""
    from dyna_jax.linalg import factorization

    _, structure, f = beam
    direct = dj.linalg.factorize(structure.stiffness()).solve(f)
    host_calls.update(factorize=0, solve=0)
    factorize = factorization._factorize_on_host

    def perturbed(factor):
        def factorized(backend, csc, values, definite=False):
            return factorize(backend, csc, values * factor, definite)
        monkeypatch.setattr(factorization, "_factorize_on_host", factorized)

    perturbed(1.0 + 1e-6)
    result = dj.analysis.static_analysis(structure, preconditioner="factorization")
    u = structure.dofmap.restrict(result.displacement)
    assert host_calls["solve"] == 3 and int(result.iterations) == 2
    print(f"refined: {relative(u, direct):.1e}")
    assert relative(u, direct) <= 1e-12
    perturbed(1.5)
    with pytest.raises(Exception, match="by the factorization of K ended with a residual above 10 times its tolerance "
                                        "after 10 refinements"):
        np.asarray(dj.analysis.static_analysis(structure, preconditioner="factorization").displacement)


def test_a_law_that_is_not_linear_keeps_the_conjugate_gradient(monkeypatch, on_the_cpu):
    """A law that is not linear (isotropic plus E tr(eps)^4, the law of the test of P5: ``topology.linear`` False)
    keeps the conjugate gradient preconditioned by the factorization: no exact solve is traced (`static._refined`
    never called), for the residual of a law that is not linear, whose tangent the factorization of K at rest does
    not invert (the guard of the laws to come). Today the residual of the statics is K u + b, K at rest, whatever the
    law (`static._residual`): the displacements are those of the direct solve to 1e-12 (measured 1.7e-15), in 2 Newton
    steps. The same block of steel takes the exact solves."""
    from dyna_jax.elements import materials
    from dyna_jax.model import setup as declarations

    def quartic(eps, E, nu):
        return materials.isotropic_elastic(eps, E, nu) + E * jnp.trace(eps) ** 4

    monkeypatch.setitem(declarations._LAWS, "test_quartic", quartic)
    traced = []
    refined = static._refined
    monkeypatch.setattr(static, "_refined", lambda *args, **kwargs: traced.append(1) or refined(*args, **kwargs))
    jax.clear_caches()

    def block(law):
        setup = dj.model.Setup(box(3, 2, 2, 0.3, 0.2, 0.2))
        setup.material("m", law=law, **STEEL)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        setup.force("pull", nodes="x1", x=2e8, z=-1e8, total=True)
        return setup.build()

    structure = block("test_quartic")
    assert structure.topology.linear == (False,)
    result = dj.analysis.static_analysis(structure, preconditioner="factorization")
    assert not traced and int(result.iterations) == 2
    direct = dj.linalg.factorize(structure.stiffness()).solve(structure.load())
    gap = relative(structure.dofmap.restrict(result.displacement), direct)
    print(f"quartic: {gap:.1e}")
    assert gap <= 1e-12
    dj.analysis.static_analysis(block("isotropic_elastic"), preconditioner="factorization")
    assert traced


# ---------------------------------------------------------------------------- imposed displacements
@pytest.mark.parametrize("preconditioner", PRECONDITIONERS)
def test_an_imposed_displacement_stretches_the_bar_exactly(bar, preconditioner):
    """u_x = delta on x = L (as declared), by lifting: the uniaxial field u = (delta x / L, -nu delta y / L,
    -nu delta z / L) everywhere, the reaction E A^2 delta / L on x = L and its opposite on x = 0."""
    mesh, structure = bar
    result = dj.analysis.static_analysis(structure, preconditioner=preconditioner)
    strain, (x, y, z) = DELTA / L, mesh.nodes.T
    exact = np.stack([strain * x, -STEEL["nu"] * strain * y, -STEEL["nu"] * strain * z], axis=1)
    np.testing.assert_allclose(result.displacement, exact, rtol=0, atol=1e-10 * DELTA)
    R = STEEL["E"] * A * A * strain
    s = mesh.node_sets
    np.testing.assert_allclose(float(jnp.sum(result.reactions[s["x1"], 0])), R, rtol=1e-10)
    np.testing.assert_allclose(float(jnp.sum(result.reactions[s["x0"], 0])), -R, rtol=1e-10)
    np.testing.assert_allclose(result.reactions[:, 1:], 0.0, atol=1e-10 * R)     # no lateral reaction
    assert int(result.iterations) == 2


@pytest.mark.parametrize("hypothesis", ["plane_stress", "plane_strain", "axisymmetric"])
def test_a_planar_bar_is_stretched_exactly(hypothesis):
    """The same lifting on planar quad4 (two dofs per node): u_x = delta on x = L of a plane bar (thickness
    0.01), or u_z = delta on the top of an axisymmetric tube (r from 1 to 3); the uniaxial field and the
    reaction E' A delta / L, with E' = E / (1 - nu^2) and nu' = nu / (1 - nu) in plane strain, A the area of
    the section (t H, or that of the whole annulus)."""
    length, height, t, nu = 2.0, 0.2, 0.01, STEEL["nu"]
    axisymmetric = hypothesis == "axisymmetric"
    mesh = rectangle(6, 2, length, height, origin=(1.0, 0.0) if axisymmetric else (0.0, 0.0))
    s, (x, y) = mesh.node_sets, mesh.nodes[:, :2].T
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    if axisymmetric:
        setup.elements("tube", formulation=hypothesis)
        setup.displacement("base", nodes="y0", y=0.0)
        setup.displacement("stretch", nodes="y1", y=DELTA)
        strain = DELTA / height
        exact = np.stack([-nu * strain * x, strain * y], axis=1)
        R, reaction = STEEL["E"] * strain * np.pi * (3.0 ** 2 - 1.0 ** 2), (s["y1"], 1)
    else:
        setup.elements("bar", formulation=hypothesis, thickness=t)
        setup.displacement("face", nodes="x0", x=0.0)
        setup.displacement("edge", nodes=np.intersect1d(s["x0"], s["y0"]), y=0.0)
        setup.displacement("stretch", nodes="x1", x=DELTA)
        strain = DELTA / length
        E, lateral = (STEEL["E"], nu) if hypothesis == "plane_stress" else (STEEL["E"] / (1 - nu ** 2), nu / (1 - nu))
        exact = np.stack([strain * x, -lateral * strain * y], axis=1)
        R, reaction = E * strain * height * t, (s["x1"], 0)
    result = dj.analysis.static_analysis(setup.build())
    np.testing.assert_allclose(result.displacement, exact, rtol=0, atol=1e-10 * DELTA)
    np.testing.assert_allclose(float(jnp.sum(result.reactions[reaction])), R, rtol=1e-10)
    assert int(result.iterations) == 2


def test_imposed_values_outside_their_region_are_ignored(bar):
    """An imposed displacement given one value per node is read on the nodes of its region only."""
    mesh, structure = bar
    noise = jnp.asarray(np.random.default_rng(0).standard_normal(mesh.n_nodes))
    clean = dj.analysis.static_analysis(structure, {"stretch.x": DELTA})
    noisy = dj.analysis.static_analysis(structure, {"stretch.x": noise.at[mesh.node_sets["x1"]].set(DELTA)})
    np.testing.assert_array_equal(noisy.displacement, clean.displacement)


def test_the_reaction_derivatives_are_exact(bar):
    """R = E A^2 delta / L: dR/dE = R / E and dR/ddelta = R / delta by grad and by jvp, d2R/dE2 = 0,
    d2R/dE ddelta = R / (E delta), and dR/ds = -R when the bar is stretched to s L (shape derivative)."""
    mesh, structure = bar
    E = STEEL["E"]
    R = E * A * A * DELTA / L

    def reaction(E, delta):
        return pull(mesh, structure, delta, {"steel.E": E})

    dR_dE, dR_dd = jax.grad(reaction, argnums=(0, 1))(E, DELTA)
    np.testing.assert_allclose([float(dR_dE), float(dR_dd)], [R / E, R / DELTA], rtol=1e-10)
    _, along_E = jax.jvp(lambda e: reaction(e, DELTA), (E,), (1.0,))
    _, along_d = jax.jvp(lambda d: reaction(E, d), (DELTA,), (1.0,))
    np.testing.assert_allclose([float(along_E), float(along_d)], [R / E, R / DELTA], rtol=1e-10)
    hessian = jax.hessian(reaction, argnums=(0, 1))(E, DELTA)
    assert abs(float(hessian[0][0])) <= 1e-10 * R / E ** 2
    np.testing.assert_allclose(float(hessian[0][1]), R / (E * DELTA), rtol=1e-10)

    def stretched_to(s):
        moved = structure.with_nodes(jnp.asarray(mesh.nodes) * jnp.array([s, 1.0, 1.0]))
        return pull(mesh, moved, DELTA)

    np.testing.assert_allclose(float(jax.grad(stretched_to)(1.0)), -R, rtol=1e-10)


# ------------------------------------------------------------------------------------------- derivatives
@pytest.mark.parametrize("preconditioner", PRECONDITIONERS)
@pytest.mark.slow
def test_derivatives_through_the_equilibrium(beam, preconditioner):
    """u is proportional to 1/E. The implicit adjoint gives du/dE = -u/E (grad, and jvp with a unit tangent,
    some 1e-12 of the solution in the scaled units), the second derivative 2u/E^2 (reverse over reverse and
    forward over reverse), Euler's identity on a per-cell field, jacfwd = jacrev on the tip in (E, nu), and a
    direction in (E, nu) and d2u/dnu2 against finite differences."""
    mesh, structure, f = beam
    tip = mesh.node_sets["x1"][0]

    def deflection(values=None):
        result = dj.analysis.static_analysis(structure, values, preconditioner=preconditioner)
        return result.displacement[tip, 2]

    E = STEEL["E"]
    u = float(deflection())
    at = lambda e: deflection({"steel.E": e})                                      # noqa: E731
    np.testing.assert_allclose(float(jax.grad(at)(E)), -u / E, rtol=1e-10)
    np.testing.assert_allclose(float(jax.jvp(at, (E,), (1.0,))[1]), -u / E, rtol=1e-10)
    np.testing.assert_allclose(float(jax.grad(lambda e: 1e-12 * at(e))(E)), -1e-12 * u / E, rtol=1e-10)
    np.testing.assert_allclose(float(jax.grad(jax.grad(at))(E)), 2 * u / E ** 2, rtol=1e-9)
    np.testing.assert_allclose(float(jax.jacfwd(jax.jacrev(at))(E)), 2 * u / E ** 2, rtol=1e-9)

    field = {"steel.E": jnp.full(structure.n_cells, E), "steel.nu": STEEL["nu"], "steel.rho": STEEL["rho"]}
    per_cell = jax.grad(deflection)(field)["steel.E"]
    np.testing.assert_allclose(float(jnp.sum(per_cell * field["steel.E"])), -u, rtol=1e-10)
    tips = lambda p: dj.analysis.static_analysis(                                   # noqa: E731
        structure, {"steel.E": p[0], "steel.nu": p[1]},
        preconditioner=preconditioner).displacement[mesh.node_sets["x1"], 2]
    p = jnp.array([E, STEEL["nu"]])
    forward, reverse = jax.jacfwd(tips)(p), jax.jacrev(tips)(p)                    # [12 tip nodes, (E, nu)]
    np.testing.assert_allclose(forward, reverse, rtol=1e-9, atol=1e-12 * float(jnp.max(jnp.abs(reverse))))
    np.testing.assert_allclose(forward[:, 0], -tips(p) / E, rtol=1e-10)

    rng = np.random.default_rng(1)
    direction = {"steel.E": jnp.asarray(rng.standard_normal(structure.n_cells)) * 1e9, "steel.nu": 0.01,
                 "steel.rho": 0.0}
    gradient = jax.grad(deflection)(field)
    exact = float(jnp.vdot(gradient["steel.E"], direction["steel.E"]) + gradient["steel.nu"] * direction["steel.nu"])
    np.testing.assert_allclose(exact, directional_fd(deflection, field, direction, 1e-2), rtol=1e-6)
    by_nu = lambda nu: deflection({"steel.nu": nu})                                 # noqa: E731
    second = float(jax.grad(jax.grad(by_nu))(STEEL["nu"]))
    h = 1e-4
    fd = (float(jax.grad(by_nu)(STEEL["nu"] + h)) - float(jax.grad(by_nu)(STEEL["nu"] - h))) / (2 * h)
    np.testing.assert_allclose(second, fd, rtol=1e-5)


# ------------------------------------------------------------------------------------------ vmap and jit
def test_vmap_over_imposed_displacements_and_parameters_equals_a_loop(bar):
    """One call for several delta (K shared: one factorization, the right-hand sides solved together), then
    for several E (one factorization each): equal to a Python loop, and R linear in both. (With Jacobi, CG
    under vmap iterates until every case converges: equal to a loop to the tolerance only.)"""
    mesh, structure = bar
    factorized = {"preconditioner": "factorization"}
    deltas = jnp.array([0.5e-3, 1e-3, 2e-3, -1e-3])
    by_delta = jax.vmap(lambda d: pull(mesh, structure, d, **factorized))(deltas)
    loop = [float(pull(mesh, structure, d, **factorized)) for d in deltas]
    np.testing.assert_allclose(by_delta, loop, rtol=1e-12)
    R = STEEL["E"] * A * A / L
    np.testing.assert_allclose(by_delta, R * deltas, rtol=1e-10)
    moduli = jnp.array([70e9, 210e9, 400e9])
    by_E = jax.vmap(lambda e: pull(mesh, structure, DELTA, {"steel.E": e}, **factorized))(moduli)
    loop = [float(pull(mesh, structure, DELTA, {"steel.E": e}, **factorized)) for e in moduli]
    np.testing.assert_allclose(by_E, loop, rtol=1e-12)
    np.testing.assert_allclose(by_E, moduli * A * A * DELTA / L, rtol=1e-10)
    iterations = jax.vmap(lambda d: dj.analysis.static_analysis(structure, {"stretch.x": d}).iterations)(deltas)
    np.testing.assert_array_equal(iterations, 2)


def test_new_parameters_do_not_recompile(bar):
    """Called directly, the analysis reuses its compiled program for new values of E and of the imposed
    displacement; under the caller's jit, new values do not retrace."""
    mesh, structure = bar
    pull(mesh, structure, DELTA)
    size = static._equilibrium._cache_size()
    for E in (70e9, 100e9):
        pull(mesh, structure, 2 * DELTA, {"steel.E": E})
    assert static._equilibrium._cache_size() == size

    traces = []

    @jax.jit
    def jitted(values):
        traces.append(1)
        return pull(mesh, structure, DELTA, values)

    values = [float(jitted({"steel.E": E})) for E in (70e9, 210e9)]
    assert len(traces) == 1
    np.testing.assert_allclose(values, [E * A * A * DELTA / L for E in (70e9, 210e9)], rtol=1e-10)


# --------------------------------------------------------------------------- a nonsmooth convex term
def _support(mesh, gap):
    nodes = np.intersect1d(mesh.node_sets["z0"], np.flatnonzero(mesh.nodes[:, 0] > 0.3))
    return nodes, np.full(nodes.size, gap)


_MESH, _ = clamped_beam()
SPRINGS, GAPS = _support(_MESH, 4e-6)
KAPPA = 1e9


def springs(structure, values, u):
    """One-sided springs under the bottom face (x > 0.3): 1/2 kappa <-(u_z + gap)>^2, convex, C1 only."""
    g = u[SPRINGS, 2] + GAPS
    return 0.5 * KAPPA * jnp.sum(jnp.where(g < 0, -g, 0.0) ** 2)


def spring_hook_forces(structure, values, u, state):
    """The forces of the springs on the nodes, -grad of their energy (they have no state)."""
    return -jax.grad(springs, argnums=2)(structure, values, u)


def spring_hook_bound(structure, values, z, state):
    """|H| z of the springs, every one closed: kappa z_z on their nodes."""
    return jnp.zeros_like(z).at[SPRINGS, 2].set(KAPPA * z[SPRINGS, 2])


#: the springs seen by the equilibrium as a contact is (the private hook of `model.contact`): an energy, no state
SPRING_HOOK = model_contact._Hook(rest=lambda structure, values: (), forces=spring_hook_forces,
                                  update=lambda structure, values, u, state: state, bound=spring_hook_bound,
                                  energy=springs)


@pytest.mark.parametrize("preconditioner", PRECONDITIONERS)
def test_a_nonsmooth_convex_term_matches_lbfgsb(beam, preconditioner):
    """The hook of the contact in the residual (`model.contact._Hook`, its forces, its bound, its energy):
    one-sided springs, some closed and some open at the solution. Newton (full steps, semismooth) gives the
    minimiser of the potential energy that SciPy's L-BFGS-B finds, and the reactions, loads and spring forces
    balance."""
    mesh, structure, f = beam
    result = static._equilibrium(structure, structure.values, kind=preconditioner, tol=1e-10, max_steps=50,
                                 backend=None, hook=SPRING_HOOK)
    gaps = np.asarray(result.displacement[SPRINGS, 2]) + GAPS
    assert 0 < np.count_nonzero(gaps < 0) < gaps.size                    # some springs closed, some open
    assert int(result.iterations) <= 10

    K = structure.stiffness()
    u_ref, f_ref = 1e-5, 1000.0

    def potential(y):
        u_f = u_ref * y
        return (0.5 * u_f @ (K @ u_f) - f @ u_f + springs(structure, structure.values,
                                                         structure.dofmap.expand(u_f))) / (u_ref * f_ref)

    value_and_grad = jax.jit(jax.value_and_grad(potential))
    best = scipy.optimize.minimize(lambda y: tuple(np.asarray(v) for v in value_and_grad(jnp.asarray(y))),
                                   np.zeros(structure.dofmap.n_free), jac=True, method="L-BFGS-B",
                                   options={"maxiter": 100000, "maxfun": 200000, "ftol": 1e-16, "gtol": 1e-13,
                                            "maxcor": 100})
    reference = structure.dofmap.expand(u_ref * best.x)
    scale = float(jnp.max(jnp.abs(reference)))
    np.testing.assert_allclose(result.displacement, reference, rtol=0, atol=1e-6 * scale)

    spring_forces = -jax.grad(springs, argnums=2)(structure, structure.values, result.displacement)
    force, moment = balance(mesh, structure, result, f, spring_forces)
    np.testing.assert_allclose(force, 0.0, atol=1e-8 * 1000.0)
    np.testing.assert_allclose(moment, 0.0, atol=1e-8 * 1000.0)


def test_no_equilibrium_within_max_steps_raises(beam):
    """A residual tolerance below round-off cannot be met: the analysis raises and says what to change."""
    mesh, structure, f = beam
    with pytest.raises(Exception, match="no equilibrium within max_steps=3 Newton steps"):
        jax.block_until_ready(dj.analysis.static_analysis(structure, tol=1e-15, max_steps=3))


# --------------------------------------------------------------------------------- settings and devices
@pytest.mark.parametrize("settings, match", [
    ({"preconditioner": "lu"}, "preconditioner='lu' unknown"),
    ({"tol": 0.0}, "tol must be a number in"), ({"tol": 1.0}, "tol must be a number in"),
    ({"tol": "1e-8"}, "tol must be a number in"), ({"tol": True}, "tol must be a number in"),
    ({"max_steps": 0}, "max_steps must be an integer"), ({"max_steps": 2.0}, "max_steps must be an integer"),
    ({"backend": "nope"}, "unknown sparse solver 'nope'"),
    ({"backend": "superlu", "preconditioner": "jacobi"}, "no use with preconditioner='jacobi'"),
    ({"values": {"tip.z": jnp.zeros(3)}}, r"the value 'tip.z' is a number, got shape \[3\]"),
    ({"values": {"clamp.x": jnp.zeros((3, 3))}}, r"the value 'clamp.x' is a number or one value per node \[84\]"),
])
def test_settings_are_checked(beam, settings, match):
    _, structure, _ = beam
    with pytest.raises(ValueError, match=match):
        dj.analysis.static_analysis(structure, **settings)


def unheld(mesh):
    """The cantilever of `beam` without its displacement: its tip load, nothing prescribed."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    return setup.build()


def test_an_unheld_structure_raises(beam):
    """K singular on the free dofs (nothing prescribed): refused before the factorization, by the rigid-body modes that
    nothing holds (U-06, MD3)."""
    mesh, _, _ = beam
    with pytest.raises(ValueError, match="a body of .* is not held by its displacements: 6 of its rigid-body modes"):
        jax.block_until_ready(dj.analysis.static_analysis(unheld(mesh), preconditioner="factorization"))


def test_jacobi_on_an_unheld_structure_reaches_the_cg_limit(beam):
    """With Jacobi, no factorization detects a singular K: its CG runs out of iterations and says so."""
    mesh, _, _ = beam
    with pytest.raises(Exception, match="not held by its displacements"):
        jax.block_until_ready(dj.analysis.static_analysis(unheld(mesh), preconditioner="jacobi"))


@pytest.mark.parametrize("preconditioner, matches", [
    ("factorization", ("non-finite values|is not finite", "singular")),          # SuperLU or the check first
    ("jacobi", ("diagonal entry that is not a positive number",) * 2)])
def test_parameters_without_stiffness_raise(beam, preconditioner, matches):
    """E not finite, or zero in the cell at the tip (its corner has no stiffness): an error, not a long loop. E is
    traced (the caller's jit), so that it reaches the solver: a value given as it is, not traced, is checked first,
    and a NaN is refused there."""
    _, structure, f = beam
    solve = jax.jit(lambda s, E: dj.analysis.static_analysis(s, {"steel.E": E}, preconditioner=preconditioner)
                    .displacement)
    for E, match in zip((jnp.nan, jnp.full(structure.n_cells, STEEL["E"]).at[-1].set(0.0)), matches):
        with pytest.raises(Exception, match=match):
            jax.block_until_ready(solve(structure, E))
    with pytest.raises(ValueError, match="the value 'steel.E' has values that are not finite"):
        dj.analysis.static_analysis(structure, {"steel.E": jnp.nan}, preconditioner=preconditioner)


def test_every_conjugate_gradient_raises_at_its_limit():
    """The wrapper itself raises past its iterations, whichever solve it serves (predictor, Newton step, or a
    derivative, which lineax solves with throw=True): here a diagonal system that CG solves in 3 iterations,
    allowed 1 (no preconditioning)."""
    n = 3
    unknowns = jax.ShapeDtypeStruct((n,), jnp.float64)
    identity = lx.FunctionLinearOperator(lambda r: r, unknowns, tags=static._SPD)
    magnitude = lx.FunctionLinearOperator(lambda z: jnp.array([1.0, 2.0, 3.0]) * z, unknowns)    # |J| z
    solver = static._PreconditionedCG(1e-12, 0.0, 1, identity, magnitude)
    operator = lx.FunctionLinearOperator(lambda z: jnp.array([1.0, 2.0, 3.0]) * z, unknowns, tags=static._SPD)
    with pytest.raises(Exception, match="did not converge within 10 iterations per free dof"):
        jax.block_until_ready(lx.linear_solve(operator, jnp.ones(n), solver, throw=False).value)
    exact = lx.linear_solve(operator, jnp.ones(n), static._PreconditionedCG(1e-12, 0.0, 10, identity, magnitude))
    np.testing.assert_allclose(exact.value, [1.0, 0.5, 1.0 / 3.0], rtol=1e-12)


def slender_beam():
    """A cantilever L / h = 10 of 4 x 2 x 2 hex20 (360 free dofs, steel E = 210e3) under a tip load of 1 along -z:
    the structure, its K and its load (the model of `tests/test_reduced_integration.py`'s check of the beam
    theory)."""
    mesh = box(4, 2, 2, 10.0, 1.0, 1.0).with_degree(2)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e3, nu=0.3)
    setup.elements("beam")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1.0, total=True)
    structure = setup.build()
    return structure, structure.stiffness(), structure.load()


def jacobi_cg(K, rtol, max_steps, stops_on_stall=True):
    """`static._PreconditionedCG` on K preconditioned by its inverse diagonal (``throw=False``)."""
    shape = jax.ShapeDtypeStruct((K.n,), jnp.float64)
    inverse, absolute = 1.0 / K.diagonal(), K.with_values(jnp.abs(K.values))
    return (lx.FunctionLinearOperator(lambda x: K @ x, shape, tags=static._SPD),
            static._PreconditionedCG(rtol, 0.0, max_steps, lx.FunctionLinearOperator(lambda r: inverse * r, shape,
                                                                                      tags=static._SPD),
                                     lx.FunctionLinearOperator(lambda z: absolute @ z, shape), throw=False,
                                     stops_on_stall=stops_on_stall))


def test_a_conjugate_gradient_that_stalls_at_the_round_off_of_its_iterate_stops_there():
    """The slender beam preconditioned by Jacobi (the default of the GPU): P b = D^-1 b is local, and |K| |P b| is
    3.8e5 times below |K| |z| (z the deflection), so the bound of the CG (rtol |b| = 4.8e-13 at rtol 1e-11, above
    FLOOR |K| |P b|) is 60 times below what float64 reaches. Its true residual stops decreasing at 4e-16 to 8e-16
    |K| |z|: the CG stops when it stalls there, below FLOOR |K| |z| (2.9e-8), after 260 iterations (residual 1.0e-10),
    z equal to SciPy's direct solve to 1e-9 (measured 2.4e-11); with 260 as its limit, the same stop, a success. With
    the stall test off (``stops_on_stall=False``,
    lineax's rule alone, the CG of main): its limit of 3 600 iterations (10 per free dof), its residual drifted to
    2.4e-7 (task T01.8: on the GPU, ``static_analysis`` of this beam raised `static._CG_LIMIT`). The cantilever held
    by nothing (K singular, its tip load unbalanced) stalls too, its iterate running away along a rigid motion and
    |K| |z| with it, its residual 280 |b|: above `static.STALL_RESIDUAL` |b|, it runs to its limit."""
    _, K, f = slender_beam()
    exact = scipy.sparse.linalg.spsolve(K.to_scipy().tocsc(), np.asarray(f))
    A, solver = jacobi_cg(K, 1e-11, 10 * K.n)
    solution = lx.linear_solve(A, f, solver, throw=False)
    z = solution.value
    residual = float(jnp.max(jnp.abs(f - K @ z)))
    scale = float(jnp.max(K.with_values(jnp.abs(K.values)) @ jnp.abs(z)))
    assert solution.result == lx.RESULTS.successful and int(solution.stats["num_steps"]) < K.n
    assert 1e-11 * float(jnp.max(jnp.abs(f))) < residual <= static.FLOOR * scale
    np.testing.assert_allclose(z, exact, rtol=0, atol=1e-9 * np.abs(exact).max())
    _, last = jacobi_cg(K, 1e-11, int(solution.stats["num_steps"]))      # the stall seen at its last allowed step
    assert lx.linear_solve(A, f, last, throw=False).result == lx.RESULTS.successful
    _, lineax_rule = jacobi_cg(K, 1e-11, 10 * K.n, stops_on_stall=False)
    assert lx.linear_solve(A, f, lineax_rule, throw=False).result == lx.RESULTS.max_steps_reached
    mesh, _ = clamped_beam()                                  # held by nothing: K singular, its tip load unbalanced
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    free = setup.build()
    A, solver = jacobi_cg(free.stiffness(), 1e-10, 10 * free.dofmap.n_free)
    assert lx.linear_solve(A, free.load(), solver, throw=False).result == lx.RESULTS.max_steps_reached


def test_the_conjugate_gradient_is_lineax_s_to_the_bit_when_it_does_not_stall(beam, on_the_cpu):
    """`static._PreconditionedCG` writes lineax's ``lx.CG`` 0.1.1 (its scaled problem: b / c, the unknown in the unit
    ``UNIT |P b|``) step for step, its stall test aside: on the hex8 cantilever preconditioned by Jacobi (a solve that
    does not stall), its solution equals that of ``lx.CG`` on the same scaled problem to the bit (measured: equal, 56
    iterations each), and also under ``jax.vmap`` over two right-hand sides. On the CPU: two programs on the GPU may
    contract their products differently."""
    _, structure, f = beam
    K = structure.stiffness()
    A, solver = jacobi_cg(K, 1e-10, 10 * K.n)

    def lineax_cg(b):
        guess = solver.preconditioner.mv(b)
        bound = jnp.maximum(1e-10 * jnp.max(jnp.abs(b)), static.FLOOR * jnp.max(solver.magnitude.mv(jnp.abs(guess))))
        c = bound / 1e-10
        unit = static.UNIT * jnp.max(jnp.abs(guess)) / c
        P = lx.FunctionLinearOperator(lambda r: solver.preconditioner.mv(r) / unit,
                                      jax.ShapeDtypeStruct(b.shape, b.dtype), tags=static._SPD)
        cg = lx.CG(rtol=1e-10, atol=1e-10, max_steps=10 * K.n)
        operator, nsd = cg.init(A, {})
        w, _, stats = cg.compute((operator * unit, nsd), b / c, {"preconditioner": P})
        return w * (unit * c), stats["num_steps"]

    def ours(b):
        solution = lx.linear_solve(A, b, solver, throw=False)
        return solution.value, solution.stats["num_steps"]

    b = jnp.stack([f, 0.5 * f + 1e-3 * jnp.sin(jnp.arange(K.n))])
    for run in (lambda g: jax.jit(g)(b[0]), lambda g: jax.jit(jax.vmap(g))(b)):
        (z, steps), (reference, reference_steps) = run(ours), run(lineax_cg)
        np.testing.assert_array_equal(steps, reference_steps)
        np.testing.assert_array_equal(z, reference)


def test_auto_takes_the_factorization_on_the_cpu_and_writes_its_settings(caplog, beam):
    """The settings at INFO in a line, the device last (decision ``2026-11-28-device-choice.md``; the platform
    itself: ``test_devices.py``), and in full at DEBUG (task MD7)."""
    _, structure, f = beam
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu), caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        dj.analysis.static_analysis(structure)
    assert [(r.levelname, r.getMessage()) for r in caplog.records if r.name == STATIC] == [
        ("INFO", "static analysis: 1 increment, Newton, tol 1e-10, at most 50 iterations, SuperLU on cpu"),
        ("DEBUG", "static analysis: 216 free dofs, Newton with exact solves by factorization (superlu, default), "
                  "tol 1e-10, at most 50 steps, on cpu")]


@pytest.mark.gpu
def test_on_the_gpu_auto_takes_jacobi_and_agrees_with_the_cpu(caplog, beam):
    """With ``jax.default_device`` on the GPU, ``auto`` takes the pure-JAX Jacobi path, and the equilibrium
    and its gradient equal those of the factorization on the CPU to 1e-8; a backend is then refused."""
    mesh, structure, f = beam
    tip = mesh.node_sets["x1"][0]

    def deflection(E, **settings):
        return dj.analysis.static_analysis(structure, {"steel.E": E}, **settings).displacement[tip, 2]

    with jax.default_device(jax.devices("cpu")[0]):
        u_cpu, g_cpu = jax.value_and_grad(deflection)(STEEL["E"], preconditioner="factorization")
    with jax.default_device(jax.devices("gpu")[0]), caplog.at_level(logging.INFO, logger="dyna_jax"):
        u_gpu, g_gpu = jax.value_and_grad(deflection)(STEEL["E"])
    assert [r.getMessage() for r in caplog.records if r.name == STATIC][-1].endswith("Jacobi on gpu")
    with jax.default_device(jax.devices("gpu")[0]), pytest.raises(ValueError, match="'auto' takes 'jacobi'"):
        dj.analysis.static_analysis(structure, backend="superlu")
    assert next(iter(u_gpu.devices())).platform == "gpu"
    np.testing.assert_allclose(float(u_gpu), float(u_cpu), rtol=1e-8)
    np.testing.assert_allclose(float(g_gpu), float(g_cpu), rtol=1e-8)



@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cudss", "superlu"])
def test_the_exact_solves_on_the_gpu_equal_the_cpu(beam, backend):
    """``preconditioner="factorization"`` on the GPU takes the exact solves too (task P11): cuDSS on the card, or with
    ``backend="superlu"`` SuperLU's factors on the host; the tip deflection and its gradient in E per cell equal those
    of the CPU (SuperLU, its buffer callbacks) within 1e-11 of their largest value (measured 1.9e-13 with cuDSS,
    3.7e-13 with SuperLU: two factorizations, their round-off), in 2 Newton steps, the results on the GPU. On the GPU
    a backend of the host keeps ``jax.pure_callback`` (the custom call ``xla_ffi_python_gpu_callback`` of the lowered
    program, never the buffer callback of the CPU, whose pointers would be the card's)."""
    from devices import run_on

    if backend not in dj.linalg.backend_names():
        pytest.skip(f"{backend} is not installed")
    mesh, structure, f = beam
    tip = mesh.node_sets["x1"]

    def deflection(E, backend=None):
        result = dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner="factorization",
                                             backend=backend)
        return jnp.sum(result.displacement[tip, 2]), result.iterations

    E = jnp.full(structure.n_cells, STEEL["E"])
    on_cpu = run_on("cpu", jax.value_and_grad(deflection, has_aux=True), E)
    on_gpu = run_on("gpu", jax.value_and_grad(partial(deflection, backend=backend), has_aux=True), E)
    (u, steps), grad = on_gpu.result
    (u0, _), grad0 = on_cpu.result
    assert next(iter(grad.devices())).platform == "gpu" and int(steps) == 2
    gap = max(abs(float(u) / float(u0) - 1.0), relative(np.asarray(grad), np.asarray(grad0)))   # their devices differ
    print(f"{backend}: {gap:.1e}; cpu first {on_cpu.first_s:.2f} s warm {on_cpu.warm_s:.4f} s, gpu first "
          f"{on_gpu.first_s:.2f} s warm {on_gpu.warm_s:.4f} s")
    assert gap <= 1e-11
    if backend == "superlu":
        with jax.default_device(jax.devices("gpu")[0]):
            text = jax.jit(partial(deflection, backend="superlu")).lower(jax.device_put(E, jax.devices("gpu")[0]))
            text = text.as_text()
        assert "xla_ffi_python_gpu_callback" in text and "xla_buffer_python" not in text
