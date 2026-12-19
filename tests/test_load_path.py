"""The load path of `analysis.static_analysis`: its positional ``path``, named values with a leading axis of
increments, solved by a ``lax.scan`` that carries the equilibrium and the contact state from an increment to the next,
K and its factorization built once outside it.

The references are independent of the path: the direct solve ``factorize(K).solve(f)`` at the values of each
increment, the exact uniaxial bar, the analysis without path at the values of each increment (the frictionless
penalty has no history: its equilibrium is unique), the recursion of a hook with a history solved densely by NumPy,
finite differences.
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import static
from dyna_jax.model import Mesh
from dyna_jax.model import contact as model_contact
from helpers import STEEL, clamped_beam

#: on the CPU also with DYNA_JAX_GPU=1 (conftest): the checks to 1e-12 assume the factorization of K
pytestmark = pytest.mark.usefixtures("on_the_cpu")
STATIC = "dyna_jax.analysis.static"
E, NU, C, DELTA = 1000.0, 0.3, 100.0, 4e-3
#: a loading, an unloading to zero (the unit of the displacements stays that of the path), a reversal
LAMBDA = np.array([0.25, 0.5, 1.0, 0.0, -0.5])
L, A = 2.0, 0.1


@pytest.fixture(scope="module")
def beam():
    """The hex8 cantilever of the helpers under its tip force "tip.z" (a total force, -1000 N declared)."""
    return clamped_beam()


@pytest.fixture(scope="module")
def arch():
    """A block [0, 0.5] x [0, 0.4] of 12 x 6 quad4 in plane strain, graded towards x = 0 (a symmetry line), its bottom
    bent to the circle of radius 1 tangent there to the rigid line y = 0 ("floor"); its top pressed by "press.y"
    (-DELTA declared), its bottom the slave of the contact "touch": (mesh, structure)."""
    flat = rectangle(12, 6, 0.5, 0.4)
    x, y = 0.5 * (flat.nodes[:, 0] / 0.5) ** 2, flat.nodes[:, 1]
    mesh = Mesh(np.c_[x, y + (1.0 - y / 0.4) * (1.0 - np.sqrt(1.0 - x ** 2))], flat.cells, flat.node_sets)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("symmetry", nodes="x0", x=0.0)
    setup.displacement("press", nodes="y1", y=-DELTA)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", penalty=C)
    return mesh, setup.build()


def increments(n, start=0.1):
    return np.linspace(start, 1.0, n)


# ----------------------------------------------------------------------------------------------- linear paths
def test_a_linear_path_is_the_direct_solve_at_each_increment(beam, caplog):
    """Without contact, each increment is factorize(K).solve(f) at its values to 1e-12 of the largest displacement
    (a loading, an unloading to zero, a reversal), in 2 Newton steps (the predictor from the previous increment is
    exact), 3 for the unloading to zero (its forces are the round-off of its predictor: one more step cancels
    them); the reactions balance the load of each increment; with E given beside the path, the displacements are
    those of the declared E times E / E'. One increment is the analysis without path. The result keeps the path
    given (float64), and the analysis says it at INFO level."""
    mesh, structure = beam
    factors = dj.linalg.factorize(structure.stiffness())
    loads = -1000.0 * LAMBDA
    with caplog.at_level(logging.INFO, logger=STATIC):
        history = dj.analysis.static_analysis(structure, None, {"tip.z": loads})
    assert "static analysis: 5 increments, " in caplog.text
    n, d = mesh.n_nodes, 3
    assert history.displacement.shape == history.reactions.shape == (5, n, d)
    assert history.contact is None and history.values == {}
    assert list(history.path) == ["tip.z"] and history.path["tip.z"].dtype == jnp.float64
    np.testing.assert_array_equal(history.path["tip.z"], loads)
    direct = np.stack([structure.dofmap.expand(factors.solve(structure.load({"tip.z": load}))) for load in loads])
    scale = np.abs(direct).max()
    np.testing.assert_allclose(history.displacement, direct, rtol=0, atol=1e-12 * scale)
    np.testing.assert_array_equal(history.iterations, [2, 2, 2, 3, 2])
    np.testing.assert_allclose(np.asarray(history.reactions[..., 2]).sum(axis=1), -loads, rtol=0, atol=1e-9 * 1000.0)

    stiffer = dj.analysis.static_analysis(structure, {"steel.E": 3.0 * STEEL["E"]}, {"tip.z": loads})
    np.testing.assert_allclose(stiffer.displacement, direct / 3.0, rtol=0, atol=1e-12 * scale)
    assert stiffer.values["steel.E"] == 3.0 * STEEL["E"]

    one = dj.analysis.static_analysis(structure, None, {"tip.z": loads[2:3]})        # the declared load
    plain = dj.analysis.static_analysis(structure)
    assert plain.path == {} and plain.displacement.shape == (n, d)
    np.testing.assert_allclose(one.displacement[0], plain.displacement, rtol=0, atol=1e-14 * scale)
    assert int(one.iterations[0]) == int(plain.iterations) == 2


def test_an_increment_far_below_the_previous_ones_keeps_its_accuracy(beam, arch):
    """The residual test of an increment is relative to its own forces (its loads: the smaller of its residual at
    rest and at its start; the internal forces of its predictor), not to the out-of-balance of the previous
    equilibrium alone: after the full load, an increment at 1e-8
    of it equals the direct solve to 1e-10 of its own displacements, with Jacobi too (whose CG stops at its
    tolerance), and on the arch, whose pairs open, an increment at 1e-6 the analysis without path to 1e-10."""
    mesh, structure = beam
    factors = dj.linalg.factorize(structure.stiffness())
    small = structure.dofmap.expand(factors.solve(structure.load({"tip.z": -1e-5})))
    for kind in ("factorization", "jacobi"):
        history = dj.analysis.static_analysis(structure, None, {"tip.z": [-1000.0, -1e-5]}, preconditioner=kind)
        np.testing.assert_allclose(history.displacement[1], small, rtol=0, atol=1e-10 * np.abs(small).max())
    mesh, structure = arch
    history = dj.analysis.static_analysis(structure, None, {"press.y": -DELTA * np.array([1.0, 1e-6])})
    alone = dj.analysis.static_analysis(structure, {"press.y": -DELTA * 1e-6})
    assert np.sum(np.asarray(history.contact.gap[0]) < 0) > np.sum(np.asarray(alone.contact.gap) < 0)
    for name in ("displacement", "reactions"):
        ref = np.asarray(getattr(alone, name))
        np.testing.assert_allclose(getattr(history, name)[1], ref, rtol=0, atol=1e-10 * np.abs(ref).max())


def test_a_gravity_grows_along_the_path_by_rho_or_by_g():
    """rho enters the gravity alone (and M, not K): a path may hold it. On the cantilever under its own weight, a
    path of rho and a path of g give the same displacements, those of the direct solve at each increment, to
    1e-12 (rho >= 0: the factors of LAMBDA but the reversal)."""
    mesh = box(6, 2, 3, 0.6, 0.1, 0.15)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.gravity("weight", z=-9.81)
    structure = setup.build()
    factors = dj.linalg.factorize(structure.stiffness())
    factor = LAMBDA[LAMBDA >= 0]
    by_rho = dj.analysis.static_analysis(structure, None, {"steel.rho": STEEL["rho"] * factor})
    by_g = dj.analysis.static_analysis(structure, None, {"weight.z": -9.81 * factor})
    direct = np.stack([structure.dofmap.expand(factors.solve(structure.load({"weight.z": -9.81 * scale})))
                       for scale in factor])
    scale = np.abs(direct).max()
    np.testing.assert_allclose(by_rho.displacement, direct, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(by_g.displacement, direct, rtol=0, atol=1e-12 * scale)


def test_a_path_of_imposed_fields_stretches_the_bar_exactly():
    """A hex8 bar on rollers stretched by u_x imposed on x = L, given on the path as one value per node at each
    increment [n, n_nodes] (the nodes outside the displacement's region ignored): the reaction E A^2 delta / L of
    each increment, to 1e-10."""
    mesh = box(4, 1, 1, L, A, A)
    s, x0 = mesh.node_sets, mesh.node_sets["x0"]
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("face", nodes="x0", x=0.0)
    setup.displacement("edge_y", nodes=np.intersect1d(x0, s["y0"]), y=0.0)
    setup.displacement("edge_z", nodes=np.intersect1d(x0, s["z0"]), z=0.0)
    setup.displacement("stretch", nodes="x1", x=1e-3)
    structure = setup.build()
    deltas = 1e-3 * np.array([0.5, 1.0, -2.0])
    fields = deltas[:, None] * np.ones(mesh.n_nodes)
    history = dj.analysis.static_analysis(structure, None, {"stretch.x": fields})
    reactions = np.asarray(history.reactions[:, s["x1"], 0]).sum(axis=1)
    np.testing.assert_allclose(reactions, STEEL["E"] * A * A * deltas / L, rtol=1e-10)


# ------------------------------------------------------------------------------------------------- with contact
def test_a_contact_path_is_the_analysis_of_each_increment(arch):
    """The frictionless penalty has no history: each increment of a path that presses the arch while the floor rises
    and falls (its point, a vector at each increment: an approach 4e-3 sin(pi t) + 5e-5) is the analysis without path
    at its values, to 1e-10 (displacements, reactions, gaps, pressures, contact forces), with the same closed pairs,
    which close then open."""
    mesh, structure = arch
    t = increments(10)
    point = np.stack([0.0 * t, 4e-3 * np.sin(np.pi * t) - DELTA * t + 5e-5], 1)
    history = dj.analysis.static_analysis(structure, None, {"press.y": -DELTA * t, "floor.point": point})
    closed = []
    for k in range(t.size):
        alone = dj.analysis.static_analysis(structure, {"press.y": -DELTA * t[k], "floor.point": point[k]})
        for name in ("displacement", "reactions"):
            ref = np.asarray(getattr(alone, name))
            np.testing.assert_allclose(getattr(history, name)[k], ref, rtol=0, atol=1e-10 * np.abs(ref).max())
        for name in ("gap", "pressure", "force"):
            ref = np.asarray(getattr(alone.contact, name))
            np.testing.assert_allclose(getattr(history.contact, name)[k], ref, rtol=0, atol=1e-10 * np.abs(ref).max())
        np.testing.assert_allclose(history.contact.energy[k], alone.contact.energy, rtol=1e-9)
        np.testing.assert_array_equal(history.contact.gap[k] < 0, alone.contact.gap < 0)
        closed.append(int(np.sum(np.asarray(alone.contact.gap) < 0)))
    assert min(closed) >= 1 and len(set(closed)) > 2 and np.any(np.diff(closed) < 0)     # pairs close and open
    assert history.contact.gap.shape == (t.size, structure.contact_nodes.size)


# ------------------------------------------------------------------------------------- a hook with a history
#: linear springs under the bottom face of the beam (x > 0.3), on its z dof, anchored at a state that creeps towards
#: the displacement at the end of each increment: a history that only the state carries
_MESH, _ = clamped_beam()
CREEP = np.intersect1d(_MESH.node_sets["z0"], np.flatnonzero(_MESH.nodes[:, 0] > 0.3))
KAPPA, ALPHA = 2e8, 0.5


def creep_forces(structure, values, u, state):
    """The forces of the springs on the nodes: -kappa (u_z - s), s the anchors of the state."""
    return jnp.zeros_like(u).at[CREEP, 2].set(-KAPPA * (u[CREEP, 2] - state))


def creep_update(structure, values, u, state):
    """The anchors at the end of the increment: s + alpha (u_z - s)."""
    return state + ALPHA * (u[CREEP, 2] - state)


CREEP_HOOK = model_contact._Hook(rest=lambda structure, values: jnp.zeros(CREEP.size), forces=creep_forces,
                                 update=creep_update, bound=lambda structure, values, z, state: jnp.zeros_like(z).at[
                                     CREEP, 2].set(KAPPA * z[CREEP, 2]), energy=None)


@pytest.mark.slow
def test_the_state_of_a_hook_goes_from_an_increment_to_the_next(beam):
    """A hook with a history (`model.contact._Hook`: springs whose anchors creep towards the displacement) along a
    path: each increment equals the recursion (K + D) u_k = f_k + D s_k, s_k+1 = s_k + alpha (u_k - s_k) solved
    densely by NumPy, to 1e-10; the derivatives of the tip deflections in E (a value) and in the scale of the loads
    (the path) equal central differences to 1e-6: the state is in the arguments of the root find, so the implicit
    adjoint differentiates the history."""
    mesh, structure = beam
    loads = -1000.0 * LAMBDA
    tip = mesh.node_sets["x1"]

    def solve(E, scale):
        params = {**structure.values, "steel.E": E}
        path = {"tip.z": scale * jnp.asarray(loads)}
        return static._equilibrium(structure, params, path, kind="factorization", tol=1e-10, max_steps=50,
                                   backend=None, hook=CREEP_HOOK)

    history = solve(STEEL["E"], 1.0)
    dofmap = structure.dofmap
    K = np.asarray(structure.stiffness().todense())
    on = np.zeros((mesh.n_nodes, 3))
    on[CREEP, 2] = 1.0
    springs = np.asarray(dofmap.restrict(jnp.asarray(on))) * KAPPA
    s = np.zeros(CREEP.size)
    for k, load in enumerate(loads):
        anchors = np.zeros((mesh.n_nodes, 3))
        anchors[CREEP, 2] = KAPPA * s
        f = np.asarray(structure.load({"tip.z": load})) + np.asarray(dofmap.restrict(jnp.asarray(anchors)))
        u = np.asarray(dofmap.expand(jnp.asarray(np.linalg.solve(K + np.diag(springs), f))))
        np.testing.assert_allclose(history.displacement[k], u, rtol=0, atol=1e-10 * np.abs(u).max())
        s = s + ALPHA * (u[CREEP, 2] - s)
    assert np.abs(s).max() > 0.1 * np.abs(np.asarray(history.displacement[..., 2])).max()   # the history matters

    def deflection(p):
        out = solve(p[0], p[1]).displacement[:, tip, 2]
        return jnp.sum(jnp.arange(1.0, loads.size + 1)[:, None] * out)

    p = jnp.array([STEEL["E"], 1.0])
    gradient = jax.grad(deflection)(p)
    for k, step in enumerate((1e-4 * STEEL["E"], 1e-4)):
        e = jnp.zeros(2).at[k].set(step)
        fd = (deflection(p + e) - deflection(p - e)) / (2 * step)
        np.testing.assert_allclose(gradient[k], fd, rtol=1e-6)
    np.testing.assert_allclose(jax.jacfwd(deflection)(p), gradient, rtol=1e-10)


# ----------------------------------------------------------------------------------------- vmap and jit
@pytest.mark.slow
def test_vmap_on_one_path_equals_the_loop_and_compiles_once(arch, caplog):
    """``jax.vmap(static_analysis, in_axes=(None, 0, None))``: cases of E on one path, equal to the loop to 1e-12;
    the result has a leading axis of cases, then of increments (the path given broadcast over the cases, as the
    values); new values and a new path of the same shapes compile nothing again (counted by ``jax.log_compiles``),
    a new number of cases compiles once; under the caller's ``jit``, nothing is traced again. Paths mapped
    (``in_axes=(None, None, 0)``) equal each path alone."""
    mesh, structure = arch
    t = increments(6)
    over = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0, None))
    moduli = jnp.array([800.0, 1000.0, 1300.0])
    swept = over(structure, {"polymer.E": moduli}, {"press.y": -DELTA * t})
    assert swept.displacement.shape == (3, t.size, mesh.n_nodes, 2)
    assert swept.path["press.y"].shape == (3, t.size) and swept.iterations.shape == (3, t.size)
    for case, modulus in enumerate(moduli):
        alone = dj.analysis.static_analysis(structure, {"polymer.E": modulus}, {"press.y": -DELTA * t})
        np.testing.assert_allclose(swept.reactions[case], alone.reactions, rtol=0,
                                   atol=1e-12 * np.abs(np.asarray(alone.reactions)).max())

    def compiled(values, path):
        caplog.clear()
        with jax.log_compiles(), caplog.at_level(logging.DEBUG, logger="jax"):
            over(structure, values, path)
        return sum("Compiling jit(_equilibrium)" in record.getMessage() for record in caplog.records)

    assert compiled({"polymer.E": 1.1 * moduli}, {"press.y": -0.5 * DELTA * t}) == 0
    assert compiled({"polymer.E": moduli[:2]}, {"press.y": -DELTA * t}) == 1          # two cases: compiled once

    traces = []

    @jax.jit
    def jitted(model, values, path):
        traces.append(1)
        return over(model, values, path).reactions

    jitted(structure, {"polymer.E": moduli}, {"press.y": -DELTA * t})
    jitted(structure, {"polymer.E": 0.9 * moduli}, {"press.y": -0.7 * DELTA * t})
    assert len(traces) == 1

    paths = {"press.y": -DELTA * np.stack([t, 0.5 * t])}
    mapped = jax.vmap(dj.analysis.static_analysis, in_axes=(None, None, 0))(structure, None, paths)
    for case in range(2):
        alone = dj.analysis.static_analysis(structure, None, {"press.y": paths["press.y"][case]})
        np.testing.assert_allclose(mapped.displacement[case], alone.displacement, rtol=0,
                                   atol=1e-12 * np.abs(np.asarray(alone.displacement)).max())


# ------------------------------------------------------------------------------------------- the derivatives
@pytest.mark.slow
def test_derivatives_through_the_path_equal_finite_differences(arch):
    """A weighted sum of the reactions of the increments, in E and nu (values) and in the scale of the approach and
    the lift of the floor (on the path): grad equals central differences whose two ends keep the closed pairs of the
    point to 1e-6, jacfwd = jacrev to 1e-10; the second derivative in nu, reverse over reverse, equals forward over
    reverse to 1e-10 and the differences of the gradient to 1e-5."""
    mesh, structure = arch
    t = increments(6)
    weights = jnp.arange(1.0, t.size + 1)
    top = mesh.node_sets["y1"]

    def solve(p):
        point = jnp.stack([0.0 * t, p[3] * t], 1)
        return dj.analysis.static_analysis(structure, {"polymer.E": p[0], "polymer.nu": p[1]},
                                           {"press.y": -p[2] * t, "floor.point": point})

    def force(p):
        return jnp.sum(weights * jnp.sum(solve(p).reactions[:, top, 1], axis=1))

    p = jnp.array([E, NU, DELTA, 5e-4])
    gradient = jax.grad(force)(p)
    closed = lambda q: np.asarray(solve(q).contact.gap) < 0
    for k, step in enumerate((1e-3 * E, 1e-5, 1e-5 * DELTA, 1e-5 * 5e-4)):
        e = jnp.zeros(4).at[k].set(step)
        np.testing.assert_array_equal(closed(p + e), closed(p - e))
        fd = (force(p + e) - force(p - e)) / (2 * step)
        np.testing.assert_allclose(gradient[k], fd, rtol=1e-6)
    np.testing.assert_allclose(jax.jacfwd(force)(p), gradient, rtol=1e-10)

    in_nu = lambda nu: force(p.at[1].set(nu))
    slope = jax.grad(in_nu)
    second = jax.grad(slope)(NU)
    np.testing.assert_allclose(jax.jacfwd(slope)(NU), second, rtol=1e-10)
    np.testing.assert_allclose(second, (slope(NU + 1e-5) - slope(NU - 1e-5)) / 2e-5, rtol=1e-5)


# ------------------------------------------------------------------------------------- outside the scan
@pytest.mark.slow
def test_the_store_of_factorizations_does_not_grow_with_the_increments(arch):
    """K and its factorization are built outside the ``scan``: one factorization per analysis, for 3 increments as
    for 30, its gradient included (the adjoint reuses it); one for a vmap over the loads of one path (K shared);
    none with Jacobi. The memory of the reverse mode (XLA's temporary buffers of the compiled gradient) grows by less
    than 4 float64 per free dof and increment (the increment is rematerialized: its carry alone is kept)."""
    mesh, structure = arch
    store = dj.linalg.STORE

    def made(run):
        before = store.created
        jax.block_until_ready(run())
        return store.created - before

    analysis = dj.analysis.static_analysis
    for n in (3, 30):
        assert made(lambda: analysis(structure, None, {"press.y": -DELTA * increments(n)})) == 1
    reaction = lambda scale: jnp.sum(analysis(structure, None, {"press.y": -scale * DELTA * increments(8)})
                                     .reactions[:, mesh.node_sets["y1"], 1])
    assert made(lambda: jax.grad(reaction)(1.0)) == 1
    over = jax.vmap(analysis, in_axes=(None, 0, None))
    assert made(lambda: over(structure, {"floor.point": jnp.array([[0.0, 0.0], [0.0, 1e-4]])},
                             {"press.y": -DELTA * increments(5)})) == 1
    assert made(lambda: analysis(structure, None, {"press.y": -DELTA * increments(5)}, preconditioner="jacobi")) == 0

    def temporary(n):
        def total(nu):
            history = analysis(structure, {"polymer.nu": nu}, {"press.y": -DELTA * increments(n)})
            return jnp.sum(history.reactions[:, mesh.node_sets["y1"], 1])
        return jax.jit(jax.grad(total)).lower(NU).compile().memory_analysis().temp_size_in_bytes

    growth = (temporary(40) - temporary(10)) / 30 / structure.dofmap.n_free
    assert growth < 4 * 8


def test_jacobi_on_a_path_equals_the_factorization(arch):
    """The pure-JAX path (Jacobi-preconditioned CG) along a contact path: the displacements of the factorized one to
    1e-8."""
    mesh, structure = arch
    path = {"press.y": -DELTA * increments(4)}
    by_f = dj.analysis.static_analysis(structure, None, path, preconditioner="factorization")
    by_j = dj.analysis.static_analysis(structure, None, path, preconditioner="jacobi")
    np.testing.assert_allclose(by_j.displacement, by_f.displacement, rtol=0,
                               atol=1e-8 * np.abs(np.asarray(by_f.displacement)).max())


# ------------------------------------------------------------------------------------------------ the checks
@pytest.mark.parametrize("values, path, error, match", [
    (None, {"polymer.E": [1.0, 2.0]}, ValueError, r"'polymer.E' cannot be on the path: a value of the material "
                                                  r"'polymer' enters K.*give it in values"),
    (None, {"bodies.thickness": [1.0, 2.0]}, ValueError, r"a value of the elements 'bodies' enters K"),
    ({"press.y": -1e-3}, {"press.y": [-1e-3, -2e-3]}, ValueError, r"given in values and on the path: give it once"),
    (None, {"press.y": [-1e-3, -2e-3], "floor.point": [[0.0, 0.0]]}, ValueError, r"different numbers of increments"),
    (None, {"press.y": -1e-3}, ValueError, r"'press.y' of the path is, at each increment, a number or one value "
                                           r"per node \[\d+\]: an array \[n_increments\] or \[n_increments, \d+\], "
                                           r"got shape \[\]"),
    (None, {"floor.point": [0.0, 0.0]}, ValueError, r"a vector \[2\]: an array \[n_increments, 2\], got shape \[2\]"),
    (None, {"press.y": np.zeros((0,))}, ValueError, r"got shape \[0\]"),
    (None, {"press.y": [-1e-3, np.nan]}, ValueError, r"'press.y' of the path at increment 1 has values that are not "
                                                     r"finite"),
    (None, {"touch.penalty": [10.0, 5.0, -1.0]}, ValueError, r"'touch.penalty' of the path at increment 2 is "
                                                             r"positive, got -1"),
    (None, {"floor.normal": [[0.0, 1.0], [0.0, 0.0]]}, ValueError, r"at increment 1 is a nonzero vector"),
    (None, {"press.z": [1.0]}, ValueError, r"'press.z' is no named value of this structure.*press.y"),
    (None, {}, ValueError, r"the path is empty"),
    (None, [("press.y", [1.0])], TypeError, r"path is a dict"),
])
def test_the_path_is_checked(arch, values, path, error, match):
    """A path is checked before any computation: its keys (known, not those of K, not given twice), its leading
    axis (the same for every key, at least one increment) and each slice as a value is (its shape, finite, the rules
    of the declaration)."""
    mesh, structure = arch
    with pytest.raises(error, match=match):
        dj.analysis.static_analysis(structure, values, path)


def test_a_traced_path_is_not_checked_but_its_shapes_are(arch):
    """Under jit the slices are not checked (traced), their shapes are."""
    mesh, structure = arch
    run = jax.jit(lambda model, path: dj.analysis.static_analysis(model, None, path).iterations)
    assert run(structure, {"press.y": -DELTA * jnp.ones(2)}).shape == (2,)
    with pytest.raises(ValueError, match="got shape"):
        run(structure, {"press.y": -DELTA})


def test_the_scene_of_a_result_with_a_path(arch):
    """The scene of the increments of a path (step V): a step per increment, its imposed displacements those of the
    path; one increment taken out of it is refused with what to draw instead (`tests/test_contact_view.py`: the scene
    of a path in full)."""
    mesh, structure = arch
    history = dj.analysis.static_analysis(structure, None, {"press.y": -DELTA * increments(2)})
    scene = dj.view.scene(structure, history)
    assert scene.meta["steps"]["kind"] == "increment" and scene.steps.tolist() == [1.0, 2.0]
    np.testing.assert_array_equal(scene.fields["displacement"].values, np.asarray(history.displacement))
    one = jax.tree_util.tree_map(lambda a: a[1], history)
    with pytest.raises(ValueError, match=r"one increment taken out of a load path \(result.path holds its slice"):
        dj.view.scene(structure, one)
