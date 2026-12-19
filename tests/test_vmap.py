"""Independent model cases through the canonical API: jit(vmap), gradients and shared factors."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from dyna_jax.linalg import eigen
from helpers import STEEL, directional_fd


@pytest.fixture(scope="module")
def model():
    """A hex8 + tet4 cantilever of steel clamped on x = 0, a total force of 1 kN along -z on x = L (its load)."""
    mesh = box(2, 1, 1, 0.3, 0.05, 0.08, tet_from_x=0.15)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1e3, total=True)
    structure = setup.build()
    load = structure.load()
    tip = structure.dofmap.free_dofs(mesh.node_sets["x1"][:1], "z")[0]
    return mesh, structure, load, tip


def test_material_fields_assembly_static_and_gradients(model):
    _, structure, load, _ = model
    fields = STEEL["E"] * jnp.array([0.8, 1.0, 1.2])[:, None] * jnp.linspace(0.9, 1.1, structure.n_cells)

    def one(field):
        values = {"steel.E": field}
        K, M = structure.stiffness(values), structure.mass(values)
        u = dj.linalg.factorize(K).solve(load)
        return K.todense(), M.todense(), u

    stiffness, mass, displacement = jax.jit(jax.vmap(one))(fields)
    expected = np.linalg.solve(np.asarray(stiffness), np.broadcast_to(np.asarray(load), displacement.shape)[..., None])
    np.testing.assert_allclose(displacement, expected[..., 0], rtol=2e-10, atol=1e-12)
    np.testing.assert_allclose(mass, np.broadcast_to(mass[0], mass.shape), rtol=1e-13)

    def compliance(field):
        K = structure.stiffness({"steel.E": field})
        return jnp.vdot(load, dj.linalg.factorize(K).solve(load))

    batch = jax.jit(jax.vmap(compliance))
    gradients = jax.jit(jax.vmap(jax.grad(compliance)))(fields)
    np.testing.assert_allclose(jnp.sum(gradients * fields, axis=1), -batch(fields), rtol=2e-10)
    direction = jnp.broadcast_to(jnp.linspace(0.5e9, 1.5e9, structure.n_cells), fields.shape)
    np.testing.assert_allclose(jnp.sum(gradients * direction, axis=1),
                               directional_fd(batch, fields, direction, 1e-3), rtol=3e-6)


def test_batched_matrix_and_multiple_right_hand_sides(model):
    _, structure, _, _ = model
    K = structure.stiffness()
    scales = jnp.array([0.8, 1.0, 1.3])
    rhs = jnp.asarray(np.random.default_rng(0).standard_normal((3, K.n, 2)))
    before = dj.linalg.STORE.created
    solutions = jax.jit(jax.vmap(lambda scale, b: dj.linalg.factorize(scale * K).solve(b)))(scales, rhs)
    solutions.block_until_ready()
    assert dj.linalg.STORE.created - before == len(scales)
    expected = np.linalg.solve(np.asarray(scales)[:, None, None] * np.asarray(K.todense()), rhs)
    np.testing.assert_allclose(solutions, expected, rtol=2e-10, atol=1e-14)


def test_force_fields_over_the_nodes_and_forces_can_both_be_mapped():
    """The regions are static (a vmap over the nodes of a region has no equivalent): the loaded nodes vary from case
    to case through a force given one value per node [n_nodes] (zero outside the nodes of the case), the force split
    over them by that field; the load of each case, and its Jacobian in the force (each component goes whole to the
    free dofs). A total force (``total=True``) is split equally over its nodes in every case of a vmap over its
    value."""
    mesh = dj.model.Mesh(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]), {"tet4": np.array([[0, 1, 2, 3]])})
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes=[0], x=0.0, y=0.0, z=0.0)
    setup.force("push", nodes=[1, 2, 3], x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    nodes = jnp.array([[1, 2], [2, 3], [1, 3]])
    forces = jnp.array([[1.0, 2.0, -3.0], [2.0, -1.0, 4.0], [-1.0, 3.0, 2.0]])
    shares = jax.vmap(lambda ids: jnp.zeros(mesh.n_nodes).at[ids].set(1.0 / ids.size))(nodes)  # [cases, n_nodes]

    def one(share, force):
        return structure.load({f"push.{c}": share * force[i] for i, c in enumerate("xyz")})

    loads = jax.jit(jax.vmap(one))(shares, forces)
    expected = np.zeros((3, 4, 3))
    for i, (node_ids, force) in enumerate(zip(np.asarray(nodes), np.asarray(forces))):
        expected[i, node_ids] = force / len(node_ids)
    np.testing.assert_allclose(structure.dofmap.expand(loads), expected)
    jacobians = jax.jit(jax.vmap(jax.jacrev(one, argnums=1)))(shares, forces)
    np.testing.assert_allclose(jacobians.sum(axis=1), np.ones((3, 3)))
    setup.force("push", nodes=[1, 2, 3], x=0.0, y=0.0, z=0.0, total=True)         # declared again: a total force
    split = setup.build()
    totals = jax.jit(jax.vmap(lambda force: split.load(dict(zip(("push.x", "push.y", "push.z"), force)))))(forces)
    expected = np.zeros((3, 4, 3))
    expected[:, 1:] = np.asarray(forces)[:, None, :] / 3.0
    np.testing.assert_allclose(split.dofmap.expand(totals), expected)


@pytest.mark.parametrize("shared", ["K", "M", None])
def test_modal_batch_uses_one_host_transfer(model, monkeypatch, shared):
    _, structure, _, _ = model
    K, M = structure.stiffness(), structure.mass()
    original, calls = eigen._eigsh_host, []

    def record(*args):
        calls.append(np.broadcast_shapes(np.shape(args[-2])[:-1], np.shape(args[-1])[:-1]))
        return original(*args)

    monkeypatch.setattr(eigen, "_eigsh_host", record)
    ks = 1.0 if shared == "K" else jnp.array([0.8, 1.0, 1.2])
    ms = 1.0 if shared == "M" else jnp.array([0.9, 1.0, 1.1])
    axes = (None if shared == "K" else 0, None if shared == "M" else 0)
    one = lambda k, m: dj.analysis.modal_analysis(k * K, m * M, 3)
    result = jax.jit(jax.vmap(one, in_axes=axes))(ks, ms)
    jax.block_until_ready(result)
    assert calls == [(3,)]
    reference = scipy.linalg.eigh(K.todense(), M.todense(), eigvals_only=True)[:3]
    np.testing.assert_allclose(result.eigenvalues, np.asarray(ks / ms)[..., None] * reference, rtol=2e-9)
    for phi, mass_scale in zip(result.modes, np.broadcast_to(ms, (3,))):
        np.testing.assert_allclose(phi.T @ (float(mass_scale) * M.todense()) @ phi, jnp.eye(3), atol=1e-11)


def test_nested_vmap_modal_parameter_grid(model):
    _, structure, _, _ = model
    K, M = structure.stiffness(), structure.mass()
    stiffness_scales, mass_scales = jnp.array([0.8, 1.2]), jnp.array([0.9, 1.0, 1.1])
    one = lambda k, m: dj.analysis.modal_analysis(k * K, m * M, 2)
    grid = jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, 0)), in_axes=(0, None)))
    result = grid(stiffness_scales, mass_scales)
    reference = scipy.linalg.eigh(K.todense(), M.todense(), eigvals_only=True)[:2]
    expected = (stiffness_scales[:, None] / mass_scales[None, :])[..., None] * reference
    np.testing.assert_allclose(result.eigenvalues, expected, rtol=2e-9)


def test_modal_batch_gradients_and_hessian_vector_products(model):
    _, structure, _, _ = model
    parameters = jnp.stack([jnp.linspace(0.9, 1.1, structure.n_cells), jnp.linspace(1.2, 1.0, structure.n_cells)])
    weights = jnp.asarray(np.random.default_rng(1).standard_normal((structure.dofmap.n_free, 2)))

    def objective(scales):
        values = {"steel.E": STEEL["E"] * scales}
        result = dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), 2)
        return 1e-3 * jnp.sum(result.frequencies) + jnp.sum(weights * result.modes)

    batch, gradients = jax.jit(jax.vmap(objective)), jax.jit(jax.vmap(jax.grad(objective)))
    direction = jnp.broadcast_to(jnp.linspace(0.1, 0.3, structure.n_cells), parameters.shape)
    np.testing.assert_allclose(jnp.sum(gradients(parameters) * direction, axis=1),
                               directional_fd(batch, parameters, direction, 1e-4), rtol=2e-6, atol=1e-8)
    hvp = jax.jit(lambda p, v: jax.jvp(gradients, (p,), (v,))[1])(parameters, direction)
    np.testing.assert_allclose(hvp, directional_fd(gradients, parameters, direction, 1e-4),
                               rtol=3e-5, atol=1e-7)


def test_vmap_geometry_changes_and_gradients(model):
    mesh, structure, load, tip = model
    nodes = jnp.asarray(mesh.nodes)

    def tip_displacement(length_scale):
        changed = structure.with_nodes(nodes * jnp.array([length_scale, 1.0, 1.0]))
        return dj.linalg.factorize(changed.stiffness()).solve(load)[tip]

    scales, direction = jnp.array([0.9, 1.0, 1.1]), jnp.array([0.2, 0.3, 0.4])
    batch = jax.jit(jax.vmap(tip_displacement))
    derivatives = jax.jit(jax.vmap(jax.grad(tip_displacement)))(scales)
    np.testing.assert_allclose(derivatives * direction, directional_fd(batch, scales, direction, 1e-4), rtol=2e-6)


@pytest.fixture(scope="module")
def damped():
    """The cantilever of `model` with Rayleigh's damping 5 M + 1e-6 K ("rayleigh"), and the node of its tip."""
    mesh = box(2, 1, 1, 0.3, 0.05, 0.08, tet_from_x=0.15)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1e3, total=True)
    setup.damping(mass=5.0, stiffness=1e-6)
    return setup.build(), int(mesh.node_sets["x1"][0])


def state_space(structure, values, load, start=None):
    """The matrix A [2n + 1, 2n + 1] of y' = A y, y = (u, v, 1) on the free dofs of ``structure`` at ``values`` (its
    damping 5 M + 1e-6 K, its constant load ``load``), and y0 from ``start`` = (u0, v0) (rest by default)."""
    K = np.asarray(structure.stiffness(values).todense())
    M = np.asarray(structure.mass(values).todense())
    n = K.shape[0]
    A = np.zeros((2 * n + 1, 2 * n + 1))
    A[:n, n:2 * n] = np.eye(n)
    A[n:2 * n, :n] = -np.linalg.solve(M, K)
    A[n:2 * n, n:2 * n] = -np.linalg.solve(M, 5.0 * M + 1e-6 * K)
    A[n:2 * n, -1] = np.linalg.solve(M, load)
    y0 = np.zeros(2 * n + 1)
    if start is not None:
        y0[:n], y0[n:2 * n] = start
    y0[-1] = 1.0
    return A, y0


def test_transient_batch_over_load_amplitudes_and_their_gradients(damped):
    """``jax.vmap`` of `analysis.transient_analysis` over three amplitudes (0.5, 1, 1.5) of the tip force and of the
    start (u0, v0 on every free dof), Tsit5 at rtol 1e-9 with the consistent mass, the damped cantilever over 4e-5 s
    (6 instants): its free dofs against the amplitude times the exponential of the state space (``scipy.linalg.expm``)
    to rtol 2e-7 and atol 1e-10 of the largest (measured 1.3e-11 of the largest); the gradient of a quadratic loss of
    the tip, quadratic in the amplitude, equals 2 loss / amplitude to 2e-6 (measured 2.2e-15). Before task TR1, the
    same case by ``integrators.Diffrax(K, M)`` on the sparse matrices, to the same tolerances."""
    structure, node = damped
    n = structure.dofmap.n_free
    u0, v0 = jnp.full(n, 1e-6), jnp.linspace(0.0, 0.01, n)
    times = jnp.linspace(0.0, 4e-5, 6)
    settings = dj.analysis.transient_settings(scheme="Tsit5", rtol=1e-9, atol=1e-13, mass="consistent")

    def history(amplitude):
        start = {"displacement": structure.dofmap.expand(amplitude * u0),
                 "velocity": structure.dofmap.expand(amplitude * v0)}
        return dj.analysis.transient_analysis(structure, {"tip.z": -1e3 * amplitude}, {"time": times}, start,
                                              settings=settings).displacement

    amplitudes = jnp.array([0.5, 1.0, 1.5])
    response = jax.vmap(jax.vmap(structure.dofmap.restrict))(jax.jit(jax.vmap(history))(amplitudes))
    A, y0 = state_space(structure, None, structure.load(), (u0, v0))
    reference = np.stack([(scipy.linalg.expm(float(t) * A) @ y0)[:n] for t in times])
    expected = np.asarray(amplitudes)[:, None, None] * reference
    print("amplitudes against expm:", np.abs(response - expected).max() / np.abs(expected).max())
    np.testing.assert_allclose(response, expected, rtol=2e-7, atol=1e-10 * np.abs(reference).max())

    def loss(amplitude):
        return jnp.sum((history(amplitude)[:, node, 2] * 1e6) ** 2)

    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(loss)))(amplitudes)
    print("gradients of the loss:", np.abs(gradients / (2.0 * values / amplitudes) - 1.0).max())
    np.testing.assert_allclose(gradients, 2.0 * values / amplitudes, rtol=2e-6)


def test_vmap_of_material_fields_through_the_transient_analysis(damped):
    """``jax.vmap`` over two fields of E (one value per cell) of `analysis.transient_analysis`, Tsit5 at rtol 1e-10
    with the consistent mass, from rest under the tip force over 1e-4 s (7 instants), the tip observed (``observe``):
    each case against the exponential of its full state space (``scipy.linalg.expm``) to rtol 3e-7 and atol 1e-11 of
    the largest (measured 1.3e-11 of the largest); the gradient of a quadratic loss of the tip in a direction of the
    fields against central differences (step 1e-3) to 2e-5 (measured 2.5e-8). Before task TR1, three modes by
    ``integrators.Diffrax(K, M)`` against the exponential of the same three modes (the reduction is not differentiable
    in E since task RB1)."""
    structure, node = damped
    fields = jnp.stack([jnp.linspace(0.9, 1.1, structure.n_cells), jnp.linspace(1.0, 1.2, structure.n_cells)])
    times = jnp.linspace(0.0, 1e-4, 7)
    settings = dj.analysis.transient_settings(scheme="Tsit5", rtol=1e-10, atol=1e-13, mass="consistent")
    observe = {"tip": lambda r: r.displacement[node, 2]}

    def tip_history(scales):
        return dj.analysis.transient_analysis(structure, {"steel.E": STEEL["E"] * scales}, {"time": times},
                                              settings=settings, observe=observe).observed["tip"]

    response = jax.jit(jax.vmap(tip_history))(fields)
    tip = int(structure.dofmap.free_dofs(np.array([node]), "z")[0])
    for actual, scales in zip(response, fields):
        values = {"steel.E": STEEL["E"] * scales}
        A, y0 = state_space(structure, values, structure.load(values))
        expected = np.array([(scipy.linalg.expm(float(t) * A) @ y0)[tip] for t in times])
        print("field against expm:", np.abs(actual - expected).max() / np.abs(expected).max())
        np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=1e-11 * np.abs(expected).max())

    def objective(scales):
        return jnp.sum((tip_history(scales) * 1e6) ** 2)

    direction = jnp.broadcast_to(jnp.linspace(0.1, 0.3, structure.n_cells), fields.shape)
    gradients = jax.jit(jax.vmap(jax.grad(objective)))(fields)
    differences = directional_fd(jax.jit(jax.vmap(objective)), fields, direction, 1e-3)
    print("gradients against differences:", np.abs(jnp.sum(gradients * direction, axis=1) / differences - 1.0).max())
    np.testing.assert_allclose(jnp.sum(gradients * direction, axis=1), differences, rtol=2e-5)
