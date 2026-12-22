"""The harmonic analysis of a structure (`analysis.harmonic_analysis`, task T02.1): Z(omega) u = f(omega), Z = K -
omega^2 M + i omega C, at each frequency, the loads with their phases.

The references are independent of the analysis: ``numpy.linalg.solve`` of the dense K, M and C (C = alpha M + beta K
written in NumPy) with the load built by hand; the superposition of every mode of ``scipy.linalg.eigh(K, M)``
(Rayleigh's damping is diagonal in the modal basis); the closed form of a bar in traction-compression, u(L) = F tan(kL)
/ (E A k), and its order of convergence; the base excitation from the K and M of the same mesh without supports,
partitioned in NumPy; ``structure.load`` at the values times cos and sin of the phases, and the gravity rho g int N dV
written in NumPy; central differences of the analysis for the derivatives.

In the GPU mode (``tools/check.sh --gpu``) the module stays on the CPU (fixture ``on_the_cpu``: its counts of
factorizations, its INFO message and its singular matrix are those of the factorization, which ``"auto"`` takes on
the CPU; on the GPU it takes the dense LU) but for its test marked ``gpu``, which compares the GPU with the CPU.
"""
import logging
import re
import time
from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from dyna_jax.analysis import harmonic as harmonic_module
from dyna_jax.model.setup import SCHEMA
from helpers import STEEL, directional_fd, reduction, relative_error

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: The damping of the beam: alpha (1/s) and beta (s) of Rayleigh.
RAYLEIGH = {"mass": 5.0, "stiffness": 1e-6}
#: The phase of the force "tip" (radians).
PHASE = 0.7


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def beam(*, phase=PHASE, damping=True, base=None, side=False, nx=6):
    """The hex8 cantilever of `helpers.clamped_beam` (6 x 2 x 3 cells, 216 free dofs), with Rayleigh's damping
    `RAYLEIGH` (``damping``), the force "tip" of -1000 N along z on x = 0.6 with ``phase``; ``base``: the phase of
    an imposed displacement of the clamp, 1e-3 along z (an excitation by the base: the clamp is "clamp" with z =
    1e-3); ``side``: a force "side" of 500 N along y and 300 N along z on x = 0.6, phase pi / 2."""
    setup = dj.model.Setup(box(nx, 2, 3, 0.6, 0.1, 0.15))
    setup.material("steel", **STEEL)
    if base is None:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    else:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=1e-3, phase=base)
    setup.force("tip", nodes="x1", z=-1000.0, total=True, phase=phase)
    if side:
        setup.force("side", nodes="x1", y=500.0, z=300.0, total=True, phase=np.pi / 2)
    if damping:
        setup.damping(**RAYLEIGH)
    return setup.build()


def dense(structure, values=None):
    """K, M and C = alpha M + beta K (NumPy, dense, the free dofs)."""
    K = np.asarray(structure.stiffness(values).todense())
    M = np.asarray(structure.mass(values).todense())
    return K, M, RAYLEIGH["mass"] * M + RAYLEIGH["stiffness"] * K


def tip_force(structure, total=-1000.0, phase=PHASE, component=2):
    """The force of "tip" on the free dofs, built by hand: ``total`` split equally over the nodes of x = 0.6, times
    e^{i phase}."""
    nodes = structure.mesh.node_sets["x1"]
    f = np.zeros(structure.dofmap.n_free, complex)
    f[structure.dofmap.index[3 * nodes + component]] = total / nodes.size * np.exp(1j * phase)
    return f


def free(structure, field):
    return np.asarray(field).reshape(field.shape[:-2] + (-1,))[..., structure.dofmap.free]


def frequencies(structure, count=60):
    """``count`` frequencies from half the first natural frequency to 1.2 times the third one (Hz), and those three."""
    K, M, _ = dense(structure)
    natural = np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True)[:3]) / (2 * np.pi)
    return np.linspace(0.5 * natural[0], 1.2 * natural[2], count), natural


# ------------------------------------------------------------------------------------------------ the oracles
def test_the_direct_response_equals_numpy():
    """60 frequencies over the first three resonances of the damped beam (276, 371, 1228 Hz), the force with a phase:
    u against ``numpy.linalg.solve(K - w^2 M + i w C, f e^{i phi})``, K and M dense, C written in NumPy, f by hand;
    the velocity, the acceleration and the held dofs. Measured 1.1e-11 of max |u_ref|, tolerance 1e-10."""
    structure = beam()
    f, _ = frequencies(structure)
    result = dj.analysis.harmonic_analysis(structure, None, {"frequency": f})
    K, M, C = dense(structure)
    load = tip_force(structure)
    worst = 0.0
    for k, fk in enumerate(f):
        w = 2 * np.pi * fk
        expected = np.linalg.solve(K - w**2 * M + 1j * w * C, load)
        u = free(structure, result.displacement[k])
        worst = max(worst, relative_error(u, expected))
        np.testing.assert_allclose(free(structure, result.velocity[k]), 1j * w * u, rtol=1e-14)
        np.testing.assert_allclose(free(structure, result.acceleration[k]), -w**2 * u, rtol=1e-14)
    assert worst < 1e-10, worst
    assert result.displacement.shape == (60, structure.dofmap.n_nodes, 3)
    assert result.displacement.dtype == jnp.complex128
    held = np.asarray(structure.dofmap.fixed).reshape(-1, 3)
    assert not np.asarray(result.displacement)[:, held].any()
    np.testing.assert_array_equal(result.frequency, f)
    assert result.inputs == () and result.observed is None and result.values == {}


def test_the_superposition_of_every_mode_equals_the_direct_response():
    """The same beam: H = sum_j phi_j phi_j^T / (w_j^2 - w^2 + i w (alpha + beta w_j^2)) f, every mode of
    ``scipy.linalg.eigh(K, M)`` (mass-normalised), another method for the same solution. Measured 3.0e-11, tolerance
    1e-9."""
    structure = beam()
    f, _ = frequencies(structure)
    result = dj.analysis.harmonic_analysis(structure, None, {"frequency": f})
    K, M, _ = dense(structure)
    w2, phi = scipy.linalg.eigh(K, M)
    load = phi.T @ tip_force(structure)
    worst = 0.0
    for k, fk in enumerate(f):
        w = 2 * np.pi * fk
        q = load / (w2 - w**2 + 1j * w * (RAYLEIGH["mass"] + RAYLEIGH["stiffness"] * w2))
        worst = max(worst, relative_error(free(structure, result.displacement[k]), phi @ q))
    assert worst < 1e-9, worst


def bar_tip(n):
    """The axial amplitude at x = L of a hex8 bar of n x 1 x 1 cells, L = 1 m, a section 0.05 x 0.05, nu = 0, its
    transverse dofs held, clamped at x = 0, a total axial force F = 1000 N at x = L, without damping, at half its
    first natural frequency (c / 4L), and the closed form F tan(kL) / (E A k)."""
    L, a, F, E, rho = 1.0, 0.05, 1000.0, 210e9, 7850.0
    mesh = box(n, 1, 1, L, a, a)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E, nu=0.0, rho=rho)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.displacement("guide", nodes=np.arange(mesh.n_nodes), y=0.0, z=0.0)
    setup.force("pull", nodes="x1", x=F, total=True)
    structure = setup.build()
    c = np.sqrt(E / rho)
    w = 0.5 * np.pi * c / (2 * L)
    result = dj.analysis.harmonic_analysis(structure, None, {"frequency": [w / (2 * np.pi)]})
    tip = np.asarray(result.displacement[0])[mesh.node_sets["x1"], 0]
    k = w / c
    return tip, F * np.tan(k * L) / (E * a * a * k)


def test_a_bar_converges_to_its_closed_form_at_second_order():
    """u(L) = F tan(kL) / (E A k) of a bar in traction-compression at half its first frequency, on 8, 16 and 32
    cells: the error decreases in h^2 (measured 2.3e-4, 5.7e-5 and 1.4e-5 of u(L), orders 2.00 and 2.00, between 1.8
    and 2.2; the finest below 1e-4); the four nodes of the end move together (measured 5e-16) and in phase (no damping:
    the imaginary part measured 0)."""
    errors = []
    for n in (8, 16, 32):
        tip, exact = bar_tip(n)
        np.testing.assert_allclose(tip.real, tip.real[0], rtol=1e-12)
        assert np.abs(tip.imag).max() <= 1e-12 * abs(exact)
        errors.append(abs(tip.real[0] - exact) / abs(exact))
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert np.all((orders > 1.8) & (orders < 2.2)), (errors, orders)
    assert errors[-1] < 1e-4, errors


def test_the_base_excitation_equals_the_partition_of_the_free_structure():
    """The clamp moves 1e-3 m along z with a phase (an excitation by the base), the damped beam: against the K, M and
    C of the same mesh without any displacement (every dof), partitioned in NumPy by the free and held dofs of the
    held structure, Z_ff u_f = f_f - Z_fp u_p and R_p = Z_pf u_f + Z_pp u_p - f_p, at 5 frequencies. Measured 2.2e-13
    on u and 1.2e-12 on the reactions, tolerance 1e-10; the lifting by -K_fp u_p alone, that of `Structure.load`, is
    off by 1.1e-3 to 2.6e-2 here (checked above 1e-4: the oracle sees the inertia and the damping of the base)."""
    structure = beam(base=0.4)
    f, _ = frequencies(structure, count=5)
    result = dj.analysis.harmonic_analysis(structure, None, {"frequency": f})
    setup = dj.model.Setup(structure.mesh)
    setup.material("steel", **STEEL)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    loose = setup.build()                                          # no displacement: every dof free
    K, M, C = dense(loose)
    held, fr = structure.dofmap.fixed, structure.dofmap.free
    p = np.flatnonzero(held)
    up = np.zeros(held.size, complex)
    up[3 * structure.mesh.node_sets["x0"] + 2] = 1e-3 * np.exp(0.4j)
    up = up[p]
    load = np.zeros(held.size, complex)
    nodes = structure.mesh.node_sets["x1"]
    load[3 * nodes + 2] = -1000.0 / nodes.size * np.exp(1j * PHASE)
    for k, fk in enumerate(f):
        w = 2 * np.pi * fk
        Z = K - w**2 * M + 1j * w * C
        uf = np.linalg.solve(Z[np.ix_(fr, fr)], load[fr] - Z[np.ix_(fr, p)] @ up)
        static = np.linalg.solve(Z[np.ix_(fr, fr)], load[fr] - K[np.ix_(fr, p)] @ up)
        assert relative_error(static, uf) > 1e-4
        reactions = Z[np.ix_(p, fr)] @ uf + Z[np.ix_(p, p)] @ up - load[p]
        u = np.asarray(result.displacement[k]).reshape(-1)
        assert relative_error(u[fr], uf) < 1e-10
        np.testing.assert_array_equal(u[p], up)
        r = np.asarray(result.reactions[k]).reshape(-1)
        assert relative_error(r[p], reactions) < 1e-10
        assert not r[fr].any()


def test_the_phases_of_a_pressure_and_a_gravity():
    """A pressure on the top face with a phase and a gravity with another, on the damped beam held at x = 0: f =
    ``structure.load`` at the amplitudes times cos of the phases plus i times sin (the load is linear in them), the
    response against ``numpy.linalg.solve`` (measured 3e-13, tolerance 1e-10); and the gravity alone against rho g int
    N dV written in NumPy (each node of a hex8 of a box gets V / 8 of each cell around it: measured 5e-16, tolerance
    1e-12)."""
    mesh = box(6, 2, 3, 0.6, 0.1, 0.15)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.pressure("push", facets="z1", p=2e5, phase=1.1)
    setup.gravity("shake", z=-9.81, phase=-0.3)
    setup.damping(**RAYLEIGH)
    structure = setup.build()
    f = np.asarray([150.0, 300.0, 900.0])
    result = dj.analysis.harmonic_analysis(structure, None, {"frequency": f})
    cos = {"push.p": 2e5 * np.cos(1.1), "shake.z": -9.81 * np.cos(-0.3)}
    sin = {"push.p": 2e5 * np.sin(1.1), "shake.z": -9.81 * np.sin(-0.3)}
    load = np.asarray(structure.load(cos)) + 1j * np.asarray(structure.load(sin))
    K, M, C = dense(structure)
    for k, fk in enumerate(f):
        w = 2 * np.pi * fk
        expected = np.linalg.solve(K - w**2 * M + 1j * w * C, load)
        assert relative_error(free(structure, result.displacement[k]), expected) < 1e-10

    volume = 0.6 * 0.1 * 0.15 / mesh.n_cells
    by_hand = np.zeros((mesh.n_nodes, 3))
    for cell in mesh.cells["hex8"]:
        by_hand[cell, 2] += STEEL["rho"] * -9.81 * volume / 8
    gravity = np.asarray(structure.load({"push.p": 0.0}))
    assert relative_error(gravity, by_hand.reshape(-1)[structure.dofmap.free]) < 1e-12


# ------------------------------------------------------------------------------------------------ the inputs, observe
def test_the_inputs_are_the_loads_alone_with_one_factorization_per_frequency():
    """``inputs=("tip", "side")``: each response equals that of an analysis where the amplitudes of the other load
    are zero (measured 0, tolerance 1e-13), its axis after that of the frequencies, and their sum the response to
    both (measured 7e-16); one factorization per frequency for both (``linalg.STORE.created`` grows by n_f, not 2
    n_f)."""
    structure = beam(side=True)
    f = np.asarray([120.0, 330.0, 700.0, 1500.0])
    before = dj.linalg.STORE.created
    both = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}, inputs=("tip", "side"))
    jax.block_until_ready(both.displacement)
    assert dj.linalg.STORE.created - before == f.size
    assert both.displacement.shape == (4, 2, structure.dofmap.n_nodes, 3) and both.inputs == ("tip", "side")
    tip = dj.analysis.harmonic_analysis(structure, {"side.y": 0.0, "side.z": 0.0}, {"frequency": f})
    side = dj.analysis.harmonic_analysis(structure, {"tip.z": 0.0}, {"frequency": f})
    for k, alone in enumerate((tip, side)):
        for field in ("displacement", "velocity", "acceleration", "reactions"):
            assert relative_error(getattr(both, field)[:, k], getattr(alone, field)) < 1e-13
    total = dj.analysis.harmonic_analysis(structure, None, {"frequency": f})
    assert relative_error(both.displacement.sum(axis=1), total.displacement) < 1e-13


def test_observe_equals_the_slices_of_the_fields():
    """``observe`` with a `doe.Select` (the tip along z), a function (the reactions of the clamp along z) and a
    reduction ``"norm_max"`` (the modulus of a complex field): equal to the slices of the complete fields (measured
    0 and 1.4e-16, tolerance 1e-15), with and without ``inputs``; the fields are then None."""
    structure = beam(side=True)
    f = np.asarray([120.0, 330.0, 700.0])
    tip = structure.mesh.node_sets["x1"]
    clamp = structure.mesh.node_sets["x0"]
    observe = {"tip": dj.doe.Select("displacement", nodes="x1", components="z", structure=structure),
               "clamp": lambda r: r.reactions[clamp, 2].sum(),
               "largest": dj.doe.Select("velocity", reduce="norm_max")}
    for inputs in (None, ("tip", "side")):
        whole = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}, inputs=inputs)
        seen = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}, inputs=inputs, observe=observe)
        assert seen.displacement is None and seen.reactions is None
        np.testing.assert_allclose(seen.observed["tip"], whole.displacement[..., tip, 2], rtol=1e-15)
        np.testing.assert_allclose(seen.observed["clamp"], whole.reactions[..., clamp, 2].sum(axis=-1), rtol=1e-15)
        largest = np.sqrt((np.abs(np.asarray(whole.velocity)) ** 2).sum(axis=-1)).max(axis=-1)
        np.testing.assert_allclose(seen.observed["largest"], largest, rtol=1e-15)
        assert seen.observed["largest"].dtype == jnp.float64


def test_the_reductions_of_select_on_a_real_field_are_those_of_before():
    """``Select(..., reduce="rms")`` and ``"norm_max"`` on a real field: bit for bit the formulas of before the
    complex fields (``sqrt(mean(x**2))``, ``sqrt(max(sum(x**2)))``), and on a complex field those of |x|."""
    field = jnp.asarray(np.random.default_rng(0).standard_normal((7, 5, 3)))
    rms = dj.doe.Select("u", reduce="rms")({"u": field})
    np.testing.assert_array_equal(rms, jnp.sqrt(jnp.mean(field**2, axis=(-2, -1))))
    norm = dj.doe.Select("u", reduce="norm_max")({"u": field})
    np.testing.assert_array_equal(norm, jnp.sqrt(jnp.max(jnp.sum(field**2, axis=-1), axis=-1)))
    z = field + 1j * jnp.asarray(np.random.default_rng(1).standard_normal((7, 5, 3)))
    np.testing.assert_allclose(dj.doe.Select("u", reduce="rms")({"u": z}),
                               np.sqrt(np.mean(np.abs(np.asarray(z)) ** 2, axis=(-2, -1))), rtol=1e-15)
    np.testing.assert_allclose(dj.doe.Select("u", reduce="max_abs")({"u": z}),
                               np.abs(np.asarray(z)).max(axis=(-2, -1)), rtol=1e-15)


# ------------------------------------------------------------------------------------------------ the derivatives
def tip_amplitude(structure, values, f, path=None):
    """|u_z| at the first node of x = 0.6 at the frequencies ``f`` (a scalar for one)."""
    node = int(structure.mesh.node_sets["x1"][0])
    result = dj.analysis.harmonic_analysis(structure, values, {"frequency": f, **(path or {})})
    return jnp.abs(result.displacement[:, node, 2]).sum()


@pytest.mark.parametrize("key, value", [("steel.E", STEEL["E"]), ("steel.rho", STEEL["rho"]), ("tip.z", -1000.0),
                                        ("tip.phase", PHASE), ("damping.mass", RAYLEIGH["mass"]),
                                        ("damping.stiffness", RAYLEIGH["stiffness"])])
def test_the_gradient_in_a_value_equals_central_differences(key, value):
    """d|u_z(tip)| / d value, the forces "tip" and "side" (the phase of "tip" changes the sum), against central
    differences (relative step 1e-6; tolerance 1e-6 of the derivative), and ``jvp`` equal to ``grad`` (1e-12): at 320
    Hz (between the first two resonances, 276 and 371 Hz) for E, rho, the force and its phase, measured 5.3e-8,
    1.0e-7, 1.8e-10 and 1.5e-9; the damping at 371 Hz, the bending in z that u_z sees (measured 6.6e-8 and 7.8e-8),
    since away from it |u_z| depends on the damping to 1e-4 only and the differences are lost in the rounding of the
    solves (1e-13 of |u|: 7e-4 at 320 Hz; `test_the_gradient_in_the_damping_off_resonance` checks it there). jvp
    against grad: measured 1.4e-13 at most."""
    structure = beam(side=True)
    f = jnp.asarray([frequencies(structure)[1][1] if key.startswith("damping") else 320.0])
    loss = lambda v: tip_amplitude(structure, {key: v}, f)
    gradient = jax.grad(loss)(value)
    tangent = jax.jvp(loss, (value,), (1.0,))[1]
    step = 1e-6 * abs(value)
    fd = (loss(value + step) - loss(value - step)) / (2 * step)
    assert abs(gradient - fd) <= 1e-6 * abs(fd), (gradient, fd)
    assert abs(gradient - tangent) <= 1e-12 * abs(gradient)


def test_the_gradient_in_the_damping_off_resonance():
    """At 320 Hz, d|u_z(tip)| / d alpha and d beta against the derivative of the solve written in NumPy, du = -Z^-1
    (i omega M) u and -Z^-1 (i omega K) u, d|u_k| = Re(conj(u_k) du_k) / |u_k|: measured 1.1e-12 and 2.5e-12,
    tolerance 1e-9."""
    structure = beam()
    f = 320.0
    K, M, C = dense(structure)
    w = 2 * np.pi * f
    Z = K - w**2 * M + 1j * w * C
    u = np.linalg.solve(Z, tip_force(structure))
    k = structure.dofmap.index[3 * int(structure.mesh.node_sets["x1"][0]) + 2]
    for key, dZ in (("damping.mass", 1j * w * M), ("damping.stiffness", 1j * w * K)):
        du = -np.linalg.solve(Z, dZ @ u)
        expected = np.real(np.conj(u[k]) * du[k]) / abs(u[k])
        gradient = jax.grad(lambda v: tip_amplitude(structure, {key: v}, jnp.asarray([f])))(RAYLEIGH[key.split(".")[1]])
        assert abs(gradient - expected) <= 1e-9 * abs(expected), (key, gradient, expected)


def test_the_gradient_in_the_frequency_and_a_path_value_and_the_second_derivative():
    """d|u_z(tip)| / df (the frequency itself) and d / d a phase on the path (that of "side" at the first of two
    frequencies), against central differences (relative step 1e-6, tolerance 1e-6): measured 1.7e-7 and 2.0e-9. The
    second derivative ``jax.jacfwd(jax.grad(...))`` in E and the frequency against central differences of the gradient
    (tolerance 1e-5): measured 1.7e-8."""
    structure = beam(side=True)
    f0 = 320.0

    def by_frequency(f):
        return tip_amplitude(structure, None, jnp.asarray([f]))

    gradient = jax.grad(by_frequency)(f0)
    fd = (by_frequency(f0 * (1 + 1e-6)) - by_frequency(f0 * (1 - 1e-6))) / (2e-6 * f0)
    assert abs(gradient - fd) <= 1e-6 * abs(fd)

    def by_path(phase):
        return tip_amplitude(structure, None, jnp.asarray([f0, 400.0]), {"side.phase": jnp.stack([phase, 0.2])})

    gradient = jax.grad(by_path)(0.5)
    fd = (by_path(0.5 + 1e-6) - by_path(0.5 - 1e-6)) / 2e-6
    assert abs(gradient - fd) <= 1e-6 * abs(fd)

    def both(x):
        E, f = x[0] * STEEL["E"], x[1] * f0
        return tip_amplitude(structure, {"steel.E": E}, jnp.stack([f]))

    x = jnp.asarray([1.0, 1.0])
    hessian = jax.jacfwd(jax.grad(both))(x)
    for j in range(2):
        direction = jnp.zeros(2).at[j].set(1.0)
        fd = directional_fd(jax.grad(both), x, direction, 1e-5)
        assert relative_error(hessian[:, j], fd) < 1e-5, (hessian[:, j], fd)


def test_the_gradient_in_the_coordinates():
    """d|u_z(tip)| / d (a stretch of the beam along x) by `Structure.with_nodes`, against central differences
    (relative step 1e-6, tolerance 1e-6): measured 7.8e-8."""
    structure = beam()
    nodes = jnp.asarray(structure.mesh.nodes)
    f = jnp.asarray([320.0])

    def loss(s):
        return tip_amplitude(structure.with_nodes(nodes * jnp.asarray([s, 1.0, 1.0])), None, f)

    gradient = jax.grad(loss)(1.0)
    fd = (loss(1.0 + 1e-6) - loss(1.0 - 1e-6)) / 2e-6
    assert abs(gradient - fd) <= 1e-6 * abs(fd)


# ------------------------------------------------------------------------------------------------ batches
def test_the_whole_result_goes_out_of_vmap_and_jit_with_its_inputs():
    """The whole `HarmonicResult` of ``inputs=("tip", "side")`` out of ``jax.vmap`` over E and out of ``jax.jit``
    (its names static): its inputs; its fields against those of the call alone, ``vmap`` 0 (tolerance 1e-13), ``jit``
    6.1e-13 (u) and 5.2e-13 (reactions), the round-off of another fusion of XLA (tolerance 1e-11)."""
    structure = beam(side=True)
    f = np.asarray([150.0, 700.0])

    def run(e):
        return dj.analysis.harmonic_analysis(structure, {"steel.E": e}, {"frequency": f}, inputs=("tip", "side"))

    E = jnp.asarray([0.95, 1.05]) * STEEL["E"]
    mapped, jitted = jax.vmap(run)(E), jax.jit(run)(E[1])
    alone = run(E[1])
    assert mapped.inputs == jitted.inputs == alone.inputs == ("tip", "side")
    assert mapped.displacement.shape == (2, 2, 2, structure.dofmap.n_nodes, 3)
    assert relative_error(mapped.displacement[1], alone.displacement) < 1e-13
    assert relative_error(mapped.reactions[1], alone.reactions) < 1e-13
    assert relative_error(jitted.displacement, alone.displacement) < 1e-11
    assert relative_error(jitted.reactions, alone.reactions) < 1e-11
    assert dj.analysis.harmonic_analysis(structure, None, {"frequency": f}).inputs == ()


def test_vmap_equals_the_loop_and_the_chunks_change_nothing():
    """``jax.vmap`` over three values of E equals the loop (measured 0, tolerance 1e-13); ``chunk`` 1, 4 and None
    (1, the factorization) give the same responses (measured 0 and 3.8e-16, tolerance 1e-14), and the dense LU too,
    of chunks None (every frequency: 16 n^2 bytes are 0.75 MB) and 3 (measured 1.3e-13 of the factorization,
    tolerance 1e-10)."""
    structure = beam()
    f = np.linspace(100.0, 1500.0, 10)
    E = jnp.asarray([0.9, 1.0, 1.1]) * STEEL["E"]
    mapped = jax.vmap(lambda e: dj.analysis.harmonic_analysis(structure, {"steel.E": e}, {"frequency": f})
                      .displacement)(E)
    for k, e in enumerate(E):
        alone = dj.analysis.harmonic_analysis(structure, {"steel.E": e}, {"frequency": f}).displacement
        assert relative_error(mapped[k], alone) < 1e-13
    reference = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}).displacement
    for chunk in (1, 4):
        settings = dj.analysis.harmonic_settings(chunk=chunk)
        got = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}, settings=settings).displacement
        assert relative_error(got, reference) < 1e-14
    for chunk in (None, 3):
        settings = dj.analysis.harmonic_settings(solver="dense", chunk=chunk)
        got = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}, settings=settings).displacement
        assert relative_error(got, reference) < 1e-10


def test_a_chunk_that_does_not_divide_the_frequencies(monkeypatch):
    """10 frequencies by ``chunk=4`` with ``linalg.STORE.max_count`` 4: the batches 4, 4 and 2 completed by the last
    frequency again (12 factorizations), one after the other, forward and reverse, so that no factorization is evicted
    before its solves (``jax.lax.map`` computed an incomplete batch apart, run before or beside its loop: evicted).
    The responses equal those of ``chunk=1`` (measured 3.8e-16, tolerance 1e-13), and the gradient in E (measured
    1.1e-13: the batch of 4 rounds otherwise; tolerance 1e-11)."""
    structure = beam()
    f = jnp.linspace(100.0, 1500.0, 10)
    node = int(structure.mesh.node_sets["x1"][0])

    def run(chunk, E=STEEL["E"]):
        settings = dj.analysis.harmonic_settings(chunk=chunk)
        result = dj.analysis.harmonic_analysis(structure, {"steel.E": E}, {"frequency": f}, settings=settings)
        return result.displacement

    reference = run(1)
    gradient = jax.grad(lambda E: jnp.abs(run(1, E)[:, node, 2]).sum())(STEEL["E"])
    monkeypatch.setattr(dj.linalg.STORE, "max_count", 4)
    before = dj.linalg.STORE.created
    assert relative_error(run(4), reference) < 1e-13
    assert dj.linalg.STORE.created - before == 12
    batched = jax.grad(lambda E: jnp.abs(run(4, E)[:, node, 2]).sum())(STEEL["E"])
    assert abs(batched - gradient) <= 1e-11 * abs(gradient)


def test_a_reverse_gradient_over_100_frequencies_and_vmap_of_8_cases():
    """The reverse mode over 100 frequencies, beyond the 64 factorizations of ``linalg.STORE``: each frequency under
    ``jax.checkpoint`` factorizes again in the backward pass (2 n_f factorizations), no eviction; its gradient in E
    against central differences (tolerance 1e-6, measured 2.4e-7). A ``jax.vmap`` of 8 cases (8 factorizations per
    host callback) equals the loop (measured 0, tolerance 1e-13)."""
    structure = beam()
    f = jnp.linspace(100.0, 1500.0, 100)
    loss = lambda E: tip_amplitude(structure, {"steel.E": E}, f)
    before = dj.linalg.STORE.created
    gradient = jax.grad(loss)(STEEL["E"])
    assert dj.linalg.STORE.created - before == 2 * f.size
    step = 1e-6 * STEEL["E"]
    fd = (loss(STEEL["E"] + step) - loss(STEEL["E"] - step)) / (2 * step)
    assert abs(gradient - fd) <= 1e-6 * abs(fd)

    E = jnp.linspace(0.8, 1.2, 8) * STEEL["E"]
    few = f[:5]
    mapped = jax.vmap(lambda e: dj.analysis.harmonic_analysis(structure, {"steel.E": e}, {"frequency": few})
                      .displacement)(E)
    for k in (0, 7):
        alone = dj.analysis.harmonic_analysis(structure, {"steel.E": E[k]}, {"frequency": few}).displacement
        assert relative_error(mapped[k], alone) < 1e-13


def test_a_new_value_or_frequency_list_compiles_nothing(caplog):
    """A new value of E, then a new list of frequencies of the same length, run the compiled program again: under
    ``jax.log_compiles`` no message names ``_harmonic`` (the first call writes 6, "Finished tracing _harmonic",
    "Compiling jit(_harmonic)", ...)."""
    structure = beam()
    f = np.linspace(100.0, 1500.0, 6)
    dj.analysis.harmonic_analysis(structure, None, {"frequency": f})
    with jax.log_compiles(True), caplog.at_level(logging.WARNING, logger="jax"):
        caplog.clear()
        jax.block_until_ready(dj.analysis.harmonic_analysis(structure, {"steel.E": 2e11}, {"frequency": f})
                              .displacement)
        jax.block_until_ready(dj.analysis.harmonic_analysis(structure, None, {"frequency": f + 10.0}).displacement)
    compiled = [r.getMessage() for r in caplog.records if "_harmonic" in r.getMessage()]
    assert not compiled, compiled


# ------------------------------------------------------------------------------------------------ the settings
def test_the_settings_are_checked_and_json_ready():
    settings = dj.analysis.harmonic_settings(solver="factorization", backend="superlu", mass="lumped", chunk=3)
    assert dj.analysis.harmonic_settings(**asdict(settings)) == settings
    assert asdict(dj.analysis.harmonic_settings()) == {"method": "direct", "solver": "auto", "backend": None,
                                                       "mass": None, "chunk": None, "modes": None,
                                                       "residual": None, "modal": None}
    with raises(ValueError, "method='fft' unknown"):
        dj.analysis.harmonic_settings(method="fft")
    with raises(ValueError, "solver='lu' unknown"):
        dj.analysis.harmonic_settings(solver="lu")
    with raises(ValueError, "it has no use with solver='dense'"):
        dj.analysis.harmonic_settings(solver="dense", backend="superlu")
    with raises(ValueError, "unknown sparse solver 'mumps'"):
        dj.analysis.harmonic_settings(backend="mumps")
    with raises(ValueError, "mass='diagonal' unknown"):
        dj.analysis.harmonic_settings(mass="diagonal")
    for chunk in (0, 1.5, True):
        with raises(ValueError, "chunk must be an integer >= 1 or None"):
            dj.analysis.harmonic_settings(chunk=chunk)
    with raises(TypeError, "settings= takes what dj.analysis.harmonic_settings(...) returns"):
        dj.analysis.harmonic_analysis(beam(), None, {"frequency": [1.0]}, settings={"solver": "dense"})


def test_a_backend_of_real_matrices_is_refused(monkeypatch):
    """A registered backend without complex values (``dtypes`` ``("float64",)``, as cuDSS) is refused by the
    settings, and by `linalg.factorize` given a complex matrix."""
    class Real:
        name = "real-only"

        def factorize(self, A):
            raise AssertionError("never called")

    monkeypatch.setitem(dj.linalg.backends._BACKENDS, "real-only", Real())
    with raises(ValueError, "backend='real-only' factorizes float64 matrices only"):
        dj.analysis.harmonic_settings(backend="real-only")
    K = beam().stiffness()
    with raises(ValueError, "backend='real-only' factorizes float64 matrices only, and these values are complex128"):
        dj.linalg.factorize(K.with_values(K.values.astype(jnp.complex128)), "real-only")


def test_the_lumped_mass():
    """``mass="lumped"``: M and the mass term of C lumped, against ``numpy.linalg.solve`` with the dense lumped M
    (``structure.mass(lumped=True)``): measured 6.3e-14, tolerance 1e-10."""
    structure = beam()
    f = np.asarray([150.0, 600.0])
    settings = dj.analysis.harmonic_settings(mass="lumped")
    result = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}, settings=settings)
    K = np.asarray(structure.stiffness().todense())
    M = np.asarray(structure.mass(lumped=True).todense())
    C = RAYLEIGH["mass"] * M + RAYLEIGH["stiffness"] * K
    for k, fk in enumerate(f):
        w = 2 * np.pi * fk
        expected = np.linalg.solve(K - w**2 * M + 1j * w * C, tip_force(structure))
        assert relative_error(free(structure, result.displacement[k]), expected) < 1e-10


def test_the_info_message(caplog):
    structure = beam()
    with caplog.at_level(logging.INFO, logger="dyna_jax.analysis.harmonic"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": [10.0, 20.0]}, inputs=("tip",))
    message, = [r.getMessage() for r in caplog.records]
    assert message == ("harmonic analysis: 216 free dofs, 36 prescribed, 2 frequencies from 10 to 20 Hz, damping, "
                       "consistent mass, Z by factorization (superlu, default), 1 frequency at a time, inputs ['tip'], "
                       "on cpu")


# ------------------------------------------------------------------------------------------------ the refusals
def test_the_refusals():
    structure = beam(side=True)
    path = {"frequency": [100.0, 200.0]}
    with raises(ValueError, "'steel.E' cannot be on the path: a value of the material 'steel' enters K, the same at "
                            "every frequency"):
        dj.analysis.harmonic_analysis(structure, None, {**path, "steel.E": [2e11, 2.1e11]})
    with raises(ValueError, "the density of the material 'steel' enters M, the same at every frequency"):
        dj.analysis.harmonic_analysis(structure, None, {**path, "steel.rho": [7800.0, 7850.0]})
    with raises(ValueError, "a value of the damping 'damping' enters C, the same at every frequency"):
        dj.analysis.harmonic_analysis(structure, None, {**path, "damping.mass": [1.0, 2.0]})
    with raises(ValueError, "the value 'tip.z' is given in values and on the path"):
        dj.analysis.harmonic_analysis(structure, {"tip.z": 1.0}, {**path, "tip.z": [1.0, 2.0]})
    with raises(ValueError, "one entry per frequency of path['frequency'] (2)"):
        dj.analysis.harmonic_analysis(structure, None, {**path, "tip.z": [1.0, 2.0, 3.0]})
    with raises(ValueError, "path['frequency'] must be finite and >= 0 (Hz), got [-1.0]"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": [-1.0, 10.0]})
    with raises(ValueError, "path['frequency'] must be finite and >= 0"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": [np.nan]})
    with raises(ValueError, "path['frequency'] holds the frequencies [n_f], n_f >= 1, got shape [0]"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": []})
    with raises(TypeError, "path is a dict with the frequencies (Hz) under 'frequency'"):
        dj.analysis.harmonic_analysis(structure, None, {"time": [0.0, 1.0]})
    with raises(ValueError, "the input 'sid' is no load declaration of this structure"):
        dj.analysis.harmonic_analysis(structure, None, path, inputs=("tip", "sid"))
    with raises(ValueError, "the input 'steel' is no load declaration"):
        dj.analysis.harmonic_analysis(structure, None, path, inputs=("steel",))
    with raises(TypeError, "inputs is None or a non-empty tuple of names of load declarations"):
        dj.analysis.harmonic_analysis(structure, None, path, inputs="tip")
    with raises(ValueError, "the inputs are distinct"):
        dj.analysis.harmonic_analysis(structure, None, path, inputs=("tip", "tip"))
    with raises(TypeError, "harmonic_analysis: observe['x'] is a function of the result of a frequency (a "
                "HarmonicResult of a frequency: r.displacement, r.contact...; a dj.doe.Select), got float"):
        dj.analysis.harmonic_analysis(structure, None, path, observe={"x": 1.0})


def test_a_contact_a_reduced_model_and_a_dense_solve_too_large_are_refused(monkeypatch):
    setup = dj.model.Setup(box(2, 1, 1))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.rigid("wall", point=(0.0, 0.0, -0.01), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="wall")
    structure = setup.build()
    with raises(ValueError, "harmonic_analysis is linear: a structure with contact is refused; the forced response "
                            "about a prestressed contact state is not in dyna_jax"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": [1.0]})
    reduced = reduction(structure, 4)
    with raises(TypeError, "harmonic_analysis: a reduced model (reduction.reduce) is not taken"):
        dj.analysis.harmonic_analysis(reduced, None, {"frequency": [1.0]})
    monkeypatch.setattr(harmonic_module, "DENSE_LIMIT", 100)
    settings = dj.analysis.harmonic_settings(solver="dense")
    with raises(ValueError, "solver='dense' builds n x n complex matrices: n = 216 free dofs > DENSE_LIMIT = 100"):
        dj.analysis.harmonic_analysis(beam(), None, {"frequency": [1.0]}, settings=settings)
    old = dj.linalg.STORE.max_count
    with raises(ValueError, f"chunk=100 factorizations at once, beyond linalg.STORE.max_count = {old}"):
        dj.analysis.harmonic_analysis(beam(), None, {"frequency": [1.0]},
                                      settings=dj.analysis.harmonic_settings(chunk=100))
    setup = dj.model.Setup(box(2, 1, 1))
    setup.material("steel", E=1.0, nu=0.3)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    with raises(ValueError, "the materials ['steel'] have no rho"):
        dj.analysis.harmonic_analysis(setup.build(), None, {"frequency": [1.0]})


def test_a_singular_matrix_raises_when_read():
    """An undamped free beam at f = 0 (Z = K, singular): the factorization raises when its result is read (a host
    callback, REGLES section 7)."""
    setup = dj.model.Setup(box(2, 1, 1))
    setup.material("steel", **STEEL)
    setup.force("tip", nodes="x1", z=1.0, total=True)
    structure = setup.build()
    with pytest.raises(Exception, match="singular"):
        np.asarray(dj.analysis.harmonic_analysis(structure, None, {"frequency": [0.0]}).displacement)


# ------------------------------------------------------------------------------------------------ the phases elsewhere
def test_static_and_transient_ignore_the_phase_and_refuse_it_on_their_paths():
    """With ``phase=0.7`` declared, `static_analysis` and `transient_analysis` equal bit for bit the same model
    without a phase (they take the amplitudes); ``"tip.phase"`` on their paths is refused with its message, and
    given in their values is ignored."""
    with_phase, without = beam(), beam(phase=None)
    assert "tip.phase" in with_phase.values and "tip.phase" not in without.values
    np.testing.assert_array_equal(dj.analysis.static_analysis(with_phase).displacement,
                                  dj.analysis.static_analysis(without).displacement)
    np.testing.assert_array_equal(dj.analysis.static_analysis(with_phase, {"tip.phase": 2.0}).displacement,
                                  dj.analysis.static_analysis(without).displacement)
    t = jnp.linspace(0.0, 1e-3, 4)
    np.testing.assert_array_equal(dj.analysis.transient_analysis(with_phase, None, {"time": t}).displacement,
                                  dj.analysis.transient_analysis(without, None, {"time": t}).displacement)
    with raises(ValueError, "'tip.phase' cannot be on the path: the phase of the load 'tip' is a value of a harmonic "
                            "analysis (dj.analysis.harmonic_analysis): a static analysis takes the amplitudes"):
        dj.analysis.static_analysis(with_phase, None, {"tip.phase": [0.1, 0.2]})
    with raises(ValueError, "the phase of the load 'tip' is a value of a harmonic analysis "
                            "(dj.analysis.harmonic_analysis): a transient analysis takes the amplitudes"):
        dj.analysis.transient_analysis(with_phase, None, {"time": t, "tip.phase": jnp.zeros(4)})


def test_the_phase_of_a_setup():
    """``phase=`` on the four load declarations: a named value at the place of the amplitudes (a number for a total
    force), written by ``to_mapping`` only when given (schema `SCHEMA`) and read back by ``from_mapping``; its shape
    checked."""
    mesh = box(2, 1, 1)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0, phase=np.zeros(mesh.n_nodes))
    setup.force("tip", nodes="x1", z=1.0, total=True, phase=0.5)
    setup.force("each", nodes="x1", y=1.0)
    setup.pressure("push", facets="z1", p=1.0, phase=0.0)
    setup.gravity("g", z=-9.81, phase=np.full(mesh.n_cells, 0.1))
    structure = setup.build()
    assert {"clamp.phase", "tip.phase", "push.phase", "g.phase"} <= set(structure.values)
    assert "each.phase" not in structure.values
    mapping = setup.to_mapping()
    written = {d["name"]: d["values"] for d in mapping["declarations"]}
    assert written["tip"]["phase"] == 0.5 and "phase" not in written["each"]
    again = dj.model.Setup.from_mapping(mapping, mesh)
    assert again.to_mapping() == mapping and mapping["schema"] == SCHEMA
    for key, value in again.build().values.items():
        np.testing.assert_array_equal(value, structure.values[key])
    with raises(ValueError, "force 'tip': phase= is a number (total=True splits it over the nodes), got shape [12]"):
        setup.force("tip", nodes="x1", z=1.0, total=True, phase=np.zeros(mesh.n_nodes))
    with raises(ValueError, "pressure 'push': phase= is a number or one value per cell [2]"):
        setup.pressure("push", facets="z1", p=1.0, phase=np.zeros(3))
    with raises(ValueError, "phase= has values that are not finite"):
        setup.gravity("g", z=-9.81, phase=np.inf)


# ------------------------------------------------------------------------------------------------ the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """The damped beam, 20 frequencies: the dense LU on the GPU (``"auto"`` there) against the factorization on the
    CPU (measured 4.0e-13, tolerance 1e-10), and the factorization with the arrays on the GPU (SuperLU on the host)
    against the CPU (measured 4.1e-13, tolerance 1e-12)."""
    from devices import run_on

    structure = beam()
    f = jnp.linspace(100.0, 1500.0, 20)
    cpu = run_on("cpu", lambda s, f: dj.analysis.harmonic_analysis(s, None, {"frequency": f}).displacement,
                 structure, f)
    gpu = run_on("gpu", lambda s, f: dj.analysis.harmonic_analysis(s, None, {"frequency": f}).displacement,
                 structure, f)
    assert next(iter(gpu.result.devices())).platform == "gpu"
    assert relative_error(gpu.result, cpu.result) < 1e-10
    settings = dj.analysis.harmonic_settings(solver="factorization")
    host = run_on("gpu", lambda s, f: dj.analysis.harmonic_analysis(s, None, {"frequency": f}, settings=settings)
                  .displacement, structure, f)
    assert relative_error(host.result, cpu.result) < 1e-12


# ------------------------------------------------------------------------------------------------ a large model
def test_z_goes_to_superlu_where_pardiso_is_the_default_of_the_cpu(monkeypatch, caplog):
    """From `linalg.backends.SMALL` free dofs on, the default of the real matrices of the CPU is PARDISO when Intel MKL
    is installed (task E0), which factorizes float64 only: Z(omega) goes to SuperLU, also with
    ``DYNA_JAX_SOLVER="pardiso"`` (the INFO message says ``superlu, default``), and ``backend="pardiso"`` is refused by
    the settings. The response against ``scipy.sparse.linalg.spsolve`` at one frequency (1008 free dofs; tolerance
    1e-11, measured 4.0e-13 both ways)."""
    import scipy.sparse.linalg as spla

    structure = beam(nx=28)
    n = structure.dofmap.n_free
    assert n == 1008 >= dj.linalg.backends.SMALL
    if "pardiso" in dj.linalg.backend_names():
        assert dj.linalg.backends._default("cpu", n).name == "pardiso"
        with raises(ValueError, "backend='pardiso' factorizes float64 matrices only"):
            dj.analysis.harmonic_settings(backend="pardiso")
    K, M = structure.stiffness(), structure.mass()
    w = 2 * np.pi * 300.0
    C = RAYLEIGH["mass"] * M.values + RAYLEIGH["stiffness"] * K.values
    Z = K.with_values(K.values - w**2 * M.values + 1j * w * C).to_scipy().tocsc()
    expected = spla.spsolve(Z, tip_force(structure))
    for variable in (None, "pardiso") if "pardiso" in dj.linalg.backend_names() else (None,):
        if variable is not None:
            monkeypatch.setenv("DYNA_JAX_SOLVER", variable)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="dyna_jax.analysis.harmonic"):
            result = dj.analysis.harmonic_analysis(structure, None, {"frequency": [300.0]})
        message, = [r.getMessage() for r in caplog.records]
        assert "Z by factorization (superlu, default)" in message
        error = relative_error(free(structure, result.displacement[0]), expected)
        print(f"DYNA_JAX_SOLVER={variable}: {error:.1e}")
        assert error < 1e-11


@pytest.mark.slow
def test_a_box_of_30000_dofs_against_scipy():
    """A hex8 box of 30 720 free dofs (40 x 15 x 15 cells), clamped at x = 0, a force with a phase at x = 1, damped,
    20 frequencies: against ``scipy.sparse.linalg.spsolve`` at three of them (Z on the pattern of K, ordered by
    ``MMD_AT_PLUS_A``: the pattern of a SciPy sum of K, M and C drops structural zeros, fills 10 % more and factorizes
    2.3 times slower at 3000 dofs; tolerance 1e-10, measured 4.4e-14 at the three). The time and
    ``linalg.STORE.nbytes()`` at the end, its largest (no factorization is released), are written in the decision."""
    import scipy.sparse.linalg as spla

    setup = dj.model.Setup(box(40, 15, 15, 1.0, 0.375, 0.375))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True, phase=PHASE)
    setup.damping(**RAYLEIGH)
    structure = setup.build()
    assert structure.dofmap.n_free == 30720
    f = np.linspace(50.0, 2000.0, 20)
    dj.linalg.STORE.clear()
    began = time.perf_counter()
    result = dj.analysis.harmonic_analysis(structure, None, {"frequency": f})
    jax.block_until_ready(result.displacement)
    elapsed = time.perf_counter() - began
    K, M = structure.stiffness(), structure.mass()
    load = np.asarray(structure.load()) * np.exp(1j * PHASE)
    for k in (0, 9, 19):
        w = 2 * np.pi * f[k]
        C = RAYLEIGH["mass"] * M.values + RAYLEIGH["stiffness"] * K.values
        Z = K.with_values(K.values - w**2 * M.values + 1j * w * C).to_scipy()      # on the pattern of K
        expected = spla.spsolve(Z, load, permc_spec="MMD_AT_PLUS_A")
        assert relative_error(free(structure, result.displacement[k]), expected) < 1e-10
    print(f"30720 dofs x 20 frequencies: {elapsed:.1f} s, STORE {dj.linalg.STORE.nbytes() / 1e9:.2f} GB")
