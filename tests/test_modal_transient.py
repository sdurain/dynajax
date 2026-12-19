"""The transient of a structure on its modes (``transient_settings(modes=n)``, task T02.7, decision
``docs/decisions/2026-12-11-modal-transient.md``) and the modal damping ratio (``Setup.damping(..., ratio=)``).

The references are independent of the analysis: the eigenpairs of the dense K and M of the free dofs by
``scipy.linalg.eigh`` (every mode), the damped oscillator of each mode in closed form, the modal equations integrated
by ``scipy.integrate.solve_ivp`` on their state form, the static correction K^-1 f - Phi Lambda^-1 Phi^T f in NumPy,
the full transient analysis (generalized-alpha is invariant under the change of basis to the modes), central
differences of the analysis itself for the derivatives. The fields are compared through Phi q, which does not depend
on the sign of the modes.
"""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.integrate
import scipy.linalg

import dyna_jax as dj
from box import box
from devices import gpu_equals_cpu, on_the_gpu
from helpers import pressed_block

#: Steel in SI units.
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
#: The beam of `helpers.clamped_beam`: a hex8 cantilever 0.6 x 0.1 x 0.15 m of 6 x 2 x 3 cells, clamped on x = 0
#: (216 free dofs), its bending frequencies distinct.
MESH = box(6, 2, 3, 0.6, 0.1, 0.15)
#: The nodes off the clamp, and a node of the tip.
FREE = np.flatnonzero(MESH.nodes[:, 0] > 1e-9)
TIP = int(MESH.node_sets["x1"][0])
#: The cells of the half x < 0.3 (the damped material "root").
ROOT = np.flatnonzero(MESH.nodes[next(iter(MESH.cells.values()))].mean(axis=1)[:, 0] < 0.3)


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def beam(*, ratio=None, rayleigh=None, root=None, field=None, velocity=None, clamped=True, tie=False):
    """The beam: the material "steel", the displacement "clamp" (x0), the force "tip" (x1, z = -1000 N in all); with
    ``field`` the force "field" [n_nodes, 3] on the nodes off the clamp; with ``ratio`` or ``rayleigh`` (mass,
    stiffness) the damping of the structure; with ``root`` (mass, stiffness) the material "root", steel damped so, on
    the cells `ROOT` ("steel" on the others); with ``velocity`` the initial velocity "throw" (x1, z); with ``tie`` the
    linear relation "tie", u_z = u_y at each node of x1."""
    setup = dj.model.Setup(MESH)
    setup.material("steel", **STEEL)
    if root is not None:
        setup.material("root", **STEEL, damping_mass=root[0], damping_stiffness=root[1])
        setup.assign("root", ROOT)
        setup.assign("steel", np.setdiff1d(np.arange(MESH.n_cells), ROOT))
    if clamped:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    if tie:
        setup.constraint("tie", [("x1", "z", 1.0), ("x1", "y", -1.0)])
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    if field is not None:
        setup.force("field", nodes=FREE, x=field[:, 0], y=field[:, 1], z=field[:, 2])
    if ratio is not None or rayleigh is not None:
        alpha, beta = rayleigh or (0.0, 0.0)
        setup.damping(mass=alpha, stiffness=beta, ratio=ratio or 0.0)
    if velocity is not None:
        setup.initial_velocity("throw", nodes="x1", z=velocity)
    return setup.build()


def dense(A):
    return np.asarray(A.todense())


def eigenpairs(structure):
    """(omega^2 [n_free], Phi [n_free, n_free] normalized to M, K, M): every eigenpair of the dense K and M."""
    K, M = dense(structure.stiffness()), dense(structure.mass())
    w2, phi = scipy.linalg.eigh(K, M)
    return w2, phi, K, M


def free_dofs(structure, field):
    """The free dofs of nodal fields [n_t, n_nodes, d] -> [n_t, n_free]."""
    return np.asarray(jax.vmap(structure.dofmap.restrict)(field))


def relative(got, exact):
    return float(np.abs(np.asarray(got) - exact).max() / np.abs(exact).max())


def settings(**kwargs):
    return dj.analysis.transient_settings(**kwargs)


def oscillators(w2, zeta, q0, v0, t):
    """The free motion of the damped oscillators q'' + 2 zeta w q' + w^2 q = 0 from q0, v0 [n] at the times t [n_t]:
    [n_t, n]."""
    w = np.sqrt(w2)
    wd = w * np.sqrt(1.0 - zeta**2)
    t = np.asarray(t)[:, None]
    decay = np.exp(-zeta * w * t)
    return decay * (q0 * (np.cos(wd * t) + zeta * w / wd * np.sin(wd * t)) + v0 / wd * np.sin(wd * t))


# ----------------------------------------------------------------------------------------------- the references
def test_generalized_alpha_on_the_modes_equals_the_full_analysis():
    """Generalized-alpha is linear and invariant under a change of basis: on n_free - 1 = 215 modes (the dense method),
    under a load orthogonal to the highest mode (a random field f - (phi_n^T f) M phi_n, a force per node, its amplitude
    on the path), Rayleigh's damping on every cell (C_r diagonal), from rest and without the static correction, the
    displacements, velocities, accelerations and reactions equal those of the full analysis of the same steps to 1e-10
    of their largest (measured 3.7e-12, 6.6e-12, 4.0e-12 and 3.4e-12)."""
    plain = beam()
    w2, phi, K, M = eigenpairs(plain)
    f = np.random.default_rng(0).standard_normal(w2.size)
    last = phi[:, -1]
    f = f - (last @ f) * (M @ last)
    field = np.asarray(plain.dofmap.expand(jnp.asarray(f)))
    structure = beam(field=field, rayleigh=(20.0, 2e-6))
    t = np.linspace(0.0, 4e-3, 41)
    amplitude = np.sin(2 * np.pi * 400.0 * t)[:, None]
    path = {"time": t, **{f"field.{c}": amplitude * field[:, i] for i, c in enumerate("xyz")}}
    values = {"tip.z": 0.0}
    full = dj.analysis.transient_analysis(structure, values, path)
    modal = dj.analysis.transient_analysis(structure, values, path, settings=settings(
        modes=w2.size - 1, residual=False, modal=dj.analysis.modal_settings(method="dense")))
    for name in ("displacement", "velocity", "acceleration", "reactions"):
        assert relative(getattr(modal, name), np.asarray(getattr(full, name))) < 1e-10, name


def test_a_step_load_against_the_damped_oscillators():
    """A step of the tip force from rest, the modal damping ratio zeta = 0.02 alone, 4 modes without the static
    correction, at rho_inf = 1: Phi q against the damped oscillators of the 4 lowest modes of ``scipy.linalg.eigh``,
    q_j = (F_j / omega_j^2) (1 - e^(-zeta omega_j t) (cos omega_dj t + zeta / sqrt(1 - zeta^2) sin omega_dj t)):
    of order 2 in the step (measured 2.000 and 2.000, in [1.8, 2.2]), 1.3e-5 of the largest displacement at the
    finest step (below 1e-4)."""
    structure = beam(ratio=0.02)
    w2, phi, K, M = eigenpairs(structure)
    w2, phi = w2[:4], phi[:, :4]
    f = np.asarray(structure.load())
    T = 2 * np.pi / np.sqrt(w2[0])
    t = np.linspace(0.0, 2 * T, 21)
    exact = (oscillators(w2, 0.02, -(phi.T @ f) / w2, 0.0, t) + (phi.T @ f) / w2) @ phi.T
    errors = []
    for substeps in (40, 80, 160):
        result = dj.analysis.transient_analysis(structure, None, {"time": t}, settings=settings(
            modes=4, residual=False, rho_inf=1.0, substeps=substeps))
        errors.append(relative(free_dofs(structure, result.displacement), exact))
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert np.all((1.8 < orders) & (orders < 2.2)), (errors, orders)
    assert errors[-1] < 1e-4


def test_a_damped_material_and_the_ratio_against_solve_ivp():
    """The damped material of the root half, the damping of the structure on every cell and the ratio zeta = 0.03
    (C_r = Phi^T C Phi + diag(2 zeta omega), full), a load as a function of time, 6 modes by Tsit5 at rtol 1e-10: Phi q
    against the modal equations of ``scipy.linalg.eigh`` integrated by ``scipy.integrate.solve_ivp`` (DOP853, rtol =
    atol = 1e-12 on their state form) to 1e-7 of the largest displacement (measured 4.4e-12)."""
    structure = beam(ratio=0.03, rayleigh=(5.0, 1e-6), root=(40.0, 4e-6))
    w2, phi, K, M = eigenpairs(structure)
    n = 6
    w2, phi = w2[:n], phi[:, :n]
    C = dense(structure.damping())
    Cr = phi.T @ C @ phi + np.diag(2 * 0.03 * np.sqrt(w2))
    assert np.abs(Cr - np.diag(np.diag(Cr))).max() > 1e-3 * np.abs(Cr).max()        # coupled by the root
    f = np.asarray(structure.load()) / -1000.0                                          # the load of tip.z = 1
    omega = 2 * np.pi * 300.0
    t = np.linspace(0.0, 5e-3, 51)

    def field(_, y):
        q, v = y[:n], y[n:]
        return np.concatenate([v, phi.T @ f * (-1000.0 * np.sin(omega * _)) - Cr @ v - w2 * q])

    ivp = scipy.integrate.solve_ivp(field, (t[0], t[-1]), np.zeros(2 * n), method="DOP853", t_eval=t, rtol=1e-12,
                                    atol=1e-12 * 1e-6)
    exact = ivp.y[:n].T @ phi.T
    path = {"time": t, "tip.z": lambda s: -1000.0 * jnp.sin(omega * s)}
    result = dj.analysis.transient_analysis(structure, None, path, settings=settings(
        modes=n, residual=False, scheme="Tsit5", rtol=1e-10, atol=1e-14))
    error = relative(free_dofs(structure, result.displacement), exact)
    print(f"a damped material and the ratio against solve_ivp: {error:.1e}")
    assert error < 1e-7


def test_the_static_correction_of_a_slow_load():
    """A slow load (a smooth step of the tip force over 20 periods of the first mode, then held 10 periods; zeta =
    0.05) on 5 modes: with the static correction the end equals the static analysis of the same force to 1e-6
    (measured 1.8e-7); without it the truncation misses 7.6e-3 of it (> 1e-3). The correction, the difference of
    the two analyses (the same q), equals K^-1 f - Phi Lambda^-1 Phi^T f of ``scipy.linalg.eigh`` in NumPy to 1e-9 of
    it (measured 2.8e-10: the correction is about 1/200 of the displacement, the difference of two terms of its size)
    and to 1e-11 of the static displacement (measured 1.9e-12). The modes by Lanczos on both devices (on the GPU the
    default is LOBPCG, task T01.4, whose modes exact to about 1e-11 make 4.2e-9 of the correction there)."""
    structure = beam(ratio=0.05)
    w2, phi, K, M = eigenpairs(structure)
    T = 2 * np.pi / np.sqrt(w2[0])
    t = np.linspace(0.0, 30 * T, 301)
    s = np.clip(t / (20 * T), 0.0, 1.0)
    ramp = -1000.0 * (6 * s**5 - 15 * s**4 + 10 * s**3)
    path = {"time": t, "tip.z": ramp}
    static = dj.analysis.static_analysis(structure).displacement
    lanczos = dj.analysis.modal_settings(method="lanczos")
    corrected = dj.analysis.transient_analysis(structure, None, path, settings=settings(modes=5, substeps=4,
                                                                                         modal=lanczos))
    truncated = dj.analysis.transient_analysis(structure, None, path, settings=settings(modes=5, substeps=4,
                                                                                         residual=False, modal=lanczos))
    assert relative(corrected.displacement[-1], np.asarray(static)) < 1e-6
    assert relative(truncated.displacement[-1], np.asarray(static)) > 1e-3
    f = np.asarray(structure.load()) / -1000.0
    k = 150
    F = ramp[k] * f
    kept = phi[:, :5]
    residual = np.linalg.solve(K, F) - kept @ ((kept.T @ F) / w2[:5])
    got = free_dofs(structure, corrected.displacement[k:k + 1] - truncated.displacement[k:k + 1])[0]
    assert relative(got, residual) < 1e-9
    assert np.abs(got - residual).max() < 1e-11 * np.abs(np.asarray(static)).max()


# ----------------------------------------------------------------------------------------------- the starts
def test_the_starts_static_restart_and_velocities():
    """From a `StaticResult` (the beam bent by the tip force, then released): Phi q against the free damped
    oscillators from q0 = Phi^T M u0 (zeta = 0.02, 5 modes, Tsit5 at rtol 1e-12) to 1e-8 of the largest
    displacement (measured 8.1e-12). A restart from the `TransientState` of the middle instant equals the run in one
    go to 1e-12 (measured 1.0e-15: its modal state, the same modes bit for bit). The same state restarted at another
    E (other modes: the signature of its basis differs) is projected: it equals the start from its fields
    {"displacement", "velocity"} to 1e-12 (measured 0), and differs from the restart at the first E (0.31). From the
    declared initial velocities (the tip at 1 m/s): against the oscillators from q0' = Phi^T M v0 to 1e-8 (measured
    8.7e-12)."""
    zeta = 0.02
    structure = beam(ratio=zeta, velocity=1.0)
    w2, phi, K, M = eigenpairs(structure)
    n = 5
    w2, phi = w2[:n], phi[:, :n]
    T = 2 * np.pi / np.sqrt(w2[0])
    t = np.linspace(0.0, 2 * T, 41)
    tsit5 = settings(modes=n, scheme="Tsit5", rtol=1e-12, atol=1e-16)
    preload = dj.analysis.static_analysis(structure)
    u0 = np.asarray(structure.dofmap.restrict(preload.displacement))
    values = {"tip.z": 0.0, "throw.z": 0.0}
    released = dj.analysis.transient_analysis(structure, values, {"time": t}, preload, settings=tsit5)
    exact = oscillators(w2, zeta, phi.T @ M @ u0, 0.0, t) @ phi.T
    assert relative(free_dofs(structure, released.displacement), exact) < 1e-8

    whole = dj.analysis.transient_analysis(structure, values, {"time": t}, preload, settings=settings(modes=n))
    middle = jax.tree.map(lambda a: a[20], whole.state)
    assert set(middle.history["modes"]) == {"q", "v", "a", "forces", "applied", "eigenvalues", "sums"}
    again = dj.analysis.transient_analysis(structure, values, {"time": t[20:]}, middle, settings=settings(modes=n))
    assert relative(again.displacement, np.asarray(whole.displacement[20:])) < 1e-12
    stiffer = {**values, "steel.E": 1.1 * STEEL["E"]}
    other = dj.analysis.transient_analysis(structure, stiffer, {"time": t[20:]}, middle, settings=settings(modes=n))
    fields = {"displacement": middle.displacement, "velocity": middle.velocity}
    given = dj.analysis.transient_analysis(structure, stiffer, {"time": t[20:]}, fields, settings=settings(modes=n))
    assert relative(other.displacement, np.asarray(given.displacement)) < 1e-12
    assert relative(other.displacement, np.asarray(again.displacement)) > 1e-3

    thrown = dj.analysis.transient_analysis(structure, {"tip.z": 0.0}, {"time": t}, settings=tsit5)
    v0 = np.asarray(structure.dofmap.restrict(structure._velocity(structure.values)))
    exact = oscillators(w2, zeta, 0.0 * w2, phi.T @ M @ v0, t) @ phi.T
    assert relative(free_dofs(structure, thrown.displacement), exact) < 1e-8


# ----------------------------------------------------------------------------------------------- the energy
def test_the_energy_balance_of_the_modes():
    """At rho_inf = 1 on 8 modes, a load on the path, Rayleigh's damping and the ratio: the balance kinetic + strain -
    external + damping + numerical of `TransientResult.energy` is zero to 1e-10 of the injected energy (the numerical
    part measured 1.2e-15 of it); the dissipated energy equals the integral of v_f^T P v_f over the saved states by
    the trapezoidal rule (P = M Phi C_r Phi^T M of ``scipy.linalg.eigh``) to the order of the step (4.9e-5 of it,
    below 1e-3)."""
    zeta = 0.02
    structure = beam(ratio=zeta, rayleigh=(10.0, 1e-6))
    w2, phi, K, M = eigenpairs(structure)
    n = 8
    w2, phi = w2[:n], phi[:, :n]
    C = dense(structure.damping())
    P = M @ phi @ (phi.T @ C @ phi + np.diag(2 * zeta * np.sqrt(w2))) @ phi.T @ M
    t = np.linspace(0.0, 4e-3, 801)
    path = {"time": t, "tip.z": -1000.0 * np.sin(2 * np.pi * 500.0 * t)}
    result = dj.analysis.transient_analysis(structure, None, path, settings=settings(modes=n, rho_inf=1.0))
    energy = {key: np.asarray(value) for key, value in result.energy.items()}
    injected = np.abs(energy["external"]).max()
    assert np.abs(energy["numerical"]).max() < 1e-10 * injected
    v = free_dofs(structure, result.velocity)
    power = np.einsum("ti,ij,tj->t", v, P, v)
    dissipated = scipy.integrate.trapezoid(power, t)
    assert abs(dissipated - energy["damping"][-1]) < 1e-3 * energy["damping"][-1]


# ----------------------------------------------------------------------------------------------- the derivatives
def test_the_derivatives_in_the_ratio_e_and_the_force():
    """The dissipated energy at the end plus the sum of the observed tip displacements, on 6 modes with the static
    correction: its derivatives in "damping.ratio", "steel.E" (through the modes and the factorization of K) and
    the amplitude of the force on the path by the reverse mode against central differences of the analysis to 1e-6
    (measured 3.7e-11, 3.7e-9, 2.9e-12; the gradient in E makes 6 bordered factorizations, one per mode, and that of
    K: `linalg.STORE.created`); the forward mode equals the reverse one to 1e-10 (measured 6.9e-14); ``jax.vmap``
    over the ratio equals the loop to 1e-13 (measured 0)."""
    structure = beam(ratio=0.02, rayleigh=(10.0, 1e-6))
    t = np.linspace(0.0, 2e-3, 41)
    pulse = np.sin(2 * np.pi * 800.0 * t)
    observe = {"tip": lambda r: r.displacement[TIP, 2]}

    def loss(x, derivatives="reverse"):
        values = {"damping.ratio": 0.02 * x["damping.ratio"], "steel.E": STEEL["E"] * x["steel.E"]}
        path = {"time": t, "tip.z": 1000.0 * x["tip.z"] * pulse}
        result = dj.analysis.transient_analysis(structure, values, path, observe=observe, settings=settings(
            modes=6, derivatives=derivatives))
        return result.energy["damping"][-1] * 1e3 + jnp.sum(result.observed["tip"]) * 1e4

    x = {"damping.ratio": 1.0, "steel.E": 1.0, "tip.z": -1.0}
    reverse = jax.grad(loss)(x)
    for key in x:
        eps = 1e-4
        up, down = dict(x), dict(x)
        up[key], down[key] = x[key] + eps, x[key] - eps
        fd = (float(loss(up)) - float(loss(down))) / (2 * eps)
        assert abs(float(reverse[key]) - fd) < 1e-6 * abs(fd), key
    direction = {key: 1.0 for key in x}
    _, forward = jax.jvp(lambda x: loss(x, "forward"), (x,), (direction,))
    assert abs(float(forward) - sum(float(v) for v in reverse.values())) < 1e-10 * abs(float(forward))

    path = {"time": t, "tip.z": -1000.0 * pulse}

    def damping(ratio):
        return dj.analysis.transient_analysis(structure, {"damping.ratio": ratio}, path,
                                              settings=settings(modes=6)).energy["damping"][-1]

    ratios = jnp.array([0.01, 0.02, 0.05])
    mapped = jax.vmap(damping)(ratios)
    loop = np.array([float(damping(r)) for r in ratios])
    assert relative(mapped, loop) < 1e-13


# ----------------------------------------------------------------------------------------------- the refusals
def test_the_settings_of_the_modes():
    """The settings of the modes are checked before any array, and their dict (``dataclasses.asdict``) builds them
    again; their messages say what to do."""
    from dataclasses import asdict
    given = settings(modes=12, modal=dj.analysis.modal_settings(method="dense"))
    assert given.residual is True and given.modal.method == "dense"
    assert settings(**asdict(given)) == given
    with raises(ValueError, "residual is the static correction of the modes left out by modes=n"):
        settings(residual=True)
    with raises(ValueError, "modal is the setting of the modes of modes=n"):
        settings(modal=dj.analysis.modal_settings())
    with raises(ValueError, "the step of generalized-alpha on the modes is a diagonal solve: take "
                            "scheme='generalized-alpha' or a solver of Diffrax"):
        settings(modes=4, scheme="central-difference")
    with raises(ValueError, "modes must be an integer >= 1"):
        settings(modes=0)
    with raises(ValueError, "residual=False factorizes nothing"):
        settings(modes=4, residual=False, backend="superlu")
    with raises(ValueError, "sets the solve of the step matrix of a structure"):
        settings(modes=4, preconditioner="jacobi")
    with raises(ValueError, "modal normalization='max' refused"):
        settings(modes=4, modal=dj.analysis.modal_settings(normalization="max"))
    with raises(TypeError, "modal takes what dj.analysis.modal_settings(...) returns"):
        settings(modes=4, modal="dense")


def test_the_refusals_of_the_modes_and_of_the_ratio():
    """What the modes do not take (a contact, a correction, a moving support, a reduced or matrix model, a free
    structure with the static correction, as many modes as free dofs) and a modal damping ratio in an analysis of
    every dof (the transient without modes, also traced, the harmonic analysis, ``linearize``, ``reduce``): each
    message names what to do."""
    t = np.linspace(0.0, 1e-3, 11)
    modes = settings(modes=4)
    structure = beam(ratio=0.02)
    with raises(ValueError, "a modal damping ratio is a damping of the modes, which transient_analysis does not "
                            "take; take settings modes=n"):
        dj.analysis.transient_analysis(structure, None, {"time": t})
    undamped = dj.analysis.transient_analysis(structure, {"damping.ratio": 0.0}, {"time": t})
    assert undamped.displacement.shape == (11, MESH.n_nodes, 3)
    with pytest.raises(Exception, match="which transient_analysis does not take"):
        jax.vmap(lambda z: dj.analysis.transient_analysis(structure, {"damping.ratio": z}, {"time": t}).displacement[
            -1, TIP, 2])(jnp.array([0.0, 0.01]))
    zero = jax.vmap(lambda z: dj.analysis.transient_analysis(structure, {"damping.ratio": z}, {"time": t}).displacement[
        -1, TIP, 2])(jnp.zeros(2))
    np.testing.assert_allclose(np.asarray(zero), float(undamped.displacement[-1, TIP, 2]), rtol=1e-13)
    with raises(ValueError, "which harmonic_analysis does not take"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": np.array([10.0, 20.0])})
    static = dj.analysis.static_analysis(structure)
    with raises(ValueError, "which linearize does not take"):
        dj.analysis.linearize(structure, static)
    assert dj.analysis.linearize(structure, static, {"damping.ratio": 0.0}).stiffness is not None
    with raises(ValueError, "which reduce does not take"):
        dj.reduction.reduce(np.eye(structure.dofmap.n_free)[:, :3], structure)
    with raises(ValueError, "a correction is a force of the nodal fields (t, u, v): not with modes"):
        dj.analysis.transient_analysis(structure, None, {"time": t}, settings=modes, correction=lambda t, u, v: u)
    with raises(ValueError, "an imposed motion along the path needs the full structure"):
        dj.analysis.transient_analysis(structure, None, {"time": t, "clamp.z": 1e-4 * t}, settings=modes)
    with raises(ValueError, f"modes={216} superposes fewer modes than the 216 free dofs"):
        dj.analysis.transient_analysis(structure, None, {"time": t}, settings=settings(modes=216))
    loose = beam(clamped=False)
    with raises(ValueError, "residual=True needs K invertible: the structure is not held; take residual=False"):
        dj.analysis.transient_analysis(loose, None, {"time": t}, settings=modes)
    with raises(ValueError, "residual=True needs K invertible: the structure is not held; take residual=False"):
        dj.analysis.transient_analysis(beam(clamped=False, tie=True), None, {"time": t}, settings=modes)
    tied = dj.analysis.transient_analysis(beam(tie=True), None, {"time": t}, settings=modes)
    assert np.all(np.isfinite(np.asarray(tied.displacement)))
    free = dj.analysis.transient_analysis(loose, None, {"time": t}, settings=settings(modes=8, residual=False))
    assert np.all(np.isfinite(np.asarray(free.displacement)))
    _, contact, _ = pressed_block(rho=1.0)
    with raises(ValueError, "modal superposition is linear: a structure with contact takes the full structure"):
        dj.analysis.transient_analysis(contact, None, {"time": t}, settings=modes)
    model = dj.model.MatrixModel(np.eye(3) * 4.0, np.eye(3))
    with raises(ValueError, "a MatrixModel takes its matrices as given"):
        dj.analysis.transient_analysis(model, None, {"time": t}, settings=modes)
    plain = beam()
    K, M = plain.stiffness(), plain.mass()
    reduced = dj.reduction.reduce(dj.analysis.modal_analysis(K, M, 4).modes, plain)
    with raises(ValueError, "a reduced model is already on its basis"):
        dj.analysis.transient_analysis(reduced, None, {"time": t}, settings=modes)


# ----------------------------------------------------------------------------------------------- the devices
@pytest.mark.gpu
def test_the_modes_on_the_gpu_equal_the_cpu():
    """20 modes by the dense method, without the static correction (the analysis in JAX alone): the tip at the end and
    its gradient in E to 1e-10 of themselves, the displacements and the strain energy to 1e-10 of their largest (each
    divided by it: the dofs near the clamp are round-off), on the GPU against the CPU (measured 9.9e-12, 2.1e-12,
    5.5e-12, 2.8e-12; the V100S and the socket 0 under the load of two checks: the first call 16.9 s on the CPU and
    91.0 s on the GPU, its compilation, then 0.13 and 0.90 s: 216 dofs and 20 modes are too few for the card)."""
    structure = beam(ratio=0.02)
    t = np.linspace(0.0, 4e-3, 81)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}
    modes = settings(modes=20, residual=False, modal=dj.analysis.modal_settings(method="dense"))

    def run(E):
        def tip(E):
            result = dj.analysis.transient_analysis(structure, {"steel.E": E}, path, settings=modes)
            return result.displacement[-1, TIP, 2], result
        (value, result), grad = jax.value_and_grad(tip, has_aux=True)(E)
        u, strain = result.displacement, result.energy["strain"]
        return value, grad, u / jnp.abs(u).max(), strain / jnp.abs(strain).max()

    gpu_equals_cpu(run, jnp.asarray(STEEL["E"]), rtol=1e-10, atol=1e-10)


# ----------------------------------------------------------------------------------------------- the time
@pytest.mark.slow
def test_a_large_box_on_thirty_modes_against_the_full_analysis():
    """A hex8 block 2 x 0.5 x 1 m of 40 x 10 x 20 cells clamped on x = 0 (27 720 free dofs), a pulse of the tip force
    (a half sine of 2 ms), 2000 steps of generalized-alpha (201 instants, 10 substeps), the tip observed: on 30 modes
    with the static correction against the full analysis, the observation within 1.6e-4 of its largest (measured; no
    strict tolerance, the truncation: asserted below 2e-2), the analysis on the modes faster on the CPU (measured on
    the socket 0, one BLAS thread, under the load of two checks: the first call 10.9 s against 121.6 s, then 6.6 s
    against 104.2 s, 15.7 times). On the V100S both take the same time (14.3 against 15.2 s, then 6.9 against 8.1 s:
    the full step is a Jacobi CG on the card, the modes are Lanczos's on the host): the time is not asserted there."""
    import time

    mesh = box(40, 10, 20, 2.0, 0.5, 1.0)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1e5, total=True)
    structure = setup.build()
    tip = int(mesh.node_sets["x1"][0])
    t = np.linspace(0.0, 0.04, 201)
    path = {"time": t, "tip.z": -1e5 * np.where(t < 2e-3, np.sin(np.pi * t / 2e-3), 0.0)}
    observe = {"tip": lambda r: r.displacement[tip, 2]}

    def run(**kwargs):
        start = time.perf_counter()
        result = dj.analysis.transient_analysis(structure, None, path, observe=observe,
                                                settings=settings(substeps=10, **kwargs))
        return np.asarray(result.observed["tip"]), time.perf_counter() - start

    full, full_s = run()
    modal, modal_s = run(modes=30)
    assert relative(modal, full) < 2e-2
    if not on_the_gpu():
        assert modal_s < full_s, (modal_s, full_s)
