"""The solvers of Diffrax on a reduced model (task TR2, decision ``docs/decisions/2026-12-04-reduced-adaptive.md``):
``transient_analysis(reduced, ..., settings=transient_settings(scheme="Tsit5", rtol=, atol=))``, the first-order form
of a structure (`analysis._explicit`) on the coordinates of the reduced model.

The references are independent of the reduced model and of its first-order form:

* the exponential of the full state space (``scipy.linalg.expm``) of the console of ``test_transient.py`` reduced on
  all its modes;
* Tsit5 of Diffrax on the reduced matrices written in the tests (`helpers.matrix_motion`: reduce(modes, K), (M), C_r
  and Phi^T f(t)) for example 03 reduced on 12 modes, and generalized-alpha at 500 substeps (case C of the decision of
  TR1);
* the modal solution in closed form of the beam whose clamp moves as a function of time (``test_imposed_motion_function
  .py``), the beam reduced on all its modes;
* generalized-alpha at many substeps for Kvaerno5 on a stiff reduced model (12 modes and the static mode of a point
  force);
* the structure itself by Tsit5 on the consistent mass for the frictionless contact of two blocks (a complete basis);
* central finite differences for the derivatives, ``jax.grad`` for ``jax.jacfwd``, the loop for ``jax.vmap``;
* the CPU for the GPU.
"""
import re

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from helpers import matrix_motion, reduction
from test_imposed_motion_function import cubed, duration, frequency, oracle
from test_reduced_model import two_blocks, worst
from test_reduced_transient import TIME
from test_transient import console
from test_transient_analysis import beam

#: on the CPU (the factorization of the full model) also with DYNA_JAX_GPU=1 (conftest), but the test marked gpu
pytestmark = pytest.mark.usefixtures("on_the_cpu")
#: The cantilever of example 03 (``examples/common.py``): length, width, height [m], steel.
L, B, H = 1.0, 0.10, 0.05
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
#: Example 03: the duration, the half-sine impact on the tip and its total force [N].
DURATION, IMPACT, PEAK = 0.005, 1e-3, -1000.0


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def settings(**kwargs):
    return dj.analysis.transient_settings(**kwargs)


def signal(t):
    """The half-sine impact of example 03, 1 over its first `IMPACT` seconds, 0 after."""
    return jnp.where(t <= IMPACT, jnp.sin(jnp.pi * t / IMPACT), 0.0)


def impact(t):
    """The tip force of example 03 [N], a function of time."""
    return PEAK * signal(t)


# ------------------------------------------------------------------------------------------- the console
def test_all_modes_against_the_state_space():
    """The console of ``test_transient.py`` (24 free dofs, Rayleigh 5 M + 2e-6 K) reduced on all its modes, the ramp of
    its tip force a function of time: Tsit5 at rtol 1e-10 (atol 1e-14, on the coordinates) and Dopri8 given as an
    instance against the exponential of the full state space (``scipy.linalg.expm``), relative to the largest
    displacement: 1e-10 (measured 1.7e-11 for both: a floor of the reference and of the basis, the same at rtol 1e-8 and
    1e-12, where generalized-alpha at 200 substeps gives 1.0e-7); ``iterations`` 0 and ``steps`` the accepted ones
    (263 for Tsit5); the energy balance integrated with the motion, its rest the error of the solver (below 1e-10 of
    the kinetic energy; measured 4.7e-14 and 2.3e-16; Dopri8 in 56 steps)."""
    case = console()
    for scheme in ("Tsit5", dfx.Dopri8()):
        run = dj.analysis.transient_analysis(case.reduced, None, case.path,
                                             settings=settings(scheme=scheme, rtol=1e-10, atol=1e-14))
        gap = case.gap(run)
        energy = run.energy
        numerical = float(np.abs(np.asarray(energy["numerical"])).max() / np.max(energy["kinetic"]))
        print("all modes against expm:", scheme, gap, int(run.steps.sum()), numerical)
        assert run.status == dfx.RESULTS.successful
        assert gap < 1e-10 and numerical < 1e-10
        assert int(run.iterations.sum()) == 0 and int(run.steps[0]) == 0 and np.all(np.asarray(run.steps[1:]) >= 1)


# ------------------------------------------------------------------------------------------- example 03
@pytest.fixture(scope="module")
def cantilever():
    """Example 03: the cantilever of 6 x 2 x 1 hex8 (``examples/common.py``), Rayleigh's damping of 2 % on its modes 1
    and 4, reduced on its 12 lowest modes; ``(structure, modal, damping, reduced, corner)``, ``corner`` the node of the
    tip at y = z = 0."""
    mesh = box(6, 2, 1, L, B, H)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=PEAK, total=True)
    setup.damping()
    structure = setup.build()
    modal = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 12)
    w_a, w_b = 2 * np.pi * float(modal.frequencies[0]), 2 * np.pi * float(modal.frequencies[3])
    damping = {"damping.mass": 2 * 0.02 * w_a * w_b / (w_a + w_b), "damping.stiffness": 2 * 0.02 / (w_a + w_b)}
    reduced = dj.reduction.reduce(modal.modes, structure, damping)
    corner = int(mesh.nodes_where(lambda x, y, z: (x == L) & (y == 0.0) & (z == 0.0))[0])
    return structure, modal, damping, reduced, corner


def example_03(cantilever, scheme_settings):
    """The tip deflection [501] of example 03 reduced, under ``scheme_settings``, and its result."""
    _, _, _, reduced, corner = cantilever
    k = int(np.searchsorted(reduced.nodes, corner))
    run = dj.analysis.transient_analysis(reduced, None, {"time": jnp.linspace(0.0, DURATION, 501), "tip.z": impact},
                                         settings=scheme_settings, observe={"tip": lambda r: r.displacement[k, 2]})
    return np.asarray(run.observed["tip"]), run


def test_example_03_against_the_reduced_matrices(cantilever):
    """Example 03 reduced on 12 modes by Tsit5 at rtol 1e-10 (atol 1e-14), the impact a function of time, against
    Tsit5 of Diffrax at rtol 1e-12 on the reduced matrices written in the test (`helpers.matrix_motion`: reduce(modes,
    K), reduce(modes, M), C_r = alpha M_r + beta K_r, Phi^T f times the impact): the tip deflection to 1e-10 of its peak
    (measured 1.1e-12 to 2.4e-12, 1709 steps: the reference of the reduced model before task TR1, now on the reduced
    model itself)."""
    structure, modal, damping, _, corner = cantilever
    tip, run = example_03(cantilever, settings(scheme="Tsit5", rtol=1e-10, atol=1e-14))
    modes = modal.modes
    K, M = dj.reduction.reduce(modes, structure.stiffness()), dj.reduction.reduce(modes, structure.mass())
    C = damping["damping.mass"] * M + damping["damping.stiffness"] * K
    f = dj.reduction.reduce(modes, structure.load())
    q = matrix_motion(K, M, jnp.linspace(0.0, DURATION, 501), lambda t: f * signal(t), C=C, dt0=1e-7)
    expected = np.asarray(q @ modes[structure.dofmap.free_dofs(np.array([corner]), "z")[0]])
    gap = np.abs(tip - expected).max() / np.abs(expected).max()
    print("example 03 against the reduced matrices:", gap, int(run.steps.sum()))
    assert gap < 1e-10


@pytest.mark.slow
def test_example_03_against_generalized_alpha(cantilever):
    """Example 03 reduced by Tsit5 at rtol 1e-10 against generalized-alpha at rho_inf 1 and 500 substeps (250 000
    steps; case C of the decision of TR1: 7.9e-10 against the old Tsit5 at rtol 1e-11): the tip deflection to 5e-9 of
    its peak (measured 8.0e-10), and generalized-alpha at its 5 substeps of example 03 (rho_inf 0.5) within 1e-4 of
    it (measured 1.06e-5: the error of the steps that Tsit5 measures, as a reference of example 03)."""
    tip, _ = example_03(cantilever, settings(scheme="Tsit5", rtol=1e-10, atol=1e-14))
    fine, _ = example_03(cantilever, settings(rho_inf=1.0, substeps=500))
    coarse, _ = example_03(cantilever, settings(substeps=5))
    peak = np.abs(tip).max()
    gaps = np.abs(fine - tip).max() / peak, np.abs(coarse - tip).max() / peak
    print("example 03, generalized-alpha against Tsit5:", gaps)
    assert gaps[0] < 5e-9 and gaps[1] < 1e-4


# ------------------------------------------------------------------------------------------- a support
def test_a_support_as_a_function():
    """The beam of ``test_imposed_motion_function.py`` reduced on all its modes (``scipy.linalg.eigh`` of its dense K
    and M), its clamp moving as A sin^3(Omega t), a function of time (task TR4): Tsit5 at rtol 1e-10 (atol 1e-14) over
    three periods of its first mode on 101 instants gives the modal solution in closed form on the free dofs, to 1e-9
    of the largest value (measured 9.0e-12 in 15 129 steps, the stable step of the highest mode of the mesh: the
    accelerations of the support in the forces of the coordinates, a_q = M_r^-1 (-F_q - B^T M L a_l)); the held values
    on the motion of the clamp exactly. The same motion by samples is
    refused (their acceleration is zero between the instants), with the advice of a function or of
    generalized-alpha."""
    structure = beam()
    K, M = np.asarray(structure.stiffness().todense()), np.asarray(structure.mass().todense())
    _, modes = scipy.linalg.eigh(K, M)
    reduced = dj.reduction.reduce(modes, structure, keep="all")
    base = cubed(frequency(structure))
    t = np.linspace(0.0, duration(structure), 101)
    run = dj.analysis.transient_analysis(reduced, {"tip.z": 0.0}, {"time": t, "clamp.z": base.function},
                                         settings=settings(scheme="Tsit5", rtol=1e-10, atol=1e-14))
    truth = oracle(structure)
    exact, _ = truth.motion(t, base)
    got = np.asarray(run.displacement).reshape(t.size, -1)
    gap = np.abs(got[:, truth.free] - exact[:, truth.free]).max() / np.abs(exact[:, truth.free]).max()
    print("a support as a function:", gap, int(run.steps.sum()))
    assert gap < 1e-9
    held = got[:, ~np.isin(np.arange(got.shape[1]), truth.free)][:, 2::3]                 # z of the clamped nodes
    np.testing.assert_allclose(held, np.broadcast_to(base.exact(t)[0][:, None], held.shape), rtol=0, atol=1e-18)
    with raises(ValueError, "the imposed displacements ['clamp.z'] move along the path: a solver of Diffrax on a "
                            "reduced model (scheme='Tsit5') does not see the accelerations of their samples"):
        dj.analysis.transient_analysis(reduced, {"tip.z": 0.0}, {"time": t, "clamp.z": base.exact(t)[0]},
                                       settings=settings(scheme="Tsit5"))


# ------------------------------------------------------------------------------------------- a stiff model
def struck():
    """``(reduced, corner, omega)``: the cantilever of example 03 struck at its corner (the force "hit", -1000 N on the
    one node at x = L, y = z = 0), Rayleigh's damping of 2 % on its modes 1 and 4, reduced on its 12 lowest modes and
    the static mode of that force (`reduction.static_basis`, orthonormalized in K): a basis whose static mode is far
    above its modes; ``omega`` its lowest and highest circular frequencies (of (K_r, M_r))."""
    mesh = box(6, 2, 1, L, B, H)
    corner = mesh.nodes_where(lambda x, y, z: (x == L) & (y == 0.0) & (z == 0.0))
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("hit", nodes=corner, z=PEAK)
    setup.damping()
    structure = setup.build()
    K = structure.stiffness()
    modal = dj.analysis.modal_analysis(K, structure.mass(), 12)
    w_a, w_b = 2 * np.pi * float(modal.frequencies[0]), 2 * np.pi * float(modal.frequencies[3])
    damping = {"damping.mass": 2 * 0.02 * w_a * w_b / (w_a + w_b), "damping.stiffness": 2 * 0.02 / (w_a + w_b)}
    basis = dj.reduction.concatenate_basis([modal.modes, dj.reduction.static_basis(structure, "loads")], orthonormal=K)
    reduced = dj.reduction.reduce(basis, structure, damping)
    K_r = np.eye(reduced.n_dofs) if reduced._stiffness is None else np.asarray(reduced._stiffness)
    omega = np.sqrt(scipy.linalg.eigh(K_r, np.asarray(reduced._mass), eigvals_only=True)[[0, -1]])
    return reduced, int(np.searchsorted(reduced.nodes, corner[0])), omega


@pytest.mark.slow
def test_kvaerno5_on_a_stiff_reduced_model():
    """Kvaerno5 (rtol 1e-8, its dense Newton on the 2 (16 + 0) + 5 unknowns of the first-order form) on the struck
    cantilever (`struck`: 16 coordinates, omega from 611 to 67 545 rad/s, the static mode 110 times the first mode), the
    1 ms impact a function of time, 5 ms on 51 instants: the deflection of the struck corner against generalized-alpha
    (rho_inf 1) at 100 and 400 substeps extrapolated by Richardson (order 2: their own gap divided by about 16, checked:
    16.0), to 1e-7 of its peak (measured 1.0e-9, Tsit5 6.8e-11; generalized-alpha at 400 substeps alone 3.0e-5 from
    Tsit5 at rtol 1e-12 over 50 ms, the period error of the static mode). The steps of Tsit5 and Kvaerno5 at rtol 1e-8
    (the stiffness): measured 814 and 740 here (2650 and 2413 over 50 ms), each step of Kvaerno5 about 15 times one of
    Tsit5 on the CPU: the modes of a modal basis keep a damping ratio below 1 (Rayleigh's), the point force excites the
    static mode, and both solvers resolve it. The hazard of a load as a function of time: on 11 instants over 50 ms (5
    ms apart) Kvaerno5 steps over the impact, its stages after its end (10 steps, the motion zero, the status
    successful), where Tsit5's first steps see it: an adaptive solver sees a function at its stages only
    (`transient_settings`, ``scheme``)."""
    reduced, corner, omega = struck()
    assert 100.0 < omega[1] / omega[0] < 120.0, omega
    times = jnp.linspace(0.0, DURATION, 51)
    path = {"time": times, "hit.z": impact}
    observe = {"tip": lambda r: r.displacement[corner, 2]}

    def deflection(scheme_settings, path=path):
        run = dj.analysis.transient_analysis(reduced, None, path, settings=scheme_settings, observe=observe)
        assert run.status == dfx.RESULTS.successful
        return np.asarray(run.observed["tip"]), int(run.steps.sum())

    kvaerno, k_steps = deflection(settings(scheme="Kvaerno5", rtol=1e-8))
    tsit, t_steps = deflection(settings(scheme="Tsit5", rtol=1e-8))
    coarse, _ = deflection(settings(rho_inf=1.0, substeps=100))
    fine, _ = deflection(settings(rho_inf=1.0, substeps=400))
    peak = np.abs(fine).max()
    extrapolated = (16.0 * fine - coarse) / 15.0
    ratio = np.abs(coarse - extrapolated).max() / np.abs(fine - extrapolated).max()
    gaps = np.abs(kvaerno - extrapolated).max() / peak, np.abs(tsit - extrapolated).max() / peak
    skipped, s_steps = deflection(settings(scheme="Kvaerno5", rtol=1e-8),
                                  {"time": jnp.linspace(0.0, 10 * DURATION, 11), "hit.z": impact})
    print("a stiff reduced model:", omega, gaps, ratio, "steps Tsit5", t_steps, "Kvaerno5", k_steps, "skipped",
          s_steps, np.abs(skipped).max())
    assert 12.0 < ratio < 20.0 and gaps[0] < 1e-7 and gaps[1] < 1e-7
    assert np.abs(skipped).max() == 0.0 and s_steps == 10


# ------------------------------------------------------------------------------------------- the contact
@pytest.mark.slow
def test_the_contact_against_the_structure():
    """The two blocks of ``test_reduced_model.py`` without friction nor drive (the frictionless penalty in small
    sliding, the only contact of the first-order form), reduced on a complete basis (the full model again), by Tsit5
    at rtol 1e-10 (atol 1e-14) against the structure by Tsit5 on the consistent mass (that of the reduced model, its
    conjugate gradient at tol 1e-12), from rest, the press closing the pairs: the displacements to 1e-9 of their
    largest value, the velocities, the accelerations and the contact forces to 1e-8 (measured 5.4e-11, 1.0e-9, 2.3e-9,
    5.3e-10: the two solvers take their own steps, their norms on other unknowns), the statuses equal, the energies to
    1e-10 of the largest (measured 1.4e-11). The steps collapse where pairs open or close (the force of a pair has a
    kink at its closing, which an adaptive solver of high order meets by smaller steps): measured 7 per interval before
    the contact, 62 and 112 in the intervals where the pairs close, 32 to 36 after (the springs of the closed pairs,
    their frequency); the test asks the intervals where a status changes to take at least twice the steps of the
    others."""
    _, structure = two_blocks(friction=None, drive=None)
    reduced = reduction(structure, keep="all", complete=True)
    tight = dict(scheme="Tsit5", rtol=1e-10, atol=1e-14)
    full = dj.analysis.transient_analysis(structure, None, {"time": TIME},
                                          settings=settings(mass="consistent", tol=1e-12, **tight))
    result = dj.analysis.transient_analysis(reduced, None, {"time": TIME}, settings=settings(**tight))
    nodes = reduced.nodes
    differences = {name: worst(getattr(result, name), np.asarray(getattr(full, name))[:, nodes])
                   for name in ("displacement", "velocity", "acceleration")}
    differences["force"] = worst(result.contact.force, np.asarray(full.contact.force)[:, nodes])
    largest = max(float(np.abs(np.asarray(v)).max()) for v in full.energy.values())
    energies = {key: float(np.abs(np.asarray(result.energy[key]) - np.asarray(value)).max() / largest)
                for key, value in full.energy.items()}
    status = np.asarray(result.contact.status)
    changed = np.any(status[1:] != status[:-1], axis=1)
    steps = np.asarray(result.steps)[1:]
    print("the contact against the structure:", differences, max(energies.values()), steps, changed)
    np.testing.assert_array_equal(status, np.asarray(full.contact.status))
    assert differences.pop("displacement") < 1e-9 and max(differences.values()) < 1e-8, differences
    assert max(energies.values()) < 1e-10, energies
    assert changed.any() and steps[changed].min() >= 2 * np.median(steps[~changed]), (steps, changed)


def test_the_contacts_with_a_history_are_refused():
    """Friction (with a drive) and the augmented Lagrangian: refused for a solver of Diffrax on a reduced model, with
    the message of the structure (one message: its first-order form holds no history), which advises a structural
    scheme."""
    mesh, structure = two_blocks()
    message = ("with a history (friction, large sliding, the augmented Lagrangian or Lagrange multipliers): a solver "
               "of Diffrax (scheme='Tsit5') integrates the first-order form y = (u, v), which holds no history (it "
               "takes the frictionless penalty in small sliding, an energy); take a structural scheme: "
               "'generalized-alpha' (every contact)")
    with raises(ValueError, message):
        dj.analysis.transient_analysis(reduction(structure, 2), None, {"time": TIME[:3]},
                                       settings=settings(scheme="Tsit5"))
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.contact("touch", slave="upper_z0", master="lower_z1", method="augmented")
    with raises(ValueError, message):
        dj.analysis.transient_analysis(reduction(setup.build(), 2), None, {"time": TIME[:3]},
                                       settings=settings(scheme="Tsit5"))


# ------------------------------------------------------------------------------------------- the derivatives
def tip_rms(reduced, parameters, scheme_settings):
    """The rms of the tip deflection of the console under the force A sin(W t), A and W the ``parameters`` closed in
    the function of the path (hoisted out of it: the derivatives reach them)."""
    case = console()
    tip = int(np.searchsorted(reduced.nodes, case.structure.topology.forces[0][1][0]))
    amplitude, omega = parameters[0], parameters[1]
    path = {"time": case.path["time"], "tip.z": lambda t: amplitude * jnp.sin(omega * t)}
    run = dj.analysis.transient_analysis(reduced, None, path, settings=scheme_settings,
                                         observe={"tip": lambda r: r.displacement[tip, 2]})
    return jnp.sqrt(jnp.mean(run.observed["tip"] ** 2))


@pytest.mark.slow
def test_the_derivatives_and_a_batch():
    """The rms of the tip deflection of the console reduced on all its modes, under A sin(W t) (A = -1000 N, W = 3e4
    rad/s, closed in the function of the path), by Tsit5 at rtol 1e-10 (atol 1e-14): ``jax.grad`` in (A, W)
    (``derivatives="reverse"``, 447 checkpoints by default) against central finite differences (steps of 1e-5 of each
    value), to 1e-6 relative (measured 2.0e-11 and 1.3e-10: the adaptive steps differ from a side to the other, their
    error over the step of the difference); ``jax.jacfwd`` with ``derivatives="forward"`` equals ``jax.grad`` to 1e-10
    (measured 6.2e-16); ``jax.vmap`` over three amplitudes equals the loop to 1e-12 (measured 2.4e-16: each case its
    own steps, the batch running until its slowest case ends); ``derivatives="both"`` refused (the number of steps is
    not known before the solve). 43 s on a loaded CPU (four compilations): slow."""
    reduced = console().reduced
    parameters = jnp.array([-1000.0, 3e4])
    reverse = settings(scheme="Tsit5", rtol=1e-10, atol=1e-14)
    gradient = np.asarray(jax.grad(tip_rms, argnums=1)(reduced, parameters, reverse))
    differences = []
    for i in range(2):
        step = 1e-5 * abs(float(parameters[i]))
        up, down = parameters.at[i].add(step), parameters.at[i].add(-step)
        differences.append((float(tip_rms(reduced, up, reverse)) - float(tip_rms(reduced, down, reverse))) / (2 * step))
    errors = np.abs(gradient - differences) / np.abs(differences)
    forward = np.asarray(jax.jacfwd(tip_rms, argnums=1)(reduced, parameters, settings(
        scheme="Tsit5", rtol=1e-10, atol=1e-14, derivatives="forward")))
    jacobian = float(np.abs(forward - gradient).max() / np.abs(gradient).max())
    amplitudes = jnp.array([-500.0, -1000.0, -2000.0])
    batch = jax.vmap(lambda a: tip_rms(reduced, jnp.stack([a, parameters[1]]), reverse))(amplitudes)
    loop = np.array([float(tip_rms(reduced, jnp.stack([a, parameters[1]]), reverse)) for a in amplitudes])
    batched = float(np.abs(np.asarray(batch) - loop).max() / np.abs(loop).max())
    print("the derivatives:", gradient, differences, errors, jacobian, batched)
    assert errors.max() < 1e-6 and jacobian < 1e-10 and batched < 1e-12
    with raises(ValueError, "derivatives='both' (diffrax.DirectAdjoint) needs the number of steps before the solve"):
        settings(scheme="Tsit5", derivatives="both")


# ------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_example_03_on_the_gpu(cantilever):
    """Example 03 reduced by Tsit5 at rtol 1e-10 (`test_example_03_against_the_reduced_matrices`) on the GPU, in JAX
    alone, equals the CPU: the tip deflection to 1e-12 of its peak (measured 3.8e-15 on the V100S), the same steps
    (measured 1709 on both), every step successful."""
    from devices import run_on

    def deflection(cantilever):
        tip, run = example_03(cantilever, settings(scheme="Tsit5", rtol=1e-10, atol=1e-14))
        return tip, run.steps, run.status

    cpu, gpu = run_on("cpu", deflection, cantilever), run_on("gpu", deflection, cantilever)
    assert cpu.result[-1] == dfx.RESULTS.successful and gpu.result[-1] == dfx.RESULTS.successful
    gap = float(np.abs(np.asarray(gpu.result[0]) - np.asarray(cpu.result[0])).max() / np.abs(cpu.result[0]).max())
    print("GPU against CPU:", gap, int(np.sum(cpu.result[1])), int(np.sum(gpu.result[1])), "times", cpu.first_s,
          cpu.warm_s, gpu.first_s, gpu.warm_s)
    assert gap < 1e-12


# ------------------------------------------------------------------------------------------- the refusals
def test_the_refusals_of_a_solver_of_diffrax(monkeypatch):
    """What a solver of Diffrax refuses on a reduced model besides the contacts with a history: the dense Newton of an
    implicit solver above `_explicit.DENSE_LIMIT` unknowns of its first-order form (2 (m + n_lifts) + 5, the limit
    lowered below them; its iterative root finder and its WARNING are those of a structure, ``test_transient_explicit
    .py``); a restart with contact of a structural scheme from a state of a solver of Diffrax (its history holds no
    contact), and of a solver of Diffrax from a state without the contact (its keys, or its energy [3]), while a solver
    of Diffrax restarts from one of generalized-alpha; ``substeps`` by the rules of a
    structure (refused with an adaptive solver, taken by a solver of fixed steps)."""
    from dyna_jax.analysis import _explicit

    structure = beam()
    reduced = reduction(structure, 2)
    unknowns = 2 * (reduced.n_dofs + len(reduced._host.lifts)) + 5
    monkeypatch.setattr(_explicit, "DENSE_LIMIT", unknowns - 1)
    path = {"time": jnp.linspace(0.0, 1e-4, 3)}
    with raises(ValueError, f"scheme='Kvaerno5' solves its stages by a dense Newton on the {unknowns} unknowns of the "
                            "first-order form (q and the imposed values, their rates, the energy and the counts), "
                            f"above DENSE_LIMIT = {unknowns - 1}"):
        dj.analysis.transient_analysis(reduced, None, path, settings=settings(scheme="Kvaerno5"))
    _, blocks = two_blocks(friction=None, drive=None)
    contact = reduction(blocks, 2)
    first = dj.analysis.transient_analysis(contact, None, {"time": TIME[:3]}, settings=settings(scheme="Tsit5"))
    state = jax.tree.map(lambda a: a[-1], first.state)
    with raises(ValueError, "the history of a TransientState start holds ['applied', 'contact', 'contact_step', "
                            "'energy', 'factorizations', 'rubbed']"):
        dj.analysis.transient_analysis(contact, None, {"time": TIME[2:5] - TIME[2]}, state)
    bare = state._replace(history={"applied": state.history["applied"], "energy": state.history["energy"][:3]})
    with raises(ValueError, "the history of a TransientState start holds ['applied', 'contact', 'contact_step', "
                            "'energy'], its energy [4 or 5]"):        # a state of a model without contact
        dj.analysis.transient_analysis(contact, None, {"time": TIME[2:5] - TIME[2]}, bare,
                                       settings=settings(scheme="Tsit5"))
    with raises(ValueError, "its energy [4 or 5]"):
        dj.analysis.transient_analysis(contact, None, {"time": TIME[2:5] - TIME[2]},
                                       bare._replace(history={**state.history, "energy": state.history["energy"][:3]}),
                                       settings=settings(scheme="Tsit5"))
    structural = dj.analysis.transient_analysis(contact, None, {"time": TIME[:3]})
    again = dj.analysis.transient_analysis(contact, None, {"time": TIME[2:5] - TIME[2]},
                                           jax.tree.map(lambda a: a[-1], structural.state),
                                           settings=settings(scheme="Tsit5"))
    assert again.status == dfx.RESULTS.successful
    with raises(ValueError, "scheme='Tsit5' is a solver of adaptive steps"):
        settings(scheme="Tsit5", substeps=2)
    euler = dj.analysis.transient_analysis(reduced, None, path, settings=settings(scheme="Euler", substeps=3))
    np.testing.assert_array_equal(np.asarray(euler.steps), [0, 3, 3])
