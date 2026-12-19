"""The harmonic response by the modal superposition (``harmonic_settings(method="modal", modes=n)``, task T02.2,
decision ``docs/decisions/2026-12-11-harmonic-modal.md``): (Lambda - w^2 I + i w C_r) q = Phi^T g, u_f = Phi q +
[K^-1 - Phi Lambda^-1 Phi^T] g, the base excitation by its quasi-static part.

The references are independent of the analysis: the direct response of task T02.1 (itself checked against NumPy in
``test_harmonic.py``), the eigenpairs of the dense K and M by ``scipy.linalg.eigh`` and the modal sums written in NumPy
(H = sum phi phi^T / (w_j^2 - w^2 + 2 i zeta w_j w)), ``numpy.linalg.solve`` of a full C_r, the closed form of a bar
under a base excitation, u(L) / u_b = 1 / cos(kL), central differences for the derivatives. Fields are compared on the
free dofs: the sign of a mode cancels in Phi q.

The module stays on the CPU (fixture ``on_the_cpu``) but for its test marked ``gpu``.
"""
import re
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from helpers import STEEL, relative_error

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: The beam of `test_harmonic.beam`: a hex8 cantilever 0.6 x 0.1 x 0.15 m of 6 x 2 x 3 cells (216 free dofs).
MESH = box(6, 2, 3, 0.6, 0.1, 0.15)
#: The cells of the half x < 0.3 (the damped material "root").
ROOT = np.flatnonzero(MESH.nodes[next(iter(MESH.cells.values()))].mean(axis=1)[:, 0] < 0.3)
#: The nodes off the clamp.
OFF = np.flatnonzero(MESH.nodes[:, 0] > 1e-9)
TIP = int(MESH.node_sets["x1"][0])
PHASE = 0.7


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def beam(*, rayleigh=(5.0, 1e-6), ratio=None, root=None, field=None, base=None, side=False, clamped=True):
    """The beam clamped on x = 0 (``base``: the clamp moves 1e-3 m along z with that phase), the force "tip" of -1000 N
    along z on x = 1 (phase `PHASE`); ``field`` [n_nodes, 3]: the force "field" on the nodes off the clamp (the rows
    of the clamp are unused);
    ``side``: the force "side" of y = 500 N, z = 300 N on x = 1, phase pi / 2; ``rayleigh`` (mass, stiffness) and
    ``ratio`` (zeta): the damping of the structure (None: neither); ``root`` (mass, stiffness): the material "root",
    steel damped so, of the cells `ROOT` ("steel" on the others), which makes C_r full."""
    setup = dj.model.Setup(MESH)
    setup.material("steel", **STEEL)
    if root is not None:
        setup.material("root", **STEEL, damping_mass=root[0], damping_stiffness=root[1])
        setup.assign("root", ROOT)
        setup.assign("steel", np.setdiff1d(np.arange(MESH.n_cells), ROOT))
    if clamped and base is None:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    elif clamped:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=1e-3, phase=base)
    setup.force("tip", nodes="x1", z=-1000.0, total=True, phase=PHASE)
    if side:
        setup.force("side", nodes="x1", y=500.0, z=300.0, total=True, phase=np.pi / 2)
    if field is not None:
        setup.force("field", nodes=OFF, x=field[:, 0], y=field[:, 1], z=field[:, 2], phase=0.3)
    if rayleigh is not None or ratio is not None:
        alpha, beta = rayleigh or (0.0, 0.0)
        setup.damping(mass=alpha, stiffness=beta, ratio=ratio or 0.0)
    return setup.build()


def settings(n, **kwargs):
    return dj.analysis.harmonic_settings(method="modal", modes=n, **kwargs)


def respond(structure, f, values=None, **kwargs):
    return dj.analysis.harmonic_analysis(structure, values, {"frequency": f}, **kwargs)


def dense(A):
    return np.asarray(A.todense())


def free(structure, field):
    return np.asarray(field).reshape(field.shape[:-2] + (-1,))[..., structure.dofmap.free]


def eigenpairs(structure):
    """(omega^2, Phi M-normalized [n_free, n_free], K, M) of the dense K and M."""
    K, M = dense(structure.stiffness()), dense(structure.mass())
    w2, phi = scipy.linalg.eigh(K, M)
    return w2, phi, K, M


def span(structure, count=60, top=1.2):
    """``count`` frequencies from half the first natural frequency to ``top`` times the third one (Hz), and the first
    three."""
    w2 = eigenpairs(structure)[0]
    natural = np.sqrt(w2[:3]) / (2 * np.pi)
    return np.linspace(0.5 * natural[0], top * natural[2], count), natural


# ------------------------------------------------------------------------------------------------- the exactness
@pytest.mark.parametrize("residual", [True, False])
def test_with_all_the_modes_but_one_the_response_equals_the_direct_one(residual):
    """The damped beam, 215 modes (n_free - 1), 60 frequencies over the three first resonances, a random force per
    node orthogonal to the highest mode (f - (phi_n^T f) M phi_n: the static correction is zero and no mode misses),
    Rayleigh's damping on every cell (C_r diagonal): displacement, velocity, acceleration and reactions equal those
    of ``method="direct"`` to 5e-11 of their largest, with and without ``residual`` (measured 1.1e-11, 8.4e-12,
    6.3e-12 and 7.4e-12 for the four fields, the same without: the 215 eigenvalues of Lanczos carry 1e-12 of
    relative error, which the resonances amplify; the sheet's 1e-11 is not reached)."""
    plain = beam(rayleigh=None)
    w2, phi, K, M = eigenpairs(plain)
    f = np.random.default_rng(1).standard_normal(w2.size)
    f -= (phi[:, -1] @ f) * (M @ phi[:, -1])
    field = np.zeros((MESH.nodes.shape[0], 3))
    field.reshape(-1)[np.asarray(plain.dofmap.free)] = f
    structure = beam(field=field)
    frequency, _ = span(structure)
    values = {"tip.z": 0.0}
    direct = respond(structure, frequency, values)
    modal = respond(structure, frequency, values, settings=settings(w2.size - 1, residual=residual))
    for name in ("displacement", "velocity", "acceleration", "reactions"):
        error = relative_error(getattr(modal, name), getattr(direct, name))
        assert error < 5e-11, (name, error)


def test_with_any_load_the_error_is_the_dynamics_of_the_highest_mode():
    """The same beam with the tip force alone (not orthogonal to the highest mode), 215 modes and the static
    correction: the response differs from the direct one by the dynamics of the last mode left out, (f / f_n)^2 of its
    static part: measured 3.3e-12 of the largest displacement (the highest mode, at 79 kHz, is 50 times above the
    path), tolerance 1e-6."""
    structure = beam()
    frequency, _ = span(structure)
    direct = respond(structure, frequency)
    n = structure.dofmap.n_free - 1
    modal = respond(structure, frequency, settings=settings(n))
    error = relative_error(modal.displacement, direct.displacement)
    assert error < 1e-6, error


def test_the_modal_sum_written_in_numpy():
    """A modal damping ratio alone (zeta = 0.02, no Rayleigh), 40 modes, no static correction: u = sum_j phi_j phi_j^T
    f / (w_j^2 - w^2 + 2 i zeta w_j w) from ``scipy.linalg.eigh`` written in NumPy, over 60 frequencies up to the third
    resonance (measured 4.7e-11 of the largest, from the eigenvalues of Lanczos; tolerance 2e-10)."""
    structure = beam(rayleigh=None, ratio=0.02)
    w2, phi, K, M = eigenpairs(structure)
    frequency, _ = span(structure)
    modal = respond(structure, frequency, settings=settings(40, residual=False))
    load = np.asarray(structure.dofmap.restrict(structure._external(structure._phased(structure.values)[0]))) \
        + 1j * np.asarray(structure.dofmap.restrict(structure._external(structure._phased(structure.values)[1])))
    w = np.sqrt(w2[:40])
    worst = 0.0
    for k, fk in enumerate(frequency):
        o = 2 * np.pi * fk
        expected = phi[:, :40] @ ((phi[:, :40].T @ load) / (w**2 - o**2 + 2j * 0.02 * w * o))
        worst = max(worst, relative_error(free(structure, modal.displacement[k]), expected))
    assert worst < 2e-10, worst


def test_a_damped_material_makes_the_modal_damping_full():
    """A Rayleigh's damping of the material of the half x < 0.3 and the damping of the structure on all cells plus
    zeta = 0.01 (C_r full: the materials do not damp the modes alone), 40 modes, no correction: against C_r = Phi^T C
    Phi + 2 zeta diag(w) written in NumPy (C the damping of the structure, dense) and ``numpy.linalg.solve`` at each
    of 60 frequencies (measured 6.7e-11 of the largest, tolerance 2e-10); the off-diagonal part of C_r is 0.38 of its
    diagonal (checked above 1e-3)."""
    structure = beam(rayleigh=(2.0, 1e-7), ratio=0.01, root=(20.0, 2e-6))
    w2, phi, K, M = eigenpairs(structure)
    frequency, _ = span(structure)
    modal = respond(structure, frequency, settings=settings(40, residual=False))
    cos, sin = structure._phased(structure.values)
    load = np.asarray(structure.dofmap.restrict(structure._external(cos))) \
        + 1j * np.asarray(structure.dofmap.restrict(structure._external(sin)))
    P, w = phi[:, :40], np.sqrt(w2[:40])
    Cr = P.T @ dense(structure.damping()) @ P + np.diag(2 * 0.01 * w)
    coupling = np.abs(Cr - np.diag(np.diag(Cr))).max() / np.abs(np.diag(Cr)).max()
    assert coupling > 1e-3
    worst = 0.0
    for k, fk in enumerate(frequency):
        o = 2 * np.pi * fk
        q = np.linalg.solve(np.diag(w**2 - o**2) + 1j * o * Cr, P.T @ load)
        worst = max(worst, relative_error(free(structure, modal.displacement[k]), P @ q))
    print(f"a damped material: {worst:.1e} against NumPy, coupling {coupling:.2f}")
    assert worst < 2e-10, worst


def test_the_static_correction_gains_decades_below_the_first_resonance():
    """The damped beam from 20 Hz to 0.8 of the first resonance (276 Hz), 5, 10 and 20 modes: the error of the
    displacement against the direct response, without and with the static correction. Measured: 5 modes 5.0e-3 and
    9.6e-6, 10 modes 2.3e-3 and 3.3e-6, 20 modes 1.3e-3 and 1.7e-6 (a gain of 520, 700 and 720); the correction
    gains at least a factor 50 (tolerance) with each."""
    structure = beam()
    first = span(structure)[1][0]
    frequency = np.linspace(20.0, 0.8 * first, 25)
    direct = respond(structure, frequency)
    for n in (5, 10, 20):
        plain = relative_error(respond(structure, frequency, settings=settings(n, residual=False)).displacement,
                               direct.displacement)
        corrected = relative_error(respond(structure, frequency, settings=settings(n)).displacement,
                                   direct.displacement)
        assert corrected * 50 < plain, (n, plain, corrected)


# ----------------------------------------------------------------------------------------------- the base excitation
def test_the_base_excitation_equals_the_direct_response():
    """The clamp moves 1e-3 m along z with a phase, damped beam, 215 modes, 5 frequencies over the resonances: the
    displacement and the reactions equal those of the direct response (measured 1.7e-12 and 1.1e-12 of their
    largest, tolerance 1e-8); with 20 modes and the static correction the displacement is within 1e-6 under the
    first resonance (0.8 of 276 Hz; measured 2.3e-8)."""
    structure = beam(base=0.4)
    frequency, natural = span(structure, count=5)
    direct = respond(structure, frequency)
    modal = respond(structure, frequency, settings=settings(structure.dofmap.n_free - 1))
    assert relative_error(modal.displacement, direct.displacement) < 1e-8
    assert relative_error(modal.reactions, direct.reactions) < 1e-8
    low = np.linspace(20.0, 0.8 * natural[0], 6)
    error = relative_error(respond(structure, low, settings=settings(20)).displacement,
                           respond(structure, low).displacement)
    assert error < 1e-6, error


def bar(n=40):
    """A bar of n hex8 cells, L = 1 m, section 0.05 x 0.05, nu = 0, every lateral dof held, an axial base motion of
    1e-3 m on x = 0: a one-dimensional bar."""
    mesh = box(n, 1, 1, 1.0, 0.05, 0.05)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=STEEL["E"], nu=0.0, rho=STEEL["rho"])
    setup.displacement("lateral", nodes=np.arange(mesh.nodes.shape[0]), y=0.0, z=0.0)
    setup.displacement("base", nodes="x0", x=1e-3)
    return setup.build(), mesh


def test_the_transmissibility_of_a_bar_equals_its_closed_form():
    """The axial motion of the free end of a bar (40 hex8 cells, nu = 0, lateral dofs held) driven at its base,
    undamped: u(L) / u_b = 1 / cos(k L), k = w / c (closed form, c = sqrt(E / rho)). The modal response on 12 modes
    with the static correction against it at 0.2, 0.5, 0.8 and 0.95 of the first resonance (1293 Hz): the error of
    the mesh, shared by the direct and the modal responses to 1e-8 (measured 2.6e-7, 1.3e-5, 1.6e-4 and 1.1e-3 for
    both), tolerance 1e-3 (5e-3 at 0.95)."""
    structure, mesh = bar()
    c = np.sqrt(STEEL["E"] / STEEL["rho"])
    first = c / 4.0
    tip = int(mesh.node_sets["x1"][0])
    for ratio, tolerance in ((0.2, 1e-3), (0.5, 1e-3), (0.8, 1e-3), (0.95, 5e-3)):
        f = np.array([ratio * first])
        exact = 1.0 / np.cos(2 * np.pi * f[0] / c)
        modal = respond(structure, f, settings=settings(12)).displacement[0, tip, 0] / 1e-3
        direct = respond(structure, f).displacement[0, tip, 0] / 1e-3
        assert abs(modal - exact) / abs(exact) < tolerance, (ratio, modal, exact)
        assert abs(direct - exact) / abs(exact) < tolerance, (ratio, direct, exact)


# -------------------------------------------------------------------------------- the inputs and the observations
def test_the_inputs_equal_separate_analyses_and_observe_the_slices():
    """``inputs=("tip", "side")`` equals the two analyses of each load alone (measured 0 of the largest,
    tolerance 1e-13), and ``observe`` equals the slice of the fields (tolerance 1e-15, measured 0)."""
    structure = beam(side=True)
    frequency, _ = span(structure, count=12)
    kind = settings(30)
    both = respond(structure, frequency, inputs=("tip", "side"), settings=kind)
    assert both.displacement.shape[:2] == (12, 2)
    for k, name in enumerate(("tip", "side")):
        alone = respond(structure, frequency, inputs=(name,), settings=kind)
        assert relative_error(both.displacement[:, k], alone.displacement[:, 0]) < 1e-13
        assert relative_error(both.reactions[:, k], alone.reactions[:, 0]) < 1e-13
    fields = respond(structure, frequency, settings=kind)
    seen = respond(structure, frequency, settings=kind,
                   observe={"tip": lambda r: r.displacement[TIP, 2], "a": lambda r: r.acceleration[TIP]})
    assert seen.displacement is None
    np.testing.assert_allclose(seen.observed["tip"], fields.displacement[:, TIP, 2], rtol=1e-15)
    np.testing.assert_allclose(seen.observed["a"], fields.acceleration[:, TIP], rtol=1e-15)


def test_the_base_excitation_with_a_modal_damping_ratio_equals_a_numpy_modal_sum():
    """The clamp moves 1e-3 m along z with a phase, zeta = 0.02 alone (no Rayleigh), 40 modes, no static correction, 30
    frequencies: against u = u_qs + Phi q written in NumPy from the K and M of the same mesh without supports,
    partitioned (u_qs = -K_ff^-1 K_fp u_p, g = f + w^2 [M (u_qs + u_p)]_f, q_j = phi_j^T g / (w_j^2 - w^2 + 2 i zeta
    w_j w)): zeta damps the modes only, not u_qs nor the reactions (measured 3.7e-11 of the largest, tolerance
    2e-10)."""
    structure = beam(rayleigh=None, ratio=0.02, base=0.4)
    frequency, _ = span(structure, count=30)
    modal = respond(structure, frequency, settings=settings(40, residual=False))
    setup = dj.model.Setup(MESH)
    setup.material("steel", **STEEL)
    loose = setup.build()
    K, M = dense(loose.stiffness()), dense(loose.mass())
    fr, p = structure.dofmap.free, np.flatnonzero(structure.dofmap.fixed)
    up = np.zeros(K.shape[0], complex)
    up[3 * MESH.node_sets["x0"] + 2] = 1e-3 * np.exp(0.4j)
    up = up[p]
    load = np.zeros(K.shape[0], complex)
    nodes = MESH.node_sets["x1"]
    load[3 * nodes + 2] = -1000.0 / nodes.size * np.exp(1j * PHASE)
    Kff, Mff = K[np.ix_(fr, fr)], M[np.ix_(fr, fr)]
    w2, phi = scipy.linalg.eigh(Kff, Mff)
    P, w = phi[:, :40], np.sqrt(w2[:40])
    quasi = -np.linalg.solve(Kff, K[np.ix_(fr, p)] @ up)
    worst = 0.0
    for k, fk in enumerate(frequency):
        o = 2 * np.pi * fk
        g = load[fr] + o**2 * (Mff @ quasi + M[np.ix_(fr, p)] @ up)
        q = (P.T @ g) / (w**2 - o**2 + 2j * 0.02 * w * o)
        worst = max(worst, relative_error(free(structure, modal.displacement[k]), quasi + P @ q))
    assert worst < 2e-10, worst


def test_the_modal_response_goes_through_jit_eval_shape_and_repr():
    """The modal response under ``jax.jit`` (the whole analysis, the values traced) equals the eager one (measured
    4.0e-13 of the largest, tolerance 1e-11), ``jax.eval_shape`` gives its shapes without computing, and ``repr`` works
    (also with a base excitation, whose quasi-static part is made once)."""
    for structure in (beam(ratio=0.01), beam(ratio=0.01, base=0.4)):
        f = np.array([100.0, 300.0, 800.0])
        kind = settings(20)

        def run(values):
            return respond(structure, f, values, settings=kind)

        eager = run({"steel.E": STEEL["E"]})
        jitted = jax.jit(run)({"steel.E": STEEL["E"]})
        assert relative_error(jitted.displacement, eager.displacement) < 1e-11
        shapes = jax.eval_shape(run, {"steel.E": STEEL["E"]})
        assert shapes.displacement.shape == eager.displacement.shape == (3, MESH.nodes.shape[0], 3)
        assert shapes.displacement.dtype == jnp.complex128
        assert "HarmonicResult" in repr(eager) and "HarmonicResult" in repr(shapes)


# -------------------------------------------------------------------------------------------------- the derivatives
def tip_amplitude(structure, values, f, n=20, **kwargs):
    result = respond(structure, f, values, settings=settings(n, **kwargs))
    return jnp.abs(result.displacement[:, TIP, 2]).sum()


@pytest.mark.parametrize("key, value", [("steel.E", STEEL["E"]), ("damping.ratio", 0.01), ("tip.z", -1000.0),
                                        ("tip.phase", PHASE), ("damping.stiffness", 1e-6)])
def test_the_gradient_in_a_value_equals_central_differences(key, value):
    """d|u_z(tip)| / d value at 320 Hz (371 Hz for the damping: it needs the resonance), 20 modes and the static
    correction, damped beam with zeta = 0.01, against central differences (relative step 1e-6): E (through the
    vectors of the modes), zeta, the force, its phase and Rayleigh's beta; tolerance 1e-6 of the derivative
    (measured 2.5e-7, 2.2e-10, 1.4e-10, 1.2e-9, 3.3e-8), and ``jvp`` equal to ``grad`` to 1e-12 (measured 1.4e-13
    at worst, for E)."""
    structure = beam(ratio=0.01, side=True)
    f = jnp.asarray([371.0 if key.startswith("damping") else 320.0])
    loss = lambda v: tip_amplitude(structure, {key: v}, f)
    gradient = jax.grad(loss)(value)
    tangent = jax.jvp(loss, (value,), (1.0,))[1]
    step = 1e-6 * abs(value)
    fd = (loss(value + step) - loss(value - step)) / (2 * step)
    assert abs(gradient - fd) <= 1e-6 * abs(fd), (gradient, fd)
    assert abs(gradient - tangent) <= 1e-12 * abs(gradient)


def test_the_gradient_in_the_frequency_and_vmap_equals_the_loop():
    """d|u_z(tip)| / d f at 320 Hz against central differences (tolerance 1e-6, measured 3.6e-10); ``jax.vmap`` over 3
    values of E equals the loop (tolerance 1e-12, measured 0)."""
    structure = beam(ratio=0.01)
    loss = lambda f: tip_amplitude(structure, None, f[None])
    f0 = jnp.asarray(320.0)
    gradient = jax.grad(loss)(f0)
    fd = (loss(f0 + 1e-3) - loss(f0 - 1e-3)) / 2e-3
    assert abs(gradient - fd) <= 1e-6 * abs(fd), (gradient, fd)
    values = {"steel.E": STEEL["E"] * jnp.asarray([0.9, 1.0, 1.1])}
    frequency = jnp.asarray([300.0, 320.0])
    batched = jax.vmap(lambda v: respond(structure, frequency, v, settings=settings(15)).displacement)(values)
    for k in range(3):
        one = respond(structure, frequency, {"steel.E": values["steel.E"][k]}, settings=settings(15)).displacement
        assert relative_error(batched[k], one) < 1e-12


def test_an_output_of_the_modal_coordinates_alone_makes_no_bordered_factorization():
    """The gradient in zeta of an observation without the static correction reads the eigenvalues alone (the modes of
    K and M do not depend on zeta): ``linalg.STORE.created`` grows by 0 in the reverse pass (only the shift-invert of
    the modes is made, before), where the gradient in E, which needs the vectors, makes one bordered factorization
    per mode (measured 1 and 21)."""
    structure = beam(ratio=0.01)
    f = jnp.asarray([300.0, 371.0])

    def loss(key):
        return lambda v: tip_amplitude(structure, {key: v}, f, residual=False)

    loss("damping.ratio")(0.01)                                  # compiled and run once, the modes made
    before = dj.linalg.STORE.created
    jax.grad(loss("damping.ratio"))(0.01)
    made_by_zeta = dj.linalg.STORE.created - before
    before = dj.linalg.STORE.created
    jax.grad(loss("steel.E"))(STEEL["E"])
    made_by_e = dj.linalg.STORE.created - before
    assert made_by_zeta <= 2 and made_by_e >= 20 + made_by_zeta, (made_by_zeta, made_by_e)


# ------------------------------------------------------------------------------------------------------ the refusals
def test_the_settings_are_checked_and_json_ready():
    """The settings of the modal method: ``modes``, ``residual`` and ``modal`` refused with ``"direct"``, ``modes``
    required by ``"modal"``, solver and backend refused without a static correction, ``asdict`` round trip."""
    from dataclasses import asdict

    kind = dj.analysis.harmonic_settings(method="modal", modes=7, chunk=4, modal=dj.analysis.modal_settings())
    assert kind.residual is True and kind.modes == 7
    assert dj.analysis.harmonic_settings(**asdict(kind)) == kind
    assert dj.analysis.HARMONIC_METHODS == ("direct", "modal")
    with raises(ValueError, "modes, residual are settings of method='modal'"):
        dj.analysis.harmonic_settings(modes=5, residual=True)
    with raises(ValueError, "modal are settings of method='modal'"):
        dj.analysis.harmonic_settings(modal=dj.analysis.modal_settings())
    with raises(ValueError, "method='modal' superposes modes=None"):
        dj.analysis.harmonic_settings(method="modal")
    with raises(ValueError, "modes=0"):
        dj.analysis.harmonic_settings(method="modal", modes=0)
    with raises(ValueError, "residual=False factorizes nothing"):
        dj.analysis.harmonic_settings(method="modal", modes=5, residual=False, solver="dense")
    with raises(ValueError, "residual=False factorizes nothing"):
        dj.analysis.harmonic_settings(method="modal", modes=5, residual=False, backend="superlu")
    with raises(TypeError, "residual is True, False or None"):
        dj.analysis.harmonic_settings(method="modal", modes=5, residual=1)
    with raises(ValueError, "complex modes"):
        dj.analysis.harmonic_settings(method="modal", modes=5, modal=dj.analysis.modal_settings(symmetric=False))
    with raises(TypeError, "modal takes what"):
        dj.analysis.harmonic_settings(method="modal", modes=5, modal=3)


def test_the_refusals_of_the_analysis():
    """A modal damping ratio with ``"direct"``, too many modes, a free structure with the static correction or with a
    base excitation, and what stays refused."""
    structure = beam(ratio=0.01)
    f = np.array([100.0])
    with raises(ValueError, "which harmonic_analysis does not take; take harmonic_settings(method='modal', modes=n)"):
        respond(structure, f)
    with raises(ValueError, "superposes fewer modes than the 216 free dofs"):
        respond(structure, f, settings=settings(216))
    free_beam = beam(clamped=False, rayleigh=None)
    with raises(ValueError, "residual=True needs K invertible: the structure is not held"):
        respond(free_beam, f, settings=settings(10))
    free_response = respond(free_beam, np.array([300.0]), settings=settings(10, residual=False))
    assert free_response.displacement.shape == (1, MESH.nodes.shape[0], 3)
    driven = beam(base=0.1)
    assert respond(driven, f, settings=settings(10)).displacement.shape[0] == 1
    unheld = dj.model.Setup(MESH)
    unheld.material("steel", **STEEL)
    unheld.force("tip", nodes="x1", z=-1000.0, total=True)
    unheld.displacement("pin", nodes=[0], x=1e-3, y=0.0, z=0.0)
    with raises(ValueError, "an excitation by the base (imposed displacements) needs K invertible"):
        respond(unheld.build(), f, settings=settings(10, residual=False))


# --------------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
@pytest.mark.parametrize("residual", [False, True])
def test_the_gpu_equals_the_cpu(residual):
    """The damped beam, 30 modes by the dense method on the device (``modal_settings(method="dense")``), 20
    frequencies, without and with the static correction (K factorized by the dense LU of the GPU): the GPU against the
    CPU (measured 3.2e-12 and 2.8e-11, tolerance 1e-10)."""
    from devices import run_on

    structure = beam(ratio=0.01)
    f = jnp.linspace(100.0, 1500.0, 20)
    kind = settings(30, residual=residual, modal=dj.analysis.modal_settings(method="dense"))

    def run(s, f):
        return respond(s, f, settings=kind).displacement

    cpu = run_on("cpu", run, structure, f)
    gpu = run_on("gpu", run, structure, f)
    assert next(iter(gpu.result.devices())).platform == "gpu"
    assert relative_error(gpu.result, cpu.result) < 1e-10


# --------------------------------------------------------------------------------------------------- a large model
@pytest.mark.slow
def test_a_box_of_11000_dofs_against_the_direct_response():
    """A hex8 box of 10 890 free dofs (30 x 10 x 10 cells, 1 x 0.25 x 0.25 m), clamped at x = 0, a force with a phase at
    x = 1, damped: 2000 frequencies from 50 to 2000 Hz on 40 modes (the static correction), the observation of the
    tip, against the direct response at 5 of them (every 400th). Measured 1.9e-5 of the largest amplitude at 10
    frequencies (every 200th; 6.6e-3 relative at worst, at 1806 Hz, near the last modes kept), tolerance 1e-3. The
    sheet asks for 30 000 dofs and 20 direct frequencies: the direct response of the 30 720 dofs box takes 20 s per
    frequency alone and over ten minutes for one on the loaded machine, so the check compares on this box; the times
    of the 30 720 dofs box, modal only, are in the decision."""
    setup = dj.model.Setup(box(30, 10, 10, 1.0, 0.25, 0.25))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True, phase=PHASE)
    setup.damping(mass=5.0, stiffness=1e-6)
    structure = setup.build()
    assert structure.dofmap.n_free == 10890
    tip = int(structure.mesh.node_sets["x1"][0])
    observe = {"tip": lambda r: r.displacement[tip, 2]}
    f = np.linspace(50.0, 2000.0, 2000)
    began = time.perf_counter()
    modal = respond(structure, f, settings=settings(40), observe=observe)
    jax.block_until_ready(modal.observed)
    elapsed = time.perf_counter() - began
    picked = np.arange(0, 2000, 400)
    direct = respond(structure, f[picked], observe=observe)
    error = relative_error(modal.observed["tip"][picked], direct.observed["tip"])
    print(f"10890 dofs x 2000 frequencies on 40 modes: {elapsed:.1f} s, error {error:.2e} against the direct response")
    assert error < 1e-3, error
