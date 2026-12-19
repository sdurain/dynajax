"""The operating deflection shapes of a transient, ``analysis.operating_shapes`` (task T02.14, decision
``docs/decisions/2026-12-18-operating-shapes.md``): two harmonics of known shapes found again (the analytic
reference), the free vibration of a beam started on its first mode, a reduced model and ``observe``, the
transformations of JAX, the gradient against finite differences, the GPU equal to the CPU, and the refusals."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from dyna_jax.analysis import TransientResult
from helpers import clamped_beam

RNG = np.random.default_rng(14)


@pytest.fixture(scope="module")
def beam():
    """A cantilever of 4 x 1 x 1 hex8 (48 free dofs) and its first 3 modes."""
    _, structure = clamped_beam(nx=4, ny=1, nz=1, lx=0.4, ly=0.05, lz=0.08)
    return structure, dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 3)


def motion(time, displacement, observed=False) -> TransientResult:
    """A `TransientResult` of these instants and displacements [n_t, n_nodes, 3]: as a field, or under ``observe``
    (``observed["displacement"]``, the field None)."""
    u = jnp.asarray(displacement)
    return TransientResult(time=jnp.asarray(time), displacement=None if observed else u, velocity=None,
                           acceleration=None, reactions=None, contact=None, energy={},
                           observed={"displacement": u} if observed else None, iterations=None, steps=None,
                           status=None, values={}, path={}, state=None)


def harmonics(structure, n=2000, step=1e-5):
    """Two harmonics on the free dofs of ``structure``, x(t) = c + a1 cos(2 pi f1 t + p1) + a2 cos(2 pi f2 t + p2),
    f1 and f2 on the grid 1 / (n h) (2,000 and 7,500 Hz), shapes a1 = 2 a2 in norm: ``(time, displacement [n_t,
    n_nodes, 3], (f1, f2), (a1 e^{i p1}, a2 e^{i p2}))``."""
    n_free = structure.dofmap.n_free
    time = step * np.arange(n)
    frequencies = (40 / (n * step), 150 / (n * step))
    shapes = [RNG.normal(size=n_free) * np.exp(1j * RNG.uniform(0, 2 * np.pi, size=n_free)) for _ in range(2)]
    shapes = [2e-3 * shapes[0] / np.linalg.norm(shapes[0]), 1e-3 * shapes[1] / np.linalg.norm(shapes[1])]
    free = RNG.normal(size=n_free) * 1e-4 + sum(np.real(a[None, :] * np.exp(2j * np.pi * f * time)[:, None])
                                                for f, a in zip(frequencies, shapes))
    nodal = np.asarray(jax.vmap(structure.dofmap.expand)(jnp.asarray(free)))
    return time, nodal, frequencies, shapes


def test_two_harmonics_are_found_with_their_frequencies_amplitudes_and_phases(beam):
    """Two harmonics on the grid of frequencies (2,000 and 7,500 Hz over 2,000 instants): the two peaks, the
    largest first, at their frequencies exactly (atol 1e-9 Hz, measured 0); their complex shapes, amplitude and
    phase at the first instant, to 1e-6 of their norm (measured 8.3e-8 and 8.8e-8: the Hann window over the whole
    record, zero at both ends); the eigenvalues (2 pi f)^2 (rtol 1e-14, measured 0); a third peak asked: refused,
    the two only (the leaks of the window are in their side lobes)."""
    structure, _ = beam
    time, nodal, frequencies, shapes = harmonics(structure)
    ods = dj.analysis.operating_shapes(structure, motion(time, nodal), count=2)
    np.testing.assert_allclose(np.asarray(ods.frequencies), frequencies, atol=1e-9)
    np.testing.assert_allclose(np.asarray(ods.eigenvalues), (2 * np.pi * np.asarray(frequencies)) ** 2, rtol=1e-14)
    for k, shape in enumerate(shapes):
        error = np.linalg.norm(np.asarray(ods.modes[:, k]) - shape) / np.linalg.norm(shape)
        assert error < 1e-6, (k, error)
    with pytest.raises(ValueError, match=r"2 peak\(s\) of 3 asked .* ask count=2"):
        dj.analysis.operating_shapes(structure, motion(time, nodal), count=3)


def tones(structure, frequencies, amplitudes, n=3000, step=1e-5):
    """Tones on one random shape of the free dofs of ``structure``, off the grid: ``(time, displacement [n_t,
    n_nodes, 3])``."""
    shape = RNG.normal(size=structure.dofmap.n_free)
    time = step * np.arange(n)
    free = sum(a * np.cos(2 * np.pi * f * time + 0.3)[:, None] * shape[None, :]
               for f, a in zip(frequencies, amplitudes))
    return time, np.asarray(jax.vmap(structure.dofmap.expand)(jnp.asarray(free)))


def test_the_side_lobes_of_a_peak_are_not_peaks_but_a_resolved_tone_is(beam):
    """One tone off the grid (11,730 Hz) under a window of 4 ms in a record of 30 ms (the session's brake: the grid
    of 1 / 30 ms is finer than the window, its side lobes are local maxima): one peak, a second asked is refused;
    with a tone of 1/10 of its amplitude 1,250 Hz away (5 bins of the window, out of its side lobes) both are found,
    each within one step of the grid (atol 34 Hz; measured 3.3 and 13 Hz)."""
    structure, _ = beam
    time, nodal = tones(structure, [11730.0], [1e-5])
    window = (13e-3, 17e-3)
    one = dj.analysis.operating_shapes(structure, motion(time, nodal), window=window)
    assert abs(float(one.frequencies[0]) - 11730.0) < 34.0
    with pytest.raises(ValueError, match=r"1 peak\(s\) of 2"):
        dj.analysis.operating_shapes(structure, motion(time, nodal), window=window, count=2)
    time, nodal = tones(structure, [11730.0, 12980.0], [1e-5, 1e-6])
    two = dj.analysis.operating_shapes(structure, motion(time, nodal), window=window, count=2)
    np.testing.assert_allclose(np.asarray(two.frequencies), [11730.0, 12980.0], atol=34.0)


def test_a_failed_transient_is_read_before_its_failure_and_refused_after(beam):
    """NaN displacements from the 1,500th instant on (a transient that failed, ``throw=False``): a window before
    them gives the shapes of the same instants without them (atol 1e-18 m, measured 0); a window over them is
    refused and the message gives the instant."""
    structure, _ = beam
    time, nodal, _, _ = harmonics(structure)
    failed = nodal.copy()
    failed[1500:] = np.nan
    window = (0.0, time[1200])
    np.testing.assert_allclose(
        np.asarray(dj.analysis.operating_shapes(structure, motion(time, failed), window=window, count=2).modes),
        np.asarray(dj.analysis.operating_shapes(structure, motion(time, nodal), window=window, count=2).modes),
        atol=1e-18)
    with pytest.raises(ValueError, match="not finite from t = 0.015"):
        dj.analysis.operating_shapes(structure, motion(time, failed))


def test_a_window_and_a_band_choose_the_instants_and_the_peaks(beam):
    """``band`` (5 to 10 kHz) keeps the second harmonic alone, found at 7,500 Hz (atol: the grid, 50 Hz; measured
    0); a window of the first half of the record (1,000 instants under the Hann window) finds both again (atol 1e-9
    Hz, measured 0), their shapes to 1e-5 (measured 6.7e-7 and 7.0e-7): the grid of frequencies stays that of the
    whole record (1 / (n h)), the window chooses the instants."""
    structure, _ = beam
    time, nodal, frequencies, shapes = harmonics(structure)
    high = dj.analysis.operating_shapes(structure, motion(time, nodal), band=(5e3, 10e3))
    np.testing.assert_allclose(float(high.frequencies[0]), frequencies[1], atol=50.0)
    half = dj.analysis.operating_shapes(structure, motion(time, nodal), window=(0.0, time[999]), count=2)
    np.testing.assert_allclose(np.asarray(half.frequencies), frequencies, atol=1e-9)
    for k, shape in enumerate(shapes):
        assert np.linalg.norm(np.asarray(half.modes[:, k]) - shape) / np.linalg.norm(shape) < 1e-5


def test_the_free_vibration_of_a_beam_started_on_its_first_mode_is_that_mode(beam):
    """The beam started on its first mode (1 um at most, at rest, its tip force 0; generalized-alpha, 40 steps per
    period, 30 periods): the ODS is at its frequency to the grid of 1 / (n h) (3.3 % of f1; measured 0.083 %), its
    MAC with the mode 1 - 1e-9 at least (measured 1 to round-off) and its amplitude 1 um (rtol 2e-2, measured
    9.5e-3: the Hann window off the grid)."""
    structure, modes = beam
    first, f1 = np.asarray(modes.modes[:, 0]), float(modes.frequencies[0])
    first = 1e-6 * first / np.abs(first).max()
    step = 1 / (40 * f1)
    time = step * np.arange(1201)
    start = {"displacement": structure.dofmap.expand(jnp.asarray(first)),
             "velocity": jnp.zeros((structure.dofmap.n_nodes, 3))}
    result = dj.analysis.transient_analysis(structure, {"tip.z": 0.0}, {"time": jnp.asarray(time)}, start)
    ods = dj.analysis.operating_shapes(structure, result)
    assert abs(float(ods.frequencies[0]) - f1) / f1 < 1 / 30
    assert float(dj.analysis.mac(ods.modes, first[:, None])[0, 0]) > 1 - 1e-9
    np.testing.assert_allclose(float(jnp.abs(ods.modes).max()), 1e-6, rtol=2e-2)


def test_observe_and_a_reduced_model_with_every_node_give_the_same_shapes(beam):
    """The displacement under ``observe`` gives the shapes of the field (exactly, measured 0); a reduced model with
    every node (``keep="all"``) those of its structure (exactly: its results are at every node, in their order); a
    reduced model without its nodes is refused, and the message says ``keep="all"``."""
    structure, modes = beam
    time, nodal, _, _ = harmonics(structure, n=500)
    field = dj.analysis.operating_shapes(structure, motion(time, nodal), count=2)
    observed = dj.analysis.operating_shapes(structure, motion(time, nodal, observed=True), count=2)
    reduced = dj.reduction.reduce(np.asarray(modes.modes), structure, keep="all")
    projected = dj.analysis.operating_shapes(reduced, motion(time, nodal), count=2)
    for other in (observed, projected):
        for a, b in zip(field[:3], other[:3]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    with pytest.raises(ValueError, match='keep="all"'):
        dj.analysis.operating_shapes(dj.reduction.reduce(np.asarray(modes.modes), structure), motion(time, nodal))


def test_operating_shapes_pass_jit_vmap_eval_shape_and_repr(beam):
    """``jax.jit`` equals the call (atol 1e-18 m on shapes of 1e-3 m, measured 1.1e-19), also with the window traced
    (measured 2.3e-19); ``jax.vmap`` over 2 cases
    equals the loop (atol 1e-18, measured 0); ``jax.eval_shape`` gives [48, 2] complex128 and [2] float64;
    the ``repr`` of the result is that of a `ModalResult`."""
    structure, _ = beam
    time, nodal, _, _ = harmonics(structure, n=500)

    def shapes(u):
        return dj.analysis.operating_shapes(structure, motion(time, u), count=2)

    eager = shapes(nodal)
    compiled = jax.jit(shapes)(jnp.asarray(nodal))
    for a, b in zip(eager[:3], compiled[:3]):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-18)
    windowed = jax.jit(lambda w: dj.analysis.operating_shapes(structure, motion(time, nodal), window=w))
    np.testing.assert_allclose(np.asarray(windowed(jnp.array([0.0, time[300]])).modes),
                               np.asarray(dj.analysis.operating_shapes(structure, motion(time, nodal),
                                                                       window=(0.0, time[300])).modes), atol=1e-18)
    cases = np.stack([nodal, 0.5 * nodal[::-1]])
    batched = jax.vmap(shapes)(jnp.asarray(cases))
    for i, case in enumerate(cases):
        np.testing.assert_allclose(np.asarray(batched.modes[i]), np.asarray(shapes(case).modes), atol=1e-18)
    shape = jax.eval_shape(shapes, jnp.asarray(nodal))
    assert (shape.modes.shape, shape.modes.dtype) == ((48, 2), jnp.complex128)
    assert (shape.frequencies.shape, shape.frequencies.dtype) == ((2,), jnp.float64)
    assert repr(eager).startswith("ModalResult(")


def test_the_gradient_of_the_shapes_is_that_of_finite_differences(beam):
    """d(sum |phi|^2)/d(scale of the displacement) and along a random direction of the displacement: ``jax.grad``
    against central differences (h 1e-3, the peaks unchanged): rtol 1e-6 (measured 2.2e-11 and 1.3e-13);
    ``jax.jvp`` equals the gradient's dot product, rtol 1e-12 (measured 0)."""
    structure, _ = beam
    time, nodal, _, _ = harmonics(structure, n=500)
    direction = jnp.asarray(RNG.normal(size=nodal.shape) * 1e-4)

    def energy(u):
        modes = dj.analysis.operating_shapes(structure, motion(time, u), count=2).modes
        return jnp.sum(jnp.real(modes * jnp.conj(modes)))

    u = jnp.asarray(nodal)
    gradient = jax.grad(energy)(u)
    h = 1e-3
    along = float(jnp.sum(gradient * direction))
    fd = (energy(u + h * direction) - energy(u - h * direction)) / (2 * h)
    np.testing.assert_allclose(along, float(fd), rtol=1e-6)
    fd_scale = (energy((1 + h) * u) - energy((1 - h) * u)) / (2 * h)
    np.testing.assert_allclose(float(jnp.sum(gradient * u)), float(fd_scale), rtol=1e-6)
    tangent = jax.jvp(energy, (u,), (direction,))[1]
    np.testing.assert_allclose(float(tangent), along, rtol=1e-12)


def test_operating_shapes_refuse_what_they_cannot_read(beam):
    """Instants of two steps, a window reversed or of fewer than 4 instants, a band reversed, a count of 0, a result
    without displacement, a result that is not a `TransientResult`: a ValueError or a TypeError that says what to
    give."""
    structure, _ = beam
    time, nodal, _, _ = harmonics(structure, n=200)
    good = motion(time, nodal)
    uneven = time.copy()
    uneven[100:] += 1e-6
    with pytest.raises(ValueError, match="of one step"):
        dj.analysis.operating_shapes(structure, motion(uneven, nodal))
    with pytest.raises(ValueError, match="t_start < t_end"):
        dj.analysis.operating_shapes(structure, good, window=(1e-3, 0.0))
    with pytest.raises(ValueError, match="fewer than 4 instants"):
        dj.analysis.operating_shapes(structure, good, window=(0.0, 2e-5))
    with pytest.raises(ValueError, match="f_low < f_high"):
        dj.analysis.operating_shapes(structure, good, band=(5e3, 1e3))
    with pytest.raises(ValueError, match="count is a positive integer"):
        dj.analysis.operating_shapes(structure, good, count=0)
    with pytest.raises(ValueError, match='"displacement": lambda r: r.displacement'):
        dj.analysis.operating_shapes(structure, good._replace(displacement=None))
    with pytest.raises(TypeError, match="a TransientResult"):
        dj.analysis.operating_shapes(structure, nodal)


@pytest.mark.gpu
def test_operating_shapes_on_the_gpu_equal_the_cpu(beam):
    """Two harmonics over 2,000 instants on 48 dofs: the GPU equals the CPU, rtol 1e-12 (measured 9.9e-16; compiled,
    0.27 ms on the V100S shared, 1.5 ms on the CPU)."""
    from devices import gpu_equals_cpu

    structure, _ = beam
    time, nodal, _, _ = harmonics(structure)
    gpu_equals_cpu(jax.jit(lambda u: dj.analysis.operating_shapes(structure, motion(time, u), count=2).modes),
                   jnp.asarray(nodal), rtol=1e-12)
