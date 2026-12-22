"""The complex modes by the homotopy perturbation (task T02.11, decision ``docs/decisions/2026-12-16-homotopy-cea.md``):
`modal_analysis` with ``modal_settings(method="homotopy")`` and ``nominal=``, `linalg._homotopy`.

The references are independent of the method: the Taylor coefficients of an eigenvalue by a Cauchy integral (the
eigenvalues of ``scipy.linalg.eig`` on a circle of the perturbation, then an FFT), the projection on the real modes
written here in NumPy, ``scipy.linalg.eig`` of the state form of the whole problem, the exact methods ``"dense"`` and
``"arnoldi"``, central finite differences. Measured on the CPU (``OPENBLAS_NUM_THREADS=1``); each
docstring gives the measured gap and the tolerance."""

import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from dyna_jax.linalg import _homotopy
from dyna_jax.linalg.eigen import Options, _eigsh
from test_cea import CASE_48, matched, pin_disc_48, small_brake
from test_complex_modes import beam, damping, dense, position, skewed

pytestmark = pytest.mark.usefixtures("on_the_cpu")

DENSE = dj.analysis.modal_settings(method="dense", symmetric=False)
ARNOLDI = dj.analysis.modal_settings(method="arnoldi", symmetric=False)


def homotopy(order=None, real_modes=None, **kwargs):
    return dj.analysis.modal_settings(method="homotopy", symmetric=False, homotopy_order=order,
                                      real_modes=real_modes, **kwargs)


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def skewed_beam(fraction=0.05):
    """``(K, M, C)``: the cantilever of `test_complex_modes.beam` (216 free dofs), K with one entry raised by
    ``fraction`` of max |K| (unsymmetric), C Rayleigh's plus a point damper (not proportional)."""
    _, K, M = beam()
    return skewed(K, fraction * float(jnp.abs(K.values).max())), M, damping(K, M)


def state_eigenvalues(K, M, C):
    """The eigenvalues of Im lambda > 0 of (lambda^2 M + lambda C + K) x = 0 (NumPy, dense), by ``scipy.linalg.eig``
    of its first-order form."""
    n = K.shape[0]
    lam = scipy.linalg.eigvals(np.block([[np.zeros((n, n)), np.eye(n)],
                                         [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]]))
    return lam[lam.imag > 0]


# ------------------------------------------------------------------------------------------ the series itself
def chain_of_springs(n=6, stiff=None, seed=0):
    """``(K0, M0, KA, MA, C)`` dense [n, n]: a chain of n masses (1 to 2 kg) on springs (1e4 to 3e4 N/m) clamped at
    one end, the last spring ``stiff`` times stiffer when given; KA, MA and C random (seed), KA unsymmetric (0.3 of
    the springs), MA antisymmetric (0.02 kg), C symmetric (10 N s/m)."""
    rng = np.random.default_rng(seed)
    k = rng.uniform(1e4, 3e4, n)
    if stiff is not None:
        k[-1] *= stiff
    K0 = np.diag(k + np.append(k[1:], 0.0)) - np.diag(k[1:], 1) - np.diag(k[1:], -1)
    M0 = np.diag(rng.uniform(1.0, 2.0, n))
    KA = 0.3 * rng.uniform(-1.0, 1.0, (n, n)) * k.min()
    MA = 0.02 * rng.uniform(-1.0, 1.0, (n, n))
    C = 10.0 * rng.uniform(-1.0, 1.0, (n, n))
    return K0, M0, KA, MA - MA.T, C + C.T


def cauchy_coefficients(K0, M0, KA, MA, C, s0, order, points=128, radius=0.5):
    """The Taylor coefficients s_0..s_order of the eigenvalue s(eps) of (K0 + eps KA) + s eps C + s^2 (M0 + eps MA)
    that is ``s0`` at eps = 0: s at ``points`` points of the circle |eps| = ``radius`` (the closest to ``s0`` of the
    eigenvalues by ``scipy.linalg.eig``), then an FFT."""
    eps = radius * np.exp(2j * np.pi * np.arange(points) / points)
    values = []
    for e in eps:
        n = K0.shape[0]
        M = M0 + e * MA
        lam = scipy.linalg.eigvals(np.block([[np.zeros((n, n)), np.eye(n)],
                                             [-np.linalg.solve(M, K0 + e * KA), -np.linalg.solve(M, e * C)]]))
        values.append(lam[np.argmin(np.abs(lam - s0))])
    return np.fft.fft(values)[:order + 1] / points / radius ** np.arange(order + 1)


def series_gap(K0, M0, KA, MA, C, nm, static=True, order=6):
    """The largest relative gap of the coefficients s_1..s_order of `_homotopy._series` (the 5 lowest modes, ``nm``
    real modes in the basis) to those of `cauchy_coefficients`; without ``static``, the static correction of Wang
    left out (the modal expansion alone)."""
    lam, Phi = scipy.linalg.eigh(K0, M0)
    lam, Phi = lam[:nm], Phi[:, :nm]
    chosen = np.arange(5)
    tau = -1e-8 * lam.max()
    lu = scipy.linalg.lu_factor(K0 - tau * M0)

    def solve(F):
        F = np.asarray(F)
        if not static:                                      # P^-1 F on the real modes: Gamma = 0
            return jnp.asarray(Phi @ ((Phi.T @ F) / (lam - tau)[:, None]))
        return jnp.asarray(scipy.linalg.lu_solve(lu, F.real) + 1j * scipy.linalg.lu_solve(lu, F.imag))

    S = np.asarray(_homotopy._series(*(jnp.asarray(A) for A in (KA, MA, C, M0, lam, Phi, chosen)), order, solve, tau,
                                     jnp.ones(chosen.size, bool))[0])
    worst = 0.0
    for j, i in enumerate(chosen):
        want = cauchy_coefficients(K0, M0, KA, MA, C, 1j * np.sqrt(lam[i]), order)
        worst = max(worst, float(np.max(np.abs(S[1:, j] - want[1:]) / np.abs(want[1:]))))
    return worst


def test_the_taylor_coefficients_against_a_cauchy_integral():
    """The coefficients s_1..s_6 of `_homotopy._series` (the 5 lowest modes of a chain of 6 springs, where |s_n| does
    not fall: a radius of convergence near 1) against the Taylor coefficients of the exact eigenvalue by a Cauchy
    integral (128 points of |eps| = 0.5, FFT): every real mode in the basis (the recursion alone), within 1e-8
    relative (measured 2.7e-10); the last mode left out of the basis, its spring 1e3 times stiffer (omega_5^2 /
    omega_6^2 = 7.1e-4: the static correction of Wang), within 5e-6 (measured 5.2e-7), the modal expansion alone
    100 times further at least (measured 8.2e-4)."""
    complete = series_gap(*chain_of_springs(), 6)
    springs = chain_of_springs(stiff=1e3)
    wang, alone = series_gap(*springs, 5), series_gap(*springs, 5, static=False)
    print(f"the Taylor coefficients against the Cauchy integral: complete {complete:.1e}; one mode out, Wang "
          f"{wang:.1e}, the modal expansion alone {alone:.1e}")
    assert complete < 1e-8 and wang < 5e-6 and alone > 100.0 * wang


# --------------------------------------------------------------------------------------- the reduced problem
def test_the_order_zero_is_the_projection_on_the_real_modes():
    """Order 0 (the classical CEA) on the skewed beam (8 modes, 16 real modes of the symmetric part, the default
    nominal) against the projection written here: ``scipy.linalg.eigh`` of ((K + K^T) / 2, M), the reduced
    (Phi^T K Phi, Phi^T M Phi, Phi^T C Phi) and the eigenvalues of its state form, within 1e-10 relative (measured
    5.3e-15); not the exact modes (1.7e-2 relative)."""
    K, M, C = skewed_beam()
    result = dj.analysis.modal_analysis(K, M, 8, C=C, settings=homotopy(0, 16))
    Kd, Md, Cd = dense(K), dense(M), dense(C)
    _, Phi = scipy.linalg.eigh(0.5 * (Kd + Kd.T), Md, subset_by_index=[0, 15])
    want = state_eigenvalues(*(Phi.T @ A @ Phi for A in (Kd, Md, Cd)))
    want = want[np.argsort(np.abs(want))[:8]]
    gap = max(matched(result.eigenvalues, want), matched(want, result.eigenvalues))
    exact = dj.analysis.modal_analysis(K, M, 8, C=C, settings=DENSE).eigenvalues
    print(f"order 0 against the projection by hand {gap:.1e}; against the exact modes "
          f"{matched(exact, result.eigenvalues):.1e}")
    assert gap < 1e-10


def test_a_complete_basis_is_the_dense_method():
    """Dense matrices, the skewed beam (216 dofs), 215 real modes and order 1: the perturbed vectors add the last
    direction, the basis spans the whole space; the 8 eigenvalues against those of the method ``"dense"``, within
    1e-10 relative (measured 1.4e-13), and the modes (MAC above 1 - 1e-10, measured 1 - 8.9e-16)."""
    K, M, C = (jnp.asarray(dense(A)) for A in skewed_beam())
    result = dj.analysis.modal_analysis(K, M, 8, C=C, settings=homotopy(1, 215))
    want = dj.analysis.modal_analysis(K, M, 8, C=C, settings=DENSE)
    gap = max(matched(result.eigenvalues, want.eigenvalues), matched(want.eigenvalues, result.eigenvalues))
    a, b = np.asarray(result.modes), np.asarray(want.modes)
    mac = np.abs(np.sum(a.conj() * b, axis=0)) ** 2 / (np.sum(np.abs(a) ** 2, axis=0) * np.sum(np.abs(b) ** 2, axis=0))
    print(f"a complete basis against the dense method {gap:.1e}, MAC 1 - {1.0 - mac.min():.1e}")
    assert gap < 1e-10 and mac.min() > 1.0 - 1e-10


def test_the_real_modes_at_a_shift_robust_to_a_stiff_dof(caplog):
    """The real modes of the nominal (``Options(which="lowest")``): the beam (216 dofs) with a spring of 1e9 max |K|
    on one dof (a bond of `linearize`): its 8 lowest modes by Lanczos at the shift of `_lowest_shift` (-1e-8 times
    the second largest diag K / diag M) in 27 solves, against 476 at the default shift (-1e-8 times the largest);
    both within 1e-8 of the beam with that dof held, by ``scipy.linalg.eigh`` (measured 1.3e-10 and 1.2e-10; on the
    runner of GitHub 1.3e-9 at the default shift, 1e12 times the eigenvalues, and 1.3e-10)."""
    _, K, M = beam()
    stiff = K.with_values(K.values.at[position(K, 100, 100)].add(1e9 * float(jnp.abs(K.values).max())))
    keep = np.delete(np.arange(K.n), 100)
    held = scipy.linalg.eigh(dense(K)[np.ix_(keep, keep)], dense(M)[np.ix_(keep, keep)], eigvals_only=True)[:8]
    gaps, solves = {}, {}
    for which in ("nearest", "lowest"):
        caplog.clear()
        with caplog.at_level("INFO", logger="dyna_jax.linalg.eigen"):
            lam = np.asarray(_eigsh(stiff, M, 8, Options(method="lanczos", which=which))[0])
        gaps[which] = np.abs(lam / held - 1.0).max()
        solves[which] = int(re.search(r"\((\d+) solves\)", caplog.text).group(1))
    print(f"against the dof held {gaps}; solves {solves}")
    assert max(gaps.values()) < 1e-8 and solves["lowest"] < solves["nearest"] / 10


@pytest.mark.slow
def test_the_brake_against_the_dense_method(caplog):
    """The brake of notebook 15 (744 dofs, the penalty, mu 0.4, Rayleigh 600 1/s; 20 modes, the nominal of
    ``linearize(..., friction=False)``, 40 real modes) against the method ``"dense"``: the largest |d lambda| /
    |lambda| of each of the 20 to the closest falls with the order, 4.9e-4, 2.2e-5 and 1.3e-8 at the orders 0, 1 and 3
    (the defaults; measured, tolerances 1e-3, 1e-4 and 5e-8); at order 3 the unstable mode (Re 383 1/s) within 5e-6
    of its Re (measured 1.7e-6; 3e-7 to 1.7e-6 as `_homotopy.STATIC_SHIFT` goes from 1e-6 to 1),
    |T(lambda) phi| / (|K|_1 |phi|) and |psi^T T(lambda)| / (|K|_1 |psi|) below 1e-7 and 2e-6 (measured 4.3e-8 and
    4.7e-7; the left ones 2e-2 without the vectors of the transposed problem); the INFO of the stabilization."""
    from test_complex_modes import residuals

    _, structure = small_brake(damping=(600.0, 0.0))
    static = dj.analysis.static_analysis(structure)
    system = dj.analysis.linearize(structure, static)
    bonded = dj.analysis.linearize(structure, static, friction=False)
    assert bonded.symmetric and not system.symmetric
    want = np.asarray(dj.analysis.modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                                                 settings=DENSE).eigenvalues)
    gaps = {}
    for order, settings in ((0, homotopy(0, 40)), (1, homotopy(1, 40)), (3, homotopy())):
        with caplog.at_level("INFO", logger="dyna_jax.linalg._homotopy"):
            result = dj.analysis.modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                                                nominal=(bonded.stiffness, bonded.mass), settings=settings)
        lam = np.asarray(result.eigenvalues)
        gaps[order] = max(np.abs(lam - z).min() / abs(z) for z in want)
    j = int(np.argmax(want.real))
    unstable = abs(lam[np.argmin(np.abs(lam - want[j]))].real / want[j].real - 1.0)
    right, left = residuals(system.stiffness, system.mass, system.damping, lam, np.asarray(result.modes),
                            np.asarray(result.left_modes))
    print("the brake: |d lambda| / |lambda| " + ", ".join(f"order {d} {g:.1e}" for d, g in gaps.items())
          + f"; at order 3 the Re of the unstable mode {unstable:.1e}, backward errors {right:.1e} (right), "
          f"{left:.1e} (left)")
    assert "from the order 2 to 3" in caplog.text and "(left)" in caplog.text
    assert gaps[0] < 1e-3 and gaps[1] < 1e-4 and gaps[3] < 5e-8 and unstable < 5e-6
    assert right < 1e-7 and left < 2e-6


# ------------------------------------------------------------------------------------------- the derivatives
def test_the_derivatives_jit_vmap_and_eval_shape():
    """The skewed beam, order 3, 16 real modes, 8 modes: d/dx of a growth rate plus a frequency, x the skewed entry,
    against Arnoldi (within 1e-8 relative, measured 1.4e-11: the gap of the eigenpairs), the central finite
    differences of the homotopy (step 1e-4 x; within 1e-6, measured 1.5e-9); ``jvp`` equals ``grad`` (1e-12, measured
    0); the derivative of a component of a mode against Arnoldi (1e-8, measured 4.5e-11) and against finite
    differences (1e-6, measured 4.6e-9); ``vmap`` equals the loop and ``jit`` the eager call (1e-12, measured 0
    and 3.0e-14); ``eval_shape`` and ``repr`` pass."""
    K, M, C = skewed_beam()
    position = int(np.flatnonzero(np.asarray(K.values) != np.asarray(skewed_beam(0.0)[0].values))[0])
    x0 = float(K.values[position])
    settings = homotopy(3, 16)

    def result(x, settings=settings):
        return dj.analysis.modal_analysis(K.with_values(K.values.at[position].set(x)), M, 8, C=C, settings=settings)

    def rate(x, settings=settings):
        lam = result(x, settings).eigenvalues
        return lam.real[5] + 1e-3 * lam.imag[3]

    def component(x, settings=settings):
        return jnp.abs(result(x, settings).modes[30, 2])

    grad, by_arnoldi = jax.grad(rate)(x0), jax.grad(rate)(x0, ARNOLDI)
    h = 1e-4 * x0                       # 1e-5 x: round-off, 1.6e-7; 1e-3 x: truncation, 2.2e-7
    fd = (rate(x0 + h) - rate(x0 - h)) / (2 * h)
    tangent = jax.jvp(rate, (x0,), (1.0,))[1]
    mode, mode_arnoldi = jax.grad(component)(x0), jax.grad(component)(x0, ARNOLDI)
    mode_fd = (component(x0 + h) - component(x0 - h)) / (2 * h)
    xs = jnp.array([0.5, 1.0, 1.5]) * x0
    mapped, loop = jax.vmap(rate)(xs), jnp.stack([rate(x) for x in xs])
    jitted = jax.jit(rate)(x0)
    gaps = {"arnoldi": abs(grad / by_arnoldi - 1), "fd": abs(fd / grad - 1), "jvp": abs(tangent / grad - 1),
            "mode arnoldi": abs(mode / mode_arnoldi - 1), "mode fd": abs(mode_fd / mode - 1),
            "vmap": float(jnp.max(jnp.abs(mapped / loop - 1))), "jit": abs(jitted / rate(x0) - 1)}
    print("the derivatives: " + ", ".join(f"{name} {float(g):.1e}" for name, g in gaps.items()))
    assert gaps["arnoldi"] < 1e-8 and gaps["fd"] < 1e-6 and gaps["jvp"] < 1e-12
    assert gaps["mode arnoldi"] < 1e-8 and gaps["mode fd"] < 1e-6
    assert gaps["vmap"] < 1e-12 and gaps["jit"] < 1e-12
    shapes = jax.eval_shape(result, x0)
    assert shapes.eigenvalues.shape == (8,) and shapes.modes.shape == (K.n, 8)
    assert "ModalResult" in repr(result(x0))


# ------------------------------------------------------------------------------------------- the refusals
def test_the_refusals():
    """Each refusal by its text: nominal= without the method "homotopy" (complex or real problem), the settings of
    the homotopy with another method, a negative order, real_modes out of [n_modes, n), a nominal of another kind,
    shape or pattern, the method on a real problem, a nominal problem with a negative eigenvalue (the symmetric part
    of a K made indefinite) or not symmetric, a shift above the real modes; a backend of the GPU taken by the settings
    (it factorizes K0 - tau M0), refused by the factorization on the CPU."""
    K, M, C = skewed_beam()
    n = K.n
    with raises(ValueError, "nominal= is the starting problem of method='homotopy'; method='arnoldi'"):
        dj.analysis.modal_analysis(K, M, 4, C=C, nominal=(K, M), settings=ARNOLDI)
    with raises(ValueError, "nominal= is the starting problem of method='homotopy', a method of complex modes"):
        dj.analysis.modal_analysis(K, M, 4, nominal=(K, M))
    with raises(ValueError, "homotopy_order: settings of method='homotopy' (complex modes), not of method='arnoldi'"):
        dj.analysis.modal_settings(method="arnoldi", symmetric=False, homotopy_order=2)
    with raises(ValueError, "real_modes: settings of method='homotopy'"):
        dj.analysis.modal_settings(symmetric=False, real_modes=20)
    with raises(ValueError, "homotopy_order must be >= 0"):
        homotopy(-1)
    with raises(ValueError, "needs n_modes <= real_modes < n: n_modes = 8, real_modes = 4"):
        dj.analysis.modal_analysis(K, M, 8, C=C, settings=homotopy(2, 4))
    with raises(ValueError, f"real_modes = {n}, n = {n}"):
        dj.analysis.modal_analysis(K, M, 8, C=C, settings=homotopy(2, n))
    with raises(ValueError, "nominal: K0 and M0 must be of the kind of K"):
        dj.analysis.modal_analysis(K, M, 4, C=C, nominal=(dense(K), dense(M)), settings=homotopy(2, 8))
    with raises(ValueError, "nominal: K0 and M0 must be [n, n]"):
        Kd, Md, Cd = (jnp.asarray(dense(A)) for A in (K, M, C))
        dj.analysis.modal_analysis(Kd, Md, 4, C=Cd, nominal=(Kd[:-1, :-1], Md[:-1, :-1]), settings=homotopy(2, 8))
    with raises(ValueError, "nominal is the pair (K0, M0)"):
        dj.analysis.modal_analysis(K, M, 4, C=C, nominal=K, settings=homotopy(2, 8))
    with raises(ValueError, "method='homotopy' is a method of complex modes"):
        dj.analysis.modal_analysis(K, M, 4, settings=dj.analysis.modal_settings(method="homotopy"))
    indefinite = skewed(K, 5.0 * float(jnp.abs(K.values).max()))   # (K + K^T) / 2: 2.5 max |K| off the diagonal
    # refused in the host callback of the report: an error of JAX that holds the ValueError (as test_complex_modes.py)
    with pytest.raises(Exception, match=re.escape("homotopy: the nominal problem (K0, M0) has a negative eigenvalue")):
        np.asarray(dj.analysis.modal_analysis(indefinite, M, 4, C=C, settings=homotopy(1, 8)).eigenvalues)
    with pytest.raises(Exception, match=re.escape("homotopy: the nominal problem (K0, M0) is not symmetric")):
        np.asarray(dj.analysis.modal_analysis(K, M, 4, C=C, nominal=(K, M), settings=homotopy(1, 8)).eigenvalues)
    above = 2j * np.pi * 21063.1                    # the 8 lowest real modes of the beam end at 4232.48 Hz
    with pytest.raises(Exception, match=re.escape("homotopy: the shift |Im sigma| = 21063.1 Hz lies above the 8 real "
                                                  "modes of the basis, the lowest of the nominal problem (up to "
                                                  "4232.48 Hz): raise real_modes")):
        np.asarray(dj.analysis.modal_analysis(K, M, 4, C=C, settings=homotopy(1, 8, sigma=above)).eigenvalues)
    if "cudss" in dj.linalg.backend_names():
        assert homotopy(backend="cudss").backend == "cudss"
        with raises(ValueError, "factorize: backend='cudss' factorizes on the GPU; this computation runs on cpu"):
            dj.analysis.modal_analysis(K, M, 4, C=C, settings=homotopy(1, 8, backend="cudss"))


def test_the_warning_of_an_order_not_stabilized(caplog):
    """The skewed beam at order 1 on 8 real modes (as many as the modes asked): the growth rates change by more than
    5 % from the order 0 to 1 (measured 5.75 %, the mode at 2513 Hz), a WARNING that says to raise the order or the
    real modes; at order 3 on 16 real modes (measured 3.1e-7 % from the order 2 to 3), none."""
    K, M, C = skewed_beam()
    with caplog.at_level("WARNING", logger="dyna_jax.linalg._homotopy"):
        dj.analysis.modal_analysis(K, M, 8, C=C, settings=homotopy(1, 8))
    assert "raise homotopy_order or real_modes (now 1 and 8)" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="dyna_jax.linalg._homotopy"):
        dj.analysis.modal_analysis(K, M, 8, C=C, settings=homotopy(3, 16))
    assert "raise homotopy_order" not in caplog.text


# -------------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """The brake of notebook 15 (20 modes, the nominal without friction, the defaults: order 3, 40 real modes): the
    GPU (LOBPCG, cuDSS, the eig of the reduced problem; ``linearize`` on the card) against the CPU (Lanczos, PARDISO),
    each eigenvalue matched to the closest, within 1e-8 of the largest (measured 1.3e-9 and 2.3e-9 in two runs: the
    real modes of LOBPCG and of Lanczos differ by their tolerance). Warm, 3.3 to 3.5 s on the GPU against 1.0 to 1.4 s
    on the CPU (16/12)."""
    from devices import run_on

    _, structure = small_brake(damping=(600.0, 0.0))
    static = dj.analysis.static_analysis(structure, tol=1e-12)

    def eigenvalues(structure, static):
        system = dj.analysis.linearize(structure, static)
        bonded = dj.analysis.linearize(structure, static, friction=False)
        return dj.analysis.modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                                          nominal=(bonded.stiffness, bonded.mass), settings=homotopy()).eigenvalues

    times = {name: run_on(name, eigenvalues, structure, static) for name in ("cpu", "gpu")}
    cpu, gpu = (times[name].result for name in ("cpu", "gpu"))
    assert isinstance(gpu, jax.Array) and {d.platform for d in gpu.devices()} == {"gpu"}
    gap = max(matched(gpu, cpu), matched(cpu, gpu))
    print(f"the homotopy, the GPU against the CPU {gap:.1e}; "
          + ", ".join(f"{name} first {t.first_s:.1f} s, warm {t.warm_s:.2f} s" for name, t in times.items()))
    assert gap < 1e-8


# ------------------------------------------------------------------------------------- the pin-disc of the thesis
def sadet_brake(disc=(9, 216, 6), pad=(14, 15, 3, 5), held="pad"):
    """The simplified brake of the paper of the method (Sadet et al., MSSP 153, 2021, section 4: tables 1 and 2,
    figure 2; `meshes/brake.py`) at its sliding equilibrium: ``(structure, static)``. The pads bonded to the disc by
    contacts of Lagrange multipliers (the coupling T_N of the paper; friction 0.6, the disc at 8.17 rad/s about z),
    held along x and y but on the face of the lining (the slaves of the bonds, which `linearize` eliminates), along z
    by springs to the ground (each pad alone on them at 1 Hz: a static analysis needs every body held), 25 bar on
    their backs; Rayleigh's damping alpha 25 1/s, beta 5e-8 s. The default mesh has the size of the paper's (18 468
    hex8, 51 384 unknowns once linearized). ``held="plate"``: the pads held along x and y by their steel plates
    alone (the model of notebook 22, task T02.12)."""
    from brake import PAD, two_pad_brake

    mesh = two_pad_brake(disc, pad, ground=True)
    pads = ("PAD_IN", "PAD_OUT")
    setup = dj.model.Setup(mesh)
    setup.material("cast_iron", E=130e9, nu=0.3, rho=7200.0)
    setup.material("steel", E=170e9, nu=0.3, rho=7300.0)
    setup.material("sinter", law="orthotropic_elastic", Ex=6.5e9, Ey=6.5e9, Ez=3.5e9, nu_xy=0.15, nu_yz=0.2,
                   nu_xz=0.2, G_xy=6.5e9 / 2.3, G_yz=1e9, G_xz=1e9, rho=2600.0)
    setup.assign("cast_iron", cells="DISC")
    setup.assign("steel", cells=[f"{p}.plate" for p in pads])
    setup.assign("sinter", cells=[f"{p}.lining" for p in pads])
    setup.displacement("hub", nodes="DISC.inner", x=0.0, y=0.0, z=0.0)
    if held == "plate":
        guided = np.unique(mesh.cells["hex8"][np.concatenate([mesh.element_sets[f"{p}.plate"] for p in pads])])
    else:
        guided = np.concatenate([np.setdiff1d(mesh.node_sets[p], mesh.node_sets[f"{p}.face"]) for p in pads])
    setup.displacement("guide", nodes=guided, x=0.0, y=0.0)
    for pad_name, disc_face in zip(pads, ("DISC.z0", "DISC.z1")):
        name = pad_name.lower()
        setup.pressure(f"{name}_back", facets=f"{pad_name}.back", p=25e5)
        setup.contact(f"{name}_rub", slave=f"{pad_name}.face", master=disc_face, friction=0.6, method="lagrange",
                      drive="rotation", omega=8.17, axis="z")
    area = (PAD["outer"] ** 2 - PAD["inner"] ** 2) / 2 * PAD["angle"]
    pad_mass = area * (7300.0 * PAD["plate"] + 2600.0 * PAD["lining"])
    setup.elements("ground", cells="GROUND", formulation="spring",
                   z=pad_mass * (2 * np.pi) ** 2 / (mesh.element_sets["GROUND"].size // 2))
    setup.damping(mass=25.0, stiffness=5e-8)
    structure = setup.build()
    return structure, dj.analysis.static_analysis(structure)


@pytest.mark.slow
def test_the_brake_of_sadet_et_al():
    """The brake of the paper of the method (`sadet_brake`, 51 384 unknowns): 44 real modes of the nominal below
    20 kHz (the paper counts 74 on its model; 45 here on a mesh three times finer), then the 44 complex modes by the
    defaults (88 real modes, order 3) against Arnoldi on the whole model: within 1e-6 relative (measured 1.8e-8), Re
    within 1e-5 relative (measured 6.0e-7 to 8.8e-7 in three runs: Arnoldi's spread), its one unstable mode
    (9727.17 Hz, Re +220.65 1/s) found; the projection on the 88 real modes alone (order 0) is off by 3.3e-2 on Re.
    From scratch on one socket the defaults 48 s, Arnoldi 52 s (bench/bench_cea_sadet.py)."""
    structure, static = sadet_brake()
    system = dj.analysis.linearize(structure, static)
    bonded = dj.analysis.linearize(structure, static, friction=False)
    real = dj.analysis.modal_analysis(bonded.stiffness, bonded.mass, 50)
    m = int(np.sum(np.asarray(real.frequencies) < 20e3))
    assert m == 44
    want = np.asarray(dj.analysis.modal_analysis(system.stiffness, system.mass, m, C=system.damping,
                                                 settings=ARNOLDI).eigenvalues)
    lam = np.asarray(dj.analysis.modal_analysis(system.stiffness, system.mass, m, C=system.damping,
                                                nominal=(bonded.stiffness, bonded.mass),
                                                settings=homotopy()).eigenvalues)
    close = want[np.abs(lam[:, None] - want[None, :]).argmin(axis=1)]
    gap = np.max(np.abs(lam - close) / np.abs(close))
    re = np.max(np.abs(lam.real - close.real) / np.abs(close.real))
    print(f"the brake of Sadet et al.: {m} modes, against Arnoldi {gap:.1e}, Re {re:.1e}; unstable "
          f"{lam[lam.real > 0] / (2j * np.pi)}")
    assert gap < 1e-6 and re < 1e-5
    assert np.sum(lam.real > 0) == np.sum(want.real > 0) == 1
    jax.clear_caches()


@pytest.mark.slow
def test_case_48_of_the_pin_disc():
    """Case 48 of the pin-disc of the author's thesis (``HYTWIN_PINDISC``, ``HYTWIN_PINDISC_REFERENCE``; 337 074 free
    dofs, the bonds of Lagrange), at the active set of the static of the thesis, the nominal of
    ``linearize(..., friction=False)``: 12 modes at the shift -1 kHz x 2 pi, the defaults (order 3, 24 real modes),
    against the eigenvalues of the formula of the thesis on its whole constrained basis (`test_cea.CASE_48`): within
    1e-8 relative (measured 2.7e-10), the growth rate of the unstable mode (2921.1791 Hz, 205.2279 1/s) within 1e-6
    (measured 4.9e-9; the projection on the same 24 real modes, order 0, gives 108.1). The analysis 132 s, Arnoldi
    131 s (bench/bench_cea_homotopy.py, 16/12)."""
    import time

    root, reference = (os.environ.get(name) for name in ("HYTWIN_PINDISC", "HYTWIN_PINDISC_REFERENCE"))
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    if not reference or not (Path(reference) / "case48_reference.npz").is_file():
        pytest.skip("the reference of the thesis absent: set HYTWIN_PINDISC_REFERENCE to the folder holding "
                    "case48_reference.npz")
    began = time.perf_counter()
    structure, start = pin_disc_48(Path(root), Path(reference))
    system = dj.analysis.linearize(structure, start)
    bonded = dj.analysis.linearize(structure, start, friction=False)
    settings = homotopy(sigma=-2.0 * np.pi * 1000.0)
    cea = dj.analysis.modal_analysis(system.stiffness, system.mass, 12, C=system.damping,
                                     nominal=(bonded.stiffness, bonded.mass), settings=settings)
    lam = np.asarray(cea.eigenvalues)
    seconds = time.perf_counter() - began
    gap = max(np.abs(lam - z).min() / abs(z) for z in CASE_48)
    j = int(np.argmax(lam.real))
    print(f"case 48 by the homotopy: the unstable mode {lam[j].imag / (2 * np.pi):.4f} Hz, Re {lam[j].real:.4f} 1/s; "
          f"against the thesis without projection {gap:.1e}; {seconds:.0f} s")
    assert gap < 1e-8 and abs(lam[j].real / CASE_48[np.argmax(CASE_48.real)].real - 1.0) < 1e-6
    jax.clear_caches()
