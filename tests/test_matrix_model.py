"""`model.MatrixModel`, matrices given without a mesh, taken by `analysis.transient_analysis` and
`analysis.static_analysis` (task TR3, decision ``docs/decisions/2026-12-04-matrix-model.md``).

The references are independent of the analysis: the exact modes of a chain of masses and springs, the exponential of
the state space of the dense matrices (``scipy.linalg.expm``, a sine load carried by two states of its own), Tsit5 of
Diffrax on the dense matrices written in the tests (`helpers.matrix_motion`), the solve of K by `linalg.factorize`,
the analyses of the structure and of the reduced model whose matrices the model holds, central finite differences for
``jax.grad`` and the loop for ``jax.vmap``.
"""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

import dyna_jax as dj
from helpers import matrix_motion
from box import box
from test_reduced_adaptive import B, DURATION, H, L, PEAK, STEEL, impact
from test_transient_analysis import beam

#: The chain: N masses MASS [kg] joined by springs STIFF [N/m], both ends fixed (the unknowns of the N masses).
N, STIFF, MASS = 8, 1e4, 0.5
#: The circular frequency of the sine load [rad/s] (between the first two modes of the chain, 34.9 and 69.0 rad/s).
OMEGA = 50.0
#: Rayleigh's damping of the damped chain, C = ALPHA M + BETA K.
ALPHA, BETA = 0.5, 2e-4


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def settings(**kwargs):
    return dj.analysis.transient_settings(**kwargs)


def chain_matrices(damped=False):
    """``(K, M, C, f)`` of the chain (dense NumPy): K tridiagonal, M diagonal, C Rayleigh's (None without
    ``damped``), f the unit force on the last mass."""
    K = STIFF * (2.0 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))
    M = MASS * np.eye(N)
    return K, M, (ALPHA * M + BETA * K) if damped else None, np.eye(N)[-1]


def chain(damped=False, sparse=False):
    """The chain as a `MatrixModel`, its load "shaker" the unit force on the last mass; ``sparse``: its matrices of
    ``scipy.sparse``."""
    K, M, C, f = chain_matrices(damped)
    if sparse:
        K, M, C = (None if A is None else sp.csr_matrix(A) for A in (K, M, C))
    return dj.model.MatrixModel(K, M, C, loads={"shaker": f})


def mode(j):
    """``(omega_j, phi_j)``: the exact mode j (1-based) of the chain, omega_j = 2 sqrt(k/m) sin(j pi / (2 (N + 1))),
    phi_j(i) = sin(i j pi / (N + 1))."""
    i = np.arange(1, N + 1)
    return 2.0 * np.sqrt(STIFF / MASS) * np.sin(j * np.pi / (2 * (N + 1))), np.sin(i * j * np.pi / (N + 1))


def sine(t):
    """The scale of the shaker, sin(OMEGA t): a function of time defined once (static)."""
    return jnp.sin(OMEGA * t)


def state_space(K, M, C, f, times):
    """The displacements [n_t, n] of M a + C v + K u = f sin(OMEGA t) from rest, by the exponential of the state space
    y = (u, v, sin, cos) (``scipy.linalg.expm``)."""
    n = K.shape[0]
    A = np.zeros((2 * n + 2, 2 * n + 2))
    A[:n, n:2 * n] = np.eye(n)
    A[n:2 * n, :n] = -np.linalg.solve(M, K)
    if C is not None:
        A[n:2 * n, n:2 * n] = -np.linalg.solve(M, C)
    A[n:2 * n, 2 * n] = np.linalg.solve(M, f)
    A[2 * n, 2 * n + 1], A[2 * n + 1, 2 * n] = OMEGA, -OMEGA          # (sin, cos)' = OMEGA (cos, -sin)
    y0 = np.zeros(2 * n + 2)
    y0[-1] = 1.0
    return np.stack([(scipy.linalg.expm(float(s) * A) @ y0)[:n] for s in times])


def gap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


# ------------------------------------------------------------------------------------------- the chain
def test_a_free_mode_of_the_chain():
    """Mode 2 of the chain (omega 69.0 rad/s), released from its shape at rest (a dict start; the shaker scaled by 0,
    its scale 1 by default), over one period: u = phi cos(omega t). Generalized-alpha at rho_inf 1 is of second order
    (its gap divided by 3.8 to 4.2 from 40 to 80 substeps per interval: measured 9.8e-5 and 2.5e-5 of the amplitude,
    4.0, the period error (omega h)^2 / 12); Tsit5 at rtol 1e-10 within 1e-8 (measured 2.3e-11); the energy of both
    conserved (the numerical rest below 1e-12 of the energy for generalized-alpha, measured 5.2e-16 and 1.1e-15;
    below 1e-8 for Tsit5, measured 4.5e-11)."""
    omega, phi = mode(2)
    times = jnp.linspace(0.0, 2 * np.pi / omega, 11)
    expected = np.cos(omega * np.asarray(times))[:, None] * phi
    start = {"displacement": phi, "velocity": np.zeros(N)}
    model, free = chain(), {"shaker.scale": 0.0}
    gaps = []
    for substeps in (40, 80):
        run = dj.analysis.transient_analysis(model, free, {"time": times}, start,
                                             settings=settings(rho_inf=1.0, substeps=substeps))
        gaps.append(gap(run.displacement, expected))
        rest = float(np.abs(run.energy["numerical"]).max() / (run.energy["kinetic"] + run.energy["strain"])[0])
        print("free mode, generalized-alpha:", substeps, gaps[-1], rest)
        assert rest < 1e-12
    precise = dj.analysis.transient_analysis(model, free, {"time": times}, start,
                                             settings=settings(scheme="Tsit5", rtol=1e-10, atol=1e-14))
    tsit5 = gap(precise.displacement, expected)
    rest = float(np.abs(precise.energy["numerical"]).max() / (precise.energy["kinetic"] + precise.energy["strain"])[0])
    print("free mode:", gaps, gaps[0] / gaps[1], tsit5, rest)
    assert 3.8 < gaps[0] / gaps[1] < 4.2 and gaps[1] < 1e-4
    assert tsit5 < 1e-8 and rest < 1e-8
    assert precise.displacement.shape == (11, N) and precise.reactions is None and precise.contact is None


def test_a_sine_load_against_the_state_space():
    """The damped chain from rest under the shaker scaled by sin(OMEGA t), a function of time, over 0.3 s (31
    instants): Tsit5 at rtol 1e-10 within 1e-8 of the exponential of the state space (measured 3.3e-11), dense and
    sparse alike (the sparse within 1e-10 of the dense, measured 8.9e-16); generalized-alpha at rho_inf 1 and 100
    substeps within 1e-4 (measured 2.8e-5); ``result.path`` holds the scales at the instants, [31] (bit for bit)."""
    K, M, C, f = chain_matrices(damped=True)
    times = jnp.linspace(0.0, 0.3, 31)
    expected = state_space(K, M, C, f, times)
    path = {"time": times, "shaker.scale": sine}
    runs = {sparse: dj.analysis.transient_analysis(chain(True, sparse), None, path,
                                                   settings=settings(scheme="Tsit5", rtol=1e-10, atol=1e-14))
            for sparse in (False, True)}
    alpha = dj.analysis.transient_analysis(chain(True), None, path, settings=settings(rho_inf=1.0, substeps=100))
    gaps = gap(runs[False].displacement, expected), gap(runs[True].displacement, runs[False].displacement), \
        gap(alpha.displacement, expected)
    print("sine load against expm:", gaps)
    assert gaps[0] < 1e-8 and gaps[1] < 1e-10 and gaps[2] < 1e-4
    np.testing.assert_array_equal(runs[False].path["shaker.scale"], jax.vmap(sine)(times))
    assert runs[False].path["shaker.scale"].shape == (31,)


def test_tsit5_the_statics_and_the_energy():
    """The damped chain under the shaker 3 sin(OMEGA t) (the scale given per instant, 61 instants over 0.3 s): Tsit5 at
    rtol 1e-10 against `helpers.matrix_motion` (Tsit5 at rtol 1e-12 on the dense matrices) within 1e-8 (measured
    5.9e-11); generalized-alpha at rho_inf 1 balances the energy to round-off (the numerical rest below 1e-12 of the
    largest kinetic energy, measured 5.2e-16). The statics under the shaker 2.5: K u = f against
    ``linalg.factorize(K).solve`` within 1e-14 (measured 0), dense and sparse; on a path of 3 increments, each one
    (within 1e-14)."""
    K, M, C, f = chain_matrices(damped=True)
    times = jnp.linspace(0.0, 0.3, 61)
    path = {"time": times, "shaker.scale": 3.0 * jnp.sin(OMEGA * times)}
    model = chain(True)
    run = dj.analysis.transient_analysis(model, None, path, settings=settings(scheme="Tsit5", rtol=1e-10, atol=1e-14))
    sampled = jnp.asarray(f) * 3.0
    reference = matrix_motion(K, M, times, lambda t: sampled * jnp.interp(t, times, jnp.sin(OMEGA * times)), C=C,
                              dt0=1e-4)
    tsit5 = gap(run.displacement, reference)
    alpha = dj.analysis.transient_analysis(model, None, path, settings=settings(rho_inf=1.0, substeps=4))
    rest = float(np.abs(alpha.energy["numerical"]).max() / np.max(alpha.energy["kinetic"]))
    print("Tsit5 against matrix_motion, the energy rest:", tsit5, rest)
    assert tsit5 < 1e-8 and rest < 1e-12
    for sparse in (False, True):
        model = chain(True, sparse)
        static = dj.analysis.static_analysis(model, {"shaker.scale": 2.5})
        expected = dj.linalg.factorize(model.stiffness()).solve(2.5 * jnp.asarray(f))
        print("statics:", sparse, gap(static.displacement, expected))
        assert gap(static.displacement, expected) < 1e-14 and static.displacement.shape == (N,)
        assert static.reactions is None and static.contact is None and static.state is None and bool(static.ok)
        stepped = dj.analysis.static_analysis(model, None, {"shaker.scale": jnp.array([1.0, 2.0, 3.0])})
        assert stepped.displacement.shape == (3, N) and stepped.ok.shape == (3,)
        np.testing.assert_allclose(stepped.displacement[2], 3.0 / 2.5 * static.displacement, rtol=1e-14)


def test_the_starts_and_a_restart():
    """The starts of a matrix model: a static of the model under the constant shaker 2 is an equilibrium (the
    transient from it under the same load stays there within 1e-12 of it, its accelerations below 1e-9 of K u / M:
    measured 5.3e-16 and 3.4e-16); a restart from the state of an instant equals the run through it bit for bit, and
    ``observe`` reads the result of the instant (its fields [n])."""
    model = chain(True)
    preload = dj.analysis.static_analysis(model, {"shaker.scale": 2.0})
    times = jnp.linspace(0.0, 0.1, 11)
    held = dj.analysis.transient_analysis(model, {"shaker.scale": 2.0}, {"time": times}, preload)
    print("held:", gap(held.displacement, jnp.broadcast_to(preload.displacement, held.displacement.shape)),
          float(np.abs(held.acceleration).max()) * MASS / (STIFF * float(np.abs(preload.displacement).max())))
    assert gap(held.displacement, jnp.broadcast_to(preload.displacement, held.displacement.shape)) < 1e-12
    assert float(np.abs(held.acceleration).max()) < 1e-9 * STIFF * float(np.abs(preload.displacement).max()) / MASS
    path = {"time": times, "shaker.scale": sine}
    whole = dj.analysis.transient_analysis(model, None, path, settings=settings(substeps=3))
    k = 4
    state = jax.tree.map(lambda a: a[k], whole.state)
    later = dj.analysis.transient_analysis(model, None, {"time": times[k:], "shaker.scale": sine}, state,
                                           settings=settings(substeps=3))
    np.testing.assert_array_equal(later.displacement, whole.displacement[k:])
    seen = dj.analysis.transient_analysis(model, None, path, settings=settings(substeps=3),
                                          observe={"last": lambda r: r.displacement[-1]})
    np.testing.assert_array_equal(seen.observed["last"], whole.displacement[:, -1])


def test_a_correction():
    """A correction c(t, u, v) = -BETA K v (a function of the state, the hybrid twin on matrices) on the chain damped
    by ALPHA M alone equals the chain damped by ALPHA M + BETA K by Tsit5 at rtol 1e-10 (the correction evaluated at
    each stage): within 1e-12 (measured 1.0e-15: the same arithmetic); its work is in the external work of the energy
    (the rest below 1e-8 of the largest kinetic energy, measured 1.4e-11, the error of the solver)."""
    K, M, _, f = chain_matrices()
    times = jnp.linspace(0.0, 0.3, 31)
    path = {"time": times, "shaker.scale": sine}
    precise = settings(scheme="Tsit5", rtol=1e-10, atol=1e-14)
    Kj = jnp.asarray(K)
    corrected = dj.analysis.transient_analysis(dj.model.MatrixModel(K, M, ALPHA * M, loads={"shaker": f}), None, path,
                                               settings=precise, correction=lambda t, u, v: -BETA * (Kj @ v))
    damped = dj.analysis.transient_analysis(chain(True), None, path, settings=precise)
    rest = float(np.abs(corrected.energy["numerical"]).max() / np.max(corrected.energy["kinetic"]))
    print("correction against the damping:", gap(corrected.displacement, damped.displacement), rest)
    assert gap(corrected.displacement, damped.displacement) < 1e-12 and rest < 1e-8


# ------------------------------------------------------------------------------------------- the patterns
def test_sparse_matrices_of_different_patterns():
    """K tridiagonal, M diagonal and C a dashpot between the masses 1 and 4 (entries that K has not), each a matrix of
    ``scipy.sparse`` of its own pattern, are put on their union (`linalg.sparse._on_one_pattern`): the motion by
    generalized-alpha (rho_inf 0.5) equals that of the same dense matrices within 1e-12 (measured 4.8e-16); a model
    built again on the same `SparseMatrix` reuses the union (the same pattern: nothing compiles again)."""
    K, M, _, f = chain_matrices()
    C = np.zeros((N, N))
    C[0, 0] = C[3, 3] = 30.0
    C[0, 3] = C[3, 0] = -30.0
    times = jnp.linspace(0.0, 0.3, 31)
    path = {"time": times, "shaker.scale": sine}
    sparse = dj.model.MatrixModel(sp.csr_matrix(K), sp.diags(np.diag(M)), sp.csr_matrix(C), loads={"shaker": f})
    dense = dj.model.MatrixModel(K, M, C, loads={"shaker": f})
    assert sparse.stiffness().pattern.csc is sparse.mass().pattern.csc is sparse.damping().pattern.csc
    assert sparse.mass().nnz == 3 * N - 2 + 2
    runs = [dj.analysis.transient_analysis(model, None, path, settings=settings(substeps=4))
            for model in (sparse, dense)]
    print("sparse of different patterns against dense:", gap(runs[0].displacement, runs[1].displacement))
    assert gap(runs[0].displacement, runs[1].displacement) < 1e-12
    Ks = dj.model.MatrixModel(sp.csr_matrix(K), sp.diags(np.diag(M))).stiffness()
    Ms = dj.model.MatrixModel(sp.diags(np.diag(M)), sp.diags(np.diag(M))).mass()
    assert Ks.pattern.csc is not Ms.pattern.csc
    first, again = (dj.model.MatrixModel(Ks, Ms) for _ in range(2))
    assert first.mass().pattern.csc is again.mass().pattern.csc


# ------------------------------------------------------------------------------------------- the matrices of a model
def test_the_matrices_of_a_structure():
    """The damped beam of ``test_transient_analysis.py`` (Rayleigh 20 M + 2e-6 K) and its matrices on the free dofs
    (``structure.stiffness()``, ``mass()``, ``damping()``, the unit load of its tip ``structure.load({"tip.z": 1.0})``)
    under the tip force -1000 sin(3e4 t) N: the same generalized-alpha (rho_inf 0.5, 4 substeps) on the structure and on
    the matrix model, its displacements equal at the free dofs within 1e-12 (measured 7.0e-14), its kinetic energy too
    (measured 1.2e-14)."""
    structure = beam(damping=True)
    times = jnp.linspace(0.0, 2e-3, 21)

    def force(t):
        return -1000.0 * jnp.sin(3e4 * t)

    run = dj.analysis.transient_analysis(structure, None, {"time": times, "tip.z": force},
                                         settings=settings(substeps=4))
    model = dj.model.MatrixModel(structure.stiffness(), structure.mass(), structure.damping(),
                                 loads={"tip": structure.load({"tip.z": 1.0})})
    matrices = dj.analysis.transient_analysis(model, None, {"time": times, "tip.scale": force},
                                              settings=settings(substeps=4))
    free = np.asarray(jax.vmap(structure.dofmap.restrict)(run.displacement))
    gaps = gap(matrices.displacement, free), gap(matrices.energy["kinetic"], run.energy["kinetic"])
    print("the matrices of a structure:", gaps)
    assert gaps[0] < 1e-12 and gaps[1] < 1e-12


@pytest.fixture(scope="module")
def example_03():
    """Example 03 as in ``test_reduced_adaptive.py``: the cantilever of 6 x 2 x 1 hex8, Rayleigh's damping of 2 % on
    its modes 1 and 4, its 12 lowest modes; ``(structure, modes, damping, reduced)``."""
    setup = dj.model.Setup(box(6, 2, 1, L, B, H))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=PEAK, total=True)
    setup.damping()
    structure = setup.build()
    modal = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 12)
    w_a, w_b = 2 * np.pi * float(modal.frequencies[0]), 2 * np.pi * float(modal.frequencies[3])
    damping = {"damping.mass": 2 * 0.02 * w_a * w_b / (w_a + w_b), "damping.stiffness": 2 * 0.02 / (w_a + w_b)}
    return structure, modal.modes, damping, dj.reduction.reduce(modal.modes, structure, damping)


def test_the_reduced_matrices_of_example_03(example_03):
    """Example 03 reduced on 12 modes (``reduction.reduce(modes, structure, damping)``) and the matrix model of its
    reduced matrices (reduce(modes, K), (M), (C) of its damping, Phi^T f of the unit tip force), under its impact, a
    function of time: the same generalized-alpha (rho_inf 0.5, 5 substeps) and Tsit5 at rtol 1e-10 give the same
    coordinates within 1e-11 of their largest (measured 1.05e-12 for both): the floor of the data, the matrices of the
    reduced model equal those reduced here to 1.3e-15 of their largest (sums in another order), times the condition
    number of K_r (1750)."""
    structure, modes, damping, reduced = example_03
    model = dj.model.MatrixModel(dj.reduction.reduce(modes, structure.stiffness()),
                                 dj.reduction.reduce(modes, structure.mass()),
                                 dj.reduction.reduce(modes, structure.damping(damping)),
                                 loads={"tip": dj.reduction.reduce(modes, structure.load({"tip.z": 1.0}))})
    times = jnp.linspace(0.0, DURATION, 101)
    gaps = []
    for scheme_settings in (settings(substeps=5), settings(scheme="Tsit5", rtol=1e-10, atol=1e-14)):
        run = dj.analysis.transient_analysis(reduced, None, {"time": times, "tip.z": impact}, settings=scheme_settings)
        mine = dj.analysis.transient_analysis(model, None, {"time": times, "tip.scale": impact},
                                              settings=scheme_settings)
        gaps.append(gap(mine.displacement, run.state.displacement[:, :12]))
    print("the reduced matrices of example 03:", gaps)
    assert max(gaps) < 1e-11


# ------------------------------------------------------------------------------------------- the derivatives
def last_mass(result):
    """The displacement of the last mass, observed (defined once: a function given to the analysis is static, a new
    one compiles again)."""
    return result.displacement[-1]


def rms(model, values, path, scheme_settings):
    """The root mean square of the displacement of the last mass over the path."""
    run = dj.analysis.transient_analysis(model, values, path, settings=scheme_settings, observe={"last": last_mass})
    return jnp.sqrt(jnp.mean(run.observed["last"] ** 2))


@pytest.mark.slow
def test_the_derivatives_and_a_batch():
    """``jax.grad`` of the rms of the last mass of the damped chain (generalized-alpha, 2 substeps) in the values of
    the sparse K along a direction (the spring of the last mass to its wall stiffened), in the scale of the shaker
    (given in values) and in an amplitude closed over by the function of the path (the dense chain), against central
    finite differences (steps 1e-4 of K, 1e-5 of the scales): within 1e-6 (measured 7.9e-9, the truncation of the
    differences, 9.7e-12 and 4.9e-12); ``jax.vmap`` over three scales equals the loop within 1e-12 (measured 4.2e-16);
    ``jax.jit`` and ``jax.eval_shape`` of the analysis of a model given as an argument, the ``repr`` of the model and
    of the result."""
    sparse, model = chain(True, sparse=True), chain(True)
    times = jnp.linspace(0.0, 0.2, 21)
    path = {"time": times, "shaker.scale": sine}
    alpha = settings(substeps=2)
    K, M, C = sparse.stiffness(), sparse.mass(), sparse.damping()
    last = (K.pattern.rows == N - 1) & (K.pattern.cols == N - 1)
    dK = jnp.where(jnp.asarray(last), STIFF, 0.0)          # the spring of the last mass to its wall

    def in_k(e):
        return rms(dj.model.MatrixModel(K.with_values(K.values + e * dK), M, C, loads={"shaker": np.eye(N)[-1]}),
                   None, path, alpha)

    def in_scale(s):
        return rms(model, {"shaker.scale": s}, {"time": times}, alpha)

    def in_amplitude(a):
        return rms(model, None, {"time": times, "shaker.scale": lambda t: a * jnp.sin(OMEGA * t)}, alpha)

    gaps = []
    for fn, at, h in ((in_k, 0.0, 1e-4), (in_scale, 2.0, 1e-5), (in_amplitude, 2.0, 1e-5)):
        exact = float(jax.grad(fn)(at))
        central = (float(fn(at + h)) - float(fn(at - h))) / (2 * h)
        gaps.append(abs(exact - central) / abs(central))
    print("the derivatives against finite differences:", gaps)
    assert max(gaps) < 1e-6
    scales = jnp.array([0.5, 1.0, 2.0])
    batch = jax.vmap(lambda s: dj.analysis.transient_analysis(model, {"shaker.scale": s}, {"time": times},
                                                              settings=alpha).displacement)(scales)
    loop = np.stack([dj.analysis.transient_analysis(model, {"shaker.scale": s}, {"time": times},
                                                    settings=alpha).displacement for s in scales])
    print("vmap against the loop:", gap(batch, loop))
    assert gap(batch, loop) < 1e-12

    def tip(model):
        return dj.analysis.transient_analysis(model, None, path, settings=alpha).displacement[:, -1]

    np.testing.assert_allclose(jax.jit(tip)(model), tip(model), rtol=1e-13, atol=1e-18)
    shape = jax.eval_shape(tip, model)
    assert shape.shape == (21,) and shape.dtype == jnp.float64
    assert repr(sparse) == "MatrixModel(8 dofs, sparse, 22 entries; K, M, C symmetric; loads ['shaker'])"
    assert repr(model) == "MatrixModel(8 dofs, dense; K, M, C symmetric; loads ['shaker'])"
    assert jax.jit(lambda m: m.load())(sparse).shape == (N,)
    assert "TransientResult" in repr(dj.analysis.transient_analysis(model, None, path))


# ------------------------------------------------------------------------------------------- the refusals
def test_the_refusals():
    """What a matrix model refuses, each with what to do: central differences, ``mass``, ``"jacobi"``, a backend on a
    dense model, a `doe.Select` in ``observe``, a value that is no scale of a load (the close names), a start of
    another shape; ``linearize``, ``reduction.reduce(basis, model)``, ``view.scene`` and ``harmonic_analysis``; at the
    build, an M that is not symmetric or not definite (dense: its Cholesky; sparse: a diagonal entry, or the pivots of
    SuperLU's symmetric mode when it is not diagonal), a mix of sparse and dense, a complex matrix, a load of another
    size, sparse values of several cases."""
    model = chain(True)
    path = {"time": jnp.linspace(0.0, 0.1, 3)}
    with raises(ValueError, "a MatrixModel takes generalized-alpha or a solver of Diffrax: central differences"):
        dj.analysis.transient_analysis(model, None, path, settings=settings(scheme="central-difference"))
    with raises(ValueError, "the mass of a MatrixModel is its M: mass='lumped'"):
        dj.analysis.transient_analysis(model, None, path, settings=settings(mass="lumped"))
    with raises(ValueError, "the step matrix of a MatrixModel is factorized: preconditioner='jacobi'"):
        dj.analysis.transient_analysis(model, None, path, settings=settings(preconditioner="jacobi"))
    with raises(ValueError, "a dense MatrixModel is factorized in JAX (LU): backend"):
        dj.analysis.transient_analysis(model, None, path, settings=settings(backend="superlu"))
    with raises(TypeError, "is a Select of dj.doe, which reads a nodal field of a mesh"):
        dj.analysis.transient_analysis(model, None, path, observe={"u": dj.doe.Select("displacement")})
    with raises(ValueError, "'shaker.scal' is no named value of this MatrixModel; close names: 'shaker.scale'"):
        dj.analysis.transient_analysis(model, {"shaker.scal": 1.0}, path)
    with raises(ValueError, "'shake.scale' is no named value of this MatrixModel; close names: 'shaker.scale'"):
        dj.analysis.transient_analysis(model, None, {**path, "shake.scale": lambda t: t})
    with raises(ValueError, "start['displacement'] is a vector [n] [8], got shape [3]"):
        dj.analysis.transient_analysis(model, None, path, {"displacement": np.zeros(3), "velocity": np.zeros(N)})
    with raises(ValueError, "static_analysis: a MatrixModel is solved by the factorization of K: preconditioner="):
        dj.analysis.static_analysis(model, preconditioner="jacobi")
    with raises(TypeError, "linearize: a model.MatrixModel is already linear: its K, M and C are model.stiffness()"):
        dj.analysis.linearize(model, dj.analysis.static_analysis(model))
    with raises(TypeError, "reduce: a model.MatrixModel is reduced by its matrices, a new MatrixModel"):
        dj.reduction.reduce(np.eye(N)[:, :2], model)
    with raises(TypeError, "scene: a model.MatrixModel has no mesh to draw"):
        dj.view.scene(model)
    with raises(TypeError, "harmonic_analysis: a model.MatrixModel is not taken"):
        dj.analysis.harmonic_analysis(model, None, {"frequency": jnp.array([1.0, 2.0])})
    K, M, C, f = chain_matrices(True)
    with raises(ValueError, "MatrixModel: M is not symmetric"):
        dj.model.MatrixModel(K, M + np.eye(N, k=1))
    with raises(ValueError, "MatrixModel: M is not positive definite (its Cholesky fails)"):
        dj.model.MatrixModel(K, M - np.diag(np.arange(N, dtype=float)))
    with raises(ValueError, "MatrixModel: M has a diagonal entry that is not positive"):
        dj.model.MatrixModel(sp.csr_matrix(K), sp.diags(np.r_[-1.0, np.ones(N - 1)]))
    with raises(TypeError, "MatrixModel: K, M and C are all sparse (linalg.SparseMatrix or scipy.sparse) or all dense"):
        dj.model.MatrixModel(sp.csr_matrix(K), M)
    with raises(ValueError, "MatrixModel: K is real"):
        dj.model.MatrixModel(K + 1j, M)
    with raises(ValueError, "MatrixModel: the load 'shaker' is a real vector [n] = [8]"):
        dj.model.MatrixModel(K, M, loads={"shaker": f[:3]})
    unsymmetric = dj.model.MatrixModel(K + np.eye(N, k=1), M)
    assert repr(unsymmetric) == "MatrixModel(8 dofs, dense; M symmetric positive definite; loads [])"
    indefinite = sp.csr_matrix(np.array([[1.0, 2.0], [2.0, 1.0]]))          # its diagonal positive, an eigenvalue -1
    with raises(ValueError, "MatrixModel: M is not positive definite (SuperLU's symmetric mode: 1 pivot <= 0)"):
        dj.model.MatrixModel(sp.eye(2, format="csr"), indefinite)
    sparse = chain(True, sparse=True)
    batched = sparse.stiffness().with_values(jnp.stack([sparse.stiffness().values] * 2))
    with raises(ValueError, "MatrixModel: K holds one case, its values [nnz], got shape [2, 22]"):
        dj.model.MatrixModel(batched, sparse.mass())


def test_a_transform_of_the_leaves_is_verified_again():
    """A ``jax.tree.map`` of the leaves keeps the facts of the build; the analyses verify the symmetry again on
    concrete values: K made unsymmetric gives partial pivoting (the facts of `_rechecked` say so), the static the same
    as `linalg.factorize` within 1e-14 (measured 0); M made unsymmetric is refused. A static of a ``jax.vmap`` over
    cases each on a load path is refused as a start, with the way."""
    model = chain(True, sparse=True)
    K = model.stiffness()
    last = jnp.asarray((K.pattern.rows == 0) & (K.pattern.cols == 1))
    changed = jax.tree.map(lambda a: a, model)
    changed = dj.model.MatrixModel.tree_unflatten(changed._facts, (K.with_values(K.values + 1e3 * last),
                                                                   model.mass(), model.damping(), changed._forms))
    assert changed._facts.symmetric and not changed._rechecked()._facts.symmetric
    static = dj.analysis.static_analysis(changed, {"shaker.scale": 2.0})
    expected = dj.linalg.factorize(changed.stiffness()).solve(2.0 * changed.load())
    assert gap(static.displacement, expected) < 1e-14
    M = model.mass()
    skewed = dj.model.MatrixModel.tree_unflatten(model._facts, (K, M.with_values(M.values + 1e-3 * last),
                                                                model.damping(), model._forms))
    with raises(ValueError, "MatrixModel: M is no longer symmetric"):
        dj.analysis.static_analysis(skewed)
    statics = jax.vmap(lambda s: dj.analysis.static_analysis(model, None, {"shaker.scale": s * jnp.ones(2)}))(
        jnp.array([1.0, 2.0]))
    with raises(ValueError, "this StaticResult holds cases of a jax.vmap (each on a load path)"):
        dj.analysis.transient_analysis(model, None, {"time": jnp.linspace(0.0, 0.1, 3)}, statics)
    assert dj.analysis._matrices._backend(model, None, "cpu") == dj.linalg.backends._default("cpu", N).name


# ------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_the_chain_on_the_gpu():
    """The damped dense chain under the sine shaker, generalized-alpha (rho_inf 0.5, 4 substeps) and Tsit5 at rtol
    1e-10, on the GPU (dense: in JAX) equal the CPU within 1e-12 (measured 7.9e-16 and 1.3e-15 on the V100S)."""
    from devices import run_on

    times = jnp.linspace(0.0, 0.3, 31)
    path = {"time": times, "shaker.scale": sine}

    def motion(model):
        return [dj.analysis.transient_analysis(model, None, path, settings=s).displacement
                for s in (settings(substeps=4), settings(scheme="Tsit5", rtol=1e-10, atol=1e-14))]

    cpu, gpu = run_on("cpu", motion, chain(True)), run_on("gpu", motion, chain(True))
    gaps = [gap(g, c) for g, c in zip(gpu.result, cpu.result)]
    print("the chain, GPU against CPU:", gaps)
    assert max(gaps) < 1e-12
