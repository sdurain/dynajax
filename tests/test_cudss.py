"""cuDSS on the GPU (``backend="cudss"``, decision ``docs/decisions/2026-11-29-gpu-direct-solver.md``) against SuperLU
on the CPU: the solves, the singularity, the static and transient analyses, the Lagrange multipliers, the memory.

Marked ``gpu`` (``tools/check.sh --gpu``), skipped where cuDSS is not installed (``"cudss"`` not in
`linalg.backend_names`). The times of the docstrings were measured on 28-29/11, the deviations on 30/11, on the
V100S (``nvidia-smi`` at 0 % before the runs; XLA's deterministic scatter-adds of the GPU mode of the tests make them
pessimistic), each first call (its compilation included) / second call.
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
import transient_contact_2d as tc
from box import box, rectangle
from devices import gpu_equals_cpu, run_on
from dyna_jax.linalg import STORE, _cudss, backends
from helpers import POLYMER, STEEL, clamped_beam, pressed_block, relative_error
from test_contact_linear_solve import posed
from test_sparse_solve import unsymmetric_matrix
from test_transient_contact import STEP, block, lumped

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif("cudss" not in dj.linalg.backend_names(), reason="cuDSS is not installed "
                                 "(pip install 'nvidia-cudss-cu12==1.*')")]
STATIC, TRANSIENT = "dyna_jax.analysis.static", "dyna_jax.analysis.transient"


@pytest.fixture(autouse=True)
def _release():
    yield
    STORE.clear()                     # the factors of the GPU freed after each test (the card is shared)


@pytest.fixture(scope="module")
def beam():
    with jax.default_device(jax.devices("cpu")[0]):
        return clamped_beam()[1]


def on_the_gpu(*arrays):
    gpu = jax.devices("gpu")[0]
    return [jax.device_put(a, gpu) for a in arrays]


def scaled(arrays):
    """Each array over its largest |value| (the deviations relative to the size of the field)."""
    return tuple(a / jnp.max(jnp.abs(a)) for a in arrays)


# ------------------------------------------------------------------------------------------------ 4. the solves
def test_dyna_jax_solver_leaves_the_default_of_the_gpu(beam, monkeypatch):
    """``DYNA_JAX_SOLVER`` chooses the solver of the host only (task E0, decision ``2026-12-02-pardiso-default.md``):
    set to ``"superlu"``, `linalg.factorize` of a matrix on the GPU takes cuDSS, the default of the GPU, and of the
    same matrix on the CPU SuperLU; unset, the CPU takes its default (SuperLU below `backends.SMALL` rows)."""
    K = beam.stiffness()
    monkeypatch.setenv("DYNA_JAX_SOLVER", "superlu")
    assert dj.linalg.factorize(jax.device_put(K, jax.devices("gpu")[0])).backend == "cudss"
    assert dj.linalg.factorize(jax.device_put(K, jax.devices("cpu")[0])).backend == "superlu"
    monkeypatch.delenv("DYNA_JAX_SOLVER")
    assert dj.linalg.factorize(jax.device_put(K, jax.devices("gpu")[0])).backend == "cudss"
    assert dj.linalg.factorize(jax.device_put(K, jax.devices("cpu")[0])).backend == backends._host_default(K.n).name


def test_the_solves_equal_superlu(beam):
    """``factorize(A, "cudss")`` on the GPU against SuperLU on the CPU: the unsymmetric matrix (LU of A^T, solved in
    transposed mode) and the stiffness of the cantilever (Cholesky), ``"N"`` (three columns and one) and ``"T"`` (the
    gradient in b), to 1e-12 of the largest component (measured 6.3e-16 for the unsymmetric matrix, 5.3e-14 for the
    stiffness); the results on the GPU; ``backend=None`` takes cuDSS on the GPU, also under ``jax.jit`` with arrays
    committed to the CPU (the default device decides): refused when it runs, with what to give."""
    rng = np.random.default_rng(0)
    gpu = jax.devices("gpu")[0]
    for A in (unsymmetric_matrix(), beam.stiffness()):
        b, w = rng.standard_normal((A.n, 3)), rng.standard_normal(A.n)
        expected = dj.linalg.factorize(A, "superlu").solve(jnp.asarray(b))
        transposed = jax.grad(lambda rhs: jnp.asarray(w) @ dj.linalg.factorize(A, "superlu").solve(rhs))(
            jnp.asarray(b[:, 0]))
        with jax.default_device(gpu):
            Ag, bg, wg = on_the_gpu(A, jnp.asarray(b), jnp.asarray(w))
            fac = dj.linalg.factorize(Ag, "cudss")
            x, x1 = fac.solve(bg), fac.solve(bg[:, 0])
            g = jax.grad(lambda rhs: wg @ fac.solve(rhs))(bg[:, 0])
            assert dj.linalg.factorize(Ag).backend == "cudss"
        for got, want in ((x, expected), (x1, expected[:, 0]), (g, transposed)):
            assert {d.platform for d in got.devices()} == {"gpu"}
            assert relative_error(got, want) < 1e-12, relative_error(got, want)
    # under jax.jit the default device decides (tracers carry none): arrays committed to the CPU reach cuDSS there
    cpu = jax.devices("cpu")[0]
    K = jax.device_put(beam.stiffness(), cpu)
    f = jax.device_put(jnp.ones(K.n), cpu)
    with jax.default_device(gpu), pytest.raises(Exception, match="traced for the GPU.*give backend='superlu'"):
        np.asarray(jax.jit(lambda K, f: dj.linalg.factorize(K).solve(f))(K, f))


def test_a_singular_matrix_is_refused(monkeypatch):
    """The stiffness of a free block (``box(2, 1, 1)``, no support): cuDSS factorizes it with pivots of round-off size
    (pivot ratio 1e-13, 6 pivots perturbed), the probes of the equilibrated matrix (PARDISO's rule) find the error
    (0.88): `SingularMatrixError`'s message at the reading of the result. Its values with a NaN: refused as by SuperLU.
    The pivot ratio of a Cholesky is that of its pivots, the square of that of the diagonal of L that cuDSS gives
    (diag(1, 1e-8, 1): 1e-8). Without the checks (``CuDSS(check_singular=False)``) the free block is factorized (the
    symmetric indefinite factorization, pivots perturbed) and its pattern is not marked indefinite: its next
    factorizations still start with Cholesky (a singular matrix, not an indefinite one)."""
    setup = dj.model.Setup(box(2, 1, 1))
    setup.material("steel", **STEEL)
    K = setup.build().stiffness()
    with jax.default_device(jax.devices("gpu")[0]):
        K, = on_the_gpu(K)
        with pytest.raises(Exception, match="matrix singular up to round-off"):
            np.asarray(dj.linalg.factorize(K, "cudss").solve(jnp.ones(K.n)))
        with pytest.raises(Exception, match="the matrix has non-finite values"):
            np.asarray(dj.linalg.factorize(K.with_values(K.values.at[0].set(jnp.nan)), "cudss").solve(jnp.ones(K.n)))
        pattern, slots = dj.linalg.SparsePattern.from_coordinates(np.arange(3), np.arange(3), 3)
        values = np.zeros(3)
        values[slots] = [1.0, 1e-8, 1.0]
        D, = on_the_gpu(dj.linalg.SparseMatrix(jnp.asarray(values), pattern))
        factors = STORE.get(int(dj.linalg.factorize(D, "cudss").handle))
        unchecked = backends.CuDSS(check_singular=False)
        unchecked.name = "cudss_unchecked"
        monkeypatch.setitem(backends._BACKENDS, unchecked.name, unchecked)
        made = STORE.get(int(dj.linalg.factorize(K, unchecked.name).handle))
    assert factors.mtype == _cudss.CUDSS_MTYPE_SPD
    assert factors.pivot_ratio(None) == pytest.approx(1e-8, rel=1e-12)
    assert made.mtype == _cudss.CUDSS_MTYPE_SYMMETRIC and made.perturbed() > 0 and not made.pattern.indefinite


def test_symmetric_indefinite_matrices_take_the_symmetric_factorization(beam):
    """Symmetric values that are not positive definite: the saddle point [[K, B^T], [B, 0]] of the cantilever with
    two dofs held by multipliers (a zero diagonal block) fails the Cholesky or has its pivots perturbed, and is
    factorized by the symmetric indefinite type; its pattern remembers it, and its next factorization starts there
    (one factorization, not two). K - sigma M with sigma between the 3rd and 4th eigenvalues (three negative
    pivots): either type, solved as SuperLU on the CPU solves them, to 1e-10 of the largest component."""
    import scipy.linalg as sla
    import scipy.sparse as sp

    K, M = beam.stiffness().to_scipy(), beam.mass().to_scipy()
    held = sp.csr_matrix((np.ones(2), ([0, 1], [3, 7])), shape=(2, K.shape[0]))
    saddle = sp.bmat([[K, held.T], [held, None]]).tocoo()
    sigma = float(np.mean(sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)[2:4]))
    shifted = (K - sigma * M).tocoo()
    rng = np.random.default_rng(1)
    for A, types in ((saddle, (_cudss.CUDSS_MTYPE_SYMMETRIC,)),
                     (shifted, (_cudss.CUDSS_MTYPE_SPD, _cudss.CUDSS_MTYPE_SYMMETRIC))):
        pattern, slots = dj.linalg.SparsePattern.from_coordinates(A.row, A.col, A.shape[0])
        values = np.zeros(pattern.nnz)
        np.add.at(values, slots, A.data)
        S, b = dj.linalg.SparseMatrix(jnp.asarray(values), pattern), rng.standard_normal(A.shape[0])
        expected = np.asarray(dj.linalg.factorize(S, "superlu").solve(jnp.asarray(b)))
        with jax.default_device(jax.devices("gpu")[0]):
            Sg, bg = on_the_gpu(S, jnp.asarray(b))
            for scale in (1.0, 2.0):                      # the second factorization of the pattern
                factors = dj.linalg.factorize(Sg.with_values(scale * Sg.values), "cudss")
                x = factors.solve(bg)
                assert relative_error(scale * x, expected) < 1e-10, relative_error(scale * x, expected)
                assert STORE.get(int(factors.handle)).mtype in types
        # the pattern starts with the symmetric indefinite type once a Cholesky of it failed
        assert _cudss._device_pattern(pattern.csc).indefinite == \
            (STORE.get(int(factors.handle)).mtype == _cudss.CUDSS_MTYPE_SYMMETRIC)


# ------------------------------------------------------------------------------------------------ 6. the static
def test_the_static_analysis_equals_superlu_on_the_cpu(caplog, beam):
    """``static_analysis(preconditioner="factorization")`` of the cantilever: cuDSS on the GPU (the default backend
    there), SuperLU on the CPU; the displacement (1.5e-14 of its largest value) and the gradient in ``"steel.E"``
    (4.7e-13) equal to 1e-10, two Newton steps on each; ``jax.vmap`` over three E equals the loop to 1e-10 (1.3e-13);
    the INFO message of the GPU names cuDSS and ends with ", on gpu" (the factorization on the device); ``"auto"`` keeps
    Jacobi on the GPU (decision ``2026-11-29-gpu-direct-solver.md``); a structure committed to the GPU under a default
    device of the CPU runs on the GPU by cuDSS (the platform of its arrays, not refused from the tracers of its jit; the
    same displacement to 1e-10, 4.6e-14)."""
    def static(E):
        result = dj.analysis.static_analysis(beam, {"steel.E": E}, preconditioner="factorization")
        return result.displacement, result.iterations

    def gradient(E):
        tip = lambda E: dj.analysis.static_analysis(beam, {"steel.E": E}, preconditioner="factorization") \
            .displacement[:, 2].min()
        return jax.grad(tip)(E)

    E = jnp.asarray(STEEL["E"])
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        times = gpu_equals_cpu(lambda E: scaled(static(E)[:1]), E, rtol=0.0, atol=1e-10)
    infos = [r.getMessage() for r in caplog.records if r.name == STATIC and r.levelno == logging.INFO]
    assert any("factorization (cudss, default)" in m and m.endswith("50 steps, on gpu") for m in infos), infos
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax"):          # "auto" on the GPU: Jacobi, also with cuDSS
        run_on("gpu", lambda: dj.analysis.static_analysis(beam).displacement)
    infos = [r.getMessage() for r in caplog.records if r.name == STATIC and r.levelno == logging.INFO]
    assert infos and all("preconditioned by jacobi," in m and m.endswith("on gpu") for m in infos), infos
    gpu_equals_cpu(gradient, E, rtol=1e-10)
    assert int(run_on("gpu", lambda E: static(E)[1], E).result) == 2
    Es = jnp.asarray([0.5, 1.0, 2.0]) * STEEL["E"]
    batch = run_on("gpu", jax.vmap(lambda E: static(E)[0]), Es).result
    loop = [run_on("gpu", lambda E: static(E)[0], E).result for E in Es]
    assert max(relative_error(b, l) for b, l in zip(batch, loop)) < 1e-10
    assert times["gpu"].warm_s > 0
    # the arrays committed to the GPU decide, also under a default device of the CPU: the jitted analysis does not
    # refuse its backend from its tracers (whose platform would be the default device's)
    gpu = jax.devices("gpu")[0]
    committed = jax.tree.map(lambda x: jax.device_put(x, gpu) if isinstance(x, jax.Array) else x, beam)
    with jax.default_device(jax.devices("cpu")[0]):
        u = dj.analysis.static_analysis(committed, preconditioner="factorization").displacement
    assert {d.platform for d in u.devices()} == {"gpu"}
    assert relative_error(u, loop[1]) < 1e-10


# --------------------------------------------------------------------------------------------- 7. the transient
def _heavy_block(method):
    """The block 8 x 4 quad4 pressed on the rigid line y = 0 by 1e-3, with a density (that of `test_devices.py`)."""
    setup = dj.model.Setup(rectangle(8, 4, 1.0, 0.5))
    setup.material("polymer", **POLYMER, rho=1e-3)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", method=method)
    return setup.build()


def test_the_transient_analysis_equals_superlu_on_the_cpu(caplog, beam):
    """Generalized-alpha, 20 steps of the cantilever under its tip load (``preconditioner="factorization"``: cuDSS on
    the GPU, SuperLU on the CPU; one factorization of the step matrix each), equal to 1e-10 (the displacement 4.1e-15 of
    its largest value, the reactions 6.6e-14); two steps of the heavy block pressed by a penalty contact (Woodbury on
    its contact dofs: the solves of several columns) equal to 1e-9 (8.9e-16, 3.3e-15, 1.4e-15); ``backend="cudss"``
    given on the GPU is that default (the same result to 1e-12, measured 2.5e-13); ``"auto"`` keeps Jacobi on the
    GPU."""
    settings = dj.analysis.transient_settings(preconditioner="factorization")
    t = {"time": jnp.linspace(0.0, 20 * 2e-5, 21)}
    def bent():
        result = dj.analysis.transient_analysis(beam, None, t, settings=settings)
        return scaled((result.displacement, result.reactions))

    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        gpu_equals_cpu(bent, rtol=0.0, atol=1e-10)
    infos = [r.getMessage() for r in caplog.records if r.name == TRANSIENT and r.levelno == logging.INFO]
    assert any("factorization (cudss, default)" in m and m.endswith("on gpu") for m in infos), infos
    heavy = _heavy_block("penalty")
    path = {"time": np.array([0.0, 1e-4, 2e-4]), "press.y": np.array([-1e-3, -1.25e-3, -1.5e-3])}

    def moved():
        start = dj.analysis.static_analysis(heavy, preconditioner="factorization")
        result = dj.analysis.transient_analysis(heavy, None, path, start, settings=settings)
        return scaled((result.displacement, result.reactions, result.contact.force))

    gpu_equals_cpu(moved, rtol=0.0, atol=1e-9)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax"):          # "auto" on the GPU: Jacobi, also with cuDSS
        run_on("gpu", lambda: dj.analysis.transient_analysis(beam, None, t).displacement)
    infos = [r.getMessage() for r in caplog.records if r.name == TRANSIENT and r.levelno == logging.INFO]
    assert all("the step by conjugate gradient (jacobi)" in m and m.endswith("on gpu") for m in infos) and infos, infos
    given = dj.analysis.transient_settings(preconditioner="factorization", backend="cudss")
    explicit = run_on("gpu", lambda: dj.analysis.transient_analysis(beam, None, t, settings=given).displacement)
    default = run_on("gpu", lambda: dj.analysis.transient_analysis(beam, None, t, settings=settings).displacement)
    # the first factorization of a pattern orders it, the next ones reuse that ordering: equal to round-off
    assert relative_error(explicit.result, default.result) < 1e-12


def test_woodbury_with_friction_on_cudss_equals_the_cpu(caplog):
    """The incline of task T01.7 at mu 0.3 (`test_contact_linear_solve.py`), 20 steps of the oracle's block, with
    ``preconditioner="factorization"``: on the GPU Woodbury's exact solves on its 42 contact dofs with the columns
    Z = S^-1 E solved by cuDSS on the card (the factors of the step matrix kept there), on the CPU by SuperLU; the
    displacements equal to 1e-8 of their largest value (the tolerance of the Newton; measured 5.2e-13), the
    INFO message of the GPU names cuDSS and Woodbury."""
    t = jnp.linspace(0.0, 20 * STEP, 21)
    values = {**tc.tilted(), "touch.friction": 0.3}
    structure, start = block(), posed()
    settings = lumped(preconditioner="factorization")

    def run():
        return dj.analysis.transient_analysis(structure, values, {"time": t}, start, settings=settings).displacement

    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        cpu, gpu = run_on("cpu", run), run_on("gpu", run)
    scale = float(jnp.max(jnp.abs(cpu.result)))
    np.testing.assert_allclose(np.asarray(gpu.result), np.asarray(cpu.result), rtol=0, atol=1e-8 * scale)
    infos = [r.getMessage() for r in caplog.records if r.name == TRANSIENT and r.levelno == logging.INFO]
    assert any("factorization (cudss, default)" in m and "Woodbury" in m and m.endswith("on gpu") for m in infos), infos


# ----------------------------------------------------------------------------------------------- 8. Lagrange
def test_lagrange_multipliers_with_cudss_equal_the_cpu(caplog):
    """The block pressed by Lagrange multipliers with friction (mu = 10: stuck), ``backend="cudss"`` given on the GPU
    (the bordered system, unsymmetric, factorized by LU on the card at every Newton step), against SuperLU on the CPU:
    the displacements, reactions and contact forces to 1e-9 (measured 2.2e-16, 1.1e-15, 7.8e-16 of their largest value),
    the gradient of the vertical reaction of the top in E (the transposed solves of the general matrix, its reverse
    mode) to 1e-8 (0 measured); no WARNING of the host with cuDSS."""
    mesh, structure, _ = pressed_block("quad4", 10.0, method="lagrange")
    top = mesh.node_sets["y1"]

    def solve(backend):
        result = dj.analysis.static_analysis(structure, backend=backend)
        return scaled((result.displacement, result.reactions, result.contact.force))

    def gradient(backend):
        load = lambda E: -jnp.sum(dj.analysis.static_analysis(structure, {"polymer.E": E}, backend=backend)
                                  .reactions[top, 1])
        return jax.grad(load)(jnp.asarray(POLYMER["E"]))

    expected = run_on("cpu", solve, None).result
    expected_gradient = run_on("cpu", gradient, None).result
    with caplog.at_level(logging.WARNING, logger="dyna_jax"):
        got = run_on("gpu", solve, "cudss").result
        got_gradient = run_on("gpu", gradient, "cudss").result
    assert not caplog.records
    for a, b in zip(got, expected):
        assert {d.platform for d in a.devices()} == {"gpu"}
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(got_gradient), np.asarray(expected_gradient), rtol=1e-8)


# ------------------------------------------------------------------------------------------------ 9. the memory
def test_factors_beyond_the_budget_are_refused(beam):
    """``STORE.configure(max_device_bytes=128 KiB)``: the factors of the cantilever (0.3 MiB on the GPU, 1.1 MiB at the
    first analysis of its pattern: the estimate of cuDSS after its analysis, plus the copy of the values; measured on a
    hex8 block of 105,840 dofs, the estimate within 5 % of what the GPU loses) are refused before the factorization,
    with what they need and what to do; with a budget of 1.5 times one factorization, ``jax.vmap`` over two moduli
    is refused (the batch never evicts its own factorizations) and leaves nothing on the card; so is a batch beyond
    ``STORE.max_count``, before any factorization."""
    old, count = STORE.max_device_bytes, STORE.max_count
    try:
        STORE.configure(max_device_bytes=2**17)
        with jax.default_device(jax.devices("gpu")[0]):
            K, = on_the_gpu(beam.stiffness())
            with pytest.raises(Exception, match=r"cuDSS: the factors need \d+\.\d MiB on the GPU, beyond the budget "
                                                r"STORE.max_device_bytes = 0.1 MiB: raise it .*or take "
                                                r"preconditioner='jacobi', a host backend"):
                np.asarray(dj.linalg.factorize(K, "cudss").solve(jnp.ones(K.n)))
            STORE.configure(max_device_bytes=old)
            jax.block_until_ready(dj.linalg.factorize(K, "cudss").handle)
            one = STORE.device_nbytes()
            STORE.clear()
            STORE.configure(max_device_bytes=int(1.5 * one))
            two = jnp.stack([K.values, 2.0 * K.values])
            with pytest.raises(Exception, match=r"cuDSS: the 2 factorizations of one batch \(jax.vmap\) need "
                                                r"\d+\.\d MiB on the GPU together, beyond the budget"):
                np.asarray(jax.vmap(lambda v: dj.linalg.factorize(K.with_values(v), "cudss").solve(jnp.ones(K.n)))(
                    two))
            assert len(STORE) == 0
            STORE.configure(max_device_bytes=old, max_count=1)
            with pytest.raises(Exception, match=r"cuDSS: a batch \(jax.vmap\) of 2 factorizations, beyond "
                                                r"STORE.max_count = 1 \(the store would evict its first ones\)"):
                np.asarray(jax.vmap(lambda v: dj.linalg.factorize(K.with_values(v), "cudss").solve(jnp.ones(K.n)))(
                    two))
            assert len(STORE) == 0
    finally:
        STORE.configure(max_device_bytes=old, max_count=count)


def test_an_allocation_that_fails_evicts_the_older_factors_once(beam, monkeypatch):
    """An allocation of cuDSS that fails (its workspace beyond what the card has free, JAX's pool or other users holding
    the rest; simulated: the status ``CUDSS_STATUS_ALLOC_FAILED`` of the analysis) evicts the older factorizations of
    the card and tries once more: made then, its solve equal to that of before to 1e-12 of the largest value (the older
    one's solves raise `FactorizationEvictedError`); failing again, MemoryError with what to take; with nothing to
    evict, at once."""
    factor = _cudss.CuDSSFactorization.factor
    failures = [0]

    def failing(self, source, stream):
        if failures[0]:
            failures[0] -= 1
            raise _cudss.CuDSSError("cuDSS: the analysis (cudssExecute ANALYSIS) failed (CUDSS_STATUS_ALLOC_FAILED)")
        return factor(self, source, stream)

    monkeypatch.setattr(_cudss.CuDSSFactorization, "factor", failing)
    refused = (r"cuDSS: the GPU has no memory left for the spd factorization of 216 unknowns \(cuDSS: the analysis "
               r"\(cudssExecute ANALYSIS\) failed \(CUDSS_STATUS_ALLOC_FAILED\); .* free{}; JAX takes 75 % of the card "
               r"unless XLA_PYTHON_CLIENT_PREALLOCATE=false\): take preconditioner='jacobi', a host backend")
    with jax.default_device(jax.devices("gpu")[0]):
        K, = on_the_gpu(beam.stiffness())
        b = jnp.ones(K.n)
        older = dj.linalg.factorize(K, "cudss")
        expected = np.asarray(older.solve(b))
        failures[0] = 1
        twice = dj.linalg.factorize(K.with_values(2.0 * K.values), "cudss")
        assert relative_error(2.0 * np.asarray(twice.solve(b)), expected) < 1e-12      # of the largest value
        assert failures[0] == 0 and len(STORE) == 1
        with pytest.raises(Exception, match="evicted"):
            np.asarray(older.solve(b))
        failures[0] = 2
        with pytest.raises(Exception, match=refused.format(", after the eviction of the older factors")):
            np.asarray(dj.linalg.factorize(K.with_values(3.0 * K.values), "cudss").solve(b))
        assert failures[0] == 0 and len(STORE) == 0
        failures[0] = 1
        with pytest.raises(Exception, match=refused.format("")):
            np.asarray(dj.linalg.factorize(K, "cudss").solve(b))
        assert failures[0] == 0 and len(STORE) == 0


def test_an_allocation_that_fails_in_the_factorization_evicts_the_oldest_only(beam, monkeypatch):
    """The same failure at the numerical factorization (simulated), the estimate of cuDSS then known and the card with
    room: the least recently used factorization of the card is evicted (the peak over `_cudss.FREE_SHARE` minus the
    free memory, at least one), not the others, and the factorization is made at the second try."""
    numeric = _cudss.CuDSSFactorization.numeric
    failures = [0]

    def failing(self, stream):
        if failures[0]:
            failures[0] -= 1
            raise _cudss.CuDSSError("cuDSS: the factorization (cudssExecute FACTORIZATION) failed "
                                    "(CUDSS_STATUS_ALLOC_FAILED)")
        return numeric(self, stream)

    monkeypatch.setattr(_cudss.CuDSSFactorization, "numeric", failing)
    with jax.default_device(jax.devices("gpu")[0]):
        K, = on_the_gpu(beam.stiffness())
        b = jnp.ones(K.n)
        first = dj.linalg.factorize(K, "cudss")
        second = dj.linalg.factorize(K.with_values(2.0 * K.values), "cudss")
        expected = np.asarray(second.solve(b))
        failures[0] = 1
        third = dj.linalg.factorize(K.with_values(3.0 * K.values), "cudss")
        assert relative_error(1.5 * np.asarray(third.solve(b)), expected) < 1e-12      # of the largest value
        assert failures[0] == 0 and len(STORE) == 2
        assert relative_error(np.asarray(second.solve(b)), expected) < 1e-12           # kept
        with pytest.raises(Exception, match="evicted"):
            np.asarray(first.solve(b))
