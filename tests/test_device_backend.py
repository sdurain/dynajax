"""The protocol of the backends of the device (decision ``docs/decisions/2026-11-29-gpu-direct-solver.md``), on the CPU.

A backend of trial, written here and not in the library, does what cuDSS does on the GPU with the arrays of the CPU:
``where = "device"``, ``factorize_device`` and ``solve_device`` by `jax.experimental.buffer_callback` (its buffers
are the arrays of the computation), the factors a dense LU of SciPy kept in `linalg.STORE` with a ``device_nbytes``
and a ``release``. It checks the way of `linalg.factorize` and of `Factorization.solve`, the derivatives, `jax.vmap`,
the budget of the device in the store, the paths of the analyses on a GPU (simulated: `_devices.platform` replaced)
and the refusals, without a GPU. cuDSS itself is checked on the GPU by `test_cudss.py`.
"""
import inspect
import logging
import re
import subprocess
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
from jax.experimental.buffer_callback import buffer_callback

import dyna_jax as dj
from dyna_jax.linalg import STORE, FactorizationEvictedError, _devices, backends
from dyna_jax.linalg.factorization import _solve_host, _symmetric
from helpers import clamped_beam, directional_fd, pressed_block, relative_error
from test_sparse_solve import unsymmetric_matrix

#: the protocol is checked with the buffers of the CPU: on the CPU also in the GPU mode of the tests
pytestmark = pytest.mark.usefixtures("on_the_cpu")


class _DenseFactors:
    """The factors of the backend of trial: a dense LU, its "device" bytes those of the LU, ``release`` recorded."""

    def __init__(self, A: np.ndarray, symmetric: bool, released: list):
        self.lu = sla.lu_factor(A)
        self.symmetric = symmetric
        self.nbytes = 0
        self.device_nbytes = A.nbytes
        self._released = released

    def solve(self, b, trans="N"):
        return sla.lu_solve(self.lu, b, trans=0 if trans == "N" else 1)

    def release(self):
        self._released.append(self)


class Trial:
    """A backend of the device on the CPU (``platforms``: ("cpu",) by default): the factorizations and the solves
    in buffer callbacks on the arrays of the computation; ``calls`` records the cases of each factorization call."""

    where = "device"

    def __init__(self, name="trial", platforms=("cpu",)):
        self.name, self.platforms = name, platforms
        self.calls, self.released = [], []
        self._solves = {trans: (lambda ctx, out, handles, b, trans=trans: self._solve_callback(trans, out, handles, b))
                        for trans in ("N", "T")}

    def _factorize_callback(self, csc, ctx, out, values, symmetric):
        v = np.asarray(values).reshape(-1, csc.nnz)
        flags = np.broadcast_to(np.asarray(symmetric), tuple(out.shape)).reshape(-1)
        self.calls.append(len(flags))
        handles = [STORE.put(_DenseFactors(csc.matrix(v[i if len(v) > 1 else 0]).toarray(), bool(flags[i]),
                                           self.released)) for i in range(len(flags))]
        np.asarray(out)[...] = np.asarray(handles, np.int64).reshape(tuple(out.shape))

    def _solve_callback(self, trans, out, handles, b):
        np.asarray(out)[...] = _solve_host(trans, np.asarray(handles), np.asarray(b))

    def factorize_device(self, csc, values, symmetric):
        callback = csc.derived(("trial", id(self)), lambda csc: partial(self._factorize_callback, csc))
        return buffer_callback(callback, jax.ShapeDtypeStruct(values.shape[:-1], jnp.int64),
                               vmap_method="expand_dims")(values, symmetric)

    def solve_device(self, handles, b, trans):
        return buffer_callback(self._solves[trans], jax.ShapeDtypeStruct(b.shape, b.dtype),
                               vmap_method="expand_dims")(handles, b)


@pytest.fixture
def trial(monkeypatch):
    backend = Trial()
    monkeypatch.setitem(backends._BACKENDS, backend.name, backend)
    yield backend
    STORE.clear()


@pytest.fixture(scope="module")
def beam():
    _, structure = clamped_beam()
    return structure


# ---------------------------------------------------------------------------------------- 1. the way of the device
def test_factorize_takes_the_way_of_the_device(trial):
    """``factorize(A, "trial")``: a `Factorization` named after its backend, its factors those of the backend in the
    store; the solves of one and three columns, ``"N"`` and ``"T"`` (the gradient in b: A^-T w), under ``jax.jit``
    too, against ``np.linalg.solve`` to 1e-12 (measured 0 to 3e-16); the symmetry decided in JAX: False for the
    unsymmetric matrix, True for the stiffness of the cantilever (measured asymmetry 6e-17 of its scale, tolerance
    `factorization.SYMMETRY_TOL` = 1e-12), False for an unsymmetric block of order 1 beside rows of 1e13 (row by row,
    not against the largest row)."""
    A = unsymmetric_matrix()
    Ad = np.asarray(A.todense())
    rng = np.random.default_rng(0)
    b, w = rng.standard_normal((A.n, 3)), rng.standard_normal(A.n)
    fac = dj.linalg.factorize(A, "trial")
    assert fac.backend == "trial" and jax.tree_util.tree_structure(fac) != jax.tree_util.tree_structure(
        dj.linalg.factorize(A))                                     # the backend is static data of the pytree
    assert isinstance(STORE.get(int(fac.handle)), _DenseFactors) and not STORE.get(int(fac.handle)).symmetric
    assert relative_error(fac.solve(jnp.asarray(b)), np.linalg.solve(Ad, b)) < 1e-12
    assert relative_error(fac.solve(jnp.asarray(b[:, 0])), np.linalg.solve(Ad, b[:, 0])) < 1e-12
    gradient = jax.grad(lambda rhs: jnp.asarray(w) @ fac.solve(rhs))(jnp.asarray(b[:, 0]))
    assert relative_error(gradient, np.linalg.solve(Ad.T, w)) < 1e-12
    jitted = jax.jit(lambda A, rhs: dj.linalg.factorize(A, "trial").solve(rhs))(A, jnp.asarray(b[:, 1]))
    assert relative_error(jitted, np.linalg.solve(Ad, b[:, 1])) < 1e-12
    K = clamped_beam()[1].stiffness()
    assert bool(_symmetric(K, K.values)) and not bool(_symmetric(A, A.values))
    rows, cols = np.array([0, 1, 1, 2, 2, 3]), np.array([0, 1, 2, 1, 2, 3])
    pattern, slots = dj.linalg.SparsePattern.from_coordinates(rows, cols, 4)
    values = np.zeros(pattern.nnz)
    values[slots] = [1e13, 2.0, 1.0, 0.5, 2.0, 1e13]            # [[2, 1], [0.5, 2]] beside rows of 1e13
    assert not bool(_symmetric(dj.linalg.SparseMatrix(jnp.asarray(values), pattern), jnp.asarray(values)))
    assert STORE.get(int(dj.linalg.factorize(K, "trial").handle)).symmetric


def test_the_derivatives_go_through_the_linear_equation(trial):
    """The gradient of ``(w . A^-1 b)^2`` in the values of A and in b equals central differences to 1e-7 (measured
    4e-10), ``jvp`` equals it to 1e-12 (3e-16), and the Hessian-vector product equals the differences of the gradient
    to 1e-6 (7e-10): the backend of the device is never differentiated (``custom_linear_solve``, its transposed
    solves)."""
    A = unsymmetric_matrix()
    rng = np.random.default_rng(2)
    b, w = jnp.asarray(rng.standard_normal(A.n)), jnp.asarray(rng.standard_normal(A.n))

    def loss(args):
        values, rhs = args
        return jnp.dot(w, dj.linalg.factorize(A.with_values(values), "trial").solve(rhs)) ** 2

    args = (A.values, b)
    direction = (jnp.asarray(rng.standard_normal(A.nnz)), jnp.asarray(rng.standard_normal(A.n)))
    gradient = jax.grad(loss)(args)
    exact = sum(float(jnp.vdot(g, d)) for g, d in zip(gradient, direction))
    assert abs(exact - directional_fd(loss, args, direction, 1e-6)) < 1e-7 * abs(exact)
    tangent = float(jax.jvp(loss, (args,), (direction,))[1])
    assert abs(tangent - exact) < 1e-12 * abs(exact)
    cube = lambda values: jnp.sum(dj.linalg.factorize(A.with_values(values), "trial").solve(b) ** 3)
    v = direction[0]
    hvp = jax.jvp(jax.grad(cube), (A.values,), (v,))[1]
    assert relative_error(hvp, directional_fd(jax.grad(cube), A.values, v, 1e-6)) < 1e-6


def test_vmap_factorizes_the_batch_in_one_call(trial):
    """``jax.vmap`` over three matrices: one call of the backend for the three factorizations (``expand_dims``), the
    solves equal to the loop to 1e-12 (measured 0)."""
    A = unsymmetric_matrix()
    b = jnp.ones(A.n)
    values = jnp.stack([A.values, 2.0 * A.values, A.values + 0.5])
    batch = jax.vmap(lambda v: dj.linalg.factorize(A.with_values(v), "trial").solve(b))(values)
    assert trial.calls == [3]
    loop = [dj.linalg.factorize(A.with_values(v), "trial").solve(b) for v in values]
    np.testing.assert_allclose(np.asarray(batch), np.asarray(loop), rtol=1e-12, atol=0.0)


def test_the_budget_of_the_device(trial):
    """`STORE.device_nbytes` counts the factors of the device; ``STORE.configure(max_device_bytes=)`` evicts the oldest
    beyond it, releases them (their memory freed), and a solve with one of them raises `FactorizationEvictedError`;
    `STORE.reserve_device` makes room before a factorization, but never by the handles it is told to keep (False
    then: they do not fit); beyond the budget of the device alone, the store evicts only factorizations of the device
    (an older one of the host stays); `STORE._discard` releases given handles; `STORE.clear` releases all. The cases of
    one batch (``STORE.put(..., keep=)``, cuDSS's callback) are kept beside the newest beyond the budget of the host,
    the others evicted, until a later put."""
    A = unsymmetric_matrix()
    size = A.n * A.n * 8
    STORE.clear()
    first = dj.linalg.factorize(A, "trial")
    second = dj.linalg.factorize(A.with_values(2.0 * A.values), "trial")
    jax.block_until_ready(second.handle)
    assert STORE.device_nbytes() == 2 * size and STORE.nbytes() == 0
    old = STORE.max_device_bytes
    try:
        STORE.configure(max_device_bytes=int(1.5 * size))
        assert len(STORE) == 1 and len(trial.released) == 1 and STORE.device_nbytes() == size
        with pytest.raises(FactorizationEvictedError, match="max_device_bytes"):
            STORE.get(int(first.handle))
        with pytest.raises(Exception, match="evicted"):
            np.asarray(first.solve(jnp.ones(A.n)))
        np.asarray(second.solve(jnp.ones(A.n)))
        assert not STORE.reserve_device(size, keep=[second.handle])     # kept: no room, nothing evicted
        assert len(STORE) == 1 and len(trial.released) == 1
        assert STORE.reserve_device(size)                   # the newest goes too: room for one more
        assert len(STORE) == 0 and len(trial.released) == 2
    finally:
        STORE.configure(max_device_bytes=old)
    kept = dj.linalg.factorize(A, "trial")
    jax.block_until_ready(dj.linalg.factorize(A, "trial").handle)
    STORE._discard([kept.handle, 10**9])                    # a handle no longer stored is skipped
    assert len(STORE) == 1 and len(trial.released) == 3
    STORE.clear()
    assert len(STORE) == 0 and len(trial.released) == 4
    assert STORE.max_device_bytes == 4 * 2**30                       # the default: 4 GiB of the shared card
    host = dj.linalg.factorize(A, "superlu")
    jax.block_until_ready(host.handle)
    for scale in (1.0, 2.0):
        jax.block_until_ready(dj.linalg.factorize(A.with_values(scale * A.values), "trial").handle)
    try:
        STORE.configure(max_device_bytes=int(1.5 * size))           # one factorization of the device too many
        assert len(STORE) == 2 and STORE.device_nbytes() == size and len(trial.released) == 5
        np.asarray(host.solve(jnp.ones(A.n)))                       # the oldest, of the host, kept
    finally:
        STORE.configure(max_device_bytes=old)
    STORE.clear()

    class Host:                                                     # 100 bytes on the host, none on the device
        nbytes = 100

    budget = STORE.max_bytes
    try:
        STORE.configure(max_bytes=250)
        older = STORE.put(Host())
        first = STORE.put(Host())
        second = STORE.put(Host(), keep=[first])                    # the same batch: three, 300 bytes
        assert len(STORE) == 2 and STORE.nbytes() == 200            # the older one evicted, not the first
        with pytest.raises(FactorizationEvictedError):
            STORE.get(older)
        third = STORE.put(Host(), keep=[first, second])             # beyond the budget: the batch kept
        assert len(STORE) == 3 and STORE.nbytes() == 300
        STORE.put(Host())                                           # a later put: within the budget again
        assert len(STORE) == 2 and STORE.nbytes() == 200
        for handle in (first, second):
            with pytest.raises(FactorizationEvictedError):
                STORE.get(handle)
        STORE.get(third)
    finally:
        STORE.configure(max_bytes=budget)
    STORE.clear()


# ---------------------------------------------------------------------- 2. the analyses on a GPU (simulated)
def test_the_analyses_take_the_backend_of_the_device_on_a_gpu(caplog, monkeypatch, beam):
    """On a GPU (simulated: `_devices.platform` gives "gpu", the arithmetic is the CPU's) whose default backend is a
    backend of the device (`_devices.DEFAULTS` ``"linalg.backend"``: cuDSS when it is installed, a backend of trial
    for ``("cpu", "gpu")`` here): ``factorize(K)`` takes it; ``static_analysis(preconditioner="factorization")``
    factorizes by it (its exact solves, task P11), its INFO message ending with ", on gpu" (nothing on the host), no
    WARNING (its settings in full: the DEBUG record after its INFO line, task MD7), the result that of SuperLU on the
    CPU to 1e-12 (measured 7.5e-14), two Newton steps; the Lagrange
    multipliers keep the host's backend by default (WARNING), and take the device's without WARNING when it is given;
    ``"auto"`` of
    `static_analysis` and of `transient_analysis` keeps Jacobi on the GPU (the factorization running there too:
    decision ``2026-11-29-gpu-direct-solver.md``)."""
    backend = Trial("both", ("cpu", "gpu"))
    monkeypatch.setitem(backends._BACKENDS, backend.name, backend)
    expected = dj.analysis.static_analysis(beam, preconditioner="factorization")
    monkeypatch.setattr(_devices, "platform", lambda trees: "gpu")
    monkeypatch.setitem(_devices.DEFAULTS["linalg.backend"], "gpu", "both")
    K = beam.stiffness()
    assert dj.linalg.factorize(K).backend == "both"
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        result = dj.analysis.static_analysis(beam, preconditioner="factorization")
    infos = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.analysis.static"
             and r.levelno == logging.DEBUG]                       # the settings in full (task MD7)
    assert infos[-1].endswith("Newton with exact solves by factorization (both, default), tol 1e-10, at most 50 "
                              "steps, "
                              "on gpu"), infos
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert relative_error(result.displacement, expected.displacement) < 1e-12 and int(result.iterations) == 2
    assert backend.calls                                            # factorized by the backend of the device
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):         # "auto": Jacobi
        dj.analysis.static_analysis(beam)
        dj.analysis.transient_analysis(beam, None, {"time": jnp.array([0.0, 1e-5, 2e-5])})
    [info] = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.analysis.static"
              and r.levelno == logging.DEBUG]
    assert "preconditioned by jacobi," in info and info.endswith(", on gpu"), info
    [info] = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.analysis.transient"
              and r.levelno == logging.DEBUG]
    assert "the step by conjugate gradient (jacobi)" in info and info.endswith(", on gpu"), info
    _, lagrange, _ = pressed_block("quad4", 10.0, method="lagrange")
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        default = dj.analysis.static_analysis(lagrange)
        given = dj.analysis.static_analysis(lagrange, backend="both")
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert ("with backend=None" in warning) == ("cudss" in dj.linalg.backend_names())
    infos = [r.getMessage() for r in caplog.records
             if r.name == "dyna_jax.analysis.static" and r.levelno == logging.DEBUG]
    assert "by factorization (superlu, default)" in infos[0] and infos[0].endswith("on gpu, the factorization on the "
                                                                                    "host")
    assert "by factorization (both)," in infos[1] and infos[1].endswith("50 steps, on gpu")
    assert relative_error(given.displacement, default.displacement) < 1e-12


# ----------------------------------------------------------------------------------------------- 3. the refusals
def test_the_refusals(monkeypatch, beam, trial):
    """A backend of the device on a computation of a platform outside its ``platforms``, in `linalg.factorize`,
    `static_analysis` and `transient_analysis`; a backend of the device for Lanczos (ARPACK on the host); "cudss"
    without its library (an unknown name). ``DYNA_JAX_SOLVER`` naming a backend of the device is refused wherever the
    default of the host is taken (the variable chooses the solver of the host only, task E0): Lanczos, the basis of
    `reduction.static_basis`, `linalg.factorize` on the CPU. Where nothing is factorized the backend is not resolved:
    central differences on the CPU with ``DYNA_JAX_SOLVER`` naming a backend of the GPU, Jacobi with it naming no
    backend, run."""
    gpu_only = Trial("gpu-only", ("gpu",))
    monkeypatch.setitem(backends._BACKENDS, gpu_only.name, gpu_only)
    advice = (r"factorizes on the GPU; this computation runs on cpu: take backend='superlu' \(or None\), or run it on "
              r"the GPU \(jax.default_device\(jax.devices\('gpu'\)\[0\]\)\)$")
    with pytest.raises(ValueError, match=f"^factorize: backend='gpu-only' {advice}"):
        dj.linalg.factorize(beam.stiffness(), "gpu-only")
    with pytest.raises(ValueError, match=f"^static_analysis: backend='gpu-only' {advice}"):
        dj.analysis.static_analysis(beam, preconditioner="factorization", backend="gpu-only")
    with pytest.raises(ValueError, match=f"^transient_analysis: backend='gpu-only' {advice}"):
        dj.analysis.transient_analysis(beam, None, {"time": jnp.array([0.0, 1e-5])}, settings=(
            dj.analysis.transient_settings(preconditioner="factorization", backend="gpu-only")))
    lanczos = (r"^modal_settings: backend='trial' factorizes on the GPU, but Lanczos \(ARPACK\) runs on the host and "
               r"would solve with it by a round trip at every Lanczos step; take a host backend for Lanczos, "
               r"backend='superlu' {}, or method='dense' \(n <= DENSE_LIMIT, on the GPU\)$")
    with pytest.raises(ValueError, match=lanczos.format(r"\(or None\)")):
        dj.analysis.modal_settings(method="lanczos", backend="trial")
    with pytest.raises(ValueError, match=lanczos.format(r"\(or None\)")):
        dj.analysis.modal_settings(backend="trial")
    hosts = str([name for name in dj.linalg.backend_names() if backends._where(backends._BACKENDS[name]) == "host"])
    variable = (r"^DYNA_JAX_SOLVER='{}' names a backend of the GPU, but the variable chooses the sparse solver of the "
                r"host \(the CPU\) only; unset it \(on the GPU, backend=None takes cuDSS when it is installed\), or "
                r"name a backend of the host: " + re.escape(hosts) + "$")
    monkeypatch.setenv("DYNA_JAX_SOLVER", "trial")
    with pytest.raises(ValueError, match=variable.format("trial")):
        dj.analysis.modal_settings(method="lanczos")
    with pytest.raises(ValueError, match=variable.format("trial")):
        dj.reduction.static_basis(beam, "loads")
    monkeypatch.setenv("DYNA_JAX_SOLVER", "gpu-only")
    with pytest.raises(ValueError, match=variable.format("gpu-only")):
        dj.linalg.factorize(beam.stiffness())
    explicit = dj.analysis.transient_settings(scheme="central-difference")
    dj.analysis.transient_analysis(beam, None, {"time": jnp.array([0.0, 1e-6])}, settings=explicit)
    monkeypatch.setenv("DYNA_JAX_SOLVER", "mumps")                   # registered nowhere
    dj.analysis.static_analysis(beam, preconditioner="jacobi")
    monkeypatch.delenv("DYNA_JAX_SOLVER")
    monkeypatch.delitem(backends._BACKENDS, "cudss", raising=False)
    with pytest.raises(ValueError, match=r"^unknown sparse solver 'cudss'; available: \["):
        dj.linalg.get_backend("cudss")


def test_cudss_is_looked_for_not_loaded_at_import(tmp_path):
    """Importing dyna_jax and listing the backends looks for the file of cuDSS only: the library is not loaded
    (``_cudss.loaded()`` False, ``libcudss`` absent from the memory of the process), so that no process starts CUDA by
    importing dyna_jax; ``DYNA_JAX_CUDSS`` naming a missing file leaves it unregistered."""
    code = ("import dyna_jax as dj; from dyna_jax.linalg import _cudss; names = dj.linalg.backend_names(); "
            "maps = open('/proc/self/maps').read(); print(_cudss.loaded(), 'libcudss' in maps, 'cudss' in names, "
            "_cudss.find_library() is not None)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out[:2] == ["False", "False"] and out[2] == out[3]
    env = {"DYNA_JAX_CUDSS": str(tmp_path / "missing.so"), "JAX_PLATFORMS": "cpu", "PATH": "/usr/bin:/bin"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.split() == ["False", "False", "False", "False"]


def test_a_cudss_found_that_does_not_load_leaves_superlu(caplog, monkeypatch):
    """cuDSS registered (its file found) but its library failing to load (`_cudss.probe`: a missing CUDA runtime, a
    wrong version): ``backend=None`` on the GPU factorizes on the host by the default of the host (PARDISO when MKL is
    installed, SuperLU below `backends.SMALL` rows or without it), with one WARNING per process saying why and what
    to do; ``DYNA_JAX_SOLVER`` chooses that backend of the host; a library that loads keeps cuDSS, whatever
    ``DYNA_JAX_SOLVER``. Nothing is loaded here (the probe's answer is set)."""
    from dyna_jax.linalg import _cudss

    stand_in = backends.CuDSS()
    monkeypatch.setitem(backends._BACKENDS, "cudss", stand_in)
    monkeypatch.setitem(_devices.DEFAULTS["linalg.backend"], "gpu", "cudss")
    monkeypatch.delenv("DYNA_JAX_SOLVER", raising=False)
    monkeypatch.setattr(backends, "_UNLOADABLE", [])
    monkeypatch.setattr(_cudss, "_PROBED", ["libcudart.so.12: cannot open shared object file"])
    host = backends._host_default()                                 # pardiso when MKL is installed, else superlu
    with caplog.at_level(logging.WARNING, logger="dyna_jax.linalg.backends"):
        assert backends._default("gpu") is host and backends._default("gpu") is host
        assert backends._default("gpu", backends.SMALL - 1).name == "superlu"
        assert backends._default("cpu") is host
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warning == ("cuDSS was found but does not load (libcudart.so.12: cannot open shared object file): the "
                       f"factorizations of the GPU with backend=None run on the host ({host.name}); reinstall it (pip "
                       "install --no-deps 'nvidia-cudss-cu12==1.*') or set DYNA_JAX_CUDSS")
    monkeypatch.setenv("DYNA_JAX_SOLVER", "superlu")
    assert backends._default("gpu").name == "superlu"
    monkeypatch.setattr(_cudss, "_PROBED", [None])
    assert backends._default("gpu") is stand_in


def test_the_experimental_api_of_jax_that_the_backend_uses():
    """`jax.experimental.buffer_callback` as `backends.CuDSS` calls it (experimental in JAX: this test fails first if
    a new version changes it): its signature; a callback ``(ctx, out, *args)`` called at the stage EXECUTE, under
    ``jax.jit`` and under ``jax.vmap`` with ``vmap_method="expand_dims"`` (the batch in one call, the unbatched
    arguments with a leading axis of 1), writing ``out`` in place."""
    from jax.experimental.buffer_callback import ExecutionStage

    parameters = inspect.signature(buffer_callback).parameters
    assert list(parameters)[:2] == ["callback", "result_shape_dtypes"], \
        "jax.experimental.buffer_callback changed: adapt linalg.backends.CuDSS and linalg._cudss"
    assert {"vmap_method", "has_side_effect", "input_output_aliases"} <= set(parameters), \
        "jax.experimental.buffer_callback changed: adapt linalg.backends.CuDSS and linalg._cudss"
    seen = []

    def add(ctx, out, x, y):
        seen.append((ctx.stage, tuple(x.shape), tuple(y.shape)))
        np.asarray(out)[...] = np.asarray(x) + np.asarray(y)

    call = buffer_callback(add, jax.ShapeDtypeStruct((3,), jnp.float64), vmap_method="expand_dims")
    x = jnp.arange(3.0)
    np.testing.assert_array_equal(np.asarray(jax.jit(call)(x, x)), 2 * np.arange(3.0))
    batch = jax.vmap(call, in_axes=(0, None))(jnp.stack([x, x + 1, x + 2, x + 3]), x)
    np.testing.assert_array_equal(np.asarray(batch), np.stack([2 * x + k for k in range(4)]))
    assert seen == [(ExecutionStage.EXECUTE, (3,), (3,)), (ExecutionStage.EXECUTE, (4, 3), (1, 3))]


def test_a_change_of_stream_waits_for_the_device():
    """`_cudss._Library.on`: the calls of cuDSS on one stream are not synchronized; a call on another stream than the
    last one waits for the device first (the handle, the data object and the descriptors of a factorization serve
    every call). A library made by hand: no CUDA."""
    import ctypes

    from dyna_jax.linalg import _cudss

    calls = []

    class Runtime:
        def cudaDeviceSynchronize(self):
            calls.append("synchronize")
            return 0

    class CuDSS:
        def cudssSetStream(self, handle, stream):
            calls.append(stream.value)
            return 0

    lib = object.__new__(_cudss._Library)
    lib.rt, lib.cudss, lib.handle, lib.last_stream = Runtime(), CuDSS(), None, None
    for stream in (7, 7, 9, 0, 0):
        lib.on(ctypes.c_void_p(stream))
    assert calls == [7, 7, "synchronize", 9, "synchronize", None, None]


def test_a_release_that_fails_keeps_the_first_error(caplog):
    """A synchronization that fails in `CuDSSFactorization.release` leaves the factorization unreleased (a later call
    frees it); on the path of another error (`_cudss._free_after_error`, in the analysis, the factorization, the
    checks) it is logged and not raised, so that the first error is the one raised (an allocation that failed is
    retried). Objects made by hand: no CUDA."""
    import threading

    from dyna_jax.linalg import _cudss

    statuses = [2, 0]

    class Runtime:
        def cudaDeviceSynchronize(self):
            return statuses.pop(0)

        def cudaGetErrorString(self, status):
            return b"out of memory"

    lib = object.__new__(_cudss._Library)
    lib.rt, lib.lock = Runtime(), threading.RLock()
    factorization = object.__new__(_cudss.CuDSSFactorization)
    factorization.lib, factorization._released, factorization._dense = lib, False, {}
    factorization.matrix = factorization.data = factorization.config = factorization.values = None
    with caplog.at_level(logging.WARNING, logger="dyna_jax.linalg._cudss"):
        _cudss._free_after_error(factorization)
    assert ("cuDSS: the factors could not be freed after an error (CUDA: cudaDeviceSynchronize (before freeing "
            "factors) failed (out of memory))") in caplog.text
    assert not factorization._released
    factorization.release()
    assert factorization._released and statuses == []


def test_the_runtime_of_cuda_is_that_of_jax_or_named(monkeypatch, tmp_path):
    """`_cudss._runtime` for a libcudss given elsewhere (``DYNA_JAX_CUDSS``) while libcudart is not loaded by its
    soname: that of the namespace ``nvidia`` (JAX's wheel ``nvidia-cuda-runtime-cu12``) when there, else an OSError
    that names it (`_cudss.probe` returns it, the WARNING of `backends._default` says it)."""
    import os

    from dyna_jax.linalg import _cudss

    def CDLL(name):
        if name == "libcudart.so.12":
            raise OSError(f"{name}: cannot open shared object file")
        return name

    monkeypatch.setattr(_cudss.ctypes, "CDLL", CDLL)
    given = str(tmp_path / "opt" / "lib" / "libcudss.so.1")
    try:
        import nvidia
        wheels = [os.path.join(place, "cuda_runtime", "lib", "libcudart.so.12") for place in nvidia.__path__]
    except ImportError:
        wheels = []
    wheels = [path for path in wheels if os.path.isfile(path)]
    if wheels:                                          # this environment: JAX's CUDA wheels
        assert _cudss._runtime(given) == wheels[0]
    monkeypatch.setattr(_cudss.os.path, "isfile", lambda path: False)
    with pytest.raises(OSError, match=r"^libcudart.so.12 \(the CUDA 12 runtime\) is neither loaded nor found in "
                                      r"\[.*\]: install jax\[cuda12\] \(or nvidia-cuda-runtime-cu12\)$"):
        _cudss._runtime(given)

