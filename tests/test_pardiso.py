"""The PARDISO backend of Intel MKL (decision docs/decisions/2026-11-28-pardiso-backend.md): its solves against dense
NumPy, its choice of matrix type, its detection of singular matrices, the release of its memory, and the analyses of
the library by it against SuperLU (two independent factorizations). Skipped when MKL is not installed; PARDISO runs
on `helpers.PARDISO_THREADS` threads (fixture ``pardiso``), on the CPU also in the GPU mode (fixture ``on_the_cpu``:
PARDISO is a backend of the host; the test marked ``gpu`` compares the two devices)."""
import gc
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import dyna_jax as dj
import dyna_jax.linalg.backends as backends
from box import box
from dyna_jax.analysis import _modal_basis
from dyna_jax.linalg import _pardiso
from dyna_jax.linalg.sparse import _CSCStructure
from helpers import NEEDS_MKL, PARDISO_THREADS, STEEL, clamped_beam, pressed_block, with_pardiso_threads
from test_sparse_solve import unsymmetric_matrix

pytestmark = [NEEDS_MKL, pytest.mark.usefixtures("on_the_cpu")]


@pytest.fixture(autouse=True)
def pardiso(monkeypatch):
    """``"pardiso"`` on `helpers.PARDISO_THREADS` threads for each test."""
    with_pardiso_threads(monkeypatch)
    return dj.linalg.get_backend("pardiso")


def relative(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def saddle_point(n=30, m=4, seed=0):
    """[[K, B^T], [B, 0]], K symmetric positive definite: symmetric indefinite, its zero block not stored (four
    diagonal entries missing from the pattern, which PARDISO's symmetric arrays need)."""
    rng = np.random.default_rng(seed)
    K = sp.random(n, n, 0.2, random_state=seed + 2)
    K = (K @ K.T + 5.0 * sp.eye(n)).tocsc()
    B = sp.csc_matrix(rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.3) + np.eye(m, n))
    return sp.bmat([[K, B.T], [B, None]]).tocsc()


# --------------------------------------------------------------------------------------------- the solves
def test_solves_against_dense_numpy_with_the_matrix_type_of_each_matrix(pardiso):
    """A x = b and A^T x = b, one and three columns, against ``np.linalg.solve``, to 1e-11 relative (measured at most
    2.3e-13): the unsymmetric matrix of `test_sparse_solve` by ``mtype = 11``, the stiffness of the clamped beam
    (equilibrated asymmetry 7.9e-17, below `backends.SYMMETRY`) by ``mtype = -2``, and the saddle point (its missing
    diagonal entries given as zeros), whose symmetric factorization perturbs 4 pivots, made again by ``mtype = 11``;
    the same through `linalg.factorize` (the factors in the store)."""
    _, structure = clamped_beam()
    cases = [(unsymmetric_matrix().to_scipy(), 11), (structure.stiffness().to_scipy(), -2), (saddle_point(), 11)]
    rng = np.random.default_rng(1)
    for A, mtype in cases:
        factorization = pardiso.factorize(A)
        assert factorization.mtype == mtype
        dense = A.toarray()
        for trans, matrix in (("N", dense), ("T", dense.T)):
            for b in (rng.standard_normal(A.shape[0]), rng.standard_normal((A.shape[0], 3))):
                x = factorization.solve(b, trans)
                assert x.shape == b.shape
                assert relative(x, np.linalg.solve(matrix, b)) < 1e-11
    A = unsymmetric_matrix()
    handle = dj.linalg.factorize(A, "pardiso").handle
    assert dj.linalg.STORE.get(int(handle)).mtype == 11
    with pytest.raises(ValueError, match="trans must be 'N' or 'T'"):
        pardiso.factorize(A.to_scipy()).solve(np.ones(A.n), "C")


def test_the_symmetry_threshold():
    """A matrix whose asymmetry is 1e-14 of its largest entry is factorized as symmetric (``mtype = -2``), one at
    1e-12 as unsymmetric (``mtype = 11``): `backends.SYMMETRY` is 1e-13. The symmetric factorization reads the lower
    triangle of the CSC arrays only: its solution is that of the dense matrix to about the condition number times the
    asymmetry (1e-10 here, the condition number 8.4e3: measured 1.2e-11); the unsymmetric one to 1e-12 (measured
    2.2e-14)."""
    _, structure = clamped_beam(nx=3, ny=1, nz=2)
    K = structure.stiffness().to_scipy()
    upper = sp.triu(K, 1).tocsc()
    scale = np.abs(K.data).max()
    b = np.random.default_rng(2).standard_normal(K.shape[0])
    for asymmetry, mtype, tol in ((1e-14, -2, 1e-10), (1e-12, 11, 1e-12)):
        A = (K + asymmetry * scale * upper / np.abs(upper.data).max()).tocsc()
        factorization = dj.linalg.get_backend("pardiso").factorize(A)
        assert factorization.mtype == mtype
        assert relative(factorization.solve(b), np.linalg.solve(A.toarray(), b)) < tol


def test_the_symmetry_is_tested_at_the_scale_of_each_entry(pardiso, caplog):
    """A stiffness of 2e12 bordered by a coupling of order 1 whose row and column differ by 1e-2 relative (an asymmetry
    of 3.2e-14 of the largest entry, below 1e-13): its equilibrated asymmetry (`backends._asymmetry`, measured 6.5e-8)
    sends it to ``mtype = 11``, and its solution equals the dense one to 1e-10 (measured 2.4e-13), where the lower
    triangle alone would give 3.2e-4. The saddle point's symmetric factorization perturbs 4 pivots and is made again
    as unsymmetric (the DEBUG message says so)."""
    _, structure = clamped_beam()
    K = structure.stiffness().to_scipy()
    K = K * (2e12 / np.abs(K.data).max())
    rng = np.random.default_rng(3)
    column = rng.standard_normal(K.shape[0])
    row = column * (1.0 + 1e-2 * rng.standard_normal(K.shape[0]))
    A = sp.bmat([[K, sp.csc_matrix(column[:, None])], [sp.csc_matrix(row[None, :]), None]]).tocsc()
    assert np.abs(A - A.T).max() < 1e-13 * np.abs(A.data).max()
    factorization = pardiso.factorize(A)
    assert factorization.mtype == 11
    b = rng.standard_normal(A.shape[0])
    assert relative(factorization.solve(b), np.linalg.solve(A.toarray(), b)) < 1e-10
    with caplog.at_level(logging.DEBUG, logger="dyna_jax.linalg.backends"):
        assert pardiso.factorize(saddle_point()).mtype == 11
    assert "4 pivots perturbed by the symmetric factorization, made again as unsymmetric" in caplog.text


def test_a_scipy_matrix_in_any_format_with_duplicates(pardiso):
    """The public protocol (``factorize(scipy matrix)``): COO with duplicate entries (summed) and CSR, against dense."""
    coo = sp.coo_matrix((np.array([1.0, 1.0, 2.0, 3.0, 0.5]), (np.array([0, 0, 1, 2, 0]), np.array([0, 0, 1, 2, 2]))),
                        shape=(3, 3))
    np.testing.assert_allclose(pardiso.factorize(coo).solve(np.ones(3)), np.linalg.solve(coo.toarray(), np.ones(3)),
                               rtol=1e-14)
    A = unsymmetric_matrix().to_scipy().tocsr()
    np.testing.assert_allclose(pardiso.factorize(A).solve(np.ones(A.shape[0])),
                               np.linalg.solve(A.toarray(), np.ones(A.shape[0])), rtol=1e-11)


def test_factorizations_on_several_threads_at_once(pardiso):
    """Four factorizations and solves in four Python threads at the same time (one PARDISO handle each, as several host
    callbacks may run together): each one equals its dense solution to 1e-11 (measured 8.1e-16)."""
    A = unsymmetric_matrix().to_scipy()
    b = np.ones(A.shape[0])

    def one(scale):
        return pardiso.factorize(scale * A).solve(b)

    with ThreadPoolExecutor(4) as pool:
        solutions = list(pool.map(one, [1.0, 2.0, 3.0, 4.0]))
    for scale, x in zip([1.0, 2.0, 3.0, 4.0], solutions):
        assert relative(x, np.linalg.solve(scale * A.toarray(), b)) < 1e-11


# ----------------------------------------------------------------------------------------------- singular
def test_a_singular_matrix_is_detected_and_a_badly_scaled_one_solved(pardiso, monkeypatch):
    """PARDISO factorizes a singular matrix without an error: the free-floating box (6 pivots perturbed, the 6 rigid
    modes), a matrix with an empty row and column (1 perturbed), and the clamped beam without its clamp (no pivot
    perturbed: its round-off pivots sit in 2 x 2 blocks, the ratio of the diagonal of its factors 2.2e-15) raise
    `SingularMatrixError` by the equilibrated probes (errors 1.6, 0.85 and 1.2), through `linalg.factorize` and the
    static analysis too; without ``check_singular`` the box gives a result. A regular matrix whose column is scaled
    by 1e-30 is solved, exactly: D^-1 A0^-1 b to 1e-12 componentwise (measured 3.4e-15), where SuperLU's pivot
    ratio sends it to its probe, which raises."""
    setup = dj.model.Setup(box(2, 1, 1))
    setup.material("unit", E=1.0, nu=0.3)
    K = setup.build().stiffness()                                      # free-floating: no displacement
    with pytest.raises(dj.linalg.SingularMatrixError, match=r"singular up to round-off \(6 perturbed pivots"):
        pardiso.factorize(K.to_scipy())
    with pytest.raises(Exception, match="singular"):
        np.asarray(dj.linalg.factorize(K, "pardiso").solve(jnp.ones(K.n)))
    assert np.isfinite(dj.linalg.Pardiso(threads=2, check_singular=False).factorize(K.to_scipy()).solve(
        np.ones(K.n))).all()

    empty = sp.csc_matrix(np.diag([1.0, 2.0, 0.0, 3.0]) + 0.5 * np.eye(4, k=1))
    empty.eliminate_zeros()
    with pytest.raises(dj.linalg.SingularMatrixError, match=r"\(1 perturbed pivots"):
        pardiso.factorize(empty)

    mesh, _ = clamped_beam()
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    unheld = setup.build()
    monkeypatch.setattr(_modal_basis, "_unheld", lambda structure: None)           # the check of U-06 comes first
    with pytest.raises(dj.linalg.SingularMatrixError, match=r"\(0 perturbed pivots, pivot ratio .*e-1"):
        pardiso.factorize(unheld.stiffness().to_scipy())
    with pytest.raises(Exception, match="singular"):
        jax.block_until_ready(dj.analysis.static_analysis(unheld, preconditioner="factorization", backend="pardiso"))

    A0 = unsymmetric_matrix().to_scipy()
    scaling = np.ones(A0.shape[0])
    scaling[5] = 1e-30
    b = np.random.default_rng(1).standard_normal(A0.shape[0])
    exact = np.linalg.solve(A0.toarray(), b) / scaling
    np.testing.assert_allclose(pardiso.factorize((A0 @ sp.diags(scaling)).tocsc()).solve(b), exact, rtol=1e-12)
    with pytest.raises(dj.linalg.SingularMatrixError, match="pivot ratio"):
        dj.linalg.get_backend("superlu").factorize((A0 @ sp.diags(scaling)).tocsc())


def test_refusals(pardiso, monkeypatch):
    """Non-finite values, threads that are not an integer >= 1, a pattern beyond the 32-bit indices or unsorted in
    its columns; a library that cannot serve (`get_backend` loads and checks it when it is named, outside any host
    callback), and the name without MKL: `get_backend` says what to install."""
    A = unsymmetric_matrix().to_scipy().copy()
    A.data[3] = np.nan
    with pytest.raises(ValueError, match="non-finite values"):
        pardiso.factorize(A)
    for threads in (0, -1, 2.0, True, "4"):
        with pytest.raises(ValueError, match="threads must be None or an integer >= 1"):
            dj.linalg.Pardiso(threads=threads)
    assert dj.linalg.Pardiso(threads=np.int64(3)).threads == 3 and dj.linalg.Pardiso().threads is None
    with pytest.raises(ValueError, match="exceeds the 32-bit indices"):
        backends._check_int32(2**31, "the pattern")
    with pytest.raises(ValueError, match="must be sorted, without duplicates"):
        pardiso._factorize_structure(_CSCStructure(2, np.array([0, 2, 3]), np.array([1, 0, 1])), np.ones(3))
    with pytest.raises(_pardiso.PardisoError, match="PARDISO error -2: not enough memory"):
        raise _pardiso.PardisoError(-2)

    def broken():
        raise RuntimeError("MKL (libmkl_rt.so.3) runs its interface layer 1, not LP64")

    monkeypatch.setattr(_pardiso, "library", broken)           # a library that cannot serve: said when named
    assert "pardiso" in dj.linalg.backend_names()
    with pytest.raises(RuntimeError, match="not LP64"):
        dj.linalg.get_backend("pardiso")
    monkeypatch.delitem(backends._BACKENDS, "pardiso")
    assert "pardiso" not in dj.linalg.backend_names()
    # the others listed: SuperLU, and cuDSS where it is installed
    with pytest.raises(ValueError, match=r"unknown sparse solver 'pardiso'; available: \[[^]]*'superlu'\]; pardiso "
                                         r"needs Intel MKL \(pip install mkl"):
        dj.linalg.get_backend("pardiso")


def test_the_library_is_found_without_being_loaded(monkeypatch, tmp_path):
    """`_pardiso.find` gives the file of ``libmkl_rt`` (``DYNA_JAX_MKL_RT`` alone when it is set, a missing file: None)
    and does not load it; a fresh ``import dyna_jax`` registers ``"pardiso"`` without loading MKL (the process does
    not map ``libmkl_rt``: its OpenMP runtime is not started)."""
    import subprocess
    import sys
    found = _pardiso.find()
    assert found is not None and "mkl_rt" in found
    monkeypatch.setenv("DYNA_JAX_MKL_RT", str(tmp_path / "missing.so"))
    assert _pardiso.find() is None
    monkeypatch.setenv("DYNA_JAX_MKL_RT", found)
    assert _pardiso.find() == found
    code = ("import dyna_jax as dj; assert 'pardiso' in dj.linalg.backend_names(); "
            "print('mkl_rt' in open('/proc/self/maps').read())")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**__import__("os").environ, "JAX_PLATFORMS": "cpu"})
    assert out.stdout.strip() == "False"


def test_the_threads_are_set_for_the_call_only(pardiso):
    """``Pardiso(threads=3)`` sets MKL's threads of the calling thread during its calls only: MKL's global setting and
    the thread-local one (0: the global one) are those of before."""
    lib = _pardiso.library()
    lib.MKL_Get_Max_Threads.restype = int
    before = lib.MKL_Get_Max_Threads()
    dj.linalg.Pardiso(threads=3).factorize(unsymmetric_matrix().to_scipy()).solve(np.ones(60))
    assert lib.MKL_Get_Max_Threads() == before
    assert lib.MKL_Set_Num_Threads_Local(0) == 0


def test_the_factorization_message_and_memory(pardiso, caplog):
    """At DEBUG, one message per factorization: size, type, factors, perturbed pivots, memory, times; ``nbytes`` (the
    memory of the store's budget) holds at least the factors in float64."""
    _, structure = clamped_beam()
    K = structure.stiffness()
    with caplog.at_level(logging.DEBUG, logger="dyna_jax.linalg.backends"):
        factorization = pardiso.factorize(K.to_scipy())
    [message] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("pardiso:")]
    assert message.startswith(f"pardiso: n = {K.n}, nnz {K.nnz}, mtype -2 (asymmetry ")
    assert f"factors {factorization._factor_nnz} entries" in message
    assert f"0 perturbed pivots, pivot ratio {factorization.pivot_ratio:.1e}" in message
    assert "probes" not in message                       # neither perturbed pivots nor a small ratio: no probe
    assert factorization.nbytes >= 8 * factorization._factor_nnz > 8 * K.nnz // 2


def test_the_memory_is_released_with_the_factorization(pardiso):
    """A factorization holds one PARDISO handle until the store drops it (`STORE.clear`, or an eviction): its memory
    is then released (phase -1), and a solve on an evicted one raises `FactorizationEvictedError`. The store is emptied
    first: full of the factorizations of the tests run before in the process (PARDISO, the default of the CPU since
    task E0, made most of them), it would evict two handles for the two made here, and the count would not rise."""
    A = unsymmetric_matrix()
    dj.linalg.STORE.clear()
    gc.collect()
    before = _pardiso.live()
    jax.block_until_ready(dj.linalg.factorize(A, "pardiso").handle)
    jax.block_until_ready(dj.linalg.factorize(A.with_values(2.0 * A.values), "pardiso").handle)
    assert _pardiso.live() >= before + 2
    old_count = dj.linalg.STORE.max_count
    try:
        dj.linalg.STORE.clear()
        gc.collect()
        assert _pardiso.live() == 0
        dj.linalg.STORE.configure(max_count=1)
        first = dj.linalg.factorize(A, "pardiso")
        jax.block_until_ready(first.handle)
        jax.block_until_ready(dj.linalg.factorize(A.with_values(2.0 * A.values), "pardiso").handle)
        gc.collect()
        assert _pardiso.live() == 1
        with pytest.raises(Exception, match="evicted"):
            np.asarray(first.solve(jnp.ones(A.n)))
    finally:
        dj.linalg.STORE.configure(max_count=old_count)


# -------------------------------------------------------------------------------------------- the analyses
def test_the_static_analysis_and_its_gradient_equal_superlu():
    """``static_analysis(..., backend="pardiso")`` on the clamped beam: the displacements equal SuperLU's to 1e-12
    relative (measured 1.3e-13: both converge the Newton-CG to its tol), the gradient of the tip deflection in
    "steel.E" to 1e-10 (measured 8.8e-14)."""
    mesh, structure = clamped_beam()
    tip = mesh.node_sets["x1"][0]

    def deflection(E, backend):
        return dj.analysis.static_analysis(structure, {"steel.E": E}, backend=backend).displacement[tip, 2]

    results = {b: dj.analysis.static_analysis(structure, backend=b) for b in ("superlu", "pardiso")}
    assert relative(results["pardiso"].displacement, results["superlu"].displacement) < 1e-12
    gradients = {b: float(jax.grad(deflection)(STEEL["E"], b)) for b in ("superlu", "pardiso")}
    assert relative(gradients["pardiso"], gradients["superlu"]) < 1e-10


def test_the_transient_analysis_equals_superlu():
    """20 steps of generalized-alpha on the clamped beam from rest under its tip force
    (``transient_settings(backend="pardiso")``): the displacements equal SuperLU's to 1e-11 (measured 3.5e-15)."""
    _, structure = clamped_beam()
    path = {"time": jnp.linspace(0.0, 4e-3, 21)}
    results = {b: dj.analysis.transient_analysis(structure, None, path,
                                                 settings=dj.analysis.transient_settings(backend=b))
               for b in ("superlu", "pardiso")}
    assert relative(results["pardiso"].displacement, results["superlu"].displacement) < 1e-11


def test_the_lagrange_multipliers_with_friction_equal_superlu():
    """The block pressed on its rigid line by Lagrange multipliers, friction mu = 10 (the bordered system is
    unsymmetric: ``mtype = 11``, and its reverse mode solves with the transpose): displacements to 1e-10 of SuperLU's
    (measured 3.3e-16), and ``jax.grad`` of the reaction of its top in "polymer.E" to 1e-10 (measured 0: the same
    float). One compiled analysis per backend: the displacement comes out with the gradient (``has_aux``)."""
    mesh, structure, _ = pressed_block("quad4", 10.0, method="lagrange")
    top = mesh.node_sets["y1"]

    def reaction(E, backend):
        result = dj.analysis.static_analysis(structure, {"polymer.E": E}, backend=backend)
        return jnp.sum(result.reactions[top, 1]), result.displacement

    results = {b: jax.value_and_grad(reaction, has_aux=True)(1000.0, b) for b in ("superlu", "pardiso")}
    (_, u_superlu), g_superlu = results["superlu"]
    (_, u_pardiso), g_pardiso = results["pardiso"]
    assert relative(u_pardiso, u_superlu) < 1e-10
    assert float(g_superlu) != 0.0
    assert relative(float(g_pardiso), float(g_superlu)) < 1e-10


def test_the_modal_analysis_and_its_derivatives_equal_superlu():
    """``modal_settings(backend="pardiso")``: K - sigma M of Lanczos (symmetric indefinite) and the bordered systems of
    the mode derivatives ``[[K - lam M, M phi], [phi^T M, 0]]`` (symmetric indefinite) by PARDISO. The eigenvalues
    equal SuperLU's to 1e-10 (measured 1.4e-14); ``jax.grad`` in "steel.E" of the first frequency plus a component
    of the second mode to 1e-8 (measured 2.7e-13)."""
    _, structure = clamped_beam()
    M = structure.mass()

    def modes(E, backend):
        return dj.analysis.modal_analysis(structure.stiffness({"steel.E": E}), M, 3,
                                          settings=dj.analysis.modal_settings(backend=backend))

    results = {b: modes(STEEL["E"], b) for b in ("superlu", "pardiso")}
    assert relative(results["pardiso"].eigenvalues, results["superlu"].eigenvalues) < 1e-10

    def output(E, backend):
        result = modes(E, backend)
        return result.frequencies[0] + 1e3 * result.modes[5, 1]

    gradients = {b: float(jax.grad(output)(STEEL["E"], b)) for b in ("superlu", "pardiso")}
    assert relative(gradients["pardiso"], gradients["superlu"]) < 1e-8


def test_the_modes_of_a_free_beam_do_not_depend_on_the_units():
    """The free-free hex20 beam of `test_modal` (6 rigid modes, K - sigma M with a condition number near 1e8), in SI
    and in mm-t-s-N-MPa: the frequencies of Lanczos by PARDISO equal those of the dense method to 1e-9 (measured 7e-12
    and 5e-12). Intel's default of two steps of iterative refinement at every solve (``iparm(8) = 2``) gave 3e-6:
    stopped by the backward error of each right-hand side, it makes the shift-invert operator slightly different from
    one solve to the next, which Lanczos does not forgive; the backend refines only after perturbed pivots
    (``iparm(8) = 0``)."""
    mesh = box(8, 2, 2, 0.4, 0.04, 0.03).with_degree(2)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    structure = setup.build()
    for values, metre in (({"steel.E": 210e9, "steel.nu": 0.3, "steel.rho": 7850.0}, 1.0),
                          ({"steel.E": 210e3, "steel.nu": 0.3, "steel.rho": 7.85e-9}, 1e3)):
        scaled = structure.with_nodes(jnp.asarray(mesh.nodes * metre))
        K, M = scaled.stiffness(values), scaled.mass(values)
        by = {method: np.asarray(dj.analysis.modal_analysis(K, M, 12, settings=dj.analysis.modal_settings(
            **settings)).eigenvalues)[6:] for method, settings in (("pardiso", {"backend": "pardiso"}),
                                                                   ("dense", {"method": "dense"}))}
        np.testing.assert_allclose(by["pardiso"], by["dense"], rtol=1e-9)


@pytest.mark.slow
def test_pardiso_is_at_least_five_times_faster_than_superlu_on_the_bench_block():
    """The stiffness of the hex8 block of `bench/bench_sparse_solvers.py` at 46 080 free dofs (4n x n x n cells,
    n = 15), factorized in the same process: PARDISO on `helpers.PARDISO_THREADS` threads at least 5 times faster than
    SuperLU (measured 13.7 s against 0.71 s on 8 threads, 3.30 s on one, on 28/11), the two solutions equal to 1e-10.
    """
    setup = dj.model.Setup(box(60, 15, 15, 4.0, 1.0, 1.0))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    K = setup.build().stiffness().to_scipy()
    assert K.shape[0] == 46_080
    b = np.random.default_rng(0).standard_normal(K.shape[0])
    times, solutions = {}, {}
    for name in ("superlu", "pardiso"):
        start = time.perf_counter()
        factorization = dj.linalg.get_backend(name).factorize(K)
        times[name] = time.perf_counter() - start
        solutions[name] = factorization.solve(b)
        del factorization
    assert relative(solutions["pardiso"], solutions["superlu"]) < 1e-10
    assert times["superlu"] > 5.0 * times["pardiso"], times


@pytest.mark.gpu
def test_on_the_gpu_the_factorization_by_pardiso_equals_the_cpu():
    """The static analysis of the clamped beam with its arrays on the GPU and ``preconditioner="factorization",
    backend="pardiso"`` (a host path: the arrays cross at each solve) equals the CPU's to 1e-12, its gradient too
    (measured 2.3e-13 and 2.9e-13; 0.035 s on the GPU against 0.041 s on the CPU for both, after the compilation,
    216 free dofs, machine loaded at 28)."""
    mesh, structure = clamped_beam()
    tip = mesh.node_sets["x1"][0]

    def deflection(E):
        return dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner="factorization",
                                           backend="pardiso").displacement[tip, 2]

    with jax.default_device(jax.devices("cpu")[0]):
        u_cpu, g_cpu = jax.value_and_grad(deflection)(STEEL["E"])
    with jax.default_device(jax.devices("gpu")[0]):
        u_gpu, g_gpu = jax.value_and_grad(deflection)(STEEL["E"])
    assert next(iter(u_gpu.devices())).platform == "gpu"
    np.testing.assert_allclose(float(u_gpu), float(u_cpu), rtol=1e-12)
    np.testing.assert_allclose(float(g_gpu), float(g_cpu), rtol=1e-12)


def test_the_threads_of_the_tests():
    """The tests run PARDISO on `helpers.PARDISO_THREADS` threads (MKL would take every core of the shared machine)."""
    assert dj.linalg.get_backend("pardiso").threads == PARDISO_THREADS


# ------------------------------------------------------------------------- the default of the CPU (task E0)
#: A subprocess that imports dyna_jax from the checkout of the tests (the current folder, as pytest runs) and its
#: helpers, on the CPU.
CHILD = ("import sys, os; sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'tests'), "
         "os.path.join(os.getcwd(), 'meshes')]\n"
         "import jax; jax.config.update('jax_enable_x64', True)\n")


def child(code, **env):
    """Run ``code`` after `CHILD` in a fresh process (MKL's loading and the start of its OpenMP are once per process);
    its stdout, stripped."""
    import os
    import subprocess
    import sys
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("DYNA_JAX_SOLVER", "KMP_BLOCKTIME", "OMP_WAIT_POLICY")}
    environment.update({"JAX_PLATFORMS": "cpu", **env})
    out = subprocess.run([sys.executable, "-c", CHILD + code], capture_output=True, text=True, env=environment)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout.strip()


@pytest.fixture(scope="module")
def large():
    """The clamped beam of 24 x 6 x 6 cells (3 528 free dofs, above `backends.SMALL`) and its tip node, built on the
    CPU also in the GPU mode (`conftest._module_on_the_cpu`): its stiffness assembled on the GPU has other bits at
    each run (the scatter-adds of XLA there; measured), and PARDISO's solution with it."""
    mesh, structure = clamped_beam(24, 6, 6)
    return structure, int(mesh.node_sets["x1"][0])


def test_the_default_of_the_cpu_is_pardiso_from_small_rows_on(large, monkeypatch, caplog):
    """``backend=None`` on the CPU (decision ``2026-12-02-pardiso-default.md``): PARDISO from `backends.SMALL` rows on,
    SuperLU below it, without a message; ``DYNA_JAX_SOLVER`` honoured at every size (the INFO message says
    "(superlu, DYNA_JAX_SOLVER)"). The static analysis of the large beam by default is PARDISO's, its INFO message
    says "(pardiso, default)", and equals SuperLU's to 1e-10 (measured 2.6e-14, two independent factorizations), its
    gradient in ``"steel.E"`` too (measured 4.4e-15). A PARDISO registered after MKL was missing becomes the default
    again (`backends.register_backend`)."""
    structure, tip = large
    monkeypatch.delenv("DYNA_JAX_SOLVER", raising=False)
    assert dj.linalg.get_backend().name == backends._host_default().name == "pardiso"
    assert backends._host_default(backends.SMALL).name == "pardiso"
    assert backends._host_default(backends.SMALL - 1).name == "superlu"
    small = clamped_beam()[1].stiffness()                                   # 216 rows
    K = structure.stiffness()
    assert dj.linalg.factorize(small).backend == "superlu" and dj.linalg.factorize(K).backend == "pardiso"

    def tip_z(E, backend=None):
        return dj.analysis.static_analysis(structure, {"steel.E": E}, backend=backend).displacement[tip, 2]

    with caplog.at_level(logging.DEBUG, logger="dyna_jax.analysis.static"):      # the settings in full
        value, gradient = jax.value_and_grad(tip_z)(STEEL["E"])
    assert "Newton with exact solves by factorization (pardiso, default)" in caplog.text
    reference, reference_gradient = jax.value_and_grad(tip_z)(STEEL["E"], "superlu")
    assert relative(value, reference) < 1e-10 and relative(gradient, reference_gradient) < 1e-10
    monkeypatch.setenv("DYNA_JAX_SOLVER", "superlu")
    assert dj.linalg.factorize(K).backend == "superlu"
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="dyna_jax.analysis.static"):
        dj.analysis.static_analysis(structure)
    assert "Newton with exact solves by factorization (superlu, DYNA_JAX_SOLVER)" in caplog.text
    monkeypatch.setenv("DYNA_JAX_SOLVER", "pardiso")
    assert dj.linalg.factorize(small).backend == "pardiso"
    monkeypatch.delenv("DYNA_JAX_SOLVER")
    monkeypatch.setattr(backends, "_MKL_MISSING", ["Intel MKL (libmkl_rt) was not found"])
    assert backends._host_default(K.n).name == "superlu"
    dj.linalg.register_backend(dj.linalg.Pardiso(threads=PARDISO_THREADS))
    assert backends._host_default(K.n).name == "pardiso"


@pytest.mark.parametrize("library", ["missing", "broken"])
def test_without_mkl_the_default_is_superlu_with_one_info(library, tmp_path):
    """``DYNA_JAX_MKL_RT`` naming a missing file (MKL not found: ``"pardiso"`` not registered) or a file that is not a
    library (found, registered, but it does not load): the default of the CPU is SuperLU at every size, a
    factorization above `backends.SMALL` rows says why once per process at INFO, with the line that installs MKL, and
    nothing below; ``backend="pardiso"`` given still raises (unknown name, or the error of the load)."""
    path = tmp_path / "libmkl_rt.so"
    if library == "broken":
        path.write_text("not a library")
    code = ("import logging, io, json\n"
            "stream = io.StringIO(); handler = logging.StreamHandler(stream)\n"
            "log = logging.getLogger('dyna_jax.linalg.backends')\n"
            "log.addHandler(handler); log.setLevel(logging.INFO)\n"
            "import dyna_jax as dj\n"
            "from dyna_jax.linalg import backends\n"
            "from helpers import clamped_beam\n"
            "small = clamped_beam()[1].stiffness()\n"
            "dj.linalg.factorize(small)\n"
            "before = stream.getvalue()\n"
            "K = clamped_beam(16, 4, 4)[1].stiffness()\n"
            "names = [dj.linalg.factorize(K).backend, dj.linalg.factorize(K).backend, dj.linalg.get_backend().name]\n"
            "try:\n"
            "    dj.linalg.get_backend('pardiso'); refused = ''\n"
            "except Exception as err:\n"
            "    refused = type(err).__name__\n"
            "infos = [line for line in stream.getvalue().splitlines() if 'SuperLU' in line]\n"
            "print(json.dumps({'n': K.n, 'registered': 'pardiso' in dj.linalg.backend_names(), 'names': names,\n"
            "                  'before': before, 'infos': infos, 'refused': refused}))\n")
    import json
    out = json.loads(child(code, DYNA_JAX_MKL_RT=str(path)).splitlines()[-1])
    assert out["n"] >= dj.linalg.backends.SMALL
    assert out["registered"] == (library == "broken")
    assert out["names"] == ["superlu"] * 3 and out["before"] == ""
    why = ("Intel MKL (libmkl_rt) was not found" if library == "missing" else
           f"Intel MKL was found but does not load ({path}: file too short)")
    assert out["infos"] == [f"{why}: the sparse factorizations of the CPU take SuperLU; PARDISO, the default when "
                            "Intel MKL is installed, factorizes 3 to 80 times faster from a few thousand dofs on: pip "
                            "install 'dyna-jax[pardiso]' (Intel MKL, x86-64 only)"]
    assert out["refused"] == ("ValueError" if library == "missing" else "OSError")


def test_pardiso_beside_another_openmp_runtime():
    """MKL loaded in a process that loaded GNU's libgomp first (torch is not in the environment of the tests: libgomp
    by ctypes, global, its runtime started by ``omp_set_num_threads`` and ``omp_get_max_threads``): ``libmkl_rt``
    then takes its GNU threading layer (``libmkl_gnu_thread``, on libgomp) instead of Intel's libiomp5, one OpenMP
    runtime in the process; a factorization by PARDISO on 4 threads solves as SuperLU does (to 1e-10, measured
    3.6e-15), and libgomp still answers after it."""
    import ctypes.util
    gomp = ctypes.util.find_library("gomp")
    if gomp is None:
        pytest.skip("libgomp not found")
    code = ("import ctypes, numpy as np\n"
            f"gomp = ctypes.CDLL({gomp!r}, mode=ctypes.RTLD_GLOBAL)\n"
            "gomp.omp_set_num_threads(3); first = gomp.omp_get_max_threads()\n"
            "import dyna_jax as dj\n"
            "from helpers import clamped_beam\n"
            "A = clamped_beam(24, 6, 6)[1].stiffness().to_scipy()\n"
            "b = np.arange(A.shape[0], dtype=float)\n"
            "x = dj.linalg.Pardiso(threads=4).factorize(A).solve(b)\n"
            "y = dj.linalg.get_backend('superlu').factorize(A).solve(b)\n"
            "maps = open('/proc/self/maps').read()\n"
            "print(first, gomp.omp_get_max_threads(), 'libmkl_gnu_thread' in maps, 'libiomp5' in maps, "
            "np.abs(x - y).max() / np.abs(y).max())\n")
    first, after, gnu_layer, iomp_mapped, gap = child(code).split()[-5:]
    assert (first, after, gnu_layer, iomp_mapped) == ("3", "3", "True", "False")
    assert float(gap) < 1e-10


def test_two_runs_on_the_same_threads_give_the_same_bits(large, monkeypatch):
    """The sequential solves of PARDISO (`_pardiso.SUBSTITUTIONS`, ``iparm(25) = 1``): two factorizations of the same
    matrix on the same number of threads, and three solves of one of them, give the same bits, in this process (4
    threads, and the default ones) and in another (a subprocess, the default threads); the static analysis of the large
    beam and its gradient too. With Intel's parallel solves (``iparm(25) = 0``) on 8 threads, 2 to 5 different solutions
    out of 5 solves of the same factors (measured on the beams n = 8 and 16 and the hollow cube h = 0.05 of the
    harness), whatever the METIS (serial or parallel); the factorizations themselves gave the same bits."""
    structure, tip = large
    monkeypatch.delenv("DYNA_JAX_SOLVER", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    A = structure.stiffness().to_scipy()
    b = np.arange(A.shape[0], dtype=float)
    for backend in (dj.linalg.Pardiso(threads=4), dj.linalg.Pardiso()):
        factors = backend.factorize(A)
        first, second, third = factors.solve(b), factors.solve(b), backend.factorize(A).solve(b)
        assert np.array_equal(first, second) and np.array_equal(first, third)
    code = ("import numpy as np, hashlib\n"
            "import dyna_jax as dj\n"
            "from helpers import clamped_beam\n"
            "A = clamped_beam(24, 6, 6)[1].stiffness().to_scipy()\n"
            "x = dj.linalg.Pardiso().factorize(A).solve(np.arange(A.shape[0], dtype=float))\n"
            "print(hashlib.sha1(x.tobytes()).hexdigest())\n")
    import hashlib
    assert child(code).splitlines()[-1] == hashlib.sha1(third.tobytes()).hexdigest()

    with_pardiso_threads(monkeypatch, None)                         # the default threads, by the default backend
    run = jax.jit(jax.value_and_grad(
        lambda E: dj.analysis.static_analysis(structure, {"steel.E": E}).displacement[tip, 2]))
    (u1, g1), (u2, g2) = (run(STEEL["E"]) for _ in range(2))
    assert np.array_equal(np.asarray(u1), np.asarray(u2)) and np.array_equal(np.asarray(g1), np.asarray(g2))


@pytest.mark.parametrize("given", [None, "200"])
def test_the_threads_of_mkl_sleep_after_a_call(given):
    """MKL starts its OpenMP with ``KMP_BLOCKTIME=0`` (`_pardiso.BLOCKTIME`) unless the variable is given, and the
    environment of the process is then as before (no ``KMP_BLOCKTIME`` for its children): after a factorization on 8
    threads its OpenMP threads use no CPU during 1 s of sleep (measured 0.0 s, against 1.25 s with Intel's 200 ms of
    spinning); a value given is honoured, and kept."""
    code = ("import os, time, resource, numpy as np\n"
            "import dyna_jax as dj\n"
            "from helpers import clamped_beam\n"
            "A = clamped_beam(24, 6, 6)[1].stiffness().to_scipy()\n"
            "dj.linalg.Pardiso(threads=8).factorize(A)\n"
            "def cpu():\n"
            "    r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime\n"
            "before = cpu(); time.sleep(1.0)\n"
            "print(os.environ.get('KMP_BLOCKTIME'), cpu() - before)\n")
    environment = {} if given is None else {"KMP_BLOCKTIME": given}
    blocktime, spent = child(code, **environment).split()[-2:]
    assert blocktime == str(given)
    if given is None:
        assert float(spent) < 0.2


def test_the_default_threads(large, monkeypatch):
    """`Pardiso` with ``threads=None`` takes MKL's number of cores up to `_pardiso.THREADS` (8), or MKL's own setting
    when ``MKL_NUM_THREADS`` is set (read by MKL at its load); the factorization records the threads of its calls."""
    lib = _pardiso.library()
    A = large[0].stiffness().to_scipy()
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    expected = max(1, min(lib.MKL_Get_Max_Threads(), _pardiso.THREADS))
    assert _pardiso.default_threads() == expected
    assert dj.linalg.Pardiso().factorize(A).threads == expected
    assert dj.linalg.Pardiso(threads=3).factorize(A).threads == 3
    monkeypatch.setenv("MKL_NUM_THREADS", "3")
    assert _pardiso.default_threads() is None
    assert dj.linalg.Pardiso().factorize(A).threads == lib.MKL_Get_Max_Threads()
