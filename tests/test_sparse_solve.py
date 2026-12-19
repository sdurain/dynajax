"""Differentiable sparse solves: values, derivatives of any order, vmap, factorization reuse, errors; each one by
SuperLU and by PARDISO (when MKL is installed: `helpers.SPARSE_BACKENDS`)."""
import os
import threading
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box
from dyna_jax.linalg import SparseMatrix, SparsePattern
from helpers import SPARSE_BACKENDS, directional_fd, relative_error, with_pardiso_threads


@pytest.fixture(params=SPARSE_BACKENDS)
def backend(request, monkeypatch):
    """The name of a sparse direct solver (PARDISO on `helpers.PARDISO_THREADS` threads)."""
    if request.param == "pardiso":
        with_pardiso_threads(monkeypatch)
    return request.param


def unsymmetric_matrix(n=60, density=0.08, seed=0):
    """Random diagonally dominant unsymmetric sparse matrix (exercises the transposed solves)."""
    rng = np.random.default_rng(seed)
    mask = rng.random((n, n)) < density
    np.fill_diagonal(mask, True)
    rows, cols = np.nonzero(mask)
    pattern, slots = SparsePattern.from_coordinates(rows, cols, n)
    values = np.zeros(pattern.nnz)
    values[slots] = rng.standard_normal(rows.size) + np.where(rows == cols, 2.0 * n * density + 2.0, 0.0)
    return SparseMatrix(jnp.asarray(values), pattern)



def test_diagonal_matches_scipy_under_jit_vmap_and_grad():
    """``SparseMatrix.diagonal`` against SciPy's, on a matrix whose pattern misses some diagonal entries
    (zeros there) and on an assembled stiffness; then jit, vmap over the values and the gradient."""
    rng = np.random.default_rng(4)
    n = 40
    mask = rng.random((n, n)) < 0.1
    mask[(np.arange(n) + 1) % n, np.arange(n)] = True           # no empty column
    mask[np.arange(0, n, 3), np.arange(0, n, 3)] = False         # a third of the diagonal not stored
    rows, cols = np.nonzero(mask)
    pattern, slots = SparsePattern.from_coordinates(rows, cols, n)
    values = np.zeros(pattern.nnz)
    values[slots] = rng.standard_normal(rows.size)
    A = SparseMatrix(jnp.asarray(values), pattern)
    np.testing.assert_array_equal(np.asarray(A.diagonal()), A.to_scipy().diagonal())
    assert not np.asarray(A.diagonal())[::3].any()

    setup = dj.model.Setup(box(3, 2, 2, tet_from_x=0.5))
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    K = setup.build().stiffness()
    np.testing.assert_array_equal(np.asarray(jax.jit(SparseMatrix.diagonal)(K)), K.to_scipy().diagonal())

    batch = jnp.stack([A.values, 2.0 * A.values])
    diagonals = jax.vmap(lambda v: A.with_values(v).diagonal())(batch)
    np.testing.assert_array_equal(np.asarray(diagonals), [A.to_scipy().diagonal(), 2.0 * A.to_scipy().diagonal()])

    weights = jnp.asarray(rng.standard_normal(n))
    gradient = jax.grad(lambda v: weights @ A.with_values(v).diagonal())(A.values)
    on = np.asarray(pattern.rows) == np.asarray(pattern.cols)
    np.testing.assert_array_equal(np.asarray(gradient),
                                  np.where(on, np.asarray(weights)[np.asarray(pattern.rows)], 0.0))


def test_solve_matches_dense_solver(backend):
    A = unsymmetric_matrix()
    b = jnp.asarray(np.random.default_rng(1).standard_normal(A.n))
    np.testing.assert_allclose(dj.linalg.factorize(A, backend).solve(b), np.linalg.solve(np.asarray(A.todense()), b),
                               rtol=1e-11)


def test_gradient_with_respect_to_values_and_rhs_matches_finite_differences(backend):
    A = unsymmetric_matrix()
    b = jnp.asarray(np.random.default_rng(2).standard_normal(A.n))
    w = jnp.asarray(np.random.default_rng(3).standard_normal(A.n))

    def loss(args):
        values, rhs = args
        return jnp.dot(w, dj.linalg.factorize(A.with_values(values), backend).solve(rhs)) ** 2

    args = (A.values, b)
    grad = jax.grad(loss)(args)
    direction = (jnp.asarray(np.random.default_rng(4).standard_normal(A.nnz)),
                 jnp.asarray(np.random.default_rng(5).standard_normal(A.n)))
    exact = sum(float(jnp.vdot(g, d)) for g, d in zip(grad, direction))
    assert abs(exact - directional_fd(loss, args, direction, 1e-6)) < 1e-7 * abs(exact)


def test_second_order_hessian_vector_product(backend):
    A = unsymmetric_matrix()
    b = jnp.asarray(np.random.default_rng(6).standard_normal(A.n))
    loss = lambda values: jnp.sum(dj.linalg.factorize(A.with_values(values), backend).solve(b) ** 3)
    v = jnp.asarray(np.random.default_rng(7).standard_normal(A.nnz))
    hvp = jax.jvp(jax.grad(loss), (A.values,), (v,))[1]
    fd = directional_fd(jax.grad(loss), A.values, v, 1e-6)
    assert relative_error(hvp, fd) < 1e-6


def test_multiple_rhs_and_scan_reuse_one_factorization(backend):
    A = unsymmetric_matrix()
    B = jnp.asarray(np.random.default_rng(8).standard_normal((A.n, 5)))
    before = dj.linalg.STORE.created
    fac = dj.linalg.factorize(A, backend)
    X = fac.solve(B)
    _, xs = jax.lax.scan(lambda c, b: (c, fac.solve(b)), 0.0, B.T)
    assert dj.linalg.STORE.created - before == 1
    np.testing.assert_allclose(X, np.linalg.solve(np.asarray(A.todense()), B), rtol=1e-11)
    np.testing.assert_allclose(xs.T, X, rtol=1e-13)


def test_vmap_over_matrices_factorizes_each_one(backend):
    A = unsymmetric_matrix()
    scales = jnp.asarray([1.0, 2.0, 3.0])
    b = jnp.ones(A.n)
    before = dj.linalg.STORE.created
    X = jax.vmap(lambda s: dj.linalg.factorize(A.with_values(A.values * s), backend).solve(b))(scales)
    assert dj.linalg.STORE.created - before == 3
    for s, x in zip(scales, X):
        np.testing.assert_allclose(x, np.linalg.solve(float(s) * np.asarray(A.todense()), b), rtol=1e-11)


def test_singular_structure_is_detected(backend):
    setup = dj.model.Setup(box(2, 1, 1))
    setup.material("unit", E=1.0, nu=0.3)
    K = setup.build().stiffness()                                      # free-floating: no displacement
    with pytest.raises(Exception, match="singular"):
        jax.block_until_ready(dj.linalg.factorize(K, backend).solve(jnp.ones(K.n)))


def test_evicted_factorization_raises_a_clear_error(backend):
    A = unsymmetric_matrix()
    old_count = dj.linalg.STORE.max_count
    try:
        dj.linalg.STORE.configure(max_count=1)
        first = dj.linalg.factorize(A, backend)
        dj.linalg.factorize(A.with_values(2.0 * A.values), backend)
        with pytest.raises(Exception, match="evicted"):
            jax.block_until_ready(first.solve(jnp.ones(A.n)))
    finally:
        dj.linalg.STORE.configure(max_count=old_count)


def test_a_solve_on_the_cpu_writes_into_the_buffer_of_xla(backend, on_the_cpu):
    """On the CPU, the host callback of a solve is a `jax.experimental.buffer_callback` that writes the solution into
    XLA's buffer (task P11, remedy R2: neither the arguments put into arrays of JAX nor the result copied out, as
    ``jax.pure_callback`` does): the lowered program of a solve, of its transpose (``jax.grad`` in b) and of a batch of
    columns calls ``xla_buffer_python_cpu_callback`` and never ``xla_ffi_python_cpu_callback``; the factorization keeps
    ``jax.pure_callback``. The solutions those of the dense solver to 1e-11. On the GPU, the factors of the host keep
    ``jax.pure_callback`` (`test_static_analysis.py`, the test of the GPU)."""
    A = unsymmetric_matrix()
    rng = np.random.default_rng(9)
    b, B = jnp.asarray(rng.standard_normal(A.n)), jnp.asarray(rng.standard_normal((A.n, 4)))
    fac = dj.linalg.factorize(A, backend)
    dense = np.asarray(A.todense())
    for fn, arg, expected in ((lambda fac, b: fac.solve(b), b, np.linalg.solve(dense, b)),
                              (lambda fac, B: fac.solve(B), B, np.linalg.solve(dense, B)),
                              (jax.grad(lambda fac, b: jnp.sum(fac.solve(b) ** 2), argnums=1), b,
                               2.0 * np.linalg.solve(dense.T, np.linalg.solve(dense, b)))):
        text = jax.jit(fn).lower(fac, arg).as_text()
        assert "xla_buffer_python_cpu_callback" in text and "xla_ffi_python_cpu_callback" not in text
        np.testing.assert_allclose(jax.jit(fn)(fac, arg), expected, rtol=1e-11)
    text = jax.jit(lambda A: dj.linalg.factorize(A, backend).handle).lower(A).as_text()
    assert "xla_ffi_python_cpu_callback" in text


def test_a_backend_that_solves_in_place_fails_instead_of_changing_xla_s_buffer(monkeypatch, on_the_cpu):
    """On the CPU the right-hand side of a solve is XLA's own buffer (task P11, remedy R2), read again after the solve:
    the backend gets it read-only, so that a backend registered by a user that would solve in place raises (at the
    reading of the result) and b is unchanged; SuperLU and PARDISO copy it (every other test)."""
    from dyna_jax.linalg import backends

    class InPlaceFactors:
        def __init__(self, factors):
            self._factors = factors

        def __getattr__(self, name):
            return getattr(self._factors, name)

        def solve(self, b, trans="N"):
            b[...] = self._factors.solve(b, trans=trans)
            return b

    class InPlace:
        name = "in place"

        def factorize(self, A):
            return InPlaceFactors(backends.SuperLU().factorize(A))

    monkeypatch.setitem(backends._BACKENDS, InPlace.name, InPlace())
    A = unsymmetric_matrix()
    b = jnp.asarray(np.random.default_rng(10).standard_normal(A.n))
    kept = np.array(b)
    fac = dj.linalg.factorize(A, InPlace.name)
    for solve in (fac.solve, partial(jax.jit(lambda fac, b: fac.solve(b)), fac)):
        with pytest.raises(Exception, match="read-only"):
            np.asarray(solve(b))
    np.testing.assert_array_equal(np.asarray(b), kept)


def test_one_factorization_takes_the_short_way_on_the_host(backend):
    """The host function of the solves (`linalg.factorization._solve_host`) with one handle (a scalar, or the [1] of
    ``vmap_method="expand_dims"``) solves b [n] or [k, n] as it is (task P11, remedy R1: one read of the store, no
    ``np.unique`` nor mask), bit for bit as the way of several handles (the same handle k times; a vector as the one
    column that main solved), trans "N" and "T"; the solutions of b's dtype whatever the backend returns (PARDISO
    float64 always)."""
    from dyna_jax.linalg import factorization

    A = unsymmetric_matrix()
    handle = np.asarray(dj.linalg.factorize(A, backend).handle)
    rng = np.random.default_rng(10)
    b, B = rng.standard_normal(A.n), rng.standard_normal((3, A.n))
    for trans in ("N", "T"):
        general = factorization._solve_host(trans, np.full(3, handle), B)
        np.testing.assert_array_equal(factorization._solve_host(trans, handle, B), general)
        np.testing.assert_array_equal(factorization._solve_host(trans, handle.reshape(1), B), general)
        one_column = dj.linalg.STORE.get(int(handle)).solve(b[:, None], trans=trans)[:, 0]     # main's way: [n, 1]
        np.testing.assert_array_equal(factorization._solve_host(trans, handle, b), one_column)
        for rhs in (b.astype(np.float32), B.astype(np.float32)):                      # b's dtype, as main's way
            assert factorization._solve_host(trans, handle, rhs).dtype == np.float32


# ------------------------------------------------------------------------------------------------ complex values
def test_the_real_paths_are_those_of_before(backend):
    """The solves of real matrices and real right-hand sides are those of before the complex values (task T02.1): the
    sparse solve [n] and [n, k] bit for bit the solve of the factors on the host, as main made it (a vector as one
    column [n, 1], the k columns together), its transposed solve too; the dense one bit for bit ``lu_solve`` of the LU
    of JAX; no complex
    type in their programs (``jax.make_jaxpr``). Against main ``32910fe`` itself (a script on both trees, not a test):
    the solutions, the gradients and a Hessian-vector product of SuperLU, PARDISO and the dense LU, and the static and
    transient analyses of `helpers.clamped_beam`, bit for bit."""
    from jax.scipy.linalg import lu_factor, lu_solve

    A = unsymmetric_matrix()
    rng = np.random.default_rng(14)
    b, B, c = jnp.asarray(rng.standard_normal(A.n)), jnp.asarray(rng.standard_normal((A.n, 3))), jnp.asarray(
        rng.standard_normal(A.n))
    fac = dj.linalg.factorize(A, backend)
    host = dj.linalg.STORE.get(int(fac.handle))
    np.testing.assert_array_equal(fac.solve(b), host.solve(np.asarray(b)[:, None], trans="N")[:, 0])
    np.testing.assert_array_equal(fac.solve(B), host.solve(np.asarray(B), trans="N"))
    y, = jax.linear_transpose(fac.solve, b)(c)
    np.testing.assert_array_equal(y, host.solve(np.asarray(c)[:, None], trans="T")[:, 0])
    dense = dj.linalg.factorize(A.todense())
    np.testing.assert_array_equal(dense.solve(b), lu_solve(lu_factor(A.todense()), b))
    for solve in (fac.solve, dense.solve):
        program = str(jax.make_jaxpr(solve)(b))
        assert "c128" not in program and "complex" not in program


#: The sparse direct solvers that factorize complex matrices (``dtypes`` of `linalg.backends`; task T02.1).
COMPLEX_BACKENDS = ["superlu"]


def complex_matrix(n=60, density=0.08, seed=0):
    """``(A, csc)``: a random sparse complex matrix, neither Hermitian nor symmetric (``scipy.sparse.random``, normal
    real and imaginary parts), its diagonal dominant with random phases; the `SparseMatrix` on the pattern of
    `SparsePattern.from_coordinates`, and its SciPy CSC."""
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    normal = lambda k: rng.standard_normal(k) + 1j * rng.standard_normal(k)
    A = sp.random(n, n, density=density, random_state=rng, data_rvs=normal, dtype=np.complex128)
    A = (A + sp.diags((2.0 * n * density + 2.0) * np.exp(2j * np.pi * rng.random(n)))).tocoo()
    pattern, slots = SparsePattern.from_coordinates(A.row, A.col, n)
    values = np.zeros(pattern.nnz, np.complex128)
    values[slots] = A.data
    return SparseMatrix(jnp.asarray(values), pattern), A.tocsc()


def complex_vector(n, seed):
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))


@pytest.mark.parametrize("backend", COMPLEX_BACKENDS)
def test_a_complex_matrix_against_scipy(backend):
    """A complex non-Hermitian matrix: its solves against ``scipy.sparse.linalg.spsolve`` (b complex, b real, B [n,
    3] complex: measured 4.9e-16 at most, tolerance 1e-12), and the transposed solve (``jax.linear_transpose`` of
    the solve, that of A^T, not of A^H) against ``spsolve(A.T, c)`` (measured 5.5e-16, tolerance 1e-12; 1.9 from
    the solve of A^H)."""
    import scipy.sparse.linalg as spla

    A, csc = complex_matrix()
    fac = dj.linalg.factorize(A, backend)
    b, c = complex_vector(A.n, 1), complex_vector(A.n, 2)
    B = jnp.stack([complex_vector(A.n, k) for k in (3, 4, 5)], axis=1)
    x = fac.solve(b)
    assert x.dtype == jnp.complex128
    assert relative_error(x, spla.spsolve(csc, np.asarray(b))) < 1e-12
    assert relative_error(fac.solve(b.real), spla.spsolve(csc, np.asarray(b.real))) < 1e-12
    assert relative_error(fac.solve(B), spla.spsolve(csc, np.asarray(B))) < 1e-12
    y, = jax.linear_transpose(fac.solve, b)(c)
    assert relative_error(y, spla.spsolve(csc.T.tocsc(), np.asarray(c))) < 1e-12
    assert relative_error(y, spla.spsolve(csc.conj().T.tocsc(), np.asarray(c))) > 1e-2       # A^H: not that one


@pytest.mark.parametrize("backend", COMPLEX_BACKENDS)
def test_the_derivatives_of_a_complex_solve(backend):
    """A real function of the complex solution, sum |x|^2, against real parameters of the values, A(t) = A (1 + t)
    entry by entry: its gradient along a random direction against central differences (step 1e-6; measured
    3.8e-10, tolerance 1e-6), ``jvp`` equal to ``grad`` (measured 0, tolerance 1e-12); and the same in a parameter
    of the right-hand side, b (1 + i s) (measured 1.5e-10)."""
    A, _ = complex_matrix()
    b = complex_vector(A.n, 6)

    def loss(t, s=0.0):
        x = dj.linalg.factorize(A.with_values(A.values * (1.0 + t)), backend).solve(b * (1.0 + 1j * s))
        return jnp.sum(x.real**2 + x.imag**2)

    t = jnp.zeros(A.nnz)
    direction = jnp.asarray(np.random.default_rng(7).standard_normal(A.nnz))
    gradient = jax.grad(loss)(t)
    exact = float(jnp.dot(gradient, direction))
    assert abs(exact - directional_fd(loss, t, direction, 1e-6)) < 1e-6 * abs(exact)
    tangent = jax.jvp(loss, (t,), (direction,))[1]
    assert abs(tangent - exact) < 1e-12 * abs(exact)
    by_s = lambda s: loss(t, s)
    gradient = jax.grad(by_s)(0.3)
    fd = (by_s(0.3 + 1e-6) - by_s(0.3 - 1e-6)) / 2e-6
    assert abs(gradient - fd) < 1e-6 * abs(fd)


def test_a_real_factorization_solves_a_complex_right_hand_side(backend):
    """Real factors (SuperLU, PARDISO, the dense LU) and a complex b [n] or [n, k]: x equals the two real solves of
    its real and imaginary parts (measured 0 with SuperLU and the dense LU, 4.1e-16 with PARDISO, whose two columns
    solved together are not those solved apart to the bit; tolerance 1e-15), complex128; its gradient flows through
    both (against central differences: measured 1.0e-9, tolerance 1e-6)."""
    errors = []
    A = unsymmetric_matrix()
    b = complex_vector(A.n, 8)
    B = jnp.stack([complex_vector(A.n, k) for k in (9, 10)], axis=1)
    for fac in (dj.linalg.factorize(A, backend), dj.linalg.factorize(A.todense())):
        x = fac.solve(b)
        assert x.dtype == jnp.complex128
        errors += [relative_error(x, fac.solve(b.real) + 1j * fac.solve(b.imag)),
                   relative_error(fac.solve(B), fac.solve(B.real) + 1j * fac.solve(B.imag))]
    loss = lambda values: jnp.sum(jnp.abs(dj.linalg.factorize(A.with_values(values), backend).solve(b)) ** 2)
    direction = jnp.asarray(np.random.default_rng(11).standard_normal(A.nnz))
    exact = float(jnp.dot(jax.grad(loss)(A.values), direction))
    fd = abs(exact - directional_fd(loss, A.values, direction, 1e-6)) / abs(exact)
    print(f"{backend}: columns {max(errors):.1e}, gradient {fd:.1e}")
    assert max(errors) <= 1e-15 and fd < 1e-6


def test_a_dense_complex_matrix_and_the_refused_types():
    """The dense LU of a complex matrix against ``numpy.linalg.solve`` (measured 0, tolerance 1e-12) and its
    transposed solve against that of A^T (measured 2.0e-16); float32 and complex64 values refused (sparse and dense),
    never cast."""
    A, csc = complex_matrix()
    dense = np.asarray(csc.todense())
    b, c = complex_vector(A.n, 12), complex_vector(A.n, 13)
    fac = dj.linalg.factorize(jnp.asarray(dense))
    assert relative_error(fac.solve(b), np.linalg.solve(dense, np.asarray(b))) < 1e-12
    y, = jax.linear_transpose(fac.solve, b)(c)
    assert relative_error(y, np.linalg.solve(dense.T, np.asarray(c))) < 1e-12
    for cast in (lambda x: x.real.astype(jnp.float32), lambda x: x.astype(jnp.complex64)):
        name = cast(A.values).dtype.name
        with pytest.raises(TypeError, match=f"sparse solves need float64 or complex128 values, got {name}"):
            dj.linalg.factorize(A.with_values(cast(A.values)))
        with pytest.raises(TypeError, match=f"dense solves need float64 or complex128 values, got {name}"):
            dj.linalg.factorize(cast(jnp.asarray(dense)))


def test_superlu_factorizes_on_its_own_thread(monkeypatch):
    """Every ``splu`` of `SuperLU` runs on the thread ``dyna_jax-superlu`` (eager, under ``jax.jit``, by its symmetric
    mode and its fall back to partial pivoting), and an error leaves it on the caller's side unchanged."""
    import scipy.sparse.linalg as spla

    threads = []
    splu = spla.splu

    def spy(*args, **kwargs):
        threads.append(threading.current_thread().name)
        return splu(*args, **kwargs)

    monkeypatch.setattr(dj.linalg.backends.spla, "splu", spy)
    A, _ = complex_matrix()
    jax.block_until_ready(dj.linalg.factorize(A).solve(jnp.ones(A.n)))
    jax.block_until_ready(jax.jit(lambda v: dj.linalg.factorize(A.with_values(v)).solve(jnp.ones(A.n)))(A.values))
    K = dj.model.Setup(box(3, 2, 2, 1.0, 0.5, 0.5))
    K.material("steel", E=210e9, nu=0.3, rho=7800.0)
    K.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    K = K.build().stiffness()
    dj.linalg.backends.SuperLU()._factorize_definite(K.to_scipy().tocsc())
    dj.linalg.backends.SuperLU()._factorize_definite((-K.to_scipy()).tocsc())       # not definite: falls back
    assert len(threads) == 5 and all(name.startswith("dyna_jax-superlu") for name in threads), threads
    with pytest.raises(dj.linalg.SingularMatrixError):
        dj.linalg.backends.SuperLU().factorize(A.with_values(A.values * 0).to_scipy().tocsc())


def test_superlu_factorizes_together_what_threads_ask_together(monkeypatch):
    """Two threads that factorize together get two threads of SuperLU that run together (each ``splu`` waits for the
    other at a barrier: one thread of SuperLU for both would break it), as before SuperLU had threads of its own
    (SciPy's ``splu`` releases the GIL); then a factorization takes an idle one again."""
    import scipy.sparse.linalg as spla

    barrier = threading.Barrier(2, timeout=30)
    threads = []
    splu = spla.splu

    def meeting(*args, **kwargs):
        threads.append(threading.current_thread().name)
        barrier.wait()
        return splu(*args, **kwargs)

    monkeypatch.setattr(dj.linalg.backends.spla, "splu", meeting)
    _, csc = complex_matrix()
    superlu = dj.linalg.backends.SuperLU()
    errors = []

    def factorize():
        try:
            superlu.factorize(csc)
        except Exception as err:                       # noqa: BLE001 - reported by the assertion below
            errors.append(err)

    callers = [threading.Thread(target=factorize) for _ in range(2)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()
    assert not errors and len(set(threads)) == 2, (errors, threads)
    monkeypatch.setattr(dj.linalg.backends.spla, "splu", splu)
    started = dj.linalg.backends._STARTED
    superlu.factorize(csc)
    assert dj.linalg.backends._STARTED == started


class _Interrupted:
    """The ``done`` of a `linalg.backends._Job` whose caller is interrupted (KeyboardInterrupt) while it waits, once
    the factorization has started."""

    def __init__(self, started):
        self.event, self.started = threading.Event(), started

    def set(self):
        self.event.set()

    def wait(self, timeout=None):
        self.started.wait(30.0)
        raise KeyboardInterrupt


def test_an_interrupted_caller_leaves_its_superlu_thread_busy_until_it_ends(monkeypatch):
    """A caller interrupted while its factorization runs (KeyboardInterrupt in the wait) does not put the thread of
    SuperLU back among the idle ones, where the next factorization would queue behind this one: the thread puts
    itself back when the factorization ends."""
    backends = dj.linalg.backends
    started, release, seen = threading.Event(), threading.Event(), []

    class Job(backends._Job):
        def __init__(self, make, A):
            super().__init__(make, A)
            self.done = _Interrupted(started)

    def slow(A):
        seen.append(backends._LOCAL.worker)
        started.set()
        release.wait(30.0)
        return A

    monkeypatch.setattr(backends, "_Job", Job)
    with pytest.raises(KeyboardInterrupt):
        backends._on_superlu_thread(slow, 1)
    worker, = seen
    assert worker is not None and worker not in backends._IDLE
    release.set()
    deadline = time.monotonic() + 10.0
    while worker not in backends._IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert worker in backends._IDLE


def test_superlu_after_its_threads_ended_and_a_clean_exit():
    """In a new process: a factorization (a thread of SuperLU starts), ``_stop_workers`` (what ``atexit`` runs: the
    threads end), a factorization again, which runs on the calling thread instead of waiting for a thread that has
    ended; factors left in the store and in a global at the exit. The process ends with status 0 and writes nothing
    on stderr (factors that die on another thread while theirs still runs leave an error of SciPy pending: status
    120, "Exception ignored in <stdout>", measured)."""
    import subprocess
    import sys

    script = (
        "import jax, numpy as np, scipy.sparse as sp\n"
        "jax.config.update('jax_enable_x64', True)\n"
        "import dyna_jax as dj\n"
        "from dyna_jax.linalg import backends\n"
        "A = (sp.random(40, 40, 0.1, random_state=0) + 10 * sp.eye(40)).tocsc()\n"
        "kept = backends.SuperLU().factorize(A)\n"
        "pattern, slots = dj.linalg.SparsePattern.from_coordinates(*A.nonzero(), 40)\n"
        "values = np.zeros(pattern.nnz); values[slots] = A[A.nonzero()].A1\n"
        "M = dj.linalg.SparseMatrix(jax.numpy.asarray(values), pattern)\n"
        "x = dj.linalg.factorize(M).solve(jax.numpy.ones(40)).block_until_ready()\n"
        "backends._stop_workers()\n"
        "late = backends.SuperLU().factorize(A)\n"
        "print('ok', backends._WORKERS[0].thread.is_alive(), np.allclose(late.solve(np.ones(40)), "
        "kept.solve(np.ones(40))))\n")
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300, env=env)
    noise = [line for line in done.stderr.splitlines() if "Exception ignored" in line or "Error" in line]
    assert done.returncode == 0 and done.stdout.split() == ["ok", "False", "True"] and not noise, (
        done.returncode, done.stdout, done.stderr[-2000:])


@pytest.mark.skipif(not os.path.exists("/proc/self/statm"), reason="reads the memory of the process from /proc")
def test_superlu_frees_factors_dropped_on_another_thread():
    """SciPy's SuperLU frees its factors only on the thread that made them: 30 factorizations of a 3-D Laplacian
    (5832 unknowns, 12 MB of factors each), asked from new threads and dropped on the main one, 2 kept. The memory
    of the process grows by 0.00 GB (measured; by 0.79 GB when SuperLU factorizes on the calling thread, SciPy
    1.18.1; tolerance 0.2 GB)."""
    import ctypes

    import scipy.sparse as sp

    libc = ctypes.CDLL(None)

    def resident():
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)                      # glibc: give the freed pages back before reading
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9

    m = 18
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    eye = sp.eye(m)
    A = (sp.kron(sp.kron(T, eye), eye) + sp.kron(sp.kron(eye, T), eye) + sp.kron(sp.kron(eye, eye), T)).tocsc()
    kept = []
    superlu = dj.linalg.backends.SuperLU(check_singular=False)
    before = resident()
    for k in range(30):
        thread = threading.Thread(target=lambda: kept.append(superlu.factorize((A * (1 + 1e-3 * k)).tocsc())))
        thread.start()
        thread.join()
        del kept[:-2]                                  # dropped on the main thread
    kept.clear()
    assert resident() - before < 0.2
