"""The sparse product ``A @ x`` (`linalg.SparseMatrix.__matmul__`, task P3, decision
``docs/decisions/2026-11-28-sparse-matvec.md``): its values against SciPy and against the formulation of before
(``segment_sum`` on the rows in CSC order), its derivatives against formulas written by hand, ``vmap`` against the
loop, ``jit``, the invariants of the patterns it relies on, and the analyses whose Krylov iterations it carries.

Three paths: the scatter-add (x [n], or fewer than ``CSR_COLUMNS`` columns, or a pattern computed in JAX), on the
CPU XLA's compressed-row kernel for x [n, k >= CSR_COLUMNS] (``K_WIDE`` columns here), and on the GPU when XLA's
operations are deterministic the sums over padded rows (tested here on the CPU, and its lowering for CUDA)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import static
from dyna_jax.linalg import SparseMatrix, SparsePattern
from dyna_jax.linalg import sparse
from dyna_jax.model import contact as model_contact
from helpers import STEEL, clamped_beam, pressed_block
from test_sparse_solve import unsymmetric_matrix

#: The columns of the wide products: the compressed-row path on the CPU.
K_WIDE = sparse.CSR_COLUMNS + 2


def before(A: SparseMatrix, x):
    """The product of before this task, written again here: a gather of x on the columns, a scatter-add on the rows
    (in CSC order, so unsorted)."""
    v = A.values if x.ndim == 1 else A.values[:, None]
    return jax.ops.segment_sum(v * x[A.pattern.cols], A.pattern.rows, num_segments=A.n)


def tet4_stiffness():
    setup = dj.model.Setup(box(4, 2, 2, cell_type="tet4"))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    return setup.build().stiffness()


def quad4_stiffness():
    setup = dj.model.Setup(rectangle(8, 4))
    setup.material("steel", **STEEL)
    setup.elements("plate", formulation="plane_stress", thickness=0.01)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    return setup.build().stiffness()


def eigen_bordered():
    """A matrix on the bordered pattern of the eigenvector tangents (`sparse._bordered_layout`: rows and columns
    computed in JAX), its values random."""
    K = clamped_beam()[1].stiffness()
    pattern, *_ = sparse._bordered_layout(K.pattern)
    values = jnp.asarray(np.random.default_rng(3).standard_normal(pattern.nnz))
    return SparseMatrix(values, pattern)


def lagrange_bordered():
    """A matrix on the bordered pattern of Lagrange multipliers (`static._bordered_matrix` of the pressed block with
    friction): K, random entries of G and scales, and the diagonal blocks read from a random linear map."""
    _, structure, _ = pressed_block("quad4", friction=0.3, method="lagrange")
    K = structure.stiffness()
    layout = static._layout(structure, K.pattern, model_contact._hook(structure).bordered)
    rng = np.random.default_rng(5)
    N = K.n + 2 * layout.component.size
    R = jnp.asarray(rng.standard_normal((N, N)))
    G = jnp.asarray(rng.standard_normal(layout.entry_row.size))
    scale = jnp.asarray(1.0 + rng.random(layout.component.size))
    return static._bordered_matrix(layout, K, G, scale, lambda z: R @ z)


@pytest.fixture(scope="module")
def matrices():
    """Every kind of pattern: built on the host (unsymmetric coordinates, hex8, tet4, quad4: the last three
    structurally symmetric) and computed in JAX (the two bordered systems)."""
    return {"unsymmetric": unsymmetric_matrix(), "hex8": clamped_beam()[1].stiffness(), "tet4": tet4_stiffness(),
            "quad4": quad4_stiffness(), "eigen bordered": eigen_bordered(), "lagrange bordered": lagrange_bordered()}


def operand(A, k, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.standard_normal(A.n if k is None else (A.n, k)))


def gap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


# ------------------------------------------------------------------------------------------------- values
@pytest.mark.parametrize("k", [None, 3, K_WIDE])
def test_the_product_equals_scipy_and_the_product_of_before_on_every_kind_of_pattern(matrices, k):
    """``A @ x`` against SciPy (``A.to_scipy() @ x``, the independent oracle) and against the formulation of before,
    x [n], [n, 3] and [n, K_WIDE], on the six patterns: within 1e-15 of max |y| (tolerance), measured identical bit
    for bit on the CPU on both paths (the compressed-row kernel adds the terms of a row in increasing columns, as
    the scatter-add and SciPy's CSC product do)."""
    for name, A in matrices.items():
        x = operand(A, k)
        y = A @ x
        assert y.shape == x.shape and y.dtype == jnp.float64, name
        assert gap(y, A.to_scipy() @ np.asarray(x)) <= 1e-15, name
        assert gap(y, before(A, x)) <= 1e-15, name
        if jax.default_backend() == "cpu":
            np.testing.assert_array_equal(np.asarray(y), np.asarray(before(A, x)), err_msg=name)


def test_the_patterns_built_on_the_host_carry_their_row_order_and_those_of_jax_do_not(matrices):
    """The invariants the product relies on, for each pattern: ``cols`` non-decreasing (CSC order); for a pattern
    built on the host its ``csr`` = (by_row, indptr[, indices]): ``by_row`` a permutation of the entries,
    ``rows[by_row]`` non-decreasing and starting at ``indptr``, the columns ``cols[by_row]`` increasing in each row, and
    equal to ``indices``, given only on the pattern that is not structurally symmetric (on the others they are
    ``rows``); the bordered patterns (computed in JAX) have none, and their product is the scatter-add."""
    for name, A in matrices.items():
        rows, cols = np.asarray(A.pattern.rows), np.asarray(A.pattern.cols)
        assert np.all(np.diff(cols) >= 0), name
        if "bordered" in name:
            assert A.pattern.csr is None, name
            continue
        by_row, indptr = (np.asarray(a) for a in A.pattern.csr[:2])
        assert (len(A.pattern.csr) == 3) == (name == "unsymmetric"), name
        indices = np.asarray(A.pattern.csr[2]) if len(A.pattern.csr) == 3 else rows
        assert sorted(by_row.tolist()) == list(range(A.nnz)), name
        assert np.all(np.diff(rows[by_row]) >= 0), name
        np.testing.assert_array_equal(indptr, np.searchsorted(rows[by_row], np.arange(A.n + 1)), err_msg=name)
        np.testing.assert_array_equal(indices, cols[by_row], err_msg=name)
        starts = np.zeros(A.nnz, bool)
        starts[indptr[:-1][indptr[:-1] < A.nnz]] = True
        assert np.all((np.diff(indices) > 0) | starts[1:]), name               # increasing within each row
        assert all(a.dtype == jnp.int32 for a in A.pattern.csr), name


def test_the_wide_product_takes_the_compressed_row_kernel_on_the_cpu_only_on_a_host_pattern(matrices):
    """The lowering for the CPU: one call of XLA's compressed-row kernel for x [n, K_WIDE] on a pattern of the host,
    none for x [n] or [n, 3], nor on a bordered pattern (no ``csr``); the lowering for the GPU of the same function
    has none (``jax.lax.platform_dependent`` keeps the branch of its platform)."""
    def calls(A, x, platform="cpu"):
        lowered = jax.jit(lambda A, x: A @ x).trace(A, x).lower(lowering_platforms=(platform,))
        return lowered.as_text().count("cpu_csr_sparse_dense_ffi")

    K = matrices["hex8"]
    assert calls(K, operand(K, K_WIDE)) == 1
    assert calls(K, operand(K, None)) == calls(K, operand(K, 3)) == 0
    assert calls(matrices["eigen bordered"], operand(matrices["eigen bordered"], K_WIDE)) == 0
    assert calls(K, operand(K, K_WIDE), "cuda") == 0


def test_the_padded_rows_of_the_deterministic_gpu_against_scipy_with_their_derivatives(matrices):
    """The formulation of the GPU when XLA is deterministic (`sparse._padded_rows`: gathers in row order and sums over
    rows padded to ``"row width"``), run here on the CPU, on the four patterns of the host: its width is the most
    entries of a row; the product against SciPy within 1e-15 of max |y| (tolerance; measured 4e-16: not bit for bit,
    the order of the sums is XLA's), x [n] and [n, 3]; its jvp, vjp (x_bar = A^T c, v_bar_p = c[row_p] x[col_p]) and
    the jvp of its vjp against the formulas of `test_the_derivatives_against_formulas_written_by_hand` (1e-14); vmap
    over the values equals the loop (1e-15)."""
    for name in ("hex8", "tet4", "quad4", "unsymmetric"):
        A = matrices[name]
        rows, cols = np.asarray(A.pattern.rows), np.asarray(A.pattern.cols)
        width = A.pattern.csc.derived("row width", sparse._row_width)
        assert width == np.bincount(rows).max(), name

        def product(v, x):
            return sparse._padded_rows(v, A.pattern.rows, A.pattern.cols, x, *A.pattern.csr, width=width)

        S = A.to_scipy()
        rng = np.random.default_rng(11)
        dv = jnp.asarray(rng.standard_normal(A.nnz))
        for k in (None, 3):
            x, dx, c = operand(A, k, 1), operand(A, k, 2), operand(A, k, 3)
            assert gap(product(A.values, x), S @ np.asarray(x)) <= 1e-15, name
            dS = A.with_values(dv).to_scipy()
            assert gap(jax.jvp(product, (A.values, x), (dv, dx))[1],
                       dS @ np.asarray(x) + S @ np.asarray(dx)) <= 1e-14, name
            v_bar, x_bar = jax.vjp(product, A.values, x)[1](c)
            c_, x_, dx_ = (np.asarray(a).reshape(A.n, -1) for a in (c, x, dx))
            assert gap(x_bar, S.T @ np.asarray(c)) <= 1e-14, name
            assert gap(v_bar, np.sum(c_[rows] * x_[cols], axis=1)) <= 1e-14, name
            _, (dv_bar, dx_bar) = jax.jvp(lambda v, x: jax.vjp(product, v, x)[1](c), (A.values, x), (dv, dx))
            assert gap(dx_bar, dS.T @ np.asarray(c)) <= 1e-14, name
            assert gap(dv_bar, np.sum(c_[rows] * dx_[cols], axis=1)) <= 1e-14, name
        scales = jnp.array([0.5, 1.0, 2.0])
        x = operand(A, None)
        batched = jax.vmap(lambda s: product(s * A.values, x))(scales)
        assert gap(batched, [np.asarray(product(s * A.values, x)) for s in scales]) <= 1e-15, name


def test_a_pad_adds_nothing_whatever_x_holds():
    """A pattern of 4 unknowns whose row 2 holds no entry (from coordinates: only an empty column is refused), x
    holding inf in the column of row 3 alone: the padded rows give the scatter-add's result exactly, row 2 zero and rows
    0 and 1 finite (their pads masked), row 3 inf; and the gradient of row 0 in the values equals the scatter-add's,
    finite on the entries of row 0 (the pads multiply a zero value by a zero of x)."""
    pattern, slots = SparsePattern.from_coordinates(np.array([0, 1, 3, 0]), np.array([0, 1, 2, 3]), 4)
    values = np.zeros(pattern.nnz)
    values[slots] = [2.0, 3.0, 5.0, 7.0]
    A = SparseMatrix(jnp.asarray(values), pattern)
    width = pattern.csc.derived("row width", sparse._row_width)
    x = jnp.array([1.0, 2.0, jnp.inf, 4.0])
    def padded(v, x):
        return sparse._padded_rows(v, pattern.rows, pattern.cols, x, *pattern.csr, width=width)

    np.testing.assert_array_equal(np.asarray(padded(A.values, x)), [30.0, 6.0, 0.0, np.inf])
    np.testing.assert_array_equal(np.asarray(padded(A.values, x)), np.asarray(before(A, x)))
    # the gradient of row 0 in the values: the scatter-add's exactly (a NaN where it has one: 0 times the inf of x on
    # the entry of row 3, the arithmetic of the reverse mode), finite on the entries of row 0 (x = 1 and 4 there)
    gradient = np.asarray(jax.grad(lambda v: padded(v, x)[0])(A.values))
    np.testing.assert_array_equal(gradient, np.asarray(jax.grad(lambda v: before(A.with_values(v), x)[0])(A.values)))
    assert np.all(np.isfinite(gradient[np.asarray(pattern.rows) == 0]))


def test_the_gpu_takes_the_padded_rows_when_xla_is_deterministic(matrices, monkeypatch):
    """`sparse._deterministic_gpu` reads ``--xla_gpu_deterministic_ops`` and ``--xla_gpu_exclude_nondeterministic_ops``
    in ``XLA_FLAGS`` (bare, ``=true``, the last occurrence of each); the lowering of ``A @ x`` for CUDA then has no
    scatter (the padded rows: gathers and sums), and has the scatter-add without them; the lowering for the CPU keeps
    the scatter-add for a vector either way."""
    K = matrices["hex8"]
    x = operand(K, None)

    def lowered(platform):
        return jax.jit(lambda A, x: A @ x).trace(K, x).lower(lowering_platforms=(platform,)).as_text()

    for flags, on in (("", False), ("--xla_gpu_deterministic_ops=false", False), ("--xla_gpu_deterministic_ops", True),
                      ("--xla_gpu_deterministic_ops=true", True),
                      ("--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=false", False),
                      ("--xla_cpu_use_thunk_runtime=true --xla_gpu_deterministic_ops=TRUE", True),
                      ("--xla_gpu_exclude_nondeterministic_ops=true", True),
                      ("--xla_gpu_exclude_nondeterministic_ops=false --xla_gpu_deterministic_ops=false", False)):
        monkeypatch.setenv("XLA_FLAGS", flags)
        assert sparse._deterministic_gpu() is on, flags
        assert ("scatter" in lowered("cuda")) is not on, flags
        assert "scatter" in lowered("cpu"), flags


def test_a_wrong_operand_is_refused():
    """x of another length than n, or of three dimensions: a ValueError that says the shapes (before, a gather
    clipped the indices in silence)."""
    A = unsymmetric_matrix()
    with pytest.raises(ValueError, match=r"A @ x: x must be \[60\] or \[60, k\], got \(59,\)"):
        A @ jnp.ones(59)
    with pytest.raises(ValueError, match=r"got \(60, 2, 2\)"):
        A @ jnp.ones((60, 2, 2))


# ------------------------------------------------------------------------------------------------- derivatives
@pytest.mark.parametrize("k", [None, K_WIDE])
def test_the_derivatives_against_formulas_written_by_hand(matrices, k):
    """For y = A(v) x: the ``jvp`` along (dv, dx) equals dA x + A dx computed by SciPy; the ``vjp`` of a cotangent c
    gives x_bar = A^T c (SciPy) and v_bar_p = sum_k c[row_p, k] x[col_p, k] (NumPy); the ``jvp`` of the ``vjp`` (the
    second order) equals dA^T c and sum_k c[row_p, k] dx[col_p, k]: within 1e-14 (tolerance; measured 0 to 4e-16), on
    a symmetric pattern (hex8) and on the unsymmetric one, both paths (x [n] and [n, K_WIDE])."""
    for name in ("hex8", "unsymmetric"):
        A = matrices[name]
        rng = np.random.default_rng(7)
        v, x = A.values, operand(A, k, 1)
        dv, dx, c = jnp.asarray(rng.standard_normal(A.nnz)), operand(A, k, 2), operand(A, k, 3)
        rows, cols = np.asarray(A.pattern.rows), np.asarray(A.pattern.cols)
        S, dS = A.to_scipy(), A.with_values(dv).to_scipy()

        def product(v, x):
            return A.with_values(v) @ x

        _, tangent = jax.jvp(product, (v, x), (dv, dx))
        assert gap(tangent, dS @ np.asarray(x) + S @ np.asarray(dx)) <= 1e-14, name
        v_bar, x_bar = jax.vjp(product, v, x)[1](c)
        c_, x_, dx_ = (np.asarray(a).reshape(A.n, -1) for a in (c, x, dx))
        assert gap(x_bar, S.T @ np.asarray(c)) <= 1e-14, name
        assert gap(v_bar, np.sum(c_[rows] * x_[cols], axis=1)) <= 1e-14, name
        _, (dv_bar, dx_bar) = jax.jvp(lambda v, x: jax.vjp(product, v, x)[1](c), (v, x), (dv, dx))
        assert gap(dx_bar, dS.T @ np.asarray(c)) <= 1e-14, name
        assert gap(dv_bar, np.sum(c_[rows] * dx_[cols], axis=1)) <= 1e-14, name


@pytest.mark.parametrize("k", [None, K_WIDE])
def test_vmap_equals_the_loop_and_jit_takes_the_matrix_as_an_argument_or_closed(matrices, k):
    """``jax.vmap`` over the values (3 scales), over x (3 operands) and over both equals the loop of single products
    within 1e-15 (measured identical); ``jax.jit`` with the matrix an argument and with a small matrix closed in the
    function gives the product of the eager call, bit for bit on the CPU (within 1e-15 on another device)."""
    A = matrices["hex8"]
    scales = jnp.array([0.5, 1.0, 2.0])
    xs = jnp.stack([operand(A, k, seed) for seed in range(3)])
    loop = np.stack([np.asarray(A.with_values(s * A.values) @ x) for s, x in zip(scales, xs)])
    both = jax.vmap(lambda s, x: A.with_values(s * A.values) @ x)(scales, xs)
    assert gap(both, loop) <= 1e-15
    over_values = jax.vmap(lambda s: A.with_values(s * A.values) @ xs[0])(scales)
    assert gap(over_values, [np.asarray(A.with_values(s * A.values) @ xs[0]) for s in scales]) <= 1e-15
    over_x = jax.vmap(lambda x: A @ x)(xs)
    assert gap(over_x, [np.asarray(A @ x) for x in xs]) <= 1e-15
    eager = np.asarray(A @ xs[0])
    for jitted in (jax.jit(lambda A, x: A @ x)(A, xs[0]), jax.jit(lambda x: A @ x)(xs[0])):
        if jax.default_backend() == "cpu":
            np.testing.assert_array_equal(np.asarray(jitted), eager)
        else:                                          # another device may fuse the sums in another order
            assert gap(jitted, eager) <= 1e-15


# ------------------------------------------------------------------------------------------------- the analyses
@pytest.fixture
def with_the_product_of_before(monkeypatch):
    """A context in which ``SparseMatrix.__matmul__`` is the product of before (`before`), the compiled programs
    cleared on the way in and out (a program compiled with the other product would be reused otherwise)."""
    class Before:
        def __enter__(self):
            jax.clear_caches()
            monkeypatch.setattr(SparseMatrix, "__matmul__", before)

        def __exit__(self, *exc):
            monkeypatch.undo()
            jax.clear_caches()

    return Before()


@pytest.mark.slow
def test_the_analyses_on_their_krylov_iterations_are_those_of_the_product_of_before(with_the_product_of_before):
    """The Krylov paths unchanged by the product: ``static_analysis`` of the cantilever with ``preconditioner=
    "jacobi"`` (its displacement within 1e-12 of the largest, the same Newton steps), 20 steps of an implicit transient
    with Jacobi (1e-11), and the tangents of 10 modes along a field of E per cell (`linalg.eigen`, products [n, 10] on
    the compressed-row path of the CPU: 1e-12), against the same analyses with the product of before. Measured
    identical bit for bit on the CPU; on the GPU (the padded rows of its deterministic mode) 2.8e-14, 2.0e-14 and
    3.8e-14 (the frequencies 4.4e-15), the same Newton steps."""
    _, structure = clamped_beam()
    tip = int(structure.mesh.node_sets["x1"][0])
    t = np.linspace(0.0, 2e-3, 21)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}
    jacobi = dj.analysis.transient_settings(preconditioner="jacobi")

    def analyses():
        static_ = dj.analysis.static_analysis(structure, preconditioner="jacobi")
        transient = dj.analysis.transient_analysis(structure, None, path, settings=jacobi)

        def modes(E):
            values = {"steel.E": E}
            result = dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), 10)
            return result.frequencies, result.modes

        # E per cell along a direction that is not uniform: it changes the shapes (a uniform E would only scale the
        # frequencies, the tangent of the mass-normalised modes then zero to round-off)
        E = jnp.full(structure.n_cells, STEEL["E"])
        direction = 1e9 * jnp.asarray(np.random.default_rng(13).standard_normal(structure.n_cells))
        _, tangents = jax.jvp(modes, (E,), (direction,))
        return (np.asarray(static_.displacement), int(np.sum(static_.iterations)),
                np.asarray(transient.displacement[:, tip]), [np.asarray(a) for a in tangents])

    now = analyses()
    with with_the_product_of_before:
        then = analyses()
    assert now[1] == then[1]
    assert gap(now[0], then[0]) <= 1e-12
    assert gap(now[2], then[2]) <= 1e-11
    assert gap(now[3][0], then[3][0]) <= 1e-12 and gap(now[3][1], then[3][1]) <= 1e-12


# ------------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_the_product_on_the_gpu_equals_the_cpu_and_repeats_bit_for_bit():
    """K of a hex8 cantilever of 24 x 4 x 4 cells: ``A @ x`` on the GPU equals the CPU within 1e-15 of max |y|, x [n]
    and [n, K_WIDE]; in the GPU mode of the tests (``--xla_gpu_deterministic_ops=true``) two runs are identical bit
    for bit."""
    _, structure = clamped_beam(24, 4, 4, 2.4, 0.4, 0.4)
    K = structure.stiffness()
    product = jax.jit(lambda A, x: A @ x)
    for k in (None, K_WIDE):
        x = np.asarray(operand(K, k))
        with jax.default_device(jax.devices("cpu")[0]):
            cpu = np.asarray(product(jax.device_put(K, jax.devices("cpu")[0]), jnp.asarray(x)))
        gpu_K, gpu_x = jax.device_put((K, x), jax.devices("gpu")[0])
        first, second = (product(gpu_K, gpu_x) for _ in range(2))
        assert next(iter(first.devices())).platform == "gpu"
        assert gap(first, cpu) <= 1e-15
        np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
