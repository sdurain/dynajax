"""The modes by LOBPCG, ``modal_settings(method="lobpcg")`` (task T01.4, decision
``docs/decisions/2026-12-11-lobpcg.md``): against SciPy (ARPACK and LAPACK, independent oracles), a free structure (six
rigid-body modes, two systems of units), the derivatives of the one rule (finite differences, the dense method's
bordered solves), the solves that JAX eliminates, ``jax.vmap`` and ``jax.jit``, the refusals, the default of each
device, the GPU against the CPU.

The models: the hex8 cantilever of the helpers (216 free dofs, distinct frequencies), the beam of the benchmarks
(``box(4 n, n, n, 4.0, 1.0, 1.0)`` clamped at x = 0, n = 3: 576 free dofs, a square section whose bending modes come
in pairs), and the free hex20 beam of ``test_modal.py``.
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.linalg as spla

import dyna_jax as dj
from box import box
from devices import gpu_equals_cpu
from helpers import STEEL, clamped_beam, directional_fd, random_like, tree_dot
from dyna_jax.linalg import _devices, _lobpcg, eigen
from dyna_jax.linalg.eigen import SHIFT_FRACTION, _backward_errors, _shift

LOBPCG = dj.analysis.modal_settings(method="lobpcg")
DENSE = dj.analysis.modal_settings(method="dense")
N_MODES = 5
VALUES = {f"steel.{key}": value for key, value in STEEL.items()}
#: The step of the central differences along the directions of ``test_modal.py`` (E by 1e9, rho by 10 per cell): 1e-2,
#: not its 1e-3. The modes of LOBPCG are exact to about 1e-11 (its backward errors stop at round-off, 1e3 eps), and a
#: relative step of 5e-6 in E turns that into 2e-6 of the differences (measured: 1.9e-6 on the weighted sum of the
#: modes, 4.7e-6 on the second derivative); at 1e-2, 2.5e-7 and 8.3e-7.
STEP = 1e-2


def bench_beam(n=3):
    """The beam of the benchmarks (`bench/cases.py`): ``box(4 n, n, n, 4.0, 1.0, 1.0)`` in hex8, steel, clamped at
    x = 0; its K and M on the free dofs."""
    setup = dj.model.Setup(box(4 * n, n, n, 4.0, 1.0, 1.0))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    return structure.stiffness(), structure.mass()


def arpack(K, M, k):
    """The k lowest eigenpairs by SciPy's ARPACK in shift-invert mode (the default shift), M-normalised, ascending."""
    Ks, Ms = K.to_scipy(), M.to_scipy()
    shift = -SHIFT_FRACTION * np.max(Ks.diagonal() / Ms.diagonal())
    lam, phi = spla.eigsh(Ks, k=k, M=Ms, sigma=shift, which="LM", tol=0.0)
    order = np.argsort(lam)
    phi = phi[:, order]
    return lam[order], phi / np.sqrt(np.einsum("ik,ik->k", phi, Ms @ phi))


# ------------------------------------------------------------------------------------------ 1. against SciPy
def test_the_modes_of_the_cantilever_match_arpack_and_lapack():
    """The 10 modes of the cantilever (216 free dofs, distinct frequencies, 63 iterations): the eigenvalues within
    6.4e-12 of ARPACK and 4.4e-12 of SciPy's dense ``eigh`` (tolerance rtol 1e-9); each mode that of ARPACK,
    |phi^T M phi_ref| = 1 within 5.6e-16 (tolerance 1e-8); phi^T M phi = I within 5.2e-15 (1e-10); the backward errors
    of `_backward_errors` at most 4.1e-13 (1e-10)."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    result = dj.analysis.modal_analysis(K, M, 10, settings=LOBPCG)
    lam, phi = np.asarray(result.eigenvalues), np.asarray(result.modes)
    reference, modes = arpack(K, M, 10)
    dense = scipy.linalg.eigh(np.asarray(K.todense()), np.asarray(M.todense()), eigvals_only=True)[:10]
    np.testing.assert_allclose(lam, reference, rtol=1e-9)
    np.testing.assert_allclose(lam, dense, rtol=1e-9)
    Ms = M.to_scipy()
    np.testing.assert_allclose(np.abs(np.einsum("ik,ik->k", phi, Ms @ modes)), 1.0, atol=1e-8)
    np.testing.assert_allclose(phi.T @ (Ms @ phi), np.eye(10), atol=1e-10)
    assert _backward_errors(K.to_scipy(), Ms, lam, phi).max() < 1e-10


def test_the_modes_of_the_bench_beam_match_arpack_by_subspace():
    """The 10 modes of the beam of the benchmarks (n = 3, 576 free dofs, 70 iterations; its square section gives pairs
    of bending modes 1e-10 apart): the eigenvalues within 6.3e-12 of ARPACK and 6.8e-11 of the dense ``eigh`` (ARPACK
    is as far from it; tolerance rtol 1e-9); the 10 modes span the space of ARPACK's (the cosines of the principal
    angles in M, the singular values of phi^T M phi_ref, within 1.7e-15 of 1; tolerance 1e-8: the 10th and 11th
    frequencies are 1 % apart; mode by mode, the pairs mix); phi^T M phi = I within 3.7e-15 (1e-10); the backward
    errors at most 1.1e-12 (1e-10)."""
    K, M = bench_beam(3)
    result = dj.analysis.modal_analysis(K, M, 10, settings=LOBPCG)
    lam, phi = np.asarray(result.eigenvalues), np.asarray(result.modes)
    reference, modes = arpack(K, M, 10)
    dense = scipy.linalg.eigh(np.asarray(K.todense()), np.asarray(M.todense()), eigvals_only=True)[:10]
    np.testing.assert_allclose(lam, reference, rtol=1e-9)
    np.testing.assert_allclose(lam, dense, rtol=1e-9)
    Ms = M.to_scipy()
    cosines = np.linalg.svd(phi.T @ (Ms @ modes), compute_uv=False)
    np.testing.assert_allclose(cosines, 1.0, atol=1e-8)
    np.testing.assert_allclose(phi.T @ (Ms @ phi), np.eye(10), atol=1e-10)
    assert _backward_errors(K.to_scipy(), Ms, lam, phi).max() < 1e-10


# ------------------------------------------------------------------------------------------- 2. a free structure
def test_a_free_structure_gives_six_rigid_modes_in_any_units():
    """The free hex20 beam of ``test_modal.py`` (no displacement, 783 dofs), 12 modes, in SI and in mm-t-s (482 and
    492 iterations: Jacobi on a slender beam of quadratic cells): 6 eigenvalues at most 1.05e-10 of lambda_7
    (tolerance 1e-9); their space that of the dense ``eigh`` (``scipy.linalg.subspace_angles``, at most 5.1e-11 rad;
    tolerance 1e-6); the modes 7 to 12 within 2.9e-11 of the dense ``eigh`` (rtol 1e-9), and the same in both systems
    of units within 1.8e-11 (rtol 1e-9): the preconditioner takes the shift of the scale of the problem."""
    mesh = box(8, 2, 2, 0.4, 0.04, 0.03).with_degree(2)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    structure = setup.build()
    eigenvalues = {}
    for units, values, metre in (("SI", {"steel.E": 210e9, "steel.nu": 0.3, "steel.rho": 7850.0}, 1.0),
                                 ("mm", {"steel.E": 210e3, "steel.nu": 0.3, "steel.rho": 7.85e-9}, 1e3)):
        scaled = structure.with_nodes(jnp.asarray(mesh.nodes * metre))
        K, M = scaled.stiffness(values), scaled.mass(values)
        result = dj.analysis.modal_analysis(K, M, 12, settings=LOBPCG)
        lam, phi = np.asarray(result.eigenvalues), np.asarray(result.modes)
        dense, vectors = scipy.linalg.eigh(np.asarray(K.todense()), np.asarray(M.todense()))
        assert np.abs(lam[:6]).max() < 1e-9 * lam[6] and lam[6] > 0
        assert np.max(scipy.linalg.subspace_angles(phi[:, :6], vectors[:, :6])) < 1e-6
        np.testing.assert_allclose(lam[6:], dense[6:12], rtol=1e-9)
        eigenvalues[units] = lam
    np.testing.assert_allclose(eigenvalues["mm"][6:], eigenvalues["SI"][6:], rtol=1e-9)


# ------------------------------------------------------------------------------------------- 3. the derivatives
def test_the_eigenvalue_derivatives_are_exact_for_homogeneous_scaling():
    """lambda is proportional to E / rho: dlambda/dE = lambda / E and dlambda/drho = -lambda / rho, measured within
    3.4e-11 and 3.3e-16 (tolerance rtol 1e-9; test_modal's 1e-10 for Lanczos: the modes of LOBPCG are exact to about
    1e-11, and dlambda/dE = phi^T dK phi is linear in their error)."""
    _, structure = clamped_beam()

    def lam(values):
        return dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), N_MODES,
                                          settings=LOBPCG).eigenvalues

    eigenvalues = np.asarray(lam(VALUES))
    jac = jax.jacrev(lam)(VALUES)
    np.testing.assert_allclose(jac["steel.E"], eigenvalues / STEEL["E"], rtol=1e-9)
    np.testing.assert_allclose(jac["steel.rho"], -eigenvalues / STEEL["rho"], rtol=1e-9)


def test_the_eigenvector_derivatives_match_finite_differences_in_both_modes():
    """A weighted sum of the modes, E and rho per cell: the jvp within 2.5e-7 of central differences of step `STEP`
    (tolerance rtol 1e-6), the gradient within 1.4e-13 of the jvp (1e-10), under ``jax.jit``."""
    _, structure = clamped_beam()
    field = {"steel.E": jnp.full(structure.n_cells, STEEL["E"]), "steel.nu": STEEL["nu"],
             "steel.rho": jnp.full(structure.n_cells, STEEL["rho"])}
    weights = jnp.asarray(np.random.default_rng(0).standard_normal((structure.dofmap.n_free, N_MODES)))

    @jax.jit
    def output(values):
        result = dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), N_MODES,
                                            settings=LOBPCG)
        return jnp.sum(weights * result.modes) + jnp.sum(result.eigenvalues) * 1e-6

    direction = random_like(field, seed=1)
    direction = {"steel.E": direction["steel.E"] * 1e9, "steel.nu": 0.0, "steel.rho": direction["steel.rho"] * 10.0}
    fd = directional_fd(output, field, direction, STEP)
    forward = float(jax.jvp(output, (field,), (direction,))[1])
    reverse = tree_dot(jax.grad(output)(field), direction)
    np.testing.assert_allclose(forward, fd, rtol=1e-6)
    np.testing.assert_allclose(reverse, forward, rtol=1e-10)


def test_the_second_derivative_of_an_eigenvalue():
    """d2 lambda / dE_a dE_b through the eigenvector derivatives (the conjugate gradients differentiated again): the
    Hessian-vector product within 1.3e-10 of that of the dense method (its bordered systems by LU), relative to the
    largest (tolerance 1e-8), and within 8.3e-7 of central differences of the gradient of step `STEP` (tolerance 2e-6:
    the differences carry the round-off of LOBPCG's gradients over the step; 7.2e-7 at the step 3e-3, the dense
    method's own 8.2e-9; measured 11/12, CPU)."""
    _, structure = clamped_beam(nx=4, ny=1, nz=2)
    field = jnp.full(structure.n_cells, STEEL["E"])

    def first_eigenvalue(settings):
        def of(E):
            values = {"steel.E": E}
            return dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), 2,
                                              settings=settings).eigenvalues[0]
        return of

    v = jnp.asarray(np.random.default_rng(2).standard_normal(structure.n_cells)) * 1e9
    hvp, dense = (np.asarray(jax.jvp(jax.grad(first_eigenvalue(settings)), (field,), (v,))[1])
                  for settings in (LOBPCG, DENSE))
    fd = directional_fd(jax.grad(first_eigenvalue(LOBPCG)), field, v, STEP)
    assert np.abs(hvp - dense).max() < 1e-8 * np.abs(dense).max()
    assert np.abs(hvp - fd).max() < 2e-6 * np.abs(fd).max()


def test_the_tangents_of_the_modes_equal_those_of_the_dense_method():
    """The same bordered systems, two solvers: the tangents of the 5 modes along a change of E per cell, by the
    deflated conjugate gradient of LOBPCG and by the dense LU of ``"dense"``, within 5.7e-11 of their largest
    component (tolerance 1e-7)."""
    _, structure = clamped_beam()
    E = jnp.full(structure.n_cells, STEEL["E"])
    dE = random_like(E, seed=4) * 1e9

    def modes(settings):
        def of(E):
            values = {"steel.E": E}
            return dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), N_MODES,
                                              settings=settings).modes
        return np.asarray(jax.jvp(of, (E,), (dE,))[1])

    lobpcg, dense = modes(LOBPCG), modes(DENSE)
    np.testing.assert_allclose(lobpcg, dense, atol=1e-7 * np.abs(dense).max())


# ------------------------------------------------------------------------------------ 4. no useless solve
def test_a_frequency_gradient_solves_nothing_for_the_modes():
    """Selecting frequencies from the modal result: the program of the gradient holds no ``custom_linear_solve`` (the
    conjugate gradients of the tangents eliminated by JAX), and the gradient in a scale s of K is half the sum, within
    7.4e-14 (tolerance 1e-10); the gradient of a sum of the modes does solve."""
    _, structure = clamped_beam(nx=3, ny=1, nz=1)
    K, M = structure.stiffness(), structure.mass()

    def frequency_sum(scale):
        return dj.analysis.modal_analysis(scale * K, M, 3, settings=LOBPCG).frequencies.sum()

    jaxpr = str(jax.make_jaxpr(jax.grad(frequency_sum))(1.0))
    assert "custom_linear_solve" not in jaxpr and "while" in jaxpr            # the loop of LOBPCG is there
    value, grad = jax.jit(jax.value_and_grad(frequency_sum))(1.0)
    np.testing.assert_allclose(grad, 0.5 * value, rtol=1e-10)
    modes = str(jax.make_jaxpr(jax.grad(lambda s: dj.analysis.modal_analysis(
        s * K, M, 3, settings=LOBPCG).modes.sum()))(1.0))
    assert "custom_linear_solve" in modes                                     # the modes do solve


# --------------------------------------------------------------------------------------- 5. vmap and jit
def test_vmap_equals_the_loop_and_jit_the_call():
    """Three values of E under ``jax.vmap`` (one while_loop; a case that has converged keeps its state while the
    others iterate): the eigenvalues and the modes equal those of a loop within 2e-12 to 5.3e-11 from run to run
    (relative to the largest of each case, of each mode), ``jax.jit`` the direct call within 1.5e-12. Tolerances 1e-9
    and 1e-8: not the 1e-12 of a direct method, because the round-off of another program (fused or batched) changes
    the path of the iterations, and the pairs stop at their tests (their eigenvalues exact to about 1e-11)."""
    _, structure = clamped_beam()

    def result(E):
        values = {"steel.E": E}
        out = dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), N_MODES, settings=LOBPCG)
        return out.eigenvalues, out.modes

    E = jnp.array([190e9, 210e9, 230e9])
    batched = jax.vmap(result)(E)
    looped = [result(e) for e in E]
    for i, tolerance in enumerate((1e-9, 1e-8)):
        expected = np.stack([np.asarray(case[i]) for case in looped])
        scale = np.abs(expected).max(axis=-2 if i else -1, keepdims=True)
        np.testing.assert_allclose(batched[i] / scale, expected / scale, rtol=0, atol=tolerance)
    compiled = jax.jit(result)(E[1])
    for got, expected in zip(compiled, looped[1]):
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9 * np.abs(expected).max())


# ------------------------------------------------------------------------------------------- 6. the refusals
@pytest.mark.parametrize("options, match", [
    ({"sigma": 1e6}, "^sigma: method='lobpcg' gives the lowest modes; the modes closest to a shift are those of "
                     r"method='lanczos' \(shift-invert\)$"),
    ({"lanczos_vectors": 20}, "^lanczos_vectors: settings of method='lanczos'; method='lobpcg' takes none$"),
    ({"backend": "superlu"}, "^backend: settings of method='lanczos'; method='lobpcg' takes none$"),
    ({"tol": 0.0}, "^tol=0 is ARPACK's machine precision; method='lobpcg' needs tol > 0$"),
    ({"tol": 1.0}, r"^tol of method='lobpcg' is a relative residual in \(0, 1\), got 1.0$"),
    ({"symmetric": False}, "^method='lobpcg' solves the real symmetric problem; complex modes"),
])
def test_the_settings_of_lanczos_are_refused(options, match):
    """The settings that LOBPCG does not take, refused by `modal_settings` before any matrix."""
    with pytest.raises(ValueError, match=match):
        dj.analysis.modal_settings(method="lobpcg", **options)


def test_what_needs_the_matrices_is_refused_by_modal_analysis():
    """Dense matrices, a block too large for the model (3 (n_modes + guard) >= n; with ``tol``, the dense method
    advised without it), free dofs without mass (concrete: by the check; under ``jax.jit``: by the report, when the
    result is read), a damping (complex modes). Under ``jax.jit``, each fault of the matrices by its own message
    (`_lobpcg.FAULTS`), LOBPCG making no iteration: a NaN in K, and an indefinite K (K - 2 max(diag K / diag M) M,
    whose diagonal makes the Jacobi preconditioner of K - shift M negative)."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    with pytest.raises(ValueError, match=r"^method='lobpcg' takes sparse matrices \(SparseMatrix\); dense matrices "
                                         r"\[n, n\] \(a reduced model\) are solved by method='dense'"):
        dj.analysis.modal_analysis(K.todense(), M.todense(), 3, settings=LOBPCG)
    with pytest.raises(ValueError, match=r"^method='lobpcg' needs 3 \(n_modes \+ guard\) = 3 \(60 \+ 12\) = 216 < n = "
                                         r"216; take method='dense'$"):
        dj.analysis.modal_analysis(K, M, 60, settings=LOBPCG)
    with pytest.raises(ValueError, match=r"^method='lobpcg' needs 3 \(n_modes \+ guard\) = 3 \(60 \+ 12\) = 216 < n = "
                                         r"216; take method='dense', without tol nor max_iterations$"):
        dj.analysis.modal_analysis(K, M, 60, settings=dj.analysis.modal_settings(method="lobpcg", tol=1e-8))
    rows, cols = np.asarray(M.pattern.rows), np.asarray(M.pattern.cols)
    massless = M.with_values(M.values.at[np.flatnonzero((rows == cols) & (rows == 0))].set(0.0))
    with pytest.raises(ValueError, match=r"^method='lobpcg' needs a positive definite M: 1 free dofs have no mass"):
        dj.analysis.modal_analysis(K, massless, 3, settings=LOBPCG)
    with pytest.raises(Exception, match="method='lobpcg': M is not positive definite in 1 of 1 cases"):
        np.asarray(jax.jit(lambda M: dj.analysis.modal_analysis(K, M, 3, settings=LOBPCG).eigenvalues)(massless))
    nan = K.with_values(K.values.at[0].set(jnp.nan))
    indefinite = K.with_values(K.values - 2.0 * float(dj.analysis.modal_analysis(K, M, 1).spectrum_scale) * M.values)
    for bad, (fault, message) in zip((nan, indefinite), [
            (1, r"K or M holds values that are not finite \(NaN or inf\) in 1 of 1 cases"),
            (3, r"the diagonal of K - shift M, its Jacobi preconditioner, is not positive in 1 of 1 cases: K is not "
                r"positive semi-definite .*take method='lanczos' with sigma")]):
        out = _lobpcg.lobpcg(bad, M, 3, _shift(np.asarray(bad.diagonal()), np.asarray(M.diagonal())), 1e-10, 2000, 0)
        assert (_lobpcg.FAULTS[int(out.fault)], int(out.iterations)) == (_lobpcg.FAULTS[fault], 0)
        with pytest.raises(Exception, match=f"method='lobpcg': {message}"):
            np.asarray(jax.jit(lambda K: dj.analysis.modal_analysis(K, M, 3, settings=LOBPCG).eigenvalues)(bad))
    with pytest.raises(ValueError, match="^method='lobpcg' solves the real symmetric problem; complex modes"):
        dj.analysis.modal_analysis(K, M, 3, C=K * 1e-5, settings=LOBPCG)


def test_an_iteration_that_does_not_converge_raises():
    """``max_iterations=2``: the report raises when the result is read (a host callback), naming the pairs, their
    residuals and what to do; never a wrong result in silence."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    settings = dj.analysis.modal_settings(method="lobpcg", max_iterations=2)
    with pytest.raises(Exception, match=r"method='lobpcg' did not converge in max_iterations=2 iterations: pairs 1, "
                                        r".* at relative residuals .*; raise max_iterations, loosen tol, or take "
                                        r"method='lanczos' \(ARPACK on the host\)"):
        np.asarray(dj.analysis.modal_analysis(K, M, 5, settings=settings).modes)


def test_tol_and_max_iterations_reach_the_iterations(caplog):
    """A loose ``tol`` (1e-4) stops earlier (35 iterations against 63 at the default 1e-10 on the cantilever) and still
    gives the eigenvalues within 3.8e-11 (tolerance 1e-6: the eigenvalue error is about the square of the residual);
    the INFO messages give the iterations, the block and the time."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        exact = np.asarray(dj.analysis.modal_analysis(K, M, 10, settings=LOBPCG).eigenvalues)
        loose = np.asarray(dj.analysis.modal_analysis(
            K, M, 10, settings=dj.analysis.modal_settings(method="lobpcg", tol=1e-4)).eigenvalues)
    np.testing.assert_allclose(loose, exact, rtol=1e-6)
    reports = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.linalg.eigen"]
    counts = [int(m.split(" iterations")[0].rsplit(" ", 1)[1]) for m in reports]
    assert len(counts) == 2 and counts[1] < counts[0]
    assert all("(block 14, jacobi preconditioner); 10 modes: " in m for m in reports)
    infos = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.analysis.modal"]
    on = _devices.platform((K, M))                                  # the GPU in the GPU mode (tools/check.sh --gpu)
    assert infos[0] == ("modal analysis: 10 modes, 216 dofs, lobpcg (jacobi preconditioner, block 14), shift auto, "
                        f"mass normalization, on {on}")
    assert infos[1].endswith(f"mass normalization, tol 0.0001, on {on}")


# ---------------------------------------------------------------------------------------- 7. the default
def test_the_default_of_sparse_matrices_follows_the_device(caplog, monkeypatch):
    """``method=None``: Lanczos on the CPU, LOBPCG on the GPU (simulated: `_devices.platform` replaced), without a
    WARNING, the same eigenvalues within 4.2e-13 (tolerance 1e-9); dense matrices take ``"dense"`` everywhere (within
    2.2e-12 of Lanczos, tolerance 1e-9); on the GPU the settings of Lanczos with ``method=None`` are refused, saying
    how to run ARPACK, and ``method="lanczos"`` runs them (``lanczos_vectors=20``: the eigenvalues of the default
    Lanczos, equal, tolerance 1e-12). Measured 11/12 on the CPU."""
    R, resolved = _devices.Resolved, _devices.resolved
    assert resolved("modal_analysis.method", None, "gpu", entry="modal_analysis") == R("lobpcg", "device", False)
    assert resolved("modal_analysis.method", None, "cpu", entry="modal_analysis") == R("lanczos", "host", False)
    assert resolved("modal_analysis.method", "lobpcg", "cpu", entry="modal_analysis") == R("lobpcg", "device", False)
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        monkeypatch.setattr(_devices, "platform", lambda trees: "cpu")        # K and M on the GPU in the GPU mode
        cpu = dj.analysis.modal_analysis(K, M, 6)
        monkeypatch.setattr(_devices, "platform", lambda trees: "gpu")
        gpu = dj.analysis.modal_analysis(K, M, 6)
        dense = dj.analysis.modal_analysis(K.todense(), M.todense(), 6)
    infos = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.analysis.modal"]
    assert infos[0].startswith("modal analysis: 6 modes, 216 dofs, lanczos (") and infos[0].endswith(", on cpu")
    assert infos[1] == ("modal analysis: 6 modes, 216 dofs, lobpcg (jacobi preconditioner, block 10), shift auto, "
                        "mass normalization, on gpu")
    assert infos[2].startswith("modal analysis: 6 modes, 216 dofs, dense") and infos[2].endswith(", on gpu")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and r.name.startswith("dyna_jax")]
    np.testing.assert_allclose(gpu.eigenvalues, cpu.eigenvalues, rtol=1e-9)
    np.testing.assert_allclose(dense.eigenvalues, cpu.eigenvalues, rtol=1e-9)
    with pytest.raises(ValueError, match=r"^lanczos_vectors: settings of method='lanczos'; method='lobpcg' takes none "
                                         r"\(the default on the gpu\); give method='lanczos' to run ARPACK on the "
                                         "host$"):
        dj.analysis.modal_analysis(K, M, 6, settings=dj.analysis.modal_settings(lanczos_vectors=20))
    with pytest.raises(ValueError, match=r"^sigma: method='lobpcg' gives the lowest modes.*\(the default on the gpu\)"):
        dj.analysis.modal_analysis(K, M, 6, settings=dj.analysis.modal_settings(sigma=1e6))
    lanczos = dj.analysis.modal_analysis(K, M, 6, settings=dj.analysis.modal_settings(method="lanczos",
                                                                                      lanczos_vectors=20))
    np.testing.assert_allclose(lanczos.eigenvalues, cpu.eigenvalues, rtol=1e-12)


def test_a_model_too_small_for_the_block_takes_the_dense_method_by_default(caplog, monkeypatch):
    """The default of the GPU (simulated) on the 216 dofs of the cantilever and 60 modes (a block of 72, 3 x 72 >= 216):
    ``"dense"``, said at INFO, its eigenvalues those of ``method="dense"`` (the same computation: rtol 1e-14, measured
    0), with a ``sigma`` too (which LOBPCG would refuse: the method is fitted before the settings are checked); with
    ``tol`` (a setting of LOBPCG, which the dense method refuses), the refusal says why the dense method was taken;
    ``method="lobpcg"`` refused, saying to take ``"dense"``. Above `DENSE_LIMIT` (lowered to 100 here) the default
    takes Lanczos on the host, with the WARNING of a fallback, its eigenvalues those of the CPU (equal, rtol 1e-12),
    and the refusal of ``"lobpcg"`` says to take ``"lanczos"``."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    monkeypatch.setattr(_devices, "platform", lambda trees: "cpu")
    lanczos = dj.analysis.modal_analysis(K, M, 60)
    monkeypatch.setattr(_devices, "platform", lambda trees: "gpu")
    with caplog.at_level(logging.INFO, logger="dyna_jax.analysis.modal"):
        small = dj.analysis.modal_analysis(K, M, 60)
    assert caplog.records[-1].getMessage().startswith("modal analysis: 60 modes, 216 dofs, dense")
    np.testing.assert_allclose(small.eigenvalues, dj.analysis.modal_analysis(K, M, 60, settings=DENSE).eigenvalues,
                               rtol=1e-14)
    shifted = [dj.analysis.modal_analysis(K, M, 60, settings=dj.analysis.modal_settings(method=method, sigma=1e6))
               for method in (None, "dense")]
    np.testing.assert_allclose(shifted[0].eigenvalues, shifted[1].eigenvalues, rtol=1e-14)
    with pytest.raises(ValueError, match=r"^tol: settings of method='lanczos' and 'arnoldi' \(ARPACK\); method='dense' "
                                         r"takes none \(method=None on the gpu takes 'dense' on these 216 dofs, too "
                                         r"few for the block of LOBPCG, its default: 3 \(60 \+ 12\) = 216 >= n\); give "
                                         "method='lanczos' to run ARPACK on the host$"):
        dj.analysis.modal_analysis(K, M, 60, settings=dj.analysis.modal_settings(tol=1e-8))
    with pytest.raises(ValueError, match=r"^method='lobpcg' needs 3 \(n_modes \+ guard\) = 3 \(60 \+ 12\) = 216 < "
                                         r"n = 216; take method='dense'$"):
        dj.analysis.modal_analysis(K, M, 60, settings=LOBPCG)
    monkeypatch.setattr(eigen, "DENSE_LIMIT", 100)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.analysis.modal"):
        hosted = dj.analysis.modal_analysis(K, M, 60)
    (warning,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warning.startswith("modal_analysis: 60 modes of 216 dofs (too many for the block of LOBPCG, 3 (60 + 12) >= "
                              "n, and above DENSE_LIMIT = ")                     # the value of modal.py, not patched
    assert ") has no path on the GPU yet: ARPACK and the factorization of K - sigma M run on the host" in warning
    assert caplog.records[-1].getMessage().startswith("modal analysis: 60 modes, 216 dofs, lanczos (")
    assert caplog.records[-1].getMessage().endswith(", on gpu, the lanczos on the host")
    np.testing.assert_allclose(hosted.eigenvalues, lanczos.eigenvalues, rtol=1e-12)
    with pytest.raises(ValueError, match=r"take method='lanczos' \(ARPACK on the host\)$"):
        dj.analysis.modal_analysis(K, M, 60, settings=LOBPCG)


def test_the_cache_of_lobpcg_holds_no_sparse_solver(tmp_path, caplog, monkeypatch):
    """``cache=`` with the default of the GPU (simulated): LOBPCG factorizes nothing, so its key holds no sparse solver
    and ``DYNA_JAX_SOLVER`` is not read (an unknown name computes, another name reads the file back, bit for bit); on
    the CPU, where the default is Lanczos, the unknown name is refused."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    path = tmp_path / "modes.npz"
    monkeypatch.setattr(_devices, "platform", lambda trees: "gpu")
    monkeypatch.setenv("DYNA_JAX_SOLVER", "nope")
    written = dj.analysis.modal_analysis(K, M, 6, cache=path)
    monkeypatch.setenv("DYNA_JAX_SOLVER", "superlu")
    with caplog.at_level(logging.INFO, logger="dyna_jax.analysis.modal"):
        read = dj.analysis.modal_analysis(K, M, 6, cache=path)
    assert any(r.getMessage().startswith(f"modal analysis: read from {path}") for r in caplog.records)
    np.testing.assert_array_equal(np.asarray(read.modes), np.asarray(written.modes))
    monkeypatch.setattr(_devices, "platform", lambda trees: "cpu")
    monkeypatch.setenv("DYNA_JAX_SOLVER", "nope")
    with pytest.raises(ValueError, match="unknown sparse solver 'nope'"):
        dj.analysis.modal_analysis(K, M, 6, cache=path)


# ---------------------------------------------------------------------------------------------- 8. the GPU
@pytest.mark.gpu
def test_the_modes_on_the_gpu_equal_the_cpu():
    """``modal_analysis(K, M, 10)`` of the cantilever: LOBPCG on the GPU, Lanczos on the CPU (``method=None`` on each):
    the frequencies within rtol 1e-9, the modes within 1e-7 of their largest component; the arrays of the GPU on the
    GPU. The derivative of a weighted sum of the modes along a direction of E per cell (the bordered systems: a
    conjugate gradient on the GPU, a factorization on the host on the CPU) within 1e-6. ``method="lobpcg"`` forced on
    both devices: equal within 1e-10. Measured (11/12, deterministic operations): the frequencies 1.7e-13, the modes
    2.2e-11, the derivative 2.4e-11 (0.35 s on the CPU, 0.41 s on the GPU, warm), LOBPCG on both 4.1e-12 and 8.0e-12."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    weights = jnp.asarray(np.random.default_rng(0).standard_normal((structure.dofmap.n_free, 10)))
    field = jnp.full(structure.n_cells, STEEL["E"])
    direction = jnp.asarray(np.random.default_rng(1).standard_normal(structure.n_cells)) * 1e9

    def modes(K, M, settings=None):
        result = dj.analysis.modal_analysis(K, M, 10, settings=settings)
        return result.frequencies, result.modes / jnp.max(jnp.abs(result.modes))

    def derivative(E, dE):
        def output(E):
            values = {"steel.E": E}
            return jnp.sum(weights * dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values),
                                                                10).modes)
        return jax.jvp(output, (E,), (dE,))[1]

    gpu_equals_cpu(lambda K, M: modes(K, M)[0], K, M, rtol=1e-9)
    gpu_equals_cpu(lambda K, M: modes(K, M)[1], K, M, rtol=0.0, atol=1e-7)
    gpu_equals_cpu(derivative, field, direction, rtol=1e-6)
    gpu_equals_cpu(lambda K, M: modes(K, M, LOBPCG), K, M, rtol=1e-10, atol=1e-10)


def test_the_block_and_its_guard():
    """The block of k modes: k + max(4, ceil(k / 5)) (`_lobpcg.block`)."""
    assert [_lobpcg.block(k) for k in (1, 10, 20, 21, 50)] == [5, 14, 24, 26, 60]
