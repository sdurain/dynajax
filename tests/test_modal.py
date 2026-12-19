"""Modal analysis: eigenpairs against a dense solver, exact scaling derivatives, eigenvector derivatives; the settings
(`modal_settings`, taken by ``modal_analysis(..., settings=)``), the scale of the spectrum, dense matrices."""
import dataclasses
import textwrap
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from devices import on_the_gpu
from helpers import STEEL, clamped_beam, directional_fd, random_like, tree_dot

N_MODES = 5
#: The named values of the material of `clamped_beam`.
VALUES = {f"steel.{key}": value for key, value in STEEL.items()}
#: The settings of the dense method, and of the normalization by the largest component.
DENSE = dj.analysis.modal_settings(method="dense")
MAX = dj.analysis.modal_settings(normalization="max")
#: Lanczos given: the tests of its settings, which ``method=None`` refuses on the GPU (LOBPCG there, task T01.4).
LANCZOS = dj.analysis.modal_settings(method="lanczos")


def test_eigenpairs_match_a_dense_solver_and_are_mass_normalised():
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    result = dj.analysis.modal_analysis(K, M, N_MODES)
    lam_dense = scipy.linalg.eigh(np.asarray(K.todense()), np.asarray(M.todense()), eigvals_only=True)[:N_MODES]
    np.testing.assert_allclose(result.eigenvalues, lam_dense, rtol=1e-10)
    phi = np.asarray(result.modes)
    np.testing.assert_allclose(phi.T @ np.asarray(M.todense()) @ phi, np.eye(N_MODES), atol=1e-10)


def test_eigenvalue_derivatives_are_exact_for_homogeneous_scaling():
    """lambda is proportional to E / rho: dlambda/dE = lambda / E and dlambda/drho = -lambda / rho."""
    _, structure = clamped_beam()

    def lam(values):
        return dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), N_MODES).eigenvalues

    eigenvalues = np.asarray(lam(VALUES))
    jac = jax.jacrev(lam)(VALUES)
    np.testing.assert_allclose(jac["steel.E"], eigenvalues / STEEL["E"], rtol=1e-10)
    np.testing.assert_allclose(jac["steel.rho"], -eigenvalues / STEEL["rho"], rtol=1e-10)


def test_eigenvector_derivatives_match_finite_differences_in_both_modes():
    _, structure = clamped_beam()
    field = {"steel.E": jnp.full(structure.n_cells, STEEL["E"]), "steel.nu": STEEL["nu"],
             "steel.rho": jnp.full(structure.n_cells, STEEL["rho"])}
    weights = jnp.asarray(np.random.default_rng(0).standard_normal((structure.dofmap.n_free, N_MODES)))

    def output(values):
        result = dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), N_MODES)
        lam, phi = result.eigenvalues, result.modes
        return jnp.sum(weights * phi) + jnp.sum(lam) * 1e-6

    direction = random_like(field, seed=1)
    direction = {"steel.E": direction["steel.E"] * 1e9, "steel.nu": 0.0, "steel.rho": direction["steel.rho"] * 10.0}
    fd = directional_fd(output, field, direction, 1e-3)
    forward = float(jax.jvp(output, (field,), (direction,))[1])
    reverse = tree_dot(jax.grad(output)(field), direction)
    np.testing.assert_allclose(forward, fd, rtol=1e-6)
    np.testing.assert_allclose(reverse, forward, rtol=1e-10)


def test_second_derivative_of_an_eigenvalue():
    """d2 lambda / dE_a dE_b through the eigenvector derivatives, against finite differences of the gradient (1e-6 of
    the largest). The step 1e-3, 1e-2 on the GPU, whose default is LOBPCG (task T01.4): its modes are exact to about
    1e-11, which a step of 1e-3 turns into 1.9e-6 of the differences (measured on the GPU); 1e-2 gives 4.8e-7."""
    _, structure = clamped_beam(nx=4, ny=1, nz=2)
    field = jnp.full(structure.n_cells, STEEL["E"])

    def first_eigenvalue(E):
        values = {"steel.E": E}
        return dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), 2).eigenvalues[0]

    v = jnp.asarray(np.random.default_rng(2).standard_normal(structure.n_cells)) * 1e9
    hvp = jax.jvp(jax.grad(first_eigenvalue), (field,), (v,))[1]
    fd = directional_fd(jax.grad(first_eigenvalue), field, v, 1e-2 if on_the_gpu() else 1e-3)
    assert np.abs(np.asarray(hvp) - fd).max() < 1e-6 * np.abs(fd).max()


def test_frequency_gradient_uses_no_eigenvector_factorizations():
    """Selecting frequencies from the one modal result preserves the cheap scalar gradient path."""
    _, structure = clamped_beam(nx=3, ny=1, nz=1)
    K, M = structure.stiffness(), structure.mass()

    def frequency_sum(scale):
        return dj.analysis.modal_analysis(scale * K, M, 3).frequencies.sum()

    before = dj.linalg.STORE.created
    value, grad = jax.jit(jax.value_and_grad(frequency_sum))(1.0)
    jax.block_until_ready((value, grad))
    assert dj.linalg.STORE.created == before
    np.testing.assert_allclose(grad, 0.5 * value, rtol=1e-10)


def test_free_structure_frequencies_do_not_depend_on_the_units():
    """Free-free hex20 beam, once in SI and once in mm-t-s-N-MPa: the default shift follows the scale of
    the problem, so the same frequencies come out (and exactly 6 rigid modes). The former fixed shift
    sigma=-1 left K - sigma M with a condition number near lambda_max: the two unit systems then gave
    frequencies 2 % apart on this beam (measured), and 5e-5 to 3e-3 off on a free EX3 specimen."""
    from box import box

    mesh = box(8, 2, 2, 0.4, 0.04, 0.03).with_degree(2)
    setup = dj.model.Setup(mesh)                                     # no displacement: 6 rigid modes
    setup.material("steel", **STEEL)
    structure = setup.build()
    eigenvalues = {}
    for units, values, metre in (("SI", {"steel.E": 210e9, "steel.nu": 0.3, "steel.rho": 7850.0}, 1.0),
                                 ("mm", {"steel.E": 210e3, "steel.nu": 0.3, "steel.rho": 7.85e-9}, 1e3)):
        scaled = structure.with_nodes(jnp.asarray(mesh.nodes * metre))
        eigenvalues[units] = np.asarray(dj.analysis.modal_analysis(
            scaled.stiffness(values), scaled.mass(values), 12).eigenvalues)
    for lam in eigenvalues.values():
        assert np.abs(lam[:6]).max() < 1e-9 * lam[6] and lam[6] > 0
    np.testing.assert_allclose(eigenvalues["mm"][6:], eigenvalues["SI"][6:], rtol=1e-9)


def test_spectrum_scale_is_the_largest_diagonal_ratio_below_the_largest_eigenvalue():
    """``ModalResult.spectrum_scale``, max(diag K / diag M): positive, proportional to the stiffness, at most
    lambda_max (Rayleigh quotient of one dof), the same for both methods, one per case under vmap; refused when no
    dof has a mass. The default shift is -SHIFT_FRACTION times it, for the host (Lanczos) and the jax.numpy (dense)
    paths alike. `analysis.spectrum_scale` is gone: the field is the one entry."""
    from dyna_jax.linalg.eigen import SHIFT_FRACTION, _shift

    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    k_diag, m_diag = K.to_scipy().diagonal(), M.to_scipy().diagonal()
    result = dj.analysis.modal_analysis(K, M, 2)
    scale = float(result.spectrum_scale)
    assert np.shape(result.spectrum_scale) == () and scale > 0
    assert scale == pytest.approx(np.max(k_diag / m_diag), rel=1e-14)
    assert float(dj.analysis.modal_analysis(K, M, 2, settings=DENSE).spectrum_scale) == scale
    for xp in (np, jnp):
        shift = float(_shift(xp.asarray(k_diag), xp.asarray(m_diag), xp))
        assert shift == pytest.approx(-SHIFT_FRACTION * scale, rel=1e-14)
    scales = jax.vmap(lambda a: dj.analysis.modal_analysis(a * K, M, 2).spectrum_scale)(jnp.array([1.0, 1e6]))
    np.testing.assert_allclose(scales, [scale, 1e6 * scale], rtol=1e-14)
    lam_max = scipy.linalg.eigh(np.asarray(K.todense()), np.asarray(M.todense()), eigvals_only=True)[-1]
    assert scale <= lam_max * (1 + 1e-12)
    with pytest.raises(Exception, match="no positive diagonal|free dofs have no mass"):    # the second: LOBPCG (GPU)
        jax.block_until_ready(dj.analysis.modal_analysis(K, 0.0 * M, 2).eigenvalues)
    assert not hasattr(dj.analysis, "spectrum_scale")


# ----------------------------------------------------------------------- methods and settings (15/11/2026)
def test_dense_method_matches_scipy_and_lanczos():
    """method="dense" (Cholesky of M + eigh in JAX) gives SciPy's dense eigenvalues and the Lanczos modes,
    with the same normalisation and sign rule."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    dense = dj.analysis.modal_analysis(K, M, N_MODES, settings=DENSE)
    lanczos = dj.analysis.modal_analysis(K, M, N_MODES)
    reference = scipy.linalg.eigh(np.asarray(K.todense()), np.asarray(M.todense()), eigvals_only=True)[:N_MODES]
    np.testing.assert_allclose(dense.eigenvalues, reference, rtol=1e-10)
    np.testing.assert_allclose(dense.modes, lanczos.modes, atol=1e-8 * float(np.abs(lanczos.modes).max()))
    phi = np.asarray(dense.modes)
    np.testing.assert_allclose(phi.T @ np.asarray(M.todense()) @ phi, np.eye(N_MODES), atol=1e-10)


def test_dense_method_derivatives_follow_the_same_rule():
    """The one JVP rule, with dense bordered solves: exact scaling derivatives, eigenvector derivatives
    against finite differences in forward and reverse mode, under jit."""
    _, structure = clamped_beam()

    def lam(values):
        return dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), N_MODES,
                                          settings=DENSE).eigenvalues

    jac = jax.jacrev(lam)(VALUES)
    np.testing.assert_allclose(jac["steel.E"], np.asarray(lam(VALUES)) / STEEL["E"], rtol=1e-10)
    field = {"steel.E": jnp.full(structure.n_cells, STEEL["E"]), "steel.nu": STEEL["nu"],
             "steel.rho": jnp.full(structure.n_cells, STEEL["rho"])}
    weights = jnp.asarray(np.random.default_rng(0).standard_normal((structure.dofmap.n_free, N_MODES)))

    @jax.jit
    def output(values):
        phi = dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), N_MODES,
                                         settings=DENSE).modes
        return jnp.sum(weights * phi)

    direction = random_like(field, seed=1)
    direction = {"steel.E": direction["steel.E"] * 1e9, "steel.nu": 0.0, "steel.rho": direction["steel.rho"] * 10.0}
    fd = directional_fd(output, field, direction, 1e-3)
    forward = float(jax.jvp(output, (field,), (direction,))[1])
    np.testing.assert_allclose(forward, fd, rtol=1e-6)
    np.testing.assert_allclose(tree_dot(jax.grad(output)(field), direction), forward, rtol=1e-10)


def test_max_normalization_scales_the_mass_normalised_modes():
    """normalization="max": the largest component of each mode is 1 in absolute value, eigenvalues and
    signs unchanged; the modes are the mass-normalised ones divided by their largest |component|, and
    their derivatives match finite differences (no sign flip when symmetric components swap)."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    mass = dj.analysis.modal_analysis(K, M, N_MODES)
    unit = dj.analysis.modal_analysis(K, M, N_MODES, settings=MAX)
    phi, psi = np.asarray(mass.modes), np.asarray(unit.modes)
    np.testing.assert_allclose(np.abs(psi).max(axis=0), 1.0, rtol=1e-15)
    np.testing.assert_allclose(psi, phi / np.abs(phi).max(axis=0), rtol=1e-12)
    np.testing.assert_array_equal(unit.eigenvalues, mass.eigenvalues)
    # E varies by cell: on the symmetric beam the largest |component| is reached at two symmetric nodes,
    # where the maximum has no derivative (JAX splits it); breaking the symmetry makes it unique.
    spread = 1.0 + 0.1 * np.random.default_rng(5).standard_normal(structure.n_cells)
    field = {"steel.E": jnp.asarray(STEEL["E"] * spread), "steel.nu": STEEL["nu"],
             "steel.rho": jnp.full(structure.n_cells, STEEL["rho"])}
    weights = jnp.asarray(np.random.default_rng(3).standard_normal((structure.dofmap.n_free, N_MODES)))

    def output(values):                   # a non-uniform change of E: the shapes change, not only their scale
        return jnp.sum(weights * dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values),
                                                            N_MODES, settings=MAX).modes)

    direction = {"steel.E": random_like(field, seed=4)["steel.E"] * 1e9, "steel.nu": 0.0,
                 "steel.rho": jnp.zeros(structure.n_cells)}
    fd = directional_fd(output, field, direction, 1e-3)
    forward = float(jax.jvp(output, (field,), (direction,))[1])
    np.testing.assert_allclose(forward, fd, rtol=1e-6)
    np.testing.assert_allclose(tree_dot(jax.grad(output)(field), direction), forward, rtol=1e-10)


def test_lanczos_settings_reach_arpack():
    """tol, lanczos_vectors and max_iterations go to ARPACK: a loose tolerance still gives the eigenvalues
    to that accuracy; too few iterations stop with a message that says what to change."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    exact = np.asarray(dj.analysis.modal_analysis(K, M, N_MODES, settings=LANCZOS).eigenvalues)
    loose = np.asarray(dj.analysis.modal_analysis(
        K, M, N_MODES, settings=dj.analysis.modal_settings(method="lanczos", tol=1e-6, lanczos_vectors=12)).eigenvalues)
    np.testing.assert_allclose(loose, exact, rtol=1e-6)
    with pytest.raises(Exception, match="did not converge.*max_iterations"):
        jax.block_until_ready(dj.analysis.modal_analysis(K, M, N_MODES, settings=dj.analysis.modal_settings(
            method="lanczos", max_iterations=1, lanczos_vectors=6)).eigenvalues)


#: Settings refused without the matrices, by `modal_settings`, and again by `modal_analysis` when they are made by
#: hand (its check runs again).
WRONG_SETTINGS = [
    ({"method": "qr"}, "method='qr' unknown"),
    ({"normalization": "unit"}, "normalization='unit' unknown"),
    ({"method": "dense", "tol": 1e-8}, "tol: settings of method='lanczos'"),
    ({"method": "dense", "backend": "superlu"}, "backend: settings of method='lanczos'"),
    ({"tol": -1.0}, "tol must be >= 0"),
    ({"tol": float("inf")}, "tol must be >= 0 and finite"),
    ({"max_iterations": 0}, "max_iterations must be >= 1"),
    ({"lanczos_vectors": 1}, "lanczos_vectors must satisfy n_modes < lanczos_vectors"),
    ({"lanczos_vectors": 12.5}, "lanczos_vectors must be an integer"),
    ({"max_iterations": True}, "max_iterations must be an integer"),
    ({"sigma": float("nan")}, "sigma must be finite"),
    ({"sigma": "100"}, "sigma must be a real number"),
    ({"backend": "no-such-solver"}, "unknown sparse solver 'no-such-solver'; available: .*'superlu'"),
    ({"backend": ""}, "unknown sparse solver ''"),
    ({"backend": 0}, "backend must be a name"),
    ({"sigma": b"100"}, "sigma must be a real number"),
    ({"tol": np.array([1e-8, 1e-6])}, "tol must be a real number"),
    ({"tol": np.True_}, "tol must be a real number"),
]


@pytest.mark.parametrize("options, match", WRONG_SETTINGS)
def test_wrong_settings_are_refused_by_modal_settings_and_again_by_modal_analysis(options, match):
    with pytest.raises(ValueError, match=match):
        dj.analysis.modal_settings(**options)
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    by_hand = dataclasses.replace(dj.analysis.modal_settings(), **options)    # not checked: modal_analysis checks it
    with pytest.raises(ValueError, match=match):
        dj.analysis.modal_analysis(K, M, N_MODES, settings=by_hand)


def test_a_complex_shift_is_a_setting_of_complex_modes_refused_for_the_real_problem():
    """``sigma=1j`` (refused by `modal_settings` before task T02.3) is the shift of complex modes: accepted by
    `modal_settings` (complex), refused by `modal_analysis` on the real problem (C None, ``symmetric=True``), as
    ``method='arnoldi'``; a complex of zero imaginary part is the real shift."""
    assert dj.analysis.modal_settings(sigma=1j).sigma == 1j
    assert dj.analysis.modal_settings(sigma=np.complex128(4.0)).sigma == 4.0
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    with pytest.raises(ValueError, match=r"^modal_analysis: a complex sigma \(1j\) shifts complex modes: give C="):
        dj.analysis.modal_analysis(K, M, N_MODES, settings=dj.analysis.modal_settings(sigma=1j))
    with pytest.raises(ValueError, match="^modal_analysis: method='arnoldi' is a method of complex modes: give C="):
        dj.analysis.modal_analysis(K, M, N_MODES, settings=dj.analysis.modal_settings(method="arnoldi"))


@pytest.mark.parametrize("n_modes, settings, match", [
    (0, {}, "n_modes must be >= 1"), (2.0, {}, "n_modes must be an integer"),
    (N_MODES, {"method": "lanczos", "lanczos_vectors": 3}, "n_modes = 5 < lanczos_vectors"),
    (N_MODES, {"method": "lanczos", "lanczos_vectors": 10**9}, "lanczos_vectors <= n = "),
])
def test_what_needs_the_number_of_modes_or_the_matrices_is_refused_by_modal_analysis(n_modes, settings, match):
    settings = dj.analysis.modal_settings(**settings)                     # accepted without n_modes and n
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    with pytest.raises(ValueError, match=match):
        dj.analysis.modal_analysis(K, M, n_modes, settings=settings)
    with pytest.raises(TypeError, match="settings= takes what dj.analysis.modal_settings"):
        dj.analysis.modal_analysis(K, M, N_MODES, settings={"method": "dense"})


def test_modal_settings_gives_the_defaults_and_python_values_and_leaves_the_size_checks(monkeypatch):
    """`modal_settings` gives checked settings, by name (`dataclasses.asdict`), the defaults when given nothing, Python
    numbers, frozen and compared by value; `modal_analysis` takes them by ``settings=`` alone (none of its keywords,
    ``C`` and ``cache`` besides, repeats them); what needs n (lanczos_vectors <= n, the dense size limit) is left to
    `modal_analysis`; registered backends count."""
    import inspect

    names = ["method", "sigma", "normalization", "tol", "max_iterations", "lanczos_vectors", "backend", "symmetric",
             "homotopy_order", "real_modes"]
    signature = inspect.signature(dj.analysis.modal_settings).parameters
    assert list(signature) == names and all(p.kind is p.KEYWORD_ONLY for p in signature.values())
    assert list(inspect.signature(dj.analysis.modal_analysis).parameters) == ["K", "M", "n_modes", "C", "settings",
                                                                               "cache", "nominal"]
    defaults = dj.analysis.modal_settings()
    assert dataclasses.asdict(defaults) == {name: p.default for name, p in signature.items()}
    assert dataclasses.asdict(defaults) == {"method": None, "sigma": None, "normalization": "mass", "tol": None,
                                            "max_iterations": None, "lanczos_vectors": None, "backend": None,
                                            "symmetric": True, "homotopy_order": None, "real_modes": None}
    settings = dj.analysis.modal_settings(sigma=np.float32(2.5), tol=1, max_iterations=np.int64(50),
                                          lanczos_vectors=10**9, normalization="max")
    assert dataclasses.asdict(settings) == {"method": None, "sigma": 2.5, "normalization": "max", "tol": 1.0,
                                            "max_iterations": 50, "lanczos_vectors": 10**9, "backend": None,
                                            "symmetric": True, "homotopy_order": None, "real_modes": None}
    assert [type(getattr(settings, k)) for k in ("sigma", "tol", "max_iterations")] == [float, float, int]
    same = dj.analysis.modal_settings(sigma=2.5, tol=1.0, max_iterations=50, lanczos_vectors=10**9,
                                      normalization="max")
    assert settings == same and hash(settings) == hash(same)
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.method = "dense"
    assert DENSE.method == "dense"
    assert dj.analysis.METHODS == ("lanczos", "dense", "lobpcg") and dj.analysis.NORMALIZATIONS == ("mass", "max")
    assert dj.analysis.DENSE_LIMIT == dj.linalg.eigen.DENSE_LIMIT
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    with pytest.raises(ValueError, match=f"lanczos_vectors <= n = {K.n}"):
        dj.analysis.modal_analysis(K, M, N_MODES, settings=dj.analysis.modal_settings(method="lanczos",
                                                                                     lanczos_vectors=K.n + 1))
    with pytest.raises(TypeError, match="unexpected keyword argument 'method'"):
        dj.analysis.modal_analysis(K, M, N_MODES, method="dense")             # no second way to give a setting

    # 0-d NumPy and JAX integers and reals, as before the settings were checked here
    assert dj.analysis.modal_settings(sigma=jnp.float64(-1.0), lanczos_vectors=jnp.int32(12)).lanczos_vectors == 12
    np.testing.assert_allclose(dj.analysis.modal_analysis(K, M, jnp.int32(3)).eigenvalues,
                               dj.analysis.modal_analysis(K, M, 3).eigenvalues, rtol=1e-12)

    import dyna_jax.linalg.backends as backends
    before = dj.linalg.backend_names()
    assert "superlu" in before and list(before) == sorted(before)
    monkeypatch.setitem(backends._BACKENDS, "zz-other", backends.SuperLU())
    assert dj.linalg.backend_names() == tuple(sorted(before + ("zz-other",)))
    assert dj.analysis.modal_settings(backend="zz-other").backend == "zz-other"
    monkeypatch.setenv("DYNA_JAX_SOLVER", "no-such-solver")             # the default is checked once Lanczos is chosen
    with pytest.raises(ValueError, match="unknown sparse solver 'no-such-solver'"):
        dj.analysis.modal_settings(method="lanczos")
    with pytest.raises(ValueError, match="unknown sparse solver 'no-such-solver'"):
        dj.analysis.modal_analysis(K, M, 2, settings=LANCZOS)           # the default of the CPU (LOBPCG on the GPU)
    assert dj.analysis.modal_settings().backend is None and DENSE.backend is None
    dj.analysis.modal_analysis(K, M, 2, settings=DENSE)                 # no backend: none checked


def test_dense_method_is_limited_to_small_models_and_composes_with_vmap(monkeypatch):
    """Above DENSE_LIMIT dofs the dense method is refused; below, it maps over a batch of matrices."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    monkeypatch.setattr(dj.linalg.eigen, "DENSE_LIMIT", K.n - 1)
    with pytest.raises(ValueError, match="DENSE_LIMIT"):
        dj.analysis.modal_analysis(K, M, 2, settings=DENSE)
    monkeypatch.undo()
    scales = jnp.array([1.0, 2.0, 4.0])
    lam = jax.jit(jax.vmap(lambda s: dj.analysis.modal_analysis(s * K, M, 3, settings=DENSE).eigenvalues))(scales)
    np.testing.assert_allclose(lam, scales[:, None] * lam[0], rtol=1e-10)


def test_review_dense_mass_check_and_warnings():
    """Review: the dense method refuses free dofs without mass (its Cholesky would give NaN silently); it
    warns on repeated eigenvalues like Lanczos, when differentiated only; differentiating
    "max"-normalised modes warns at a tie of
    the largest |component|, and only when differentiating."""
    import warnings

    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    rows, cols = np.asarray(M.pattern.rows), np.asarray(M.pattern.cols)
    massless = M.with_values(M.values.at[np.flatnonzero((rows == cols) & (rows == 0))].set(0.0))
    with pytest.raises(ValueError, match="1 free dofs have no mass"):
        dj.analysis.modal_analysis(K, massless, 3, settings=DENSE)
    _, square = clamped_beam(nx=6, ny=2, nz=2, ly=0.1, lz=0.1)           # square section: double bending modes
    Ks, Ms = square.stiffness(), square.mass()
    for method in ("lanczos", "dense"):
        settings = dj.analysis.modal_settings(method=method)
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                # a plain call: silent (U-04, MD3)
            jax.block_until_ready(dj.analysis.modal_analysis(Ks, Ms, 4, settings=settings).eigenvalues)
        with pytest.warns(RuntimeWarning, match="repeated eigenvalues"):  # differentiated: it warns
            jax.block_until_ready(jax.jit(lambda s: jax.jvp(lambda t: dj.analysis.modal_analysis(
                t * Ks, Ms, 4, settings=settings).eigenvalues, (s,), (s,)))(1.0))

    def max_modes(E):
        values = {"steel.E": E}
        return dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), 3, settings=MAX).modes

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jax.block_until_ready(max_modes(STEEL["E"]))                     # no derivative asked: silent
    with pytest.warns(RuntimeWarning, match="largest \\|component\\|"):
        jax.block_until_ready(jax.jvp(max_modes, (STEEL["E"],), (1e9,))[1])


def _docstring_example() -> str:
    """The code of the section "From a structure to its modes" of `docs/guide/spectral-analyses.md` (the long text of
    the docstring of `modal_analysis`, moved there by the task MD6), dedented."""
    text = (Path(__file__).resolve().parents[1] / "docs" / "guide" / "spectral-analyses.md").read_text()
    lines = []
    for line in text.split("**From a structure to its modes.**")[1].split("::\n", 1)[1].splitlines():
        if line.strip() and not line.startswith(" " * 4):          # the indented block ends at the next paragraph
            break
        lines.append(line)
    return textwrap.dedent("\n".join(lines))


def test_modes_of_a_structure_by_its_operators():
    """The docstring example of `modal_analysis` run as written (a hex8 cantilever, 5 modes), against its figures: the
    frequencies at rest 276.3808, 370.5553, 1227.6820, 1603.7434, 1937.4865 Hz (measured on the CPU: rtol 1e-6), the
    prestressed modes (`linearize` of this linear structure without contact: the same frequencies, rtol 1e-10), and
    the dense solver ``scipy.linalg.eigh`` of the same matrices (rtol 1e-10)."""
    namespace = {"dj": dj, "box": box}
    exec(_docstring_example(), namespace)
    structure, modes, prestressed = namespace["structure"], namespace["modes"], namespace["prestressed"]
    np.testing.assert_allclose(modes.frequencies, [276.3808, 370.5553, 1227.6820, 1603.7434, 1937.4865],
                               rtol=1e-6)
    np.testing.assert_allclose(prestressed.frequencies, modes.frequencies, rtol=1e-10)
    assert namespace["shapes"].shape == (5, structure.dofmap.n_nodes, 3)
    lam = scipy.linalg.eigh(np.asarray(structure.stiffness().todense()), np.asarray(structure.mass().todense()),
                            eigvals_only=True)[:5]
    np.testing.assert_allclose(modes.eigenvalues, lam, rtol=1e-10)
