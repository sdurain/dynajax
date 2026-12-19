"""Complex modes (task T02.3, decision ``docs/decisions/2026-12-03-complex-modes.md``): `modal_analysis` with ``C=``
or ``modal_settings(symmetric=False)``, the quadratic eigenproblem (lambda^2 M + lambda C + K) phi = 0, psi^T T = 0.

The references are independent of the library: the roots of the quartic det(T(lambda)) of two dofs by
``numpy.roots``, ``scipy.linalg.eig`` (QZ, left and right vectors) of the state pencil written here in NumPy, the real
modes of `modal_analysis` with the closed forms of Rayleigh's damping, central finite differences for the
derivatives. Measured on the CPU (``OPENBLAS_NUM_THREADS=1``); each docstring gives the measured gap
and the tolerance. In the GPU mode the module stays on the CPU (fixture ``on_the_cpu``) but for its test marked
``gpu``."""

import warnings
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
import dyna_jax.linalg.eigen_complex as eigen_complex
from helpers import STEEL, clamped_beam, directional_fd, relative_error

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: Rayleigh's damping of the beam (1/s, s) and a point damper on one diagonal entry (N s/m): C not proportional.
ALPHA, BETA, DAMPER = 5.0, 2e-6, 3e3
#: The dof of the point damper, and the row of the entry (i, j) made unsymmetric in K or M (`skew_entry`).
DAMPED_DOF, SKEW_ROW = 10, 12
METHODS = ("arnoldi", "dense")      # the exact methods; "homotopy", an approximation: tests/test_homotopy.py


def settings(method=None, **kwargs):
    return dj.analysis.modal_settings(method=method, **kwargs)


def position(A, i, j) -> int:
    """The index in ``A.values`` of the entry (i, j) of the pattern."""
    rows, cols = np.asarray(A.pattern.rows), np.asarray(A.pattern.cols)
    found = np.flatnonzero((rows == i) & (cols == j))
    assert found.size == 1, (i, j)
    return int(found[0])


def beam(**kwargs):
    """The cantilever of `helpers.clamped_beam` (216 free dofs by default) and its K, M."""
    _, structure = clamped_beam(**kwargs)
    return structure, structure.stiffness(), structure.mass()


def damping(K, M, alpha=ALPHA, beta=BETA, damper=DAMPER):
    """alpha M + beta K plus a point damper on the diagonal entry of `DAMPED_DOF`."""
    C = M * alpha + K * beta
    return C.with_values(C.values.at[position(C, DAMPED_DOF, DAMPED_DOF)].add(damper))


def skew_entry(A) -> tuple:
    """``(i, j)``: an off-diagonal entry of the pattern of A, i = `SKEW_ROW` and j its first column beyond the node of
    i (another node of one of its cells)."""
    rows, cols = np.asarray(A.pattern.rows), np.asarray(A.pattern.cols)
    return SKEW_ROW, int(cols[(rows == SKEW_ROW) & (cols > SKEW_ROW + 2)].min())


def skewed(A, value, entry=None):
    """A with ``value`` added to its entry (i, j) only (None: `skew_entry`): unsymmetric."""
    return A.with_values(A.values.at[position(A, *(entry or skew_entry(A)))].add(value))


def skewed_mass(M, fraction=0.02):
    """M with an antisymmetric pair of terms, +-``fraction`` of its entry `skew_entry`: M^T != M, (M + M^T) / 2 = M."""
    entry = skew_entry(M)
    bump = fraction * float(M.values[position(M, *entry)])
    return skewed(skewed(M, bump, entry), -bump, entry[::-1])


def dense(A):
    return np.asarray(A.todense())


def oracle(K, M, C, k, sigma=None):
    """``(lam, phi, psi)``: the reference, in NumPy and SciPy alone. The state pencil A z = mu B z, A = [[0, I], [-K /
    w^2, -C / w]], B = [[I, 0], [0, M]] (z = (phi, mu phi), lambda = w mu, w = sqrt(max |diag K| / max |diag M|) to
    balance it), by ``scipy.linalg.eig`` (QZ) with its left vectors (psi = conj of their second block); the k
    eigenvalues of Im lambda >= 0 (|Im| <= 1e-8 |lambda| counted once) closest to sigma (None: -sqrt(1e-8 max(diag K /
    diag M))), sorted by Im then Re; phi^H M_s phi = 1 with its first component within 1e-12 of its largest modulus
    real positive, psi^T (2 lambda M + C) phi = 1."""
    Kd, Md, Cd = dense(K), dense(M), dense(C)
    n = Kd.shape[0]
    w = np.sqrt(np.abs(np.diag(Kd)).max() / np.abs(np.diag(Md)).max())
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Kd / w ** 2, -Cd / w]])
    B = np.block([[np.eye(n), np.zeros((n, n))], [np.zeros((n, n)), Md]])
    mu, left, right = scipy.linalg.eig(A, B, left=True, right=True)
    lam = w * mu
    if sigma is None:
        sigma = -np.sqrt(1e-8 * np.max(np.diag(Kd) / np.diag(Md)))
    keep = lam.imag >= -1e-8 * np.abs(lam)
    candidates = np.flatnonzero(keep)
    chosen = candidates[np.argsort(np.abs(lam[candidates] - sigma))[:k]]
    imag = np.where(np.abs(lam[chosen].imag) <= 1e-8 * np.abs(lam[chosen]), 0.0, lam[chosen].imag)
    chosen = chosen[np.lexsort((lam[chosen].real, imag))]
    lam, phi, psi = lam[chosen], right[:n, chosen], np.conj(left[n:, chosen])
    for j in range(k):
        size = np.abs(phi[:, j])
        p = np.flatnonzero(size >= (1 - 1e-12) * size.max())[0]
        phi[:, j] *= np.abs(phi[p, j]) / phi[p, j]
        phi[:, j] /= np.sqrt(np.real(phi[:, j].conj() @ (0.5 * (Md + Md.T)) @ phi[:, j]))
        psi[:, j] /= psi[:, j] @ ((2 * lam[j] * Md + Cd) @ phi[:, j])
    return lam, phi, psi


def mac(a, b):
    """The modal assurance criterion of the columns of a and b: |a^H b|^2 / (|a|^2 |b|^2)."""
    return np.abs(np.sum(a.conj() * b, axis=0)) ** 2 / (np.sum(np.abs(a) ** 2, axis=0) * np.sum(np.abs(b) ** 2, axis=0))


def residuals(K, M, C, lam, phi, psi):
    """The largest |T(lambda) phi| / (|K|_1 |phi|) and |psi^T T(lambda)| / (|K|_1 |psi|) of the modes (NumPy)."""
    Kd, Md, Cd = dense(K), dense(M), dense(C)
    scale = np.linalg.norm(Kd, 1)
    right = left = 0.0
    for j, value in enumerate(np.asarray(lam)):
        T = Kd + value * Cd + value ** 2 * Md
        right = max(right, np.linalg.norm(T @ phi[:, j]) / (scale * np.linalg.norm(phi[:, j])))
        left = max(left, np.linalg.norm(psi[:, j] @ T) / (scale * np.linalg.norm(psi[:, j])))
    return right, left


# ------------------------------------------------------------------------------------------- the references
def test_two_dofs_against_the_roots_of_the_quartic():
    """M = diag(m1, m2), K unsymmetric (k12 != k21), C not proportional, dense [2, 2] (``"dense"``,
    ``symmetric=False``, both modes): lambda against the roots of det(lambda^2 M + lambda C + K), a quartic written
    here, by ``numpy.roots`` (measured 1.3e-15, tolerance 1e-12 relative); T(lambda) phi = 0 and psi^T T(lambda) = 0
    (measured 2.9e-16 and 2.7e-16, tolerance 1e-12 relative to |K| |phi|)."""
    m1, m2 = 2.0, 1.0
    k11, k12, k21, k22 = 300.0, -100.0, -40.0, 150.0
    c11, c12, c21, c22 = 0.8, -0.3, -0.3, 0.5
    K = jnp.array([[k11, k12], [k21, k22]])
    M = jnp.diag(jnp.array([m1, m2]))
    C = jnp.array([[c11, c12], [c21, c22]])
    quartic = np.polysub(np.polymul([m1, c11, k11], [m2, c22, k22]), np.polymul([c12, k12], [c21, k21]))
    roots = np.roots(quartic)
    result = dj.analysis.modal_analysis(K, M, 2, C=C, settings=settings(symmetric=False))
    lam = np.asarray(result.eigenvalues)
    assert np.all(lam.imag > 0)
    expected = np.sort_complex(roots[roots.imag > 0])
    assert np.abs(np.sort_complex(lam) - expected).max() / np.abs(expected).max() < 1e-12
    phi, psi = np.asarray(result.modes), np.asarray(result.left_modes)
    Kn, Mn, Cn = (np.asarray(a) for a in (K, M, C))
    for j in range(2):
        T = Kn + lam[j] * Cn + lam[j] ** 2 * Mn
        assert np.linalg.norm(T @ phi[:, j]) < 1e-12 * np.linalg.norm(Kn) * np.linalg.norm(phi[:, j])
        assert np.linalg.norm(psi[:, j] @ T) < 1e-12 * np.linalg.norm(Kn) * np.linalg.norm(psi[:, j])
    np.testing.assert_allclose(np.asarray(result.frequencies), lam.imag / (2 * np.pi), rtol=1e-15)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("problem", ["symmetric", "unsymmetric K", "unsymmetric M"])
def test_the_modes_of_the_beam_against_scipy(method, problem):
    """The cantilever (216 free dofs), C = alpha M + beta K plus a point damper; K made unsymmetric by a term on one
    entry of its pattern, or M by an antisymmetric pair of terms (``symmetric=False``): 8 modes against the QZ of
    SciPy on the state pencil (`oracle`): lambda (measured at most 1.6e-13 relative, tolerance 1e-11), phi and psi
    after the same normalization (measured at most 1.2e-11 relative to their largest component, tolerance 1e-9); the
    residuals |T(lambda) phi| and |psi^T T(lambda)| relative to |K|_1 |phi| (`residuals`; measured at most 7.7e-15,
    tolerance 1e-12)."""
    structure, K, M = beam()
    C = damping(K, M)
    symmetric = problem == "symmetric"
    if problem == "unsymmetric K":
        K = skewed(K, 0.05 * float(jnp.abs(K.values).max()))
    elif problem == "unsymmetric M":
        M = skewed_mass(M)
    result = dj.analysis.modal_analysis(K, M, 8, C=C, settings=settings(method, symmetric=symmetric))
    right, left = residuals(K, M, C, result.eigenvalues, np.asarray(result.modes), np.asarray(result.left_modes))
    assert right < 1e-12 and left < 1e-12
    lam, phi, psi = oracle(K, M, C, 8)
    assert relative_error(result.eigenvalues, lam) < 1e-11
    assert relative_error(result.modes, phi) < 1e-9
    assert relative_error(result.left_modes, psi) < 1e-9


def test_without_damping_the_complex_modes_are_the_real_ones():
    """C = 0 and ``symmetric=False``: lambda = +-i omega (the one of Im > 0 kept), omega that of the real modes of
    `modal_analysis` (measured at most 2.3e-13 relative, tolerance 1e-10), Re lambda 0 (measured 2.0e-14 of the
    largest omega, tolerance 1e-10), the modes those of the real problem up to their phase (1 - MAC measured 2.4e-15,
    tolerance 1e-12), the left modes proportional to the right ones (1 - MAC measured 2.4e-15)."""
    _, K, M = beam()
    real = dj.analysis.modal_analysis(K, M, 6)
    for method in METHODS:
        result = dj.analysis.modal_analysis(K, M, 6, settings=settings(method, symmetric=False))
        lam = np.asarray(result.eigenvalues)
        omega = np.sqrt(np.asarray(real.eigenvalues))
        assert np.abs(lam.real).max() < 1e-10 * omega.max()
        np.testing.assert_allclose(lam.imag, omega, rtol=1e-10)
        np.testing.assert_allclose(result.frequencies, real.frequencies, rtol=1e-10)
        phi, psi, phi_real = (np.asarray(a) for a in (result.modes, result.left_modes, real.modes))
        assert np.abs(1 - mac(phi, phi_real)).max() < 1e-12
        assert np.abs(1 - mac(psi, phi)).max() < 1e-12


def test_rayleigh_damping_gives_the_closed_form():
    """C = alpha M + beta K: lambda = -zeta omega + i omega sqrt(1 - zeta^2), zeta = alpha / (2 omega) + beta omega / 2,
    omega those of the real modes (measured 1.2e-13, tolerance 1e-10 relative), both methods; the damping ratio
    -Re lambda / |lambda| is zeta (measured 4.2e-12 relative, tolerance 1e-9)."""
    _, K, M = beam()
    omega = np.sqrt(np.asarray(dj.analysis.modal_analysis(K, M, 6).eigenvalues))
    zeta = ALPHA / (2 * omega) + BETA * omega / 2
    expected = -zeta * omega + 1j * omega * np.sqrt(1 - zeta ** 2)
    for method in METHODS:
        lam = np.asarray(dj.analysis.modal_analysis(K, M, 6, C=M * ALPHA + K * BETA,
                                                    settings=settings(method)).eigenvalues)
        assert np.abs(lam - expected).max() / np.abs(expected).max() < 1e-10
        np.testing.assert_allclose(-lam.real / np.abs(lam), zeta, rtol=1e-9)


def test_a_complex_shift_gives_the_modes_closest_to_it():
    """sigma = i 2 pi f_5 (near the fifth mode): the 3 modes closest to f_5 come out, equal to those of the default
    shift (measured 3.2e-14 relative, tolerance 1e-10), both methods (Arnoldi factorizes P(sigma), complex, by
    SuperLU)."""
    _, K, M = beam()
    C = damping(K, M)
    reference = dj.analysis.modal_analysis(K, M, 8, C=C, settings=settings("dense"))
    lam = np.asarray(reference.eigenvalues)
    target = 2j * np.pi * float(reference.frequencies[4])
    closest = lam[np.argsort(np.abs(lam - target))[:3]]
    closest = closest[np.argsort(closest.imag)]
    for method in METHODS:
        near = dj.analysis.modal_analysis(K, M, 3, C=C, settings=settings(method, sigma=target))
        assert relative_error(near.eigenvalues, closest) < 1e-10


# ------------------------------------------------------------------------------------------- normalization
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("normalization", ["mass", "max"])
def test_the_normalizations(method, normalization):
    """``"mass"``: phi^H M phi = 1 and the pivot (the first component within 1e-12 of the largest modulus) real
    positive; ``"max"``: the pivot equal to 1; both: psi^T (2 lambda M + C) phi = 1; measured at most 3.6e-15,
    tolerance 1e-13, the M unsymmetric with ``symmetric=False`` (M_s = (M + M^T) / 2 in the norm)."""
    _, K, M = beam()
    C = damping(K, M)
    M = skewed_mass(M)
    result = dj.analysis.modal_analysis(K, M, 5, C=C, settings=settings(method, symmetric=False,
                                                                           normalization=normalization))
    lam, phi, psi = (np.asarray(a) for a in (result.eigenvalues, result.modes, result.left_modes))
    Md, Cd = dense(M), dense(C)
    size = np.abs(phi)
    pivot = np.argmax(size >= (1 - 1e-12) * size.max(axis=0), axis=0)
    at = phi[pivot, np.arange(5)]
    if normalization == "mass":
        np.testing.assert_allclose(np.real(np.einsum("ik,ij,jk->k", phi.conj(), 0.5 * (Md + Md.T), phi)), 1.0,
                                   atol=1e-13)
        assert np.all(at.real > 0) and np.abs(at.imag).max() < 1e-13 * np.abs(at).max()
    else:
        np.testing.assert_allclose(at, 1.0, atol=1e-13)
    pairing = np.einsum("ik,ik->k", psi, 2 * lam * (Md @ phi) + Cd @ phi)
    np.testing.assert_allclose(pairing, 1.0, atol=1e-13)


# ------------------------------------------------------------------------------------------------ derivatives
def problem_of(structure, p):
    """K, M, C of the parameters ``p``: E per cell, alpha, beta and the unsymmetric term of K (`skew_entry`)."""
    K = skewed(structure.stiffness({"steel.E": p["E"]}), p["skew"])
    M = structure.mass()
    return K, M, damping(K, M, p["alpha"], p["beta"])


def start(structure):
    """The parameters: E per cell (a random field: no symmetry, no tie of two moduli), alpha, beta, the skew term."""
    rng = np.random.default_rng(0)
    return {"E": jnp.asarray(STEEL["E"] * (1 + 0.2 * rng.random(structure.n_cells))), "alpha": jnp.asarray(ALPHA),
            "beta": jnp.asarray(BETA), "skew": jnp.asarray(2e8)}


def direction(structure):
    rng = np.random.default_rng(1)
    return {"E": jnp.asarray(1e9 * rng.standard_normal(structure.n_cells)), "alpha": jnp.asarray(0.5),
            "beta": jnp.asarray(2e-7), "skew": jnp.asarray(5e7)}


@pytest.mark.parametrize("method", METHODS)
def test_eigenvalue_derivatives_against_finite_differences(method):
    """Re lambda and Im lambda of 4 modes, in E (per cell), alpha, beta and the unsymmetric term of K together
    (``symmetric=False``): the jvp in one direction against central finite differences (step 1e-3; measured at most
    7.8e-8 relative, tolerance 1e-6), ``jax.grad`` = ``jax.jvp`` for each output (measured 2.8e-14 of the largest,
    tolerance 1e-12); the second derivative ``jax.jacfwd(jax.grad)`` of the growth rate of the first mode, its row in
    alpha in the direction, against finite differences of the gradient (measured 1.2e-7, tolerance 1e-5)."""
    structure, _, _ = beam(nx=4, ny=1, nz=2)
    use = settings(method, symmetric=False)
    p0, dp = start(structure), direction(structure)

    def eigenvalues(p):
        K, M, C = problem_of(structure, p)
        lam = dj.analysis.modal_analysis(K, M, 4, C=C, settings=use).eigenvalues
        return jnp.concatenate([lam.real, lam.imag])

    forward = np.asarray(jax.jvp(eigenvalues, (p0,), (dp,))[1])
    fd = np.asarray(directional_fd(eigenvalues, p0, dp, 1e-3))
    assert np.abs(forward - fd).max() < 1e-6 * np.abs(fd).max()
    for i in range(8):
        grad = jax.grad(lambda p: eigenvalues(p)[i])(p0)
        reverse = sum(float(jnp.vdot(grad[key], dp[key])) for key in p0)
        assert abs(reverse - forward[i]) < 1e-12 * np.abs(forward).max()

    def growth(p):
        return eigenvalues(p)[0]

    hessian = jax.jacfwd(jax.grad(growth))(p0)
    second = sum(float(jnp.vdot(hessian["alpha"][key], dp[key])) for key in p0)
    fd2 = float(directional_fd(lambda p: jax.grad(growth)(p)["alpha"], p0, dp, 1e-3))
    assert abs(second - fd2) < 1e-5 * abs(fd2)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("normalization", ["mass", "max"])
def test_mode_derivatives_against_finite_differences(method, normalization):
    """A real function of the right and the left modes (Re phi_i, |psi_i|^2 weighted on every dof, of 3 modes), in E,
    alpha, beta and the unsymmetric term: the jvp against central finite differences (step 1e-2: their round-off
    grows as the step shrinks, 9e-6 at 1e-4; measured at most 7.0e-7 relative, tolerance 1e-5) and against
    ``jax.grad`` (measured at most 5.5e-13, tolerance 1e-10)."""
    structure, _, _ = beam(nx=4, ny=1, nz=2)
    use = settings(method, symmetric=False, normalization=normalization)
    p0, dp = start(structure), direction(structure)
    n = structure.dofmap.n_free
    rng = np.random.default_rng(3)
    a, b = (jnp.asarray(rng.standard_normal((n, 3))) for _ in range(2))

    def output(p):
        K, M, C = problem_of(structure, p)
        result = dj.analysis.modal_analysis(K, M, 3, C=C, settings=use)
        scale = jnp.abs(result.left_modes).max()
        return jnp.sum(a * jnp.real(result.modes)) + jnp.sum(b * jnp.abs(result.left_modes / scale) ** 2)

    forward = float(jax.jvp(output, (p0,), (dp,))[1])
    fd = float(directional_fd(output, p0, dp, 1e-2))
    assert abs(forward - fd) < 1e-5 * abs(fd)
    grad = jax.grad(output)(p0)
    reverse = sum(float(jnp.vdot(grad[key], dp[key])) for key in p0)
    assert abs(reverse - forward) < 1e-10 * abs(forward)


@pytest.mark.parametrize("method", METHODS)
def test_an_eigenvalue_alone_makes_no_bordered_factorization(method):
    """``jax.jit(jax.value_and_grad)`` of a function of the eigenvalues alone: no factorization in `linalg.STORE` (the
    bordered systems eliminated by JAX); of a mode, one per mode with ``"arnoldi"`` (sparse, on the host), none with
    ``"dense"`` (the LU of JAX)."""
    structure, K, M = beam(nx=3, ny=1, nz=1)
    C = damping(K, M)
    use = settings(method)

    def rate(scale):
        return dj.analysis.modal_analysis(scale * K, M, 3, C=C, settings=use).eigenvalues.real.sum()

    def shape(scale):
        return jnp.real(dj.analysis.modal_analysis(scale * K, M, 3, C=C, settings=use).modes).sum()

    before = dj.linalg.STORE.created
    jax.block_until_ready(jax.jit(jax.value_and_grad(rate))(1.0))
    assert dj.linalg.STORE.created == before
    jax.block_until_ready(jax.jit(jax.value_and_grad(shape))(1.0))
    assert dj.linalg.STORE.created - before == (3 if method == "arnoldi" else 0)


@pytest.mark.parametrize("method", METHODS)
def test_vmap_equals_the_loop(method):
    """``jax.vmap`` over three values of E (M and C shared) equals the loop: eigenvalues (measured at most 3.6e-13
    relative), right and left modes (measured at most 3.9e-12), tolerance 1e-10."""
    structure, _, M = beam(nx=4, ny=1, nz=2)
    C = damping(structure.stiffness(), M)
    use = settings(method)

    def modes(E):
        result = dj.analysis.modal_analysis(structure.stiffness({"steel.E": E}), M, 3, C=C, settings=use)
        return result.eigenvalues, result.modes, result.left_modes

    E = jnp.array([190e9, 210e9, 230e9])
    batch = jax.vmap(modes)(E)
    loop = [modes(value) for value in E]
    for i in range(3):
        for got, want in zip(batch, loop[i]):
            assert relative_error(got[i], want) < 1e-10


# ----------------------------------------------------------------------------------------------- the methods
@pytest.mark.slow
def test_arnoldi_equals_dense_on_a_box():
    """A hex8 box of 1890 free dofs (``box(18, 6, 4)``, 0.9 x 0.3 x 0.2 m, clamped at x = 0: a rectangular section,
    its bending modes distinct; a square one has pairs 1e-7 apart, whose vectors mix), C not proportional (Rayleigh
    plus a point damper), 10 modes: ``"arnoldi"`` against ``"dense"`` (measured 1.3e-12 on lambda, tolerance 1e-10;
    9.8e-12 on phi and 2.8e-11 on psi, tolerance 1e-9), and ``symmetric=True`` (one Arnoldi run, psi = phi / phi^T T'
    phi) against ``symmetric=False`` (two runs paired) on this symmetric problem (lambda bit for bit, psi 1.6e-12;
    tolerance 1e-10). Times (one socket, one BLAS thread, the machine shared): the dense method 62 s (the eig of 3780
    unknowns), Arnoldi 0.22 s, 0.43 s with ``symmetric=False``."""
    from box import box

    setup = dj.model.Setup(box(18, 6, 4, 0.9, 0.3, 0.2))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    K, M = structure.stiffness(), structure.mass()
    assert K.n == 1890
    C = damping(K, M)
    arnoldi, dense_ = (dj.analysis.modal_analysis(K, M, 10, C=C, settings=settings(method)) for method in METHODS)
    assert relative_error(arnoldi.eigenvalues, dense_.eigenvalues) < 1e-10
    assert relative_error(arnoldi.modes, dense_.modes) < 1e-9
    assert relative_error(arnoldi.left_modes, dense_.left_modes) < 1e-9
    general = dj.analysis.modal_analysis(K, M, 10, C=C, settings=settings("arnoldi", symmetric=False))
    assert relative_error(general.eigenvalues, arnoldi.eigenvalues) < 1e-10
    assert relative_error(general.left_modes, arnoldi.left_modes) < 1e-10


@pytest.mark.slow
def test_arnoldi_on_a_large_box():
    """A hex8 box of 29 640 free dofs (``box(40, 18, 12)``, 1 x 0.45 x 0.3 m, clamped at x = 0: a rectangular
    section), damped by Rayleigh (alpha = 5 1/s, beta = 2e-6 s), 20 modes by Arnoldi: the backward error of each mode,
    |T(lambda) phi| / ((|K|_1 + |lambda| |C|_1 + |lambda|^2 |M|_1) |phi|), right and left (measured at most 3.2e-14,
    tolerance 1e-10). 11.3 s (PARDISO factorizes P(sigma), the default of the CPU with MKL), its real modes by
    Lanczos 4.9 s (one socket, the machine shared: the decision)."""
    import scipy.sparse.linalg as spla

    from box import box

    setup = dj.model.Setup(box(40, 18, 12, 1.0, 0.45, 0.3))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.damping(mass=ALPHA, stiffness=BETA)
    structure = setup.build()
    K, M, C = structure.stiffness(), structure.mass(), structure.damping()
    assert K.n == 29640
    result = jax.block_until_ready(dj.analysis.modal_analysis(K, M, 20, C=C))
    Ks, Ms, Cs = K.to_scipy(), M.to_scipy(), C.to_scipy()
    lam, phi, psi = (np.asarray(a) for a in (result.eigenvalues, result.modes, result.left_modes))
    norms = [spla.norm(A, 1) for A in (Ks, Cs, Ms)]
    for j, value in enumerate(lam):
        scale = norms[0] + abs(value) * norms[1] + abs(value) ** 2 * norms[2]
        right = Ks @ phi[:, j] + value * (Cs @ phi[:, j]) + value ** 2 * (Ms @ phi[:, j])
        left = Ks.T @ psi[:, j] + value * (Cs.T @ psi[:, j]) + value ** 2 * (Ms.T @ psi[:, j])
        assert np.linalg.norm(right) < 1e-10 * scale * np.linalg.norm(phi[:, j])
        assert np.linalg.norm(left) < 1e-10 * scale * np.linalg.norm(psi[:, j])


# -------------------------------------------------------------------------------------------------- refusals
def test_what_is_refused():
    """The refusals of task T02.3, each by its text: Lanczos on complex modes (in the settings with
    ``symmetric=False``, in the analysis with C), Arnoldi on dense matrices, its settings on dense matrices, a C on
    another pattern or of another kind, ``"dense"`` beyond DENSE_LIMIT // 2 dofs on sparse matrices, n_modes out of
    range, ``lanczos_vectors`` too small for Arnoldi, ``symmetric`` not a bool, the right and left spectra of Arnoldi
    that disagree (`eigen_complex.MATCH_GAP` set below zero)."""
    structure, K, M = beam(nx=3, ny=1, nz=1)
    C = damping(K, M)
    with pytest.raises(ValueError, match=r"^method='lanczos' solves the real symmetric problem; complex modes \(C "
                                         r"given or symmetric=False\) take 'arnoldi', 'dense' or 'homotopy': "
                                         r"symmetric=False$"):
        settings("lanczos", symmetric=False)
    with pytest.raises(ValueError, match="^method='lanczos' solves the real symmetric problem"):
        dj.analysis.modal_analysis(K, M, 2, C=C, settings=settings("lanczos"))
    with pytest.raises(ValueError, match="^method='lanczos' solves the real symmetric problem.*a complex sigma"):
        settings("lanczos", sigma=1j)
    with pytest.raises(ValueError, match="^method='arnoldi' takes sparse matrices"):
        dj.analysis.modal_analysis(K.todense(), M.todense(), 2, C=C.todense(), settings=settings("arnoldi"))
    with pytest.raises(ValueError, match="^tol: settings of method='arnoldi', which takes sparse matrices"):
        dj.analysis.modal_analysis(K.todense(), M.todense(), 2, C=C.todense(), settings=settings(tol=1e-8))
    with pytest.raises(ValueError, match="^K, M and C must all be sparse"):
        dj.analysis.modal_analysis(K, M, 2, C=C.todense())
    other = dj.linalg.SparseMatrix(C.values, dj.linalg.SparsePattern(C.pattern.rows, C.pattern.cols,
                                                                     type(C.pattern.csc)(C.n, C.pattern.csc.indptr,
                                                                                         C.pattern.csc.indices)))
    with pytest.raises(ValueError, match=r"^C must be on the sparse pattern of K \(as structure.damping\(\) is\)"):
        dj.analysis.modal_analysis(K, M, 2, C=other)
    with pytest.raises(ValueError, match=r"^need 1 <= n_modes < n = \d+ for method=.arnoldi."):
        dj.analysis.modal_analysis(K, M, K.n, C=C)
    with pytest.raises(ValueError, match="^n_modes must be an integer"):
        dj.analysis.modal_analysis(K, M, 2.0, C=C)
    with pytest.raises(ValueError, match=r"^lanczos_vectors must satisfy 10 <= lanczos_vectors <= 2n = "):
        dj.analysis.modal_analysis(K, M, 2, C=C, settings=settings(lanczos_vectors=9))
    with pytest.raises(ValueError, match=r"^symmetric is True \(K, C and M symmetric\) or False"):
        settings(symmetric="no")
    _, big = clamped_beam(nx=40, ny=4, nz=6)
    Kb = big.stiffness()
    assert Kb.n > eigen_complex.COMPLEX_DENSE_LIMIT
    with pytest.raises(ValueError, match=r"^method='dense' of complex modes builds the state form of 2n unknowns: "
                                         r"n = \d+ > DENSE_LIMIT // 2 = 3000; use method='arnoldi'$"):
        dj.analysis.modal_analysis(Kb, big.mass(), 2, C=Kb * 0.0, settings=settings("dense"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(eigen_complex, "MATCH_GAP", -1.0)
        with pytest.raises(Exception, match="arnoldi: the right and left spectra of Arnoldi disagree"):
            np.asarray(dj.analysis.modal_analysis(K, M, 2, C=C, settings=settings("arnoldi", symmetric=False))
                       .eigenvalues)


@pytest.mark.parametrize("method", METHODS)
def test_a_free_body_without_damping_is_refused(method):
    """A free hex8 box (no support), C = 0 (``symmetric=False``) or beta K (its rigid motions undamped): lambda = 0
    is double and defective, computed as two roots +-delta, delta ~ 1e-8 w0; refused by the message of the non-simple
    eigenvalues (`eigen_complex.SPLIT_RATIO`), with Arnoldi before the disagreement of its two runs that it causes.
    Damped by alpha M (1 1/s), its rigid motions are simple (lambda = 0 and -alpha, each six times: a
    repeated-eigenvalue warning when differentiated), accepted: the 12 of them, all real (their round-off |Im lambda|
    ~ 1e-10 w0 is below `eigen_complex.REAL_RATIO` w0), within 1e-9 w0 of 0 and -1 (measured 1.0e-10 w0)."""
    from box import box

    setup = dj.model.Setup(box(4, 2, 2, 0.4, 0.05, 0.06))
    setup.material("steel", **STEEL)
    free = setup.build()
    K, M = free.stiffness(), free.mass()
    message = r"mode \d+ \(lambda = .*\): psi\^T T'\(lambda\) phi = 0: the eigenvalue is not simple \(a free body"
    with pytest.raises(Exception, match=message):
        np.asarray(dj.analysis.modal_analysis(K, M, 6, settings=settings(method, symmetric=False)).eigenvalues)
    with pytest.raises(Exception, match=message):
        np.asarray(dj.analysis.modal_analysis(K, M, 6, C=K * 1e-6, settings=settings(method)).eigenvalues)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                        # a plain call: no repeated-eigenvalue warning (U-04)
        damped = dj.analysis.modal_analysis(K, M, 12, C=M * 1.0, settings=settings(method))
        lam = np.asarray(damped.eigenvalues)
    with pytest.warns(RuntimeWarning, match="repeated eigenvalues"):                  # differentiated: it warns
        jax.block_until_ready(jax.jit(lambda s: jax.jvp(lambda t: dj.analysis.modal_analysis(
            K, M, 12, C=M * t, settings=settings(method)).eigenvalues, (s,), (s,)))(1.0))
    w0 = np.sqrt(np.abs(np.asarray(K.diagonal())).max() / np.asarray(M.diagonal()).max())
    assert np.abs(lam[:6] + 1.0).max() < 1e-9 * w0 and np.abs(lam[6:]).max() < 1e-9 * w0
    assert np.all(np.asarray(damped.frequencies) >= 0.0)       # max(Im lambda, 0): the round-off Im of a real root
    stiff = K.with_values(K.values.at[position(K, 5, 5)].multiply(1e6))    # w0 x 450: the round-off of 0 follows w_t
    with pytest.raises(Exception, match=message):
        np.asarray(dj.analysis.modal_analysis(stiff, M, 6, settings=settings(method, symmetric=False)).eigenvalues)


@pytest.mark.filterwarnings("ignore:repeated eigenvalues")     # six rigid frequencies closer than its round-off
@pytest.mark.parametrize("method", METHODS)
def test_a_stiff_dof_does_not_refuse_the_low_modes(method):
    """The free hex8 box on an uneven foundation (diag K + (2 pi 3 Hz)^2 (1 + r_i) diag M, r_i in [0, 1): six distinct
    rigid frequencies from 3 to 4.2 Hz) and one dof 1e6 times stiffer, undamped (C = 0): its w0 (the state form) is
    450 times larger, its typical frequency w_t (`eigen_complex._typical`) 75 times. 2 omega_min = 8.2e-7 w_t but
    1.2e-7 w0: the scale w0 refused these simple modes as non-simple (the review); w_t accepts them, their omega
    within 2e-2 of `scipy.linalg.eigh` (measured 2.2e-3 dense, 5.4e-3 Arnoldi: both and SciPy carry the round-off of
    the stiff dof, the accuracy set by omega / w_t, decision)."""
    from box import box

    setup = dj.model.Setup(box(4, 2, 2, 0.4, 0.05, 0.06))
    setup.material("steel", **STEEL)
    free = setup.build()
    K0, M = free.stiffness(), free.mass()
    rows, cols = np.asarray(K0.pattern.rows), np.asarray(K0.pattern.cols)
    diag = np.flatnonzero(rows == cols)
    spread = 1 + np.random.default_rng(0).random(diag.size)
    K = K0.with_values(K0.values.at[diag].add((2 * np.pi * 3.0) ** 2 * np.asarray(M.values)[diag] * spread))
    K = K.with_values(K.values.at[diag[5]].multiply(1e6))
    k_diag, m_diag = np.asarray(K.diagonal()), np.asarray(M.diagonal())
    w0, typical = eigen_complex._w0(k_diag, m_diag), eigen_complex._typical(k_diag, m_diag)
    omega = np.sqrt(scipy.linalg.eigh(dense(K), dense(M), eigvals_only=True)[:6])
    assert 2 * omega.min() < eigen_complex.SPLIT_RATIO * w0 and 2 * omega.min() > eigen_complex.SPLIT_RATIO * typical
    lam = np.asarray(dj.analysis.modal_analysis(K, M, 6, C=K * 0.0, settings=settings(method)).eigenvalues)
    assert np.abs(np.sort(lam.imag) - omega).max() < 2e-2 * omega.min()


def test_the_dense_method_refuses_a_mass_that_is_not_positive_definite():
    """A free dof without mass: refused by the check of concrete values (``"dense"``, ``symmetric=True``), and under
    ``jax.jit`` by the host report (its Cholesky factorization failed); an M of indefinite symmetric part with
    ``normalization="mass"``: refused (take ``"max"``), accepted with ``"max"``."""
    _, K, M = beam(nx=3, ny=1, nz=1)
    C = damping(K, M)
    Md = jnp.asarray(dense(M)).at[0, :].set(0.0).at[:, 0].set(0.0)
    with pytest.raises(ValueError, match="^method='dense' needs a positive definite M: 1 free dofs have no mass"):
        dj.analysis.modal_analysis(dense(K), Md, 2, C=dense(C))
    Kd, Cd = jnp.asarray(dense(K)), jnp.asarray(dense(C))
    run = jax.jit(lambda m: dj.analysis.modal_analysis(Kd, m, 2, C=Cd).eigenvalues)
    with pytest.raises(Exception, match=r"M is not positive definite \(its Cholesky factorization failed\)"):
        np.asarray(run(Md))
    K2, M2 = jnp.eye(2), jnp.diag(jnp.array([1.0, -1.0]))        # lambda^2 = -1 and lambda^2 = 1
    with pytest.raises(Exception, match=r"phi\^H M_s phi = -1 <= 0 .*take normalization='max'"):
        np.asarray(dj.analysis.modal_analysis(K2, M2, 2, settings=settings(symmetric=False)).eigenvalues)
    lam = dj.analysis.modal_analysis(K2, M2, 2, settings=settings(symmetric=False, normalization="max")).eigenvalues
    np.testing.assert_allclose(np.asarray(lam), [-1.0, 1j], atol=1e-14)      # the closest to sigma ~ -1e-4


@pytest.mark.skipif("pardiso" not in dj.linalg.backend_names(), reason="Intel MKL (libmkl_rt) not found")
def test_a_complex_shift_refuses_a_real_backend():
    """``backend="pardiso"`` (float64 only) with a complex sigma: refused by `modal_settings`; with a real sigma,
    PARDISO factorizes P(sigma) and the modes equal those of SuperLU (measured 3.0e-15, tolerance 1e-10)."""
    with pytest.raises(ValueError, match=r"^modal_settings: a complex sigma \(1j\) makes K \+ sigma C \+ sigma\^2 M "
                                         r"complex, which backend='pardiso' does not factorize"):
        settings("arnoldi", sigma=1j, backend="pardiso")
    _, K, M = beam()
    C = damping(K, M)
    by = {name: dj.analysis.modal_analysis(K, M, 5, C=C, settings=settings("arnoldi", backend=name)).eigenvalues
          for name in ("superlu", "pardiso")}
    assert relative_error(by["pardiso"], by["superlu"]) < 1e-10


# --------------------------------------------------------------------------------- the structure, the viewer
def test_structure_damping():
    """``Structure.damping`` equals its kernel ``_damping`` bit for bit (consistent and lumped), None without a
    damping declaration; ``jax.vmap`` over alpha equals the loop, and ``jax.grad`` in alpha and beta of a weighted sum
    of its values is that of M and K (C is linear in them: measured 0 and 1.1e-16 relative, tolerance 1e-14)."""
    from box import box

    mesh = box(3, 1, 1)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    assert setup.build().damping() is None
    setup.damping(mass=ALPHA, stiffness=BETA)
    structure = setup.build()
    for lumped in (False, True):
        C = structure.damping(lumped=lumped)
        kernel = structure._damping(structure._params(None, "damping"), lumped=lumped)
        assert np.array_equal(np.asarray(C.values), np.asarray(kernel.values))
        assert C.pattern.csc is structure.stiffness().pattern.csc
    weights = jnp.asarray(np.random.default_rng(0).standard_normal(structure.stiffness().nnz))
    alphas = jnp.array([1.0, 2.0, 3.0])
    batch = jax.vmap(lambda a: structure.damping({"damping.mass": a}).values)(alphas)
    loop = jnp.stack([structure.damping({"damping.mass": a}).values for a in alphas])
    assert np.array_equal(np.asarray(batch), np.asarray(loop))
    grad = jax.grad(lambda v: jnp.sum(weights * structure.damping(v).values))(
        {"damping.mass": ALPHA, "damping.stiffness": BETA})
    np.testing.assert_allclose(grad["damping.mass"], jnp.sum(weights * structure.mass().values), rtol=1e-14)
    np.testing.assert_allclose(grad["damping.stiffness"], jnp.sum(weights * structure.stiffness().values), rtol=1e-14)
    with pytest.raises(TypeError, match="^damping: lumped is True or False"):
        structure.damping(lumped="yes")


def test_the_scene_of_complex_modes():
    """``view.scene(structure, modal_analysis(K, M, 4, C=C))`` is built without rendering: a step per mode, the real and
    imaginary parts of the turned modes, and the data of each step ``growth_rate`` (Re lambda), ``damping_ratio``
    (-Re lambda / |lambda|) and ``unstable`` (False here)."""
    structure, K, M = beam(nx=3, ny=1, nz=1)
    C = damping(K, M)
    result = dj.analysis.modal_analysis(K, M, 4, C=C)
    scene = dj.view.scene(structure, result)
    lam = np.asarray(result.eigenvalues)
    data = scene.meta["steps"]["data"]
    assert len(data) == 4
    for entry, value in zip(data, lam):
        assert entry["growth_rate"] == pytest.approx(value.real, rel=1e-12)
        assert entry["damping_ratio"] == pytest.approx(-value.real / abs(value), rel=1e-12)
        assert entry["unstable"] is False


def test_the_device_line_of_the_complex_modes():
    """The line ``"modal_analysis.complex_method"`` of `linalg._devices` holds `COMPLEX_METHODS`: Arnoldi on the host,
    the dense method and the homotopy on the device; ``"auto"`` takes Arnoldi on the CPU and the dense method on the
    GPU."""
    from dyna_jax.linalg import _devices

    line = "modal_analysis.complex_method"
    assert set(_devices.PATHS[line]) == set(dj.analysis.COMPLEX_METHODS)
    assert _devices.PATHS[line] == {"arnoldi": "host", "dense": "device", "homotopy": "device"}
    assert _devices.DEFAULTS[line] == {"cpu": "arnoldi", "gpu": "dense"}


def test_the_messages(caplog):
    """The INFO of the settings (``dyna_jax.analysis.modal``) and of the solve (``dyna_jax.linalg.eigen_complex``):
    the method, its backend, the shift, the frequencies and the growth rates; DEBUG, the backward errors."""
    import logging

    _, K, M = beam(nx=3, ny=1, nz=1)
    C = damping(K, M)
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        jax.block_until_ready(dj.analysis.modal_analysis(K, M, 2, C=C).eigenvalues)
    texts = [r.getMessage() for r in caplog.records]
    assert any(t.startswith("modal analysis: 2 complex modes, ") and "damped, symmetric, arnoldi (superlu, default), "
               "shift auto, mass normalization, on cpu" in t for t in texts), texts
    assert any(t.startswith("arnoldi: shift -") and "superlu factorization" in t and "growth rates" in t
               for t in texts), texts
    assert any(t.startswith("arnoldi: backward errors") for t in texts), texts


# ------------------------------------------------------------------------------------------------------ the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """The dense method of complex modes on the GPU (``method=None`` there, ``jax.lax.linalg.eig`` by cuSOLVER for the
    right vectors, the left ones by a solve with V^T on the card) against the CPU (``method=None``: Arnoldi), the beam
    damped (216 free dofs), 6 modes after normalization, and ``symmetric=False`` with an unsymmetric K: lambda within
    1.1e-13, phi and psi within 4.9e-12 (measured; tolerance 1e-10). 0.14 s on the GPU, 0.04 s on the CPU (compiled;
    the first call 8 s on the GPU)."""
    from devices import run_on

    _, K, M = beam()
    C = damping(K, M)
    Ku = skewed(K, 0.05 * float(jnp.abs(K.values).max()))
    for k_, symmetric in ((K, True), (Ku, False)):
        def modes(K, M, C):
            r = dj.analysis.modal_analysis(K, M, 6, C=C, settings=settings(symmetric=symmetric))
            return r.eigenvalues, r.modes, r.left_modes

        cpu = run_on("cpu", modes, k_, M, C)
        gpu = run_on("gpu", modes, k_, M, C)
        assert next(iter(gpu.result[0].devices())).platform == "gpu"
        for got, want in zip(gpu.result, cpu.result):
            assert relative_error(got, want) < 1e-10
