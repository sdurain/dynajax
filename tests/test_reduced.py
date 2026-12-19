"""A reduced model, example 2 of the plan of the setup in small (the app
``docs/plans/2026-11-21-mise-en-donnees.md``): an assembly of a plate and four screws in two materials, loaded by a
pressure, forces and gravity, projected on its modes. The stiffness is affine in the Young's modulus of a material, so
its projection is too: JAX gives the affine term (``jax.jacfwd``), and the reduced model ``Kr0 + E dKr`` equals the
direct projection of the stiffness at every E. `modal_analysis` takes the dense reduced matrices by its one entry (the
dense method, their default), under ``jax.vmap`` and ``jax.grad``.

References: the direct projection ``reduce(basis, structure.stiffness({"alu.E": E}))`` (one assembly per E), SciPy's
dense generalized eigensolver on the reduced matrices, the closed form of the eigenvalue derivative (phi^T dKr phi
for mass-normalised modes) and central finite differences.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from dyna_jax.model import Assembly, Part, PartDefinition, ProductTree, Setup, Zone
from helpers import directional_fd, relative_error

#: The Young's modulus of the aluminium as declared, and the moduli of the sweep (MPa).
E0 = 70e3
SWEEP = jnp.linspace(65e3, 75e3, 5)
#: The size of the basis and the number of modes of the reduced model.
BASIS, MODES = 12, 6


@pytest.fixture(scope="module")
def bracket():
    """``(structure, basis, (Kr0, dKr, Mr, fr))``: a plate of aluminium on four steel screws (one definition, "M8"),
    clamped at its base, a pressure on the joint, forces on the heads and gravity (mm, t, s, N, MPa); the basis of its
    first `BASIS` modes and the reduced model affine in ``"alu.E"``."""
    mesh = box(6, 2, 2, lx=6.0, ly=2.0, lz=1.0)
    x = mesh.cell_centers()
    screws = {f"SCREW_{k}": np.flatnonzero(np.isclose(x[:, 0], column + 0.5) & (x[:, 2] > 0.5))
              for k, column in enumerate((0, 2, 3, 5))}                    # the upper cells of four columns
    plate = np.flatnonzero(x[:, 2] < 0.5)
    rest = np.setdiff1d(np.arange(mesh.n_cells), np.concatenate([plate, *screws.values()]))
    mesh = mesh.with_sets(element_sets={"PLATE": np.union1d(plate, rest), **screws},
                          node_sets={"BASE": mesh.nodes_where(lambda x, y, z: z == 0.0),
                                     "SCREW_HEADS": mesh.nodes_where(lambda x, y, z: (z == 1.0) & (x > 4.4))},
                          facet_sets={"FACE_JOINT": np.stack([plate, np.full(plate.size, 5)], axis=1)})
    tree = ProductTree(Assembly("bracket", [Part("plate", zone=Zone(elements="PLATE"), material="alu")] +
                                [Part(f"screw_{k}", "M8", zone=Zone(elements=f"SCREW_{k}")) for k in range(4)]),
                       definitions={"M8": PartDefinition("M8", material="steel")})
    setup = Setup(mesh, tree)
    setup.material("alu", E=E0, nu=0.33, rho=2.7e-9)
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.displacement("clamp", nodes="BASE", x=0.0, y=0.0, z=0.0)
    setup.pressure("joint", facets="FACE_JOINT", p=2.0)
    setup.force("screws", nodes="SCREW_HEADS", z=-500.0, total=True)
    setup.gravity("weight", z=-9810.0)
    structure = setup.build()

    reduce = dj.reduction.reduce
    K, M = structure.stiffness(), structure.mass()
    basis = dj.analysis.modal_analysis(K, M, BASIS).modes
    dKr = jax.jacfwd(lambda E: reduce(basis, structure.stiffness({"alu.E": E})))(E0)
    Kr0 = reduce(basis, K) - E0 * dKr
    return structure, basis, (Kr0, dKr, reduce(basis, M), reduce(basis, structure.load()))


def direct(structure, basis, E):
    """The stiffness projected on the basis after its assembly at E."""
    return dj.reduction.reduce(basis, structure.stiffness({"alu.E": E}))


def test_the_reduced_stiffness_is_affine_in_E_and_equals_the_direct_projection(bracket):
    """``Kr0 + E dKr`` is the projection of the stiffness assembled at E, for E inside and outside the sweep; dKr is
    the slope between any two moduli (the stiffness is affine in E: the cells of the plate scale with it, the
    screws do not), and it is not the whole reduced stiffness over E (the steel screws are no part of it)."""
    structure, basis, (Kr0, dKr, Mr, fr) = bracket
    assert Kr0.shape == dKr.shape == Mr.shape == (BASIS, BASIS) and fr.shape == (BASIS,)
    for E in (*np.asarray(SWEEP), 40e3, 140e3):
        assert relative_error(Kr0 + E * dKr, direct(structure, basis, E)) < 1e-12, E
    slope = (direct(structure, basis, 80e3) - direct(structure, basis, 60e3)) / 20e3
    assert relative_error(dKr, slope) < 1e-9
    assert relative_error(E0 * dKr, Kr0 + E0 * dKr) > 1e-2                          # Kr0: the steel screws
    np.testing.assert_allclose(Mr, np.eye(BASIS), atol=1e-12)                       # mass-normalised modes


def test_modal_analysis_takes_the_dense_reduced_matrices(bracket):
    """The dense method is the default of dense matrices: its eigenpairs are SciPy's on the reduced matrices,
    mass-normalised, and at E0 the modes of the full model (the basis is made of them); the scale of the spectrum is
    max(diag Kr / diag Mr); the eigenvalues scale with the stiffness; "max" normalization applies; the size limit of
    the dense method is that of sparse matrices made dense, not of matrices given dense."""
    structure, basis, (Kr0, dKr, Mr, _) = bracket
    full = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), MODES)
    for E in (E0, 72.5e3):
        Kr = Kr0 + E * dKr
        result = dj.analysis.modal_analysis(Kr, Mr, MODES)
        reference, vectors = scipy.linalg.eigh(np.asarray(Kr), np.asarray(Mr), subset_by_index=[0, MODES - 1])
        np.testing.assert_allclose(result.eigenvalues, reference, rtol=1e-11)
        phi = np.asarray(result.modes)
        np.testing.assert_allclose(phi.T @ np.asarray(Mr) @ phi, np.eye(MODES), atol=1e-12)
        np.testing.assert_allclose(np.abs(phi), np.abs(vectors), atol=1e-10)
        np.testing.assert_allclose(result.frequencies, np.sqrt(reference) / (2 * np.pi), rtol=1e-11)
        assert float(result.spectrum_scale) == pytest.approx(np.max(np.diag(Kr) / np.diag(Mr)), rel=1e-14)
        if E == E0:
            np.testing.assert_allclose(result.eigenvalues, full.eigenvalues, rtol=1e-10)
    Kr = Kr0 + E0 * dKr
    explicit = dj.analysis.modal_analysis(Kr, Mr, MODES, settings=dj.analysis.modal_settings(method="dense"))
    np.testing.assert_array_equal(explicit.eigenvalues, dj.analysis.modal_analysis(Kr, Mr, MODES).eigenvalues)
    np.testing.assert_allclose(dj.analysis.modal_analysis(3.0 * Kr, Mr, MODES).eigenvalues, 3.0 * full.eigenvalues,
                               rtol=1e-10)
    unit = dj.analysis.modal_analysis(Kr, Mr, MODES, settings=dj.analysis.modal_settings(normalization="max"))
    np.testing.assert_allclose(np.abs(unit.modes).max(axis=0), 1.0, rtol=1e-15)


def test_what_dense_matrices_refuse(bracket, monkeypatch):
    """Lanczos and its settings take sparse matrices only (before the bound of lanczos_vectors); K and M of one
    representation and one square size; the dense method needs a positive definite mass, here too: a mass without
    a positive diagonal is refused before the solve, an indefinite one by its failed Cholesky factorization, under
    jit and vmap too (rather than NaN results); the limit of the dense method does not apply."""
    structure, basis, (Kr0, dKr, Mr, _) = bracket
    Kr = Kr0 + E0 * dKr
    settings = dj.analysis.modal_settings
    with pytest.raises(ValueError, match="method='lanczos' takes sparse matrices"):
        dj.analysis.modal_analysis(Kr, Mr, MODES, settings=settings(method="lanczos"))
    with pytest.raises(ValueError, match="tol, backend: settings of method='lanczos', which takes sparse matrices"):
        dj.analysis.modal_analysis(Kr, Mr, MODES, settings=settings(tol=1e-8, backend="superlu"))
    with pytest.raises(ValueError, match=r"must both be sparse \(SparseMatrix\) or both dense"):
        dj.analysis.modal_analysis(structure.stiffness(), Mr, MODES)
    with pytest.raises(ValueError, match=r"square matrices of one size \[n, n\]"):
        dj.analysis.modal_analysis(Kr, Mr[:-1, :-1], MODES)
    with pytest.raises(ValueError, match=f"n_modes < n = {BASIS}"):
        dj.analysis.modal_analysis(Kr, Mr, BASIS)
    with pytest.raises(ValueError, match="lanczos_vectors: settings of method='lanczos', which takes sparse"):
        dj.analysis.modal_analysis(Kr, Mr, 3, settings=settings(lanczos_vectors=3))   # not a bound of n_modes
    with pytest.raises(ValueError, match="1 free dofs have no mass"):
        dj.analysis.modal_analysis(Kr, Mr.at[0, 0].set(0.0), MODES)
    indefinite = Mr.at[0, 1].set(2.0).at[1, 0].set(2.0)          # a positive diagonal, an eigenvalue -1
    for run in (lambda m: dj.analysis.modal_analysis(Kr, m, MODES).eigenvalues,
                jax.jit(lambda m: dj.analysis.modal_analysis(Kr, m, MODES).eigenvalues),
                lambda m: jax.vmap(lambda a: dj.analysis.modal_analysis(Kr, a * m, MODES).eigenvalues)(
                    jnp.array([1.0, 2.0]))):
        with pytest.raises(Exception, match=r"M is not positive definite \(its Cholesky factorization failed\) in"):
            jax.block_until_ready(run(indefinite))                # never NaN without an error
    monkeypatch.setattr(dj.linalg.eigen, "DENSE_LIMIT", BASIS - 1)
    np.testing.assert_allclose(dj.analysis.modal_analysis(Kr, Mr, MODES).eigenvalues,
                               scipy.linalg.eigh(np.asarray(Kr), np.asarray(Mr), eigvals_only=True)[:MODES], rtol=1e-11)


def test_the_reduced_model_maps_over_E_like_the_direct_projection(bracket):
    """The reduced model of the plan, mapped over E by ``jax.vmap`` without any assembly: its frequencies and its
    static displacement (``basis @ solve(Kr, fr)``, on the free dofs) equal those of the direct projection at each E
    and those of a Python loop; the frequencies follow E monotonically."""
    structure, basis, (Kr0, dKr, Mr, fr) = bracket

    def reduced(E):
        Kr = Kr0 + E * dKr                                    # BASIS x BASIS, without assembly
        return dj.analysis.modal_analysis(Kr, Mr, MODES).frequencies, basis @ jnp.linalg.solve(Kr, fr)

    freqs, u = jax.vmap(reduced)(SWEEP)
    assert freqs.shape == (SWEEP.size, MODES) and u.shape == (SWEEP.size, structure.dofmap.n_free)
    for k, E in enumerate(np.asarray(SWEEP)):
        Kd = direct(structure, basis, E)
        np.testing.assert_allclose(freqs[k], dj.analysis.modal_analysis(Kd, Mr, MODES).frequencies, rtol=1e-11)
        np.testing.assert_allclose(u[k], basis @ jnp.linalg.solve(Kd, fr), rtol=1e-10, atol=1e-14 * np.abs(u).max())
        loop_f, loop_u = reduced(E)
        np.testing.assert_allclose(freqs[k], loop_f, rtol=1e-12)
        np.testing.assert_allclose(u[k], loop_u, rtol=1e-12, atol=1e-15 * np.abs(u).max())
    assert np.all(np.diff(np.asarray(freqs), axis=0) > 0)
    assert np.all(np.isfinite(np.asarray(u))) and np.abs(u).max() > 0


@pytest.mark.slow
def test_the_gradients_go_through_the_dense_modal_analysis(bracket):
    """d lambda_i / dE of the reduced model is phi_i^T dKr phi_i (mass-normalised modes: the closed form of the one
    derivative rule), equal to central differences; forward and reverse modes agree; the second derivative of an
    eigenvalue (through the eigenvector derivatives, dense bordered solves) matches differences of the gradient;
    the gradient of the reduced first frequency is that of the full model within the reduction error."""
    structure, basis, (Kr0, dKr, Mr, _) = bracket

    def eigenvalues(E):
        return dj.analysis.modal_analysis(Kr0 + E * dKr, Mr, MODES).eigenvalues

    phi = dj.analysis.modal_analysis(Kr0 + E0 * dKr, Mr, MODES).modes
    closed = jnp.einsum("ai,ab,bi->i", phi, dKr, phi)
    forward = jax.jacfwd(eigenvalues)(E0)
    np.testing.assert_allclose(forward, closed, rtol=1e-10)
    np.testing.assert_allclose(jax.jacrev(eigenvalues)(E0), forward, rtol=1e-12)
    np.testing.assert_allclose(directional_fd(eigenvalues, E0, 1.0, 10.0), forward, rtol=1e-7)
    second = jax.grad(jax.grad(lambda E: eigenvalues(E)[1]))(E0)
    fd = directional_fd(jax.grad(lambda E: eigenvalues(E)[1]), E0, 1.0, 10.0)
    assert float(second) == pytest.approx(float(fd), rel=1e-5)

    def f1(values):
        K, M = structure.stiffness(values), structure.mass(values)
        return dj.analysis.modal_analysis(K, M, 1).frequencies[0]

    full = jax.grad(f1)({"alu.E": E0})["alu.E"]
    reduced = jax.grad(lambda E: dj.analysis.modal_analysis(Kr0 + E * dKr, Mr, 1).frequencies[0])(E0)
    assert float(reduced) == pytest.approx(float(full), rel=1e-10)        # the basis holds the first mode at E0
