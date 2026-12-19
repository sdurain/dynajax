"""SuperLU's symmetric mode for the matrices that the library builds symmetric positive definite (task P2, decision
``2026-11-28-superlu-symmetric-mode.md``): the private hint ``definite`` of `linalg.factorization._factorize`, the
safety net of `SuperLU._factorize_definite` (the signs of the pivots, no row exchanged, the pivot ratio), and the
callers that pass the hint or not. The oracles: NumPy's dense solve, and partial pivoting (another path of
computation, with row exchanges)."""
import logging
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

import dyna_jax as dj
import transient_contact_2d as tc
from box import box, rectangle
from dyna_jax.analysis import static
from dyna_jax.integrators._schemes import _coefficients
from dyna_jax.linalg import backends
from dyna_jax.linalg.factorization import _factorize
from helpers import STEEL, clamped_beam, directional_fd, pressed_block, relative_error

#: SuperLU is a backend of the host: the default device is the CPU, also in the GPU mode (`conftest.on_the_cpu`: on
#: the GPU, ``backend=None`` takes cuDSS when it is installed, T01.2), but for the test marked ``gpu``.
pytestmark = pytest.mark.usefixtures("on_the_cpu")

BACKENDS = "dyna_jax.linalg.backends"
#: The mesh of P1's harness for the timing test (a gmsh tet4 hollow cube, 10 350 free dofs).
HOLLOW_CUBE = Path(__file__).resolve().parents[1] / "bench" / "data" / "hollow_cube" / "hollow_cube_0.05.npz"


# ------------------------------------------------------------------------------------------------- the matrices
def _held(mesh, hypothesis=None):
    """The structure of ``mesh`` in steel, clamped on x = 0 (``hypothesis``: that of a planar mesh)."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    axes = ("x", "y", "z")
    if hypothesis is not None:
        setup.elements("plate", formulation=hypothesis)
        axes = ("x", "y")
    setup.displacement("clamp", nodes="x0", **{a: 0.0 for a in axes})
    return setup.build()


def _step_matrix(structure, rho_inf=0.9, h=1e-4, alpha=1.0, beta=1e-5):
    """S = c_a M + c_v C + c_u K of generalized-alpha at the step h (`_schemes.GeneralizedAlpha`), C = alpha M +
    beta K."""
    alpha_m, alpha_f, gamma, b = _coefficients(rho_inf)
    c_u = 1.0 - alpha_f
    c_a, c_v = (1.0 - alpha_m) / (b * h**2), c_u * gamma / (b * h)
    K, M = structure.stiffness(), structure.mass()
    return K.with_values((c_a + c_v * alpha) * M.values + (c_u + c_v * beta) * K.values)


def _definite_matrices():
    return {
        "hex8 beam K": clamped_beam()[1].stiffness(),
        "tet4 box K": _held(box(4, 2, 2, cell_type="tet4")).stiffness(),
        "quad4 plane strain K": _held(rectangle(8, 4), "plane_strain").stiffness(),
        "hex8 beam step matrix": _step_matrix(clamped_beam()[1]),
    }


DEFINITE = _definite_matrices()


def _scipy(A):
    return A.pattern.csc.matrix(np.asarray(A.values))


def _laplacian(n=30, shift=0.0):
    """The 2D Laplacian of n x n points (5 points) minus ``shift`` I, a SciPy CSC matrix."""
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    I = sp.identity(n)
    return (sp.kron(T, I) + sp.kron(I, T) - shift * sp.identity(n * n)).tocsc()


def _fall_backs(caplog):
    return [r.getMessage() for r in caplog.records if r.name == BACKENDS and r.levelno == logging.INFO]


class _SpliuSpy:
    """Records the keyword arguments of each call of ``scipy.sparse.linalg.splu`` made by the backend."""

    def __init__(self, monkeypatch):
        self.calls = []
        self._splu = backends.spla.splu
        monkeypatch.setattr(backends.spla, "splu", self)

    def __call__(self, A, **kwargs):
        self.calls.append(kwargs)
        return self._splu(A, **kwargs)

    @property
    def modes(self):
        return ["symmetric" if c.get("options", {}).get("SymmetricMode") else "partial" for c in self.calls]


class _Spy:
    """A backend that notes which of ``factorize`` and ``_factorize_definite`` the library calls, and delegates to
    SuperLU."""

    name = "spy"

    def __init__(self):
        self.calls = []
        self._superlu = backends.SuperLU()

    def factorize(self, A):
        self.calls.append("factorize")
        return self._superlu.factorize(A)

    def _factorize_definite(self, A):
        self.calls.append("definite")
        return self._superlu._factorize_definite(A)


@pytest.fixture
def spy(monkeypatch):
    spy = _Spy()
    monkeypatch.setitem(backends._BACKENDS, "spy", spy)
    return spy


@pytest.fixture
def partial_only(monkeypatch):
    """SuperLU's ``_factorize_definite`` replaced by its ``factorize``: the analyses forced to partial pivoting."""
    monkeypatch.setattr(backends.SuperLU, "_factorize_definite", backends.SuperLU.factorize)


# ------------------------------------------------------------------------------------------- 1. the same solution
@pytest.mark.parametrize("name", list(DEFINITE))
def test_the_symmetric_mode_solves_as_partial_pivoting_and_as_numpy(name):
    """On four symmetric positive definite matrices (K of hex8, tet4 and quad4 in plane strain, held; the step
    matrix of generalized-alpha of the beam, Rayleigh damping): ``_factorize(A, definite=True).solve`` equals
    ``factorize(A).solve`` (measured 3.2e-13 on the hex8 beam, whose K has a condition number of 3.5e4, 2.3e-15 at
    most on the others; tolerance 1e-12) and NumPy's dense solve (2.4e-13 and 2.5e-15; tolerance 1e-11), on one and
    three columns (3.1e-13), and its transposed solve (``jax.grad`` of ``w @ solve(f)`` in f) equals NumPy's solve
    with A^T (2.6e-13; tolerance 1e-11)."""
    A = DEFINITE[name]
    dense = np.asarray(A.todense())
    rng = np.random.default_rng(0)
    f, w, F = rng.standard_normal(A.n), rng.standard_normal(A.n), rng.standard_normal((A.n, 3))
    factors = _factorize(A, definite=True)
    x = factors.solve(jnp.asarray(f))
    assert relative_error(x, dj.linalg.factorize(A).solve(jnp.asarray(f))) < 1e-12
    assert relative_error(x, np.linalg.solve(dense, f)) < 1e-11
    assert relative_error(factors.solve(jnp.asarray(F)), np.linalg.solve(dense, F)) < 1e-11
    transposed = jax.grad(lambda f: jnp.asarray(w) @ factors.solve(f))(jnp.asarray(f))
    assert relative_error(transposed, np.linalg.solve(dense.T, w)) < 1e-11


# ------------------------------------------------------------------------------------- 2. the mode is taken
def test_the_hint_takes_superlu_symmetric_mode_with_the_same_fill(monkeypatch, caplog):
    """With the hint, ``splu`` is called once, with ``diag_pivot_thresh=0`` and ``SymmetricMode``, the ordering of
    the backend; the fill (L + U) is that of partial pivoting on the tet4 box (4712 both; tolerance 0.01 %), no
    row is exchanged, and nothing is written at INFO (the normal path is silent); without the hint, ``splu`` is
    called as before (the ordering alone)."""
    A = DEFINITE["tet4 box K"]
    f = jnp.ones(A.n)
    splu = _SpliuSpy(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger=BACKENDS):
        np.asarray(_factorize(A, definite=True).solve(f))
        np.asarray(dj.linalg.factorize(A).solve(f))
    assert splu.calls == [dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}),
                          dict(permc_spec="MMD_AT_PLUS_A")]
    assert _fall_backs(caplog) == []
    debug = [r.getMessage() for r in caplog.records if r.name == BACKENDS]
    assert "symmetric mode" in debug[0] and "partial pivoting" in debug[1]
    backend = backends.SuperLU()
    symmetric, partial = backend._factorize_definite(_scipy(A)), backend.factorize(_scipy(A))
    assert abs(symmetric._factor_nnz - partial._factor_nnz) <= 1e-4 * partial._factor_nnz
    np.testing.assert_array_equal(symmetric._lu.perm_r, symmetric._lu.perm_c)


def test_another_ordering_than_a_symmetric_one_keeps_partial_pivoting(monkeypatch):
    """``SuperLU(permc_spec="COLAMD")`` (an ordering of A^T A, not a symmetric permutation): the hint factorizes by
    ``factorize``; ``"NATURAL"`` takes the symmetric mode."""
    A = _scipy(DEFINITE["tet4 box K"])
    splu = _SpliuSpy(monkeypatch)
    backends.SuperLU(permc_spec="COLAMD")._factorize_definite(A)
    backends.SuperLU(permc_spec="NATURAL")._factorize_definite(A)
    assert splu.modes == ["partial", "symmetric"]
    assert splu.calls[0] == dict(permc_spec="COLAMD")


# --------------------------------------------------------------------------------------------- 3. the safety net
def test_an_indefinite_matrix_falls_back_to_partial_pivoting(monkeypatch, caplog):
    """K - sigma M of the beam, sigma between its 3rd and 4th eigenvalues (scipy.linalg.eigh, dense): indefinite. With
    the hint, ``splu`` runs in symmetric mode, then again with partial pivoting, one INFO message says why (3 pivots
    <= 0), and the solution equals NumPy's (measured 2.6e-14, tolerance 1e-10)."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    lam = scipy.linalg.eigh(np.asarray(K.todense()), np.asarray(M.todense()), eigvals_only=True)
    sigma = 0.5 * (lam[2] + lam[3])
    A = K.with_values(K.values - sigma * M.values)
    f = np.random.default_rng(1).standard_normal(A.n)
    splu = _SpliuSpy(monkeypatch)
    with caplog.at_level(logging.INFO, logger=BACKENDS):
        x = np.asarray(_factorize(A, definite=True).solve(jnp.asarray(f)))
    assert splu.modes == ["symmetric", "partial"]
    assert _fall_backs(caplog) == [
        f"superlu: the matrix taken as symmetric positive definite is not (3 pivots <= 0; n = {A.n}): factorized "
        "again with partial pivoting"]
    assert relative_error(x, np.linalg.solve(np.asarray(A.todense()), f)) < 1e-10


def test_the_signs_of_the_pivots_see_what_their_ratio_does_not(caplog):
    """The 2D Laplacian of 30 x 30 points minus 3.3 I: indefinite, yet in symmetric mode SuperLU raises nothing,
    exchanges no row and its pivot ratio (measured 1.4e-5) is far above `PIVOT_RATIO`: the fall back comes from the
    signs of the pivots (317 <= 0), also with ``check_singular=False`` (the net guards the mode, not the
    singularity); the solution equals NumPy's (measured 1.7e-14, tolerance 1e-10)."""
    A = _laplacian(shift=3.3)
    lu = backends.spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    pivots = lu.U.diagonal()
    np.testing.assert_array_equal(lu.perm_r, lu.perm_c)
    assert backends._pivot_ratio(pivots) > 1e3 * backends.PIVOT_RATIO
    negative = int(np.count_nonzero(pivots <= 0))
    assert negative > 0
    f = np.random.default_rng(2).standard_normal(A.shape[0])
    for backend in (backends.SuperLU(), backends.SuperLU(check_singular=False)):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=BACKENDS):
            x = backend._factorize_definite(A).solve(f)
        assert _fall_backs(caplog) == [
            f"superlu: the matrix taken as symmetric positive definite is not ({negative} pivots <= 0; n = 900): "
            "factorized again with partial pivoting"]
        assert relative_error(x, np.linalg.solve(A.toarray(), f)) < 1e-10


def test_a_zero_on_the_diagonal_falls_back(caplog):
    """A bordered matrix [[K, B], [B^T, 0]] (the tet4 box, B three unit columns on three dofs: the multipliers of
    three imposed values): symmetric, indefinite, zeros on the diagonal that the ordering takes first (degree 1); the
    symmetric mode exchanges rows (or meets an exactly zero pivot) and falls back; the solution equals NumPy's
    (measured 1.0e-15, tolerance 1e-10). A border on every dof (degree n) would come last, its pivot made negative
    by the elimination: the signs see it then."""
    K = _scipy(DEFINITE["tet4 box K"])
    n, dofs = K.shape[0], [0, 17, 40]
    B = sp.csc_matrix((np.full(3, float(K.diagonal().mean())), (dofs, range(3))), shape=(n, 3))
    A = sp.bmat([[K, B], [B.T, None]], format="csc")
    f = np.random.default_rng(3).standard_normal(A.shape[0])
    with caplog.at_level(logging.INFO, logger=BACKENDS):
        x = backends.SuperLU()._factorize_definite(A).solve(f)
    (message,) = _fall_backs(caplog)
    assert "(rows exchanged;" in message or "(an exactly zero pivot;" in message
    assert relative_error(x, np.linalg.solve(A.toarray(), f)) < 1e-10


def test_a_singular_matrix_with_the_hint_raises_the_same_error():
    """The free block box(2, 1, 1) without a support (`test_sparse_solve.test_singular_structure_is_detected`): with
    the hint, the symmetric mode falls back (pivots <= 0) or probes its factors (all positive, a ratio of round-off),
    and `SingularMatrixError` comes with its message (at the read of the result: the error of a host callback)."""
    setup = dj.model.Setup(box(2, 1, 1))
    setup.material("unit", E=1.0, nu=0.3)
    K = setup.build().stiffness()
    with pytest.raises(Exception, match="singular up to round-off"):
        np.asarray(_factorize(K, definite=True).solve(jnp.ones(K.n)))
    with pytest.raises(backends.SingularMatrixError, match="singular up to round-off"):
        backends.SuperLU()._factorize_definite(_scipy(K))


def test_a_regular_matrix_with_a_tiny_pivot_ratio_is_probed_not_factorized_again(monkeypatch, caplog):
    """K of the tet4 box beside a dof of stiffness 1e-3 (its pivot ratio 1.7e-15, under `PIVOT_RATIO`), symmetric
    positive definite and regular: every pivot positive, no row exchanged, so the probes of `_check_regular` judge the
    symmetric factors (one call of ``splu``, no INFO message, as partial pivoting would probe its own), and the
    solution equals NumPy's (measured 4e-28 of its largest component, the soft dof's; tolerance 1e-10)."""
    K = _scipy(DEFINITE["tet4 box K"])
    A = sp.block_diag([K, sp.identity(1) * 1e-3], format="csc")
    lu = backends.spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    assert backends._pivot_ratio(lu.U.diagonal()) < 1e-2 * backends.PIVOT_RATIO
    splu = _SpliuSpy(monkeypatch)
    f = np.random.default_rng(5).standard_normal(A.shape[0])
    with caplog.at_level(logging.INFO, logger=BACKENDS):
        x = backends.SuperLU()._factorize_definite(A).solve(f)
    assert splu.modes == ["symmetric"] and _fall_backs(caplog) == []
    assert relative_error(x, np.linalg.solve(A.toarray(), f)) < 1e-10


def test_a_backend_without_the_private_method_gets_factorize(monkeypatch):
    """A backend registered by a user with ``name`` and ``factorize`` only: the hint calls its ``factorize``
    (`backends._factorize`), and the solution equals NumPy's (tolerance 1e-11)."""

    class Plain:
        name = "plain"
        calls = 0

        def factorize(self, A):
            Plain.calls += 1
            return backends.SuperLU().factorize(A)

    monkeypatch.setitem(backends._BACKENDS, "plain", Plain())
    A = DEFINITE["quad4 plane strain K"]
    f = np.random.default_rng(4).standard_normal(A.n)
    x = _factorize(A, "plain", definite=True).solve(jnp.asarray(f))
    assert Plain.calls == 1
    assert relative_error(x, np.linalg.solve(np.asarray(A.todense()), f)) < 1e-11


# -------------------------------------------------------------------------------------- 4. the choice of the callers
def test_the_static_preconditioner_takes_the_hint_but_not_the_bordered_systems(spy):
    """`static_analysis` with the factorization: K of the beam with the hint; the pressed block with friction too (K
    preconditions its BiCGStab); with Lagrange multipliers, the bordered systems without it."""
    _, beam = clamped_beam()
    np.asarray(dj.analysis.static_analysis(beam, preconditioner="factorization", backend="spy").displacement)
    assert spy.calls == ["definite"]
    spy.calls.clear()
    _, structure, _ = pressed_block("quad4", 0.3)
    np.asarray(dj.analysis.static_analysis(structure, preconditioner="factorization", backend="spy").displacement)
    assert spy.calls and set(spy.calls) == {"definite"}
    spy.calls.clear()
    _, structure, _ = pressed_block("quad4", method="lagrange")
    np.asarray(dj.analysis.static_analysis(structure, backend="spy").displacement)
    assert spy.calls and set(spy.calls) == {"factorize"}


def test_the_step_matrix_of_generalized_alpha_takes_the_hint(spy):
    """`transient_analysis` of the beam in generalized-alpha with the factorization, 5 steps: the step matrix with
    the hint."""
    _, beam = clamped_beam()
    settings = dj.analysis.transient_settings(preconditioner="factorization", backend="spy")
    np.asarray(dj.analysis.transient_analysis(beam, None, {"time": np.linspace(0.0, 5e-4, 6)},
                                              settings=settings).displacement)
    assert spy.calls == ["definite"]


@pytest.mark.slow
def test_the_step_matrix_with_contact_takes_the_hint(spy):
    """The same with contact (10 s, its compilation): the oracle's block on its penalty springs (Woodbury on the
    factors of the step matrix), a free body that the mass makes definite."""
    settings = dj.analysis.transient_settings(preconditioner="factorization", backend="spy")
    np.asarray(dj.analysis.transient_analysis(_oracle_block(), None, {"time": np.linspace(0.0, 5e-4, 6)},
                                              settings=settings).displacement)
    assert spy.calls and set(spy.calls) == {"definite"}


def _oracle_block():
    """The oracle's block on the ground (`test_transient_contact.block`, frictionless penalty), on 8 x 4 cells."""
    setup = dj.model.Setup(rectangle(8, 4, tc.L, tc.H))
    setup.material("polymer", E=tc.E, nu=tc.NU, rho=tc.RHO)
    setup.elements("block", formulation="plane_strain")
    setup.gravity("weight", x=0.0, y=-tc.G)
    setup.rigid("ground", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="ground", penalty=tc.PENALTY)
    return setup.build()


def test_the_modal_shift_takes_the_hint_when_it_is_not_positive(spy):
    """`modal_analysis` (Lanczos) of the beam: at the default shift (negative) K - sigma M with the hint; at a shift
    given between the 3rd and 4th eigenvalues, without it; the derivative of a mode (its bordered systems) without
    it."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    settings = dj.analysis.modal_settings(backend="spy")
    lam = np.asarray(dj.analysis.modal_analysis(K, M, 6, settings=settings).eigenvalues)
    assert spy.calls == ["definite"]
    spy.calls.clear()
    sigma = float(0.5 * (lam[2] + lam[3]))
    dj.analysis.modal_analysis(K, M, 6, settings=dj.analysis.modal_settings(sigma=sigma, backend="spy"))
    assert spy.calls == ["factorize"]
    spy.calls.clear()
    tip = 3 * K.n // 4

    def component(scale):
        return dj.analysis.modal_analysis(K.with_values(scale * K.values), M, 3, settings=settings).modes[tip, 0]

    np.asarray(jax.grad(component)(1.0))
    assert spy.calls[0] == "definite" and spy.calls[1:] and set(spy.calls[1:]) == {"factorize"}


# ------------------------------------------------------------------------------- 5. the analyses do not change
def test_the_static_analysis_equals_partial_pivoting_and_keeps_grad_and_vmap(monkeypatch):
    """The static deflection of the beam with the factorization equals the same analysis forced to partial pivoting
    (measured 1.4e-13, tolerance 1e-12); its derivative in ``"steel.E"`` equals central finite differences (measured
    1.1e-8, tolerance 1e-7); ``jax.vmap`` over 3 values of E equals the loop (measured 1.9e-13, tolerance 1e-12) and
    makes 3 factorizations."""
    mesh, structure = clamped_beam()
    tip = mesh.node_sets["x1"][0]

    def deflection(E):
        return dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner="factorization"
                                           ).displacement[tip, 2]

    u = float(deflection(STEEL["E"]))
    g = float(jax.grad(deflection)(STEEL["E"]))
    fd = float(directional_fd(deflection, STEEL["E"], 1.0, 1e-4 * STEEL["E"]))
    assert abs(g - fd) < 1e-7 * abs(fd)
    values = jnp.asarray([0.8, 1.0, 1.3]) * STEEL["E"]
    before = dj.linalg.STORE.created
    batch = np.asarray(jax.vmap(deflection)(values))
    assert dj.linalg.STORE.created - before == 3
    np.testing.assert_allclose(batch, [float(deflection(E)) for E in values], rtol=1e-12)
    with monkeypatch.context() as patch:
        patch.setattr(backends.SuperLU, "_factorize_definite", backends.SuperLU.factorize)
        u_partial = float(deflection(STEEL["E"]))
    assert abs(u - u_partial) < 1e-12 * abs(u_partial)


def test_the_transient_and_the_modes_equal_partial_pivoting(monkeypatch):
    """A transient of 20 steps of the beam (generalized-alpha, the factorization) equals the same forced to partial
    pivoting (measured 1.7e-15, tolerance 1e-11); its first 10 frequencies too (measured 8.3e-14, tolerance 1e-10),
    and the derivative of the first one in a scale of K (measured 4.2e-13, tolerance 1e-10)."""
    _, structure = clamped_beam()
    K, M = structure.stiffness(), structure.mass()
    settings = dj.analysis.transient_settings(preconditioner="factorization")
    path = {"time": np.linspace(0.0, 2e-3, 21)}

    def run():
        u = dj.analysis.transient_analysis(structure, None, path, settings=settings).displacement
        f = dj.analysis.modal_analysis(K, M, 10).frequencies
        g = jax.grad(lambda s: dj.analysis.modal_analysis(K.with_values(s * K.values), M, 3).frequencies[0])(1.0)
        return np.asarray(u), np.asarray(f), float(g)

    u, f, g = run()
    with monkeypatch.context() as patch:
        patch.setattr(backends.SuperLU, "_factorize_definite", backends.SuperLU.factorize)
        u_partial, f_partial, g_partial = run()
    assert relative_error(u, u_partial) < 1e-11
    np.testing.assert_allclose(f, f_partial, rtol=1e-10)
    assert abs(g - g_partial) < 1e-10 * abs(g_partial)


# -------------------------------------------------------------------- the BiCGStab of friction, once more on a gap
class _FalseSuccess:
    """lineax's BiCGStab whose first run in each trace of the wrapper reports success on its start where ``fake``
    (a function of the right-hand side) holds, after ``steps`` iterations when given (its own otherwise): a stand-in
    for a recursive residual that drifted below its bound while the true one did not; its second run (the run once
    more) real, or made worse by ``second`` when given (a function of its result). lineax traces the wrapper's
    ``compute`` twice (its shape, then its value), each with its two runs."""

    traced = 0
    fake = staticmethod(lambda vector: jnp.array(True))
    steps = None
    second = None

    def __init__(self, solver):
        self.solver = solver

    def compute(self, state, vector, options):
        w, result, stats = self.solver.compute(state, vector, options)
        _FalseSuccess.traced += 1
        if _FalseSuccess.traced % 2 == 1:
            fake = _FalseSuccess.fake(vector)
            w = jnp.where(fake, options["y0"], w)
            result = lx.RESULTS.where(fake, lx.RESULTS.successful, result)
            if _FalseSuccess.steps is not None:
                stats = {**stats, "num_steps": jnp.where(fake, _FalseSuccess.steps, stats["num_steps"])}
        elif _FalseSuccess.second is not None:
            w = _FalseSuccess.second(w)
        return w, result, stats

    def __getattr__(self, name):
        return getattr(self.solver, name)


class _Gapped(static._PreconditionedBiCGStab):
    def _bicgstab(self, max_steps=None):
        return _FalseSuccess(super()._bicgstab(max_steps))


def test_the_bicgstab_of_friction_runs_once_more_when_its_true_residual_is_above_the_check(monkeypatch):
    """`analysis.static._PreconditionedBiCGStab`: a first run that lineax reports converged with a true residual
    above `RESIDUAL_CHECK` times its bound (BiCGStab's recursive residual drifts from the true one by round-off: once
    in the 1252 solves of the sliding block of `test_transient_contact.test_large_sliding_in_2d` with the step matrix
    in symmetric mode) is run once more from its result, and J z = b holds to 1e-11; under ``jax.vmap``, only the
    lane that needs it: the other keeps its first result and its count of iterations, bit for bit those of the batch
    without the stand-in; the second run has the iterations that the first left (a first run that took all but 2
    ends at the limit, ``max_steps`` in all); a second run that is worse (not finite) is not kept: the first result
    and its failed check; without the second run, the check raises (as before)."""
    rng = np.random.default_rng(0)
    n = 30
    A = np.eye(n) * 4 + rng.normal(size=(n, n)) * 0.3
    operator = lx.MatrixLinearOperator(jnp.asarray(A))
    unknowns = jax.ShapeDtypeStruct((n,), jnp.float64)
    P = lx.FunctionLinearOperator(lambda r: r / jnp.asarray(np.diag(A)), unknowns, tags=static._SPD)
    identity = lx.FunctionLinearOperator(lambda z: z, unknowns)
    b = rng.normal(size=n)
    batch = jnp.asarray(np.stack([b, -b]))
    monkeypatch.setattr(_FalseSuccess, "fake", staticmethod(lambda vector: jnp.array(True)))
    _FalseSuccess.traced = 0
    z = lx.linear_solve(operator, jnp.asarray(b), _Gapped(1e-12, 0.0, 10 * n, P, identity)).value
    assert _FalseSuccess.traced > 0 and _FalseSuccess.traced % 2 == 0
    np.testing.assert_allclose(z, np.linalg.solve(A, b), rtol=0, atol=1e-11)

    def batched(solver):
        solution = jax.vmap(lambda v: lx.linear_solve(operator, v, solver))(batch)
        return np.asarray(solution.value), np.asarray(solution.stats["num_steps"])

    monkeypatch.setattr(_FalseSuccess, "fake", staticmethod(lambda vector: vector[0] * np.sign(b[0]) < 0))
    _FalseSuccess.traced = 0
    lanes, steps = batched(_Gapped(1.1e-12, 0.0, 10 * n, P, identity))              # the lane of -b fooled
    np.testing.assert_allclose(lanes, np.linalg.solve(A, batch.T).T, rtol=0, atol=1e-11)
    alone, alone_steps = batched(static._PreconditionedBiCGStab(1.1e-12, 0.0, 10 * n, P, identity))
    np.testing.assert_array_equal(lanes[0], alone[0])
    assert steps[0] == alone_steps[0] and steps[1] > alone_steps[1]
    # the budget: a first run that took all but 2 iterations leaves 2 to the second, which ends at the limit
    monkeypatch.setattr(_FalseSuccess, "fake", staticmethod(lambda vector: jnp.array(True)))
    monkeypatch.setattr(_FalseSuccess, "steps", 10 * n - 2)
    _FalseSuccess.traced = 0
    solution = lx.linear_solve(operator, jnp.asarray(b), _Gapped(1e-12, 0.0, 10 * n, P, identity, throw=False),
                               throw=False)
    assert solution.result == lx.RESULTS.max_steps_reached and int(solution.stats["num_steps"]) == 10 * n
    jax.clear_caches()                                          # the solve of b with throw=True traced again
    _FalseSuccess.traced = 0
    with pytest.raises(Exception, match="did not converge within 10 iterations per unknown"):
        np.asarray(lx.linear_solve(operator, jnp.asarray(b), _Gapped(1e-12, 0.0, 10 * n, P, identity)).value)
    monkeypatch.setattr(_FalseSuccess, "steps", None)
    # a second run that is worse (not finite) is not kept: the first result, and its check fails as without it
    monkeypatch.setattr(_FalseSuccess, "second", staticmethod(lambda w: w * jnp.nan))
    jax.clear_caches()
    _FalseSuccess.traced = 0
    solution = lx.linear_solve(operator, jnp.asarray(2.0 * b), _Gapped(1e-12, 0.0, 10 * n, P, identity, throw=False),
                               throw=False)
    assert solution.result == lx.RESULTS.stagnation and np.all(np.isfinite(np.asarray(solution.value)))
    jax.clear_caches()
    _FalseSuccess.traced = 0
    with pytest.raises(Exception, match="residual above 10 times its tolerance"):
        np.asarray(lx.linear_solve(operator, jnp.asarray(2.0 * b), _Gapped(1e-12, 0.0, 10 * n, P, identity)).value)
    monkeypatch.setattr(_FalseSuccess, "second", None)
    monkeypatch.setattr(_FalseSuccess, "fake", staticmethod(lambda vector: jnp.array(True)))
    monkeypatch.setattr(static.eqxi, "unvmap_any", lambda x: jnp.array(False))      # no second run
    jax.clear_caches()                                                               # traced again
    _FalseSuccess.traced = 0
    with pytest.raises(Exception, match="residual above 10 times its tolerance"):
        np.asarray(lx.linear_solve(operator, jnp.asarray(1.5 * b), _Gapped(1e-12, 0.0, 10 * n, P, identity)).value)


class _Report:
    """A BiCGStab whose runs end at ``bounds`` times the tolerance from the solution and report ``ended``."""

    def __init__(self, solver, ended, bounds):
        self.solver, self.ended, self.bounds = solver, ended, bounds

    def compute(self, state, vector, options):
        w, _, stats = self.solver.compute(state, vector, options)
        return w * (1.0 + self.bounds * self.solver.rtol), getattr(lx.RESULTS, self.ended), stats

    def __getattr__(self, name):
        return getattr(self.solver, name)


class _Ended(static._PreconditionedBiCGStab):
    ended: str = eqx.field(static=True, default="")
    bounds: float = eqx.field(static=True, default=0.0)

    def _bicgstab(self, max_steps=None):
        return _Report(super()._bicgstab(max_steps), self.ended, self.bounds)


@pytest.mark.parametrize("ended, text", [("breakdown", "broke down"), ("max_steps_reached", "did not converge within")])
def test_the_true_residual_decides_however_the_run_ended(ended, text):
    """`analysis.static._PreconditionedBiCGStab`: a run that ends by a breakdown, or at its limit, on an iterate whose
    true residual passes the check (3 times the bound, below `RESIDUAL_CHECK` = 10) gives that iterate as the solution,
    with and without ``throw`` (the review of T07.4, 13/12: a breakdown there raised "broke down" on a converged solve,
    unless a later run was closer): J z = b to 4 times rtol |b|, measured 3.0, and no run after it; at 100 times the
    bound, the failure of the run is the result, and raises."""
    n, rtol = 30, 1e-10
    A = np.eye(n) * 4 + np.random.default_rng(0).normal(size=(n, n)) * 0.3
    operator = lx.MatrixLinearOperator(jnp.asarray(A))
    unknowns = jax.ShapeDtypeStruct((n,), jnp.float64)
    P = lx.FunctionLinearOperator(lambda r: r / jnp.asarray(np.diag(A)), unknowns, tags=static._SPD)
    identity = lx.FunctionLinearOperator(lambda z: z, unknowns)
    b = jnp.asarray(np.random.default_rng(1).normal(size=n))

    def solve(bounds, throw=False):
        return lx.linear_solve(operator, b, _Ended(rtol, 0.0, 10 * n, P, identity, throw=throw, ended=ended,
                                                   bounds=bounds), throw=throw)

    plain = lx.linear_solve(operator, b, static._PreconditionedBiCGStab(rtol, 0.0, 10 * n, P, identity))
    near = solve(3.0)
    assert near.result == lx.RESULTS.successful and near.stats["num_steps"] == plain.stats["num_steps"]
    np.testing.assert_array_equal(near.value, solve(3.0, throw=True).value)
    assert 2.0 < np.abs(A @ np.asarray(near.value) - b).max() / (rtol * np.abs(b).max()) < 4.0
    assert solve(100.0).result == getattr(lx.RESULTS, ended)
    with pytest.raises(Exception, match=text):
        np.asarray(solve(100.0, throw=True).value)


# ------------------------------------------------------------------------------------------------------ 6. the GPU
@pytest.mark.gpu
def test_on_the_gpu_the_factorization_preconditioner_equals_the_cpu():
    """`static_analysis(preconditioner="factorization", backend="superlu")` with the GPU as the default device
    (SuperLU stays a host callback: the hint reaches it; ``backend=None`` would take cuDSS there, T01.2) equals the
    CPU (measured 1.8e-13, tolerance 1e-12)."""
    mesh, structure = clamped_beam()
    with jax.default_device(jax.devices("cpu")[0]):
        u_cpu = np.asarray(dj.analysis.static_analysis(structure, preconditioner="factorization").displacement)
    with jax.default_device(jax.devices("gpu")[0]):
        result = dj.analysis.static_analysis(structure, preconditioner="factorization", backend="superlu")
        assert next(iter(result.displacement.devices())).platform == "gpu"
        u_gpu = np.asarray(result.displacement)
    assert relative_error(u_gpu, u_cpu) < 1e-12


# ------------------------------------------------------------------------------------------------------ 7. a time
@pytest.mark.slow
@pytest.mark.skipif(not HOLLOW_CUBE.exists(), reason=f"{HOLLOW_CUBE} (the meshes of P1's harness) is not there")
def test_the_symmetric_mode_is_faster_on_gmsh_tetrahedra():
    """K of the tet4 hollow cube at h = 0.05 (10 350 free dofs, the harness's mesh): at one OpenBLAS thread (that of
    tools/check.sh), the symmetric mode is at least 3 times faster than partial pivoting, with the same fill (measured
    9.1 times, 6.72 s against 0.74 s, on a loaded socket; the exact figure goes to the harness)."""
    d = np.load(HOLLOW_CUBE)
    mesh = dj.model.Mesh(d["points"], {"tet4": d["tets"].astype(np.int64)},
                         node_sets={"wall": np.flatnonzero(d["boundary_mask_full"])})
    setup = dj.model.Setup(mesh)
    setup.material("solid", E=1.0, nu=0.3, rho=1.0)
    setup.displacement("wall", nodes="wall", x=0.0, y=0.0, z=0.0)
    A = _scipy(setup.build().stiffness())
    backend = backends.SuperLU()

    def best(factorize):
        times = []
        for _ in range(2):
            began = time.perf_counter()
            factors = factorize(A)
            times.append(time.perf_counter() - began)
        return min(times), factors._factor_nnz

    partial, fill_partial = best(backend.factorize)
    symmetric, fill_symmetric = best(backend._factorize_definite)
    assert fill_symmetric == fill_partial
    assert partial > 3.0 * symmetric, (partial, symmetric)
