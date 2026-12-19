"""The CEA reduced on a basis built once (task T02.12, decision ``docs/decisions/2026-12-17-reduced-cea.md``):
`reduction.homotopy_basis` (the basis of the method ``"homotopy"``, returned) and ``linearize(..., basis=V)`` (the
tangent of the whole structure projected on V, Q = keep * V without the dofs that the bonds eliminate at each
equilibrium), then the dense complex modes of the [m, m] matrices.

The references are independent of the projection: the dense method and Arnoldi on the whole tangent, the method
``"homotopy"`` of `modal_analysis` (its own projection, its columns set aside decoupled), the projection written in
NumPy, central finite differences, the loop for ``jax.vmap``, the CPU for the GPU. The eigenvalues are compared each to
the closest of a larger set of the reference: the 20th mode of the small brake is one of a doublet split by 1.4e-8
(93 964.304 and 93 964.305 rad/s), which two exact methods may take apart. Measured on the CPU; each
docstring gives the measured gap and the tolerance. The quick tests take the block on the belt of `test_cea.py` (72
free dofs: the dense method on the whole tangent in a fraction of a second), the slow ones the small brake (744) and
the coarse brake of Sadet et al. (3240)."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from helpers import clamped_beam, reduction
from test_cea import block_on_a_belt, small_brake
from test_homotopy import sadet_brake

pytestmark = pytest.mark.usefixtures("on_the_cpu")

DENSE = dj.analysis.modal_settings(method="dense", symmetric=False)
ARNOLDI = dj.analysis.modal_settings(method="arnoldi", symmetric=False)
DENSE_REAL = dj.analysis.modal_settings(method="dense")


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def gap(got, want) -> float:
    """The largest |d lambda| / |lambda| of each of ``got`` to the closest of ``want``."""
    got, want = np.asarray(got), np.asarray(want)
    near = want[np.abs(got[:, None] - want[None, :]).argmin(axis=1)]
    return float(np.max(np.abs(got - near) / np.abs(near)))


def eigenvalues(system, k, settings=DENSE):
    """The ``k`` complex eigenvalues of a linearized system (dense: its [m, m] matrices on a basis too)."""
    return dj.analysis.modal_analysis(system.stiffness, system.mass, k, C=system.damping, settings=settings).eigenvalues


def homotopy(system, bonded, k, order, real_modes):
    """``(T, V)``: the basis of the homotopy of ``system`` (`reduction.homotopy_basis`, its nominal ``bonded``) and
    the same as motions of the free dofs (``free_dofs``)."""
    T = dj.reduction.homotopy_basis(system.stiffness, system.mass, k, C=system.damping,
                                    nominal=(bonded.stiffness, bonded.mass), order=order, real_modes=real_modes)
    return T, system.free_dofs(T)


def the_method(system, bonded, k, order, real_modes):
    """The eigenvalues of the method ``"homotopy"`` of `modal_analysis` (the basis built and projected inside)."""
    settings = dj.analysis.modal_settings(method="homotopy", symmetric=False, homotopy_order=order,
                                          real_modes=real_modes)
    return dj.analysis.modal_analysis(system.stiffness, system.mass, k, C=system.damping,
                                      nominal=(bonded.stiffness, bonded.mass), settings=settings).eigenvalues


def chain(structure, values, tol=1e-12):
    """``(static, system, bonded)``: the static of ``structure`` at ``values``, its tangent and its nominal."""
    static = dj.analysis.static_analysis(structure, values, tol=tol)
    return (static, dj.analysis.linearize(structure, static),
            dj.analysis.linearize(structure, static, friction=False))


def complete(structure, bonded, method):
    """Every physical mode of the nominal (``scipy.linalg.eigh`` of (K0, M0)), as motions of the free dofs: n_free
    with the penalty, n_free minus the bonded pairs with Lagrange (one dof eliminated per sliding pair)."""
    physical = structure.dofmap.n_free - (structure.contact_nodes.size if method == "lagrange" else 0)
    _, Phi = scipy.linalg.eigh(np.asarray(bonded.stiffness.todense()), np.asarray(bonded.mass.todense()),
                               subset_by_index=[0, physical - 1])
    return bonded.free_dofs(jnp.asarray(Phi))


def mac(a, b) -> float:
    """The least MAC of the columns of ``a`` and ``b``."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.min(np.abs(np.sum(a.conj() * b, axis=0)) ** 2
                        / (np.sum(np.abs(a) ** 2, axis=0) * np.sum(np.abs(b) ** 2, axis=0))))


#: The block: its friction of reference, the modes of interest and the settings of its basis (53 vectors with the
#: penalty, 55 with Lagrange, of 72 free dofs)
BLOCK_MU, BLOCK_K, BLOCK_ORDER, BLOCK_REAL = 0.3, 6, 2, 12


@pytest.fixture(scope="module", params=["penalty", "lagrange"])
def block(request):
    """``(method, structure, static, system, bonded)``: the block on the belt of `test_cea.block_on_a_belt` (72 free
    dofs, mu 0.3, every pair sliding), its contact of ``method``, its static, its tangent and its nominal."""
    _, structure = block_on_a_belt(request.param)
    return (request.param, structure, *chain(structure, None))


# ---------------------------------------------------------------------------------------------- the projection
def test_a_complete_basis_is_the_whole_tangent(block):
    """Every physical mode of the nominal in the basis (72 with the penalty, 60 with Lagrange: its 12 bonded dofs
    eliminated): the 12 lowest complex modes of the projected tangent equal those of the dense method on the whole
    tangent within 1e-10 relative (measured 1.5e-13 with the penalty, 1.0e-13 with Lagrange), their motions too (MAC
    above 1 - 1e-10, measured 1 - 5.6e-16 and 1 - 6.7e-16); the matrices [m, m] dense, not symmetric, the spurious
    modes of the bonds absent."""
    method, structure, static, system, bonded = block
    V = complete(structure, bonded, method)
    small = dj.analysis.linearize(structure, static, basis=V)
    m = V.shape[1]
    assert isinstance(small.stiffness, jax.Array) and not small.symmetric
    assert small.stiffness.shape == small.mass.shape == small.damping.shape == (m, m)
    reduced = dj.analysis.modal_analysis(small.stiffness, small.mass, 12, C=small.damping, settings=DENSE)
    whole = dj.analysis.modal_analysis(system.stiffness, system.mass, 14, C=system.damping, settings=DENSE)
    lam, want = np.asarray(reduced.eigenvalues), np.asarray(whole.eigenvalues)
    same = np.abs(lam[:, None] - want[None, :]).argmin(axis=1)
    worst, least = gap(lam, want), mac(small.free_dofs(reduced.modes), system.free_dofs(whole.modes)[:, same])
    print(f"{method}: a complete basis of {m} modes against the whole tangent {worst:.1e}, MAC 1 - {1.0 - least:.1e}")
    assert worst < 1e-10 and least > 1.0 - 1e-10


def test_the_basis_of_the_homotopy_at_its_friction(block):
    """At the friction of its construction (mu 0.3), the basis of the homotopy (6 modes, order 2, 12 real modes: 53
    vectors with the penalty, 55 with Lagrange) projected by ``linearize(..., basis=)``: the eigenvalues of the method
    ``"homotopy"`` of `modal_analysis` (the same basis) within 1e-10 (measured 3.1e-14 and 1.4e-14), those of the
    dense method on the whole tangent within 1e-6 (measured 6.6e-8 and 1.4e-8); the three matrices equal Q^T (K_T,
    M_T, C_T) Q written in NumPy (Q = keep * V) within 1e-12 (measured 2.8e-16 and 7.3e-16)."""
    method, structure, static, system, bonded = block
    T, V = homotopy(system, bonded, BLOCK_K, BLOCK_ORDER, BLOCK_REAL)
    small = dj.analysis.linearize(structure, static, basis=V)
    keep = np.ones(T.shape[0]) if system._keep is None else np.asarray(system._keep)
    Q = keep[:, None] * np.asarray(V)
    matrices = 0.0
    for got, whole in ((small.stiffness, system.stiffness), (small.mass, system.mass), (small.damping, system.damping)):
        want = Q.T @ np.asarray(whole.todense()) @ Q
        matrices = max(matrices, float(np.abs(np.asarray(got) - want).max() / np.abs(want).max()))
    lam = eigenvalues(small, BLOCK_K)
    same = gap(lam, the_method(system, bonded, BLOCK_K, BLOCK_ORDER, BLOCK_REAL))
    whole = gap(lam, eigenvalues(system, BLOCK_K + 4))
    print(f"{method}: {T.shape[1]} vectors; against the method 'homotopy' {same:.1e}, the whole tangent {whole:.1e}; "
          f"the matrices by hand {matrices:.1e}")
    assert same < 1e-10 and whole < 1e-6 and matrices < 1e-12


def test_the_basis_at_other_frictions(block):
    """The basis built at mu 0.3, projected at mu 0.1 and 0.5 (the same statuses, every pair sliding): the largest
    |d lambda| / |lambda| of the 6 modes against the dense method on the whole tangent below 1e-6 (measured 7.8e-9
    and 2.5e-7 with the penalty, 5.1e-10 and 5.4e-8 with Lagrange); the real modes of the nominal at mu 0.3 at the
    same size (53 or 55 of them: the classical projection, the order 0) 100 times further at least at each friction
    (measured 9.3e-5 and 2.3e-3, 1.2e-5 and 2.1e-4: 9 300 and 3 800 times at least)."""
    method, structure, static, system, bonded = block
    T, V = homotopy(system, bonded, BLOCK_K, BLOCK_ORDER, BLOCK_REAL)
    real = dj.analysis.modal_analysis(bonded.stiffness, bonded.mass, T.shape[1],
                                      settings=dj.analysis.modal_settings(method="dense"))
    classical = bonded.free_dofs(real.modes)
    errors = {"homotopy": [], "real modes": []}
    for mu in (0.1, 0.5):
        other, tangent, _ = chain(structure, {"touch.friction": mu})
        np.testing.assert_array_equal(np.asarray(other.contact.status), np.asarray(static.contact.status))
        want = eigenvalues(tangent, BLOCK_K + 4)
        for name, basis in (("homotopy", V), ("real modes", classical)):
            errors[name].append(gap(eigenvalues(dj.analysis.linearize(structure, other, basis=basis), BLOCK_K), want))
    ratio = min(r / h for h, r in zip(errors["homotopy"], errors["real modes"]))
    print(f"{method}: " + "; ".join(f"{name} " + ", ".join(f"{e:.1e}" for e in values)
                                    for name, values in errors.items()) + f"; the real modes {ratio:.3g} times further")
    assert max(errors["homotopy"]) < 1e-6 and ratio > 100.0


# ------------------------------------------------------------------------------------- the contract of a result
def test_jit_vmap_eval_shape_repr_and_the_derivatives():
    """The block with Lagrange, its basis of the homotopy at mu 0.3: ``jax.vmap`` of ``linearize(..., basis=V)``
    over two statics (V shared) equals the loop (1e-12, measured 0), ``jax.jit`` the eager call (1e-12, measured
    6.4e-15); ``eval_shape`` gives [m, m] matrices, ``repr`` passes, two projected systems have one tree structure;
    ``free_dofs`` is P_T Q y. The growth rate of the least stable mode, through the static, ``linearize(...,
    basis=)`` and the dense modes: d/dmu by ``jax.grad`` against central differences (step 1e-4 mu, within 1e-6
    relative, measured 1.2e-8). Along a random direction W of the basis (|W| = max |V|): the derivative of the mode at
    585 Hz by ``jax.grad`` against ``jax.jvp`` (1e-10, measured 4.5e-12) and central differences (step 1e-5, within
    1e-4, measured 1.0e-5: a Ritz value is stationary in its basis to first order, the derivative is 1e-4 of
    |lambda| and the differences meet the round-off below that step, the curvature above), and that of a weighted sum
    of the entries of Q^T K_T Q, quadratic in V, against its central difference (exact at any step: 1e-10, measured
    1.5e-14)."""
    _, structure = block_on_a_belt("lagrange")
    static, system, bonded = chain(structure, None)
    T, V = homotopy(system, bonded, BLOCK_K, BLOCK_ORDER, BLOCK_REAL)
    m = V.shape[1]

    def lam(static, V):
        return eigenvalues(dj.analysis.linearize(structure, static, basis=V), BLOCK_K)

    statics = jax.vmap(lambda mu: dj.analysis.static_analysis(structure, {"touch.friction": mu}, tol=1e-12))(
        jnp.array([0.2, 0.4]))
    mapped = jax.vmap(lam, in_axes=(0, None))(statics, V)
    loop = jnp.stack([lam(jax.tree.map(lambda a: a[i], statics), V) for i in range(2)])
    vmapped = float(jnp.max(jnp.abs(mapped - loop) / jnp.abs(loop)))
    eager = lam(static, V)
    jitted = float(jnp.max(jnp.abs(jax.jit(lam)(static, V) - eager) / jnp.abs(eager)))
    shapes = jax.eval_shape(lambda s, V: dj.analysis.linearize(structure, s, basis=V), static, V)
    assert shapes.stiffness.shape == shapes.mass.shape == shapes.damping.shape == (m, m)
    small = dj.analysis.linearize(structure, static, basis=V)
    assert "LinearizedSystem" in repr(small)
    pair = [dj.analysis.linearize(structure, jax.tree.map(lambda a: a[i], statics), basis=V) for i in range(2)]
    assert jax.tree.structure(pair[0]) == jax.tree.structure(pair[1])
    y = jnp.asarray(np.random.default_rng(0).standard_normal((m, 3)))
    np.testing.assert_allclose(np.asarray(small.free_dofs(y)), np.asarray(system.free_dofs(small._kept @ y)),
                               rtol=0.0, atol=1e-12 * float(jnp.abs(V).max() * jnp.abs(y).max()))

    def growth(mu, V=V):
        static = dj.analysis.static_analysis(structure, {"touch.friction": mu}, tol=1e-12)
        return jnp.max(lam(static, V).real)

    mu0, h = BLOCK_MU, 1e-4 * BLOCK_MU
    by_grad = float(jax.grad(growth)(mu0))
    by_fd = float((growth(mu0 + h) - growth(mu0 - h)) / (2 * h))
    W = jnp.asarray(np.random.default_rng(1).standard_normal(V.shape)) * jnp.abs(V).max()

    def along(V):                            # the mode at 585 Hz, apart from the others
        return lam(static, V)[3]

    def energy(V):                           # a weighted sum of the entries of Q^T K_T Q: quadratic in V
        return jnp.sum(R * dj.analysis.linearize(structure, static, basis=V).stiffness)

    R = jnp.asarray(np.random.default_rng(2).standard_normal((m, m)))
    t = 1e-5
    directional = complex(jnp.sum(jax.grad(lambda V: along(V).real)(V) * W)
                          + 1j * jnp.sum(jax.grad(lambda V: along(V).imag)(V) * W))
    tangent = complex(jax.jvp(along, (V,), (W,))[1])
    fd_basis = complex((along(V + t * W) - along(V - t * W)) / (2 * t))
    quadratic = float(jnp.sum(jax.grad(energy)(V) * W))
    fd_quadratic = float((energy(V + W) - energy(V - W)) / 2)          # exact for a quadratic, at any step
    gaps = {"vmap": vmapped, "jit": jitted, "mu": abs(by_fd / by_grad - 1), "jvp": abs(tangent / directional - 1),
            "eigenvalue fd": abs(fd_basis / directional - 1), "Q^T K Q fd": abs(fd_quadratic / quadratic - 1)}
    print("the contract: " + ", ".join(f"{name} {g:.1e}" for name, g in gaps.items())
          + f"; d sigma / d mu {by_grad:.6g} 1/s")
    assert gaps["vmap"] < 1e-12 and gaps["jit"] < 1e-12 and gaps["mu"] < 1e-6 and gaps["jvp"] < 1e-10
    assert gaps["eigenvalue fd"] < 1e-4 and gaps["Q^T K Q fd"] < 1e-10


def test_a_structure_without_contact():
    """The clamped beam of `helpers.clamped_beam` (216 free dofs), no contact (the review of the branch: its path
    raised): ``linearize(..., basis=V)`` on 12 of its real modes is Vᵀ K V and Vᵀ M V by hand (NumPy) within 1e-12
    (measured 5.1e-16 and 5.6e-16), symmetric, without damping; ``free_dofs(y)`` is V y exactly; its 6 lowest
    modes those of the whole model within 1e-12 (measured 2.0e-13: the real modes span their own modes)."""
    _, structure = clamped_beam()
    static = dj.analysis.static_analysis(structure)
    whole = dj.analysis.linearize(structure, static)
    real = dj.analysis.modal_analysis(whole.stiffness, whole.mass, 12)
    V = real.modes
    small = dj.analysis.linearize(structure, static, basis=V)
    K, M = (np.asarray(A.todense()) for A in (whole.stiffness, whole.mass))
    Vn = np.asarray(V)
    gaps = {name: float(np.max(np.abs(np.asarray(got) - Vn.T @ A @ Vn)) / np.max(np.abs(Vn.T @ A @ Vn)))
            for name, got, A in (("K", small.stiffness, K), ("M", small.mass, M))}
    y = jnp.arange(1.0, 13.0)
    lam = dj.analysis.modal_analysis(small.stiffness, small.mass, 6, settings=DENSE_REAL).eigenvalues
    gaps["modes"] = float(np.max(np.abs(np.asarray(lam) / np.asarray(real.eigenvalues[:6]) - 1.0)))
    print(f"a structure without contact, {structure.dofmap.n_free} free dofs: " + ", ".join(
        f"{name} {gap:.1e}" for name, gap in gaps.items()))
    assert small.symmetric and small.damping is None and small.stiffness.shape == (12, 12)
    assert gaps["K"] < 1e-12 and gaps["M"] < 1e-12 and gaps["modes"] < 1e-12
    np.testing.assert_array_equal(np.asarray(small.free_dofs(y)), Vn @ np.asarray(y))


# ----------------------------------------------------------------------------------------- refusals and cache
def test_the_refusals():
    """Each refusal by its text: a basis given with a reduced model, a basis of another shape (rows, a vector, no
    column, complex values), ``free_dofs`` of coordinates of another size; `homotopy_basis` under ``jax.jit``, with
    real_modes out of [n_modes, n), a negative order, a nominal that is not symmetric (refused on the host after the
    computation), a cache that is a folder."""
    _, structure = block_on_a_belt()
    static, system, bonded = chain(structure, None)
    n = structure.dofmap.n_free
    V = system.free_dofs(jnp.eye(n)[:, :8])
    reduced = reduction(structure, 10)
    pressed = dj.analysis.static_analysis(reduced, tol=1e-12)
    with raises(ValueError, "linearize: basis= projects the tangent of a structure on motions of its free dofs; a "
                            "reduced model is projected already"):
        dj.analysis.linearize(reduced, pressed, basis=V)
    for wrong, text in ((jnp.zeros((n + 1, 3)), f"float64 [{n + 1}, 3]"), (jnp.zeros(n), f"float64 [{n}]"),
                        (jnp.zeros((n, 0)), f"float64 [{n}, 0]"), (jnp.zeros((n, 3), complex), f"complex128 [{n}, 3]")):
        with raises(ValueError, f"linearize: basis is a real array [n_free, m] = [{n}, m], m >= 1, of motions of the "
                                f"free dofs (system.free_dofs(modes) of a linearized system of this structure, built "
                                f"once); got {text}"):
            dj.analysis.linearize(structure, static, basis=wrong)
    small = dj.analysis.linearize(structure, static, basis=V)
    with raises(ValueError, "free_dofs: q is [m, ...] = [8, ...], got shape [9, 2]"):
        small.free_dofs(jnp.zeros((9, 2)))
    with raises(ValueError, "homotopy_basis: the basis is built once, its dependent columns dropped on the host"):
        jax.jit(lambda K: dj.reduction.homotopy_basis(K, system.mass, 4, C=system.damping,
                                                      nominal=(bonded.stiffness, bonded.mass)))(system.stiffness)
    with raises(ValueError, "method='homotopy' needs n_modes <= real_modes < n: n_modes = 4, real_modes = 72"):
        dj.reduction.homotopy_basis(system.stiffness, system.mass, 4, nominal=(bonded.stiffness, bonded.mass),
                                    real_modes=n)
    with raises(ValueError, "homotopy_order must be >= 0"):
        dj.reduction.homotopy_basis(system.stiffness, system.mass, 4, nominal=(bonded.stiffness, bonded.mass),
                                    order=-1)
    with raises(ValueError, "homotopy_basis: the nominal problem (K0, M0) is not symmetric"):
        dj.reduction.homotopy_basis(system.stiffness, system.mass, 4, nominal=(system.stiffness, system.mass))
    with raises(ValueError, "homotopy_basis: cache='.' is a folder"):
        dj.reduction.homotopy_basis(system.stiffness, system.mass, 4, nominal=(bonded.stiffness, bonded.mass),
                                    cache=".")


def test_the_cache_of_the_basis(tmp_path, caplog):
    """``homotopy_basis(..., cache=path)``: written once, read back the second time (the same array, to the bit),
    computed again and written over for another order (the settings of its key)."""
    _, structure = block_on_a_belt()
    _, system, bonded = chain(structure, None)
    path = tmp_path / "basis.npz"

    def basis(order):
        return dj.reduction.homotopy_basis(system.stiffness, system.mass, 4, C=system.damping,
                                           nominal=(bonded.stiffness, bonded.mass), order=order, cache=path)

    with caplog.at_level("INFO", logger="dyna_jax.reduction.basis"):
        first = basis(2)
        assert "the basis is computed, then written there" in caplog.text and "written to" in caplog.text
        caplog.clear()
        again = basis(2)
        assert "read from" in caplog.text
        caplog.clear()
        other = basis(1)
        assert "holds the result of other inputs: the settings differ" in caplog.text
    np.testing.assert_array_equal(again, first)
    assert other.shape[1] < first.shape[1]


# -------------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """The small brake (744 dofs, the penalty, Rayleigh 600 1/s): the basis of the homotopy (20 modes, order 3, 40
    real modes) built on each device (LOBPCG and cuDSS on the GPU, Lanczos and PARDISO on the CPU), the tangent
    projected and its dense modes there: the 20 eigenvalues, each matched to the closest of the other device, within
    1e-8 of the largest (measured 3.6e-9: the real modes of LOBPCG and Lanczos differ by their tolerance). Warm,
    9.4 s on the GPU (shared: another process at 84 %) against 7.2 s on the CPU."""
    from devices import run_on
    from test_cea import matched

    _, structure = small_brake(damping=(600.0, 0.0))
    static = dj.analysis.static_analysis(structure, tol=1e-12)

    def reduced(structure, static):
        system = dj.analysis.linearize(structure, static)
        bonded = dj.analysis.linearize(structure, static, friction=False)
        _, V = homotopy(system, bonded, 20, 3, 40)
        return eigenvalues(dj.analysis.linearize(structure, static, basis=V), 20)

    times = {name: run_on(name, reduced, structure, static) for name in ("cpu", "gpu")}
    cpu, gpu = (times[name].result for name in ("cpu", "gpu"))
    assert isinstance(gpu, jax.Array) and {d.platform for d in gpu.devices()} == {"gpu"}
    worst = max(matched(gpu, cpu), matched(cpu, gpu))
    print(f"the reduced CEA, the GPU against the CPU {worst:.1e}; "
          + ", ".join(f"{name} first {t.first_s:.1f} s, warm {t.warm_s:.2f} s" for name, t in times.items()))
    assert worst < 1e-8


# ---------------------------------------------------------------------------------------------- the slow ones
@pytest.mark.slow
@pytest.mark.parametrize("method", ["penalty", "lagrange"])
def test_the_small_brake(method):
    """The small brake of `test_cea.small_brake` (744 free dofs, Rayleigh 600 1/s, mu 0.4, its 16 pairs sliding),
    the contact of ``method`` (penalty, Lagrange): a complete basis (744 modes with the penalty, 728 with Lagrange)
    gives the 20 lowest modes of the dense method on the whole tangent within 1e-10 (measured 4.4e-12, 8.5e-12); the
    basis of the homotopy at mu 0.4 (20 modes, order 3, 40 real modes: 212 and 124 vectors) the 20 modes of the
    method ``"homotopy"`` within 1e-10 (measured 8.3e-13, 7.6e-14; against 26 of the projection: a doublet at the
    cut) and Arnoldi at the tolerance of `test_homotopy.py`, 5e-8 (measured 1.3e-8, 3.0e-9); at mu 0.1, 0.25 and
    0.6 (the same statuses) within 1e-7 of Arnoldi (measured 7.2e-10 to 3.4e-8, 2.6e-10 to 6.3e-9), the real modes
    at the same size 1000 times further at least (8.4e-6 to 3.2e-4, 2.1e-4 to 8.5e-3: 9 600 and 840 000 times)."""
    _, structure = small_brake(damping=(600.0, 0.0), method=method)
    static, system, bonded = chain(structure, None)
    small = dj.analysis.linearize(structure, static, basis=complete(structure, bonded, method))
    whole = eigenvalues(system, 26)
    exact = gap(eigenvalues(small, 20), whole)
    T, V = homotopy(system, bonded, 20, 3, 40)
    lam = eigenvalues(dj.analysis.linearize(structure, static, basis=V), 20)
    projected = eigenvalues(dj.analysis.linearize(structure, static, basis=V), 26)
    same, arnoldi = gap(the_method(system, bonded, 20, 3, 40), projected), gap(lam, eigenvalues(system, 26, ARNOLDI))
    real = dj.analysis.modal_analysis(bonded.stiffness, bonded.mass, T.shape[1])
    classical = bonded.free_dofs(real.modes)
    errors = {"homotopy": [], "real modes": []}
    for mu in (0.1, 0.25, 0.6):
        other, tangent, _ = chain(structure, {"rub.friction": mu})
        np.testing.assert_array_equal(np.asarray(other.contact.status), np.asarray(static.contact.status))
        want = eigenvalues(tangent, 26, ARNOLDI)
        for name, basis in (("homotopy", V), ("real modes", classical)):
            errors[name].append(gap(eigenvalues(dj.analysis.linearize(structure, other, basis=basis), 20), want))
    ratio = min(r / h for h, r in zip(errors["homotopy"], errors["real modes"]))
    print(f"the small brake, {method}: complete {exact:.1e}; {T.shape[1]} vectors, the method 'homotopy' {same:.1e}, "
          f"Arnoldi {arnoldi:.1e}; other frictions " + "; ".join(f"{name} " + ", ".join(f"{e:.1e}" for e in values)
                                                                 for name, values in errors.items())
          + f", {ratio:.3g} times")
    assert exact < 1e-10 and same < 1e-10 and arnoldi < 5e-8
    assert max(errors["homotopy"]) < 1e-7 and ratio > 1e3
    jax.clear_caches()


@pytest.mark.slow
def test_the_coarse_brake_of_sadet_et_al():
    """The brake of `test_homotopy.sadet_brake` on the coarse mesh of notebook 22 (3 240 free dofs, the pads held by
    their plates, Lagrange): the basis of the homotopy built once at mu 0.6 (N = 52 real modes of the nominal below
    20 kHz, order 3, 2N real modes: 651 vectors) gives the N lowest modes of Arnoldi on the whole tangent at mu 0.3,
    0.6 and 0.8 within 1e-6 (measured 2.5e-8, 1.4e-7, 2.8e-7), the sign of every growth rate the same; the 651 real
    modes of the classical basis at the same size 100 times further at least (7.8e-4, 4.4e-3, 1.1e-2: 31 000
    times). 247 s on the CPU, alone."""
    structure, _ = sadet_brake((3, 72, 2), (5, 5, 2, 2), held="plate")
    static, system, bonded = chain(structure, None, tol=1e-10)
    band = dj.analysis.modal_analysis(bonded.stiffness, bonded.mass, 120)
    n = int(np.sum(np.asarray(band.frequencies) < 20e3))
    T, V = homotopy(system, bonded, n, 3, 2 * n)
    real = dj.analysis.modal_analysis(bonded.stiffness, bonded.mass, T.shape[1],
                                      settings=dj.analysis.modal_settings(method="dense"))
    classical = bonded.free_dofs(real.modes)
    errors = {"homotopy": [], "real modes": []}
    signs = []
    for mu in (0.3, 0.6, 0.8):
        values = {"pad_in_rub.friction": mu, "pad_out_rub.friction": mu}
        other, tangent, _ = chain(structure, values, tol=1e-10)
        want = np.asarray(eigenvalues(tangent, n + 6, ARNOLDI))
        for name, basis in (("homotopy", V), ("real modes", classical)):
            lam = np.asarray(eigenvalues(dj.analysis.linearize(structure, other, basis=basis), n))
            errors[name].append(gap(lam, want))
            if name == "homotopy":
                near = want[np.abs(lam[:, None] - want[None, :]).argmin(axis=1)]
                signs.append(bool(np.all(np.sign(lam.real) == np.sign(near.real))))
    ratio = min(r / h for h, r in zip(errors["homotopy"], errors["real modes"]))
    print(f"the coarse brake of Sadet et al.: {structure.dofmap.n_free} free dofs, N = {n}, {T.shape[1]} vectors; "
          + "; ".join(f"{name} " + ", ".join(f"{e:.1e}" for e in values) for name, values in errors.items())
          + f"; {ratio:.3g} times; the signs {signs}")
    assert n == 52 and max(errors["homotopy"]) < 1e-6 and all(signs) and ratio > 100
    jax.clear_caches()

