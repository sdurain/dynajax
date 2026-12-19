"""The transient of a reduced model with contact (``transient_analysis(reduced, ...)``): step R2 of the plan
``docs/plans/2026-11-27-pin-disc.md`` (decision ``docs/decisions/2026-11-27-pin-disc.md``, section "Step R2").

The references are independent of the reduced model:

* the full model (`transient_analysis` of the structure): a complete basis (the identity on the free dofs) gives it
  again, with friction and a drive, a moving support, the augmented Lagrangian, from rest and from the static (1e-10);
* a small brake (a pad of 2 x 2 quad4 pressed on a strip that its drive runs under it, friction 0.3): its steady
  sliding is unstable by the coupling of two modes (the mechanism of the squeal, step S); a reduced basis of 18 of its
  64 dofs gives the sum of the normal forces of the full model to 1 % and its growth rate to 2 %, both against
  `scipy.linalg.eig` of the linearization of the steady sliding (a reference, not a tolerance);
* the exact Newton: the tangent kept from a step to the next gives the same motion (to the tolerance);
* the exact solution of a free vibration (central differences, second order) and the statics (a start from it is an
  equilibrium of the transient);
* central finite differences for the derivatives in the friction and the gap, the loop for ``jax.vmap``.
"""
import re

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla

import dyna_jax as dj
from box import box, rectangle
from devices import run_on
from dyna_jax.analysis import _reduced
from dyna_jax.model import contact as _contact
from helpers import reduction, stack
from test_reduced_model import two_blocks, worst

#: on the CPU (the factorization of the full model) also with DYNA_JAX_GPU=1 (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
TOL = 1e-12
TIME = jnp.linspace(0.0, 0.02, 21)


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def against_full(reduced, full, result, *, first: int = 0) -> dict:
    """The largest relative differences of a transient of the reduced model to that of the full one, at the kept nodes
    (every node): displacements, velocities and accelerations (relative to their largest value, or to the largest
    displacement over the step of the path where the full model is at rest), the fields of the contact, the energies
    (relative to the largest energy); the statuses equal from the instant ``first``."""
    nodes = reduced.nodes
    u_full = np.asarray(full.displacement)[:, nodes]
    h = float(full.time[1] - full.time[0])
    scale = np.abs(u_full).max()
    out = {"displacement": worst(result.displacement, u_full)}
    for name, power in (("velocity", 1), ("acceleration", 2)):
        reference = np.asarray(getattr(full, name))[:, nodes]
        floor = max(np.abs(reference).max(), scale / h**power)
        out[name] = float(np.abs(np.asarray(getattr(result, name)) - reference).max() / floor)
    out["force"] = worst(result.contact.force, np.asarray(full.contact.force)[:, nodes])
    for name in ("gap", "pressure", "traction", "slip", "normal", "tangential"):
        out[name] = worst(getattr(result.contact, name), getattr(full.contact, name))
    largest = max(float(np.abs(np.asarray(v)).max()) for v in full.energy.values())
    assert set(result.energy) == set(full.energy)
    for key, value in full.energy.items():
        out[f"energy {key}"] = float(np.abs(np.asarray(result.energy[key]) - np.asarray(value)).max() / largest)
    np.testing.assert_array_equal(np.asarray(result.contact.status)[first:], np.asarray(full.contact.status)[first:])
    return out


# --------------------------------------------------------------------------------------------- a complete basis
@pytest.mark.parametrize("drive, orthonormal", [((1.0, 2.0, 0.0), "K"), (None, "K"), ((1.0, 2.0, 0.0), "M")])
def test_a_complete_basis_is_the_full_transient(drive, orthonormal):
    """A complete basis (the identity on the free dofs), orthonormal in K (K_r = I) or in M (K_r dense, in the step
    matrix and the internal force): the transient from rest, with friction, with and without a drive (pairs sticking
    and sliding as the press closes them), equals that of the full model at every node, to 1e-10 (measured 5.5e-13 in
    K and 5.4e-13 in M with a drive, 6.0e-11 without, the contact forces): displacements, velocities, accelerations,
    contact forces, gaps, pressures, tractions, slips, statuses, and the energies (kinetic, strain, contact, external
    work, damping, friction, drive, numerical); without a drive the tractions, the tangential forces and the slips to
    1e-9 (those of the stuck pairs: their slip is elastic, their traction k times it; the stiffness of the penalty over
    the traction amplifies the difference of the displacements, 1.8e-11, that the two Newton leave at tol 1e-12;
    measured 8.4e-10, 4.2e-10 and 9.5e-11); the fields are those of the kept nodes, no reactions, the state that of
    the reduced unknowns (the coordinates, then the imposed values)."""
    mesh, structure = two_blocks(drive=drive)
    reduced = reduction(structure, keep="all", complete=True, orthonormal=orthonormal)
    assert (reduced._stiffness is None) == (orthonormal == "K")
    settings = dj.analysis.transient_settings(tol=TOL)
    full = dj.analysis.transient_analysis(structure, None, {"time": TIME}, settings=settings)
    result = dj.analysis.transient_analysis(reduced, None, {"time": TIME}, settings=settings)
    assert result.status == dfx.RESULTS.successful
    differences = against_full(reduced, full, result)
    if drive is None:       # stuck pairs: their traction is k times their elastic slip, the penalty amplifies the
        for name in ("traction", "tangential", "slip"):                # difference of u left by the two Newton
            assert differences.pop(name) < 1e-9, differences
    assert max(differences.values()) < 1e-10, differences
    statuses = np.bincount(np.asarray(result.contact.status).ravel(), minlength=3)
    assert statuses[2] > 0 and (drive is not None or statuses[1] > 0), statuses
    assert result.reactions is None and result.displacement.shape == (TIME.size, mesh.n_nodes, 3)
    assert result.state.displacement.shape == (TIME.size, reduced.n_dofs + len(reduced._host.lifts))
    np.testing.assert_allclose(np.asarray(result.state.displacement)[:, reduced.n_dofs:][-1],
                               [0.0, 0.0, 0.0, 0.0, 0.0, -1e-3], atol=1e-15)          # base, then press


def test_a_complete_basis_from_its_static_and_with_a_moving_support():
    """The transient from the static of the reduced model (a drive: every pair in steady sliding) is an equilibrium,
    as that of the full model from its static: the same to 1e-10 (the statuses from the first step: at the start the
    pairs sit on Coulomb's disc, where the round-off decides between stuck and sliding); the press moving along the
    path (the supports of the reduced model: their values held unknowns, Newmark's relations on them, M_e and C_e
    coupled to the coordinates, the work of the supports in the energy) equals the full model to 1e-10."""
    mesh, structure = two_blocks()
    reduced = reduction(structure, keep="all", complete=True)
    settings = dj.analysis.transient_settings(tol=TOL)
    full = dj.analysis.transient_analysis(structure, None, {"time": TIME}, dj.analysis.static_analysis(
        structure, tol=TOL), settings=settings)
    result = dj.analysis.transient_analysis(reduced, None, {"time": TIME}, dj.analysis.static_analysis(
        reduced, tol=TOL), settings=settings)
    differences = against_full(reduced, full, result, first=1)
    assert max(differences.values()) < 1e-10, differences
    assert np.abs(np.asarray(result.velocity)).max() < 1e-10 * np.abs(np.asarray(result.displacement)).max() / 1e-3
    path = {"time": TIME, "press.z": -1e-3 * (1.0 + 0.5 * jnp.sin(300.0 * TIME))}
    full = dj.analysis.transient_analysis(structure, None, path, settings=settings)
    result = dj.analysis.transient_analysis(reduced, None, path, settings=settings)
    differences = against_full(reduced, full, result)
    assert max(differences.values()) < 1e-10, differences
    assert float(np.abs(np.asarray(full.energy["external"])).max()) > 0.0


def test_the_augmented_lagrangian():
    """A contact of method "augmented" with friction (its multipliers the outer fixed point of each equilibrium, that
    of the full analysis): a complete basis equals the full model, static and transient, to 1e-10 at contact_tol
    1e-12 (the tractions, the tangential forces and the slips to 1e-9: stuck pairs, as without a drive in the first
    test, 2.2e-10 measured, and slips that carry the tangential multipliers over the stiffness, L_T / k, found by the
    outer fixed point to its tolerance; the nodal forces, which hold the tangential ones, too: 1.05e-10 measured since
    the updates of a time step stop on the forces)."""
    lower = box(4, 3, 2, 1.2, 0.8, 0.3, origin=(-0.1, -0.1, -0.3))
    upper = box(3, 2, 2, 1.0, 0.6, 0.4)
    mesh = stack(lower, upper)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.force("pull", nodes="upper_x1", x=0.05, total=True)
    setup.damping(mass=1.0)
    setup.contact("touch", slave="upper_z0", master="lower_z1", friction=0.3, method="augmented")
    structure = setup.build()
    reduced = reduction(structure, keep="all", complete=True)
    static_full = dj.analysis.static_analysis(structure, tol=TOL, contact_tol=1e-12)
    static = dj.analysis.static_analysis(reduced, tol=TOL, contact_tol=1e-12)
    assert worst(static.displacement, static_full.displacement) < 1e-10
    assert worst(static.contact.pressure, static_full.contact.pressure) < 1e-10
    settings = dj.analysis.transient_settings(tol=TOL, contact_tol=1e-12)
    full = dj.analysis.transient_analysis(structure, None, {"time": TIME}, settings=settings)
    result = dj.analysis.transient_analysis(reduced, None, {"time": TIME}, settings=settings)
    differences = against_full(reduced, full, result)
    for name in ("traction", "tangential", "slip", "force"):    # stuck pairs; the slips carry L_T / k, to contact_tol
        assert differences.pop(name) < 1e-9, differences
    assert max(differences.values()) < 1e-10, differences


def test_more_rows_of_pairs_than_coordinates():
    """A block one cell thick pressed by its top onto a rigid floor (friction 0.3, a drive), its bottom also the slave
    of a second contact against a far plane (open): 150 rows of pairs for 75 coordinates (a complete basis), where the
    Newton steps invert the tangent on the coordinates (Woodbury the other way): the static and the transient equal
    the full model to 1e-10."""
    mesh = box(4, 4, 1, 1.0, 1.0, 0.2)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.rigid("far", point=(0.0, 0.0, -1.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="floor", friction=0.3, drive=(1.0, 0.5, 0.0))
    setup.contact("away", slave="z0", master="far")
    structure = setup.build()
    reduced = reduction(structure, keep="all", complete=True)
    assert reduced._rows.shape == (150, 75)
    static_full = dj.analysis.static_analysis(structure, tol=TOL)
    static = dj.analysis.static_analysis(reduced, tol=TOL)
    assert worst(static.displacement, static_full.displacement) < 1e-10
    assert worst(static.contact.traction, static_full.contact.traction) < 1e-10
    settings = dj.analysis.transient_settings(tol=TOL)
    path = {"time": TIME[:6], "press.z": -1e-3 * jnp.linspace(1.0, 1.2, 6)}
    full = dj.analysis.transient_analysis(structure, None, path, static_full, settings=settings)
    result = dj.analysis.transient_analysis(reduced, None, path, static, settings=settings)
    differences = against_full(reduced, full, result, first=1)
    assert max(differences.values()) < 1e-10, differences


def test_the_kept_tangent_is_the_exact_newton(monkeypatch):
    """Six modes and the static modes: the tangent kept from a step to the next while the statuses of the pairs hold
    (the default, `_reduced.REUSE`) gives the motion of the exact Newton (a tangent factorized at each step) to the
    tolerance, with fewer factorizations (the history ``"factorizations"``)."""
    mesh, structure = two_blocks()
    reduced = reduction(structure, 6)
    settings = dj.analysis.transient_settings(tol=TOL)
    kept = dj.analysis.transient_analysis(reduced, None, {"time": TIME}, settings=settings)
    monkeypatch.setattr(_reduced, "REUSE", False)
    exact = dj.analysis.transient_analysis(reduced, None, {"time": TIME}, settings=settings)
    assert worst(kept.displacement, exact.displacement) < 1e-10
    assert worst(kept.contact.force, exact.contact.force) < 1e-10
    lus = [np.asarray(r.state.history["factorizations"][-1]) for r in (kept, exact)]      # inversions, updates
    assert lus[0].sum() < lus[1][0] / 2 and lus[1][1] == 0, lus
    np.testing.assert_array_equal(np.asarray(kept.contact.status), np.asarray(exact.contact.status))


PAIRS = 24
CAPACITIES = sorted({k for k in (int(np.ceil(share * PAIRS)) for share in _reduced.SHARES) if k < PAIRS})


def closed_pairs(live: int, seed: int = 0) -> tuple:
    """``(Y, c, D)`` of `_reduced._inverted` for 24 pairs in 3D: Y [72, 72] random, the rows of the first pair 1000
    times larger, D [24, 3, 3] random on ``live`` pairs drawn among the 24, the first one last (open unless all are
    closed), zero on the others (open: their tangent is zero). The slots of a capacity beyond the pairs repeat the index
    of the first pair: its large rows would make them the pivots of the small matrix of `_inverted` (its columns of the
    open pairs off the identity by 2e-16, the identity rows of those slots not taken)."""
    rng = np.random.default_rng(seed)
    p = 3 * PAIRS
    D = rng.standard_normal((PAIRS, 3, 3))
    D[np.append(1 + rng.permutation(PAIRS - 1), 0)[live:]] = 0.0
    Y = rng.standard_normal((p, p)) / p
    Y[:3] *= 1e3
    return jnp.asarray(Y), 0.7, jnp.asarray(D)


def whole_inverse(Y, c, D):
    """(I - c Y D)^-1, D the block diagonal of the pairs' tangents: the definition, in JAX."""
    return jnp.linalg.inv(jnp.eye(len(Y)) - c * Y @ jax.scipy.linalg.block_diag(*D))


@pytest.mark.parametrize("live", sorted({0, PAIRS, *CAPACITIES, *(k + 1 for k in CAPACITIES)}))
def test_the_inverse_on_the_closed_pairs(live):
    """The inverse of a step's tangent on the pairs, (I - c Y D)^-1, by Woodbury on the pairs whose tangent is not zero
    (`_reduced._inverted`: every capacity of `_reduced.SHARES`, full and one pair beyond, none and all the pairs
    closed) equals its definition (`whole_inverse`) to 1e-12, and so does its derivative along the tangents of the
    closed pairs (``jax.jvp``); by a capacity, the columns of the open pairs are exactly those of the identity (those of
    the first pair too, which the slots beyond the pairs repeat); under ``jax.vmap`` with another case of 2 closed
    pairs (one capacity for both, that of the larger) each case equals its own inverse."""
    Y, c, D = closed_pairs(live)
    closed = np.any(np.asarray(D) != 0.0, axis=(1, 2))
    dD = jnp.where(closed[:, None, None], closed_pairs(PAIRS, seed=1)[2], 0.0)
    inverse, d_inverse = jax.jvp(lambda D: _reduced._inverted(Y, c, D), (D,), (dD,))
    expected, d_expected = jax.jvp(lambda D: whole_inverse(Y, c, D), (D,), (dD,))
    assert worst(inverse, expected) < 1e-12
    assert worst(d_inverse, d_expected) < 1e-12
    if live <= CAPACITIES[-1]:
        opened = np.repeat(~closed, 3)
        np.testing.assert_array_equal(np.asarray(inverse)[:, opened], np.eye(3 * PAIRS)[:, opened])
    other = closed_pairs(2, seed=2)[2]
    batch = jax.vmap(_reduced._inverted, in_axes=(None, None, 0))(Y, c, jnp.stack([D, other]))
    assert worst(batch[0], expected) < 1e-12
    assert worst(batch[1], whole_inverse(Y, c, other)) < 1e-12


@pytest.mark.gpu
def test_the_inverse_on_the_closed_pairs_on_the_gpu():
    """`_reduced._inverted` on the GPU (``tools/check.sh --gpu``) equals the CPU to 1e-12, for 3 closed pairs of the 24
    (the smallest capacity) and 13 (the whole inverse)."""
    from devices import gpu_equals_cpu

    for live in (3, 13):
        Y, c, D = closed_pairs(live)
        gpu_equals_cpu(jax.jit(lambda Y, D: _reduced._inverted(Y, c, D)), Y, D, rtol=1e-12, atol=1e-12)


def pressed_block():
    """``(structure, reduced, path)``: the scenario of the bench's case ``reduced_transient`` (``bench/cases.py``, n =
    4): a block of polymer (8 x 8 x 4 hex8, 1 x 1 x 0.5, E 1000, rho 1.2e-9) pressed by its top ("press") onto a rigid
    floor to 1e-3 in 25 steps of 10 us, then half released in 25 more, friction 0.3 (81 pairs), reduced to 20 modes
    and the static modes. A copy of ``block(4, friction=0.3)`` and of the path of ``_reduced_transient`` there (the
    ramp is written in the case): change both together."""
    mesh = box(8, 8, 4, 1.0, 1.0, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3, rho=1.2e-9)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="floor", friction=0.3)
    structure = setup.build()
    reduced = reduction(structure, 20)
    ramp = np.concatenate([np.linspace(0.0, 1.0, 26), np.linspace(1.0, 0.5, 26)[1:]])
    path = {"time": jnp.linspace(0.0, 5e-4, 51), "press.z": jnp.asarray(-1e-3 * ramp)}
    return structure, reduced, path


def test_a_block_pressed_then_half_released(monkeypatch):
    """The scenario of the bench's case ``reduced_transient`` (``bench/cases.py``, task V4): a block of polymer (8 x 8
    x 4 hex8, 1 x 1 x 0.5, E 1000, rho 1.2e-9) pressed by its top onto a rigid floor to 1e-3 in 25 steps of 10 us, then
    half released in 25 more, friction 0.3 (81 pairs), reduced to 20 modes and the static modes, the default settings.
    Its lowest mode is at 245 kHz, omega h about 15: a quasi-static motion, where the prediction of generalized-alpha is
    far from the root (it carries on the slips of the step before). Each step starts from the prediction or from the
    previous equilibrium, the one of the smaller merit (decision
    ``docs/decisions/2026-12-02-reduced-transient-start.md``): every step within the default 50 Newton steps, at most
    19 (from the prediction alone 55, an error at the third step; at most 30 here); the kept tangent gives the motion of
    the exact Newton to 6.0e-10 and 6.1e-10 on the contact forces (1e-9: the tolerance 1e-10 of the Newton over 50
    steps), the statuses equal; and the full model (an independent reference: its sparse solves, its Newton from the
    trial of the stuck pairs) to 4.1e-7 on the displacements and 1.3e-7 on the contact forces (1e-6: the reduction),
    the statuses equal at every step."""
    structure, reduced, path = pressed_block()
    kept = dj.analysis.transient_analysis(reduced, None, path)
    assert kept.status == dfx.RESULTS.successful
    assert int(np.max(kept.iterations)) <= 30, np.asarray(kept.iterations)
    statuses = np.asarray(kept.contact.status)
    assert np.all(np.bincount(statuses.ravel().astype(int), minlength=3)[1:] > 0)        # pairs stuck and sliding
    monkeypatch.setattr(_reduced, "REUSE", False)
    exact = dj.analysis.transient_analysis(reduced, None, path)
    assert worst(kept.displacement, exact.displacement) < 1e-9
    assert worst(kept.contact.force, exact.contact.force) < 1e-9
    np.testing.assert_array_equal(statuses, np.asarray(exact.contact.status))
    full = dj.analysis.transient_analysis(structure, None, path)
    nodes = reduced.nodes
    assert worst(kept.displacement, np.asarray(full.displacement)[:, nodes]) < 1e-6
    assert worst(kept.contact.force, np.asarray(full.contact.force)[:, nodes]) < 1e-6
    np.testing.assert_array_equal(statuses, np.asarray(full.contact.status))


@pytest.mark.gpu
def test_the_block_pressed_then_half_released_on_the_gpu():
    """`pressed_block` on the GPU (``tools/check.sh --gpu``) equals the CPU: the displacements and the contact forces at
    every instant within 1e-9 of their largest value (measured 1.4e-10 and 3.6e-10: the tolerance 1e-10 of the Newton,
    whose steps differ by the round-off, at most 20 a step on the GPU and 19 on the CPU), every step successful on
    both. The analysis on the V100S 9.1 s the first call, 0.08 s the second; on the CPU 5.4 and 0.22 s (machine
    shared, load 13)."""
    _, reduced, path = pressed_block()

    def motion(reduced):
        result = dj.analysis.transient_analysis(reduced, None, path)
        return result.displacement, result.contact.force, result.status

    cpu, gpu = run_on("cpu", motion, reduced), run_on("gpu", motion, reduced)
    assert cpu.result[2] == dfx.RESULTS.successful and gpu.result[2] == dfx.RESULTS.successful
    assert {d.platform for d in gpu.result[0].devices()} == {"gpu"}
    differences = [worst(g, c) for g, c in zip(gpu.result[:2], cpu.result[:2])]
    assert max(differences) < 1e-9, differences


# --------------------------------------------------------------------------------------------------- a brake
def brake():
    """``(mesh, structure)``: a pad of 1 x 1, 2 x 2 quad4 (E 1000, its top "press" held in x and pushed by 1e-3), on a
    strip of 3 x 0.5, 12 x 2 quad4 (E 1e4, its bottom held), in plane strain (rho 1e-9); the bottom of the pad the
    slave of "touch" on the top of the strip, friction 0.3, the matter of the strip running at 1e3 along x."""
    lower = rectangle(12, 2, 3.0, 0.5, origin=(-1.0, -0.5))
    upper = rectangle(2, 2, 1.0, 1.0)
    mesh = stack(lower, upper)
    setup = dj.model.Setup(mesh)
    setup.material("strip", E=1e4, nu=0.3, rho=1e-9)
    setup.assign("strip", cells=np.arange(lower.n_cells))
    setup.material("pad", E=1000.0, nu=0.3, rho=1e-9)
    setup.assign("pad", cells=np.arange(lower.n_cells, mesh.n_cells))
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("hold", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", friction=0.3, drive=(1e3, 0.0))
    return mesh, setup.build()


def linearized_growth(reduced) -> complex:
    """The eigenvalue of largest real part of the steady sliding of ``reduced`` linearized at its static: M_r a + (I -
    W^T D W) q = 0 (C_r none), D the tangent of the steady law of the pairs (`model.contact._pair_tangent`), by
    ``scipy.linalg.eig`` of the first-order form (dense NumPy)."""
    static = dj.analysis.static_analysis(reduced, tol=TOL)
    structure = reduced.structure
    W = np.asarray(reduced._rows)
    r = (W @ np.asarray(static.state.coordinates)).reshape(-1, 2) + np.asarray(
        _contact._moved(structure, structure._lifting(structure.values)))
    D = np.asarray(_contact._pair_tangent(structure, structure.values, jnp.asarray(r), static.state.contact, True))
    n = reduced.n_dofs
    J = np.eye(n) - W.T @ np.einsum("nij,njk->nik", D, W.reshape(-1, 2, n)).reshape(-1, n)
    first = np.block([[np.zeros((n, n)), np.eye(n)],
                      [-np.linalg.solve(np.asarray(reduced._mass), J), np.zeros((n, n))]])
    lam = sla.eigvals(first)
    return lam[np.argmax(lam.real)]


@pytest.mark.slow
def test_a_small_brake_squeals_as_the_full_model():
    """The brake (`brake`) slides steadily: its linearization has one pair of complex modes that grows (sigma 2.0e5
    1/s at omega 3.4e6 rad/s, the coupling of two modes of the pad, step S's mechanism). A reduced basis of 8 modes and
    the static modes (18 of 64 dofs) has its growing mode (sigma to 1e-3 of the complete one). From the static, its
    press stepped by 1e-4 (a seed in the basis: its static response is a column of it), 8 / sigma of generalized-alpha
    at 50 steps per period: the sum of the normal forces on the pad of the reduced transient is that of the full one
    to 1 % (its fluctuation grown to 15 % of its mean, by about 270 times), the growth rate of its envelope that of
    the full one to 2 % (both within 2 % of the linearization)."""
    mesh, structure = brake()
    complete = linearized_growth(reduction(structure, complete=True))
    reduced = reduction(structure, 8)
    assert reduced.n_dofs == 18
    sigma, omega = complete.real, abs(complete.imag)
    assert 0.03 < sigma / omega < 0.1, (sigma, omega)
    assert abs(linearized_growth(reduced).real / sigma - 1.0) < 1e-3
    h = 2 * np.pi / omega / 50
    t = jnp.arange(int(round(8.0 / sigma / h)) + 1) * h
    values = {"press.y": -1e-3 * (1.0 + 1e-4)}
    settings = dj.analysis.transient_settings(tol=TOL)
    pad = structure.contact_nodes
    slaves = np.searchsorted(reduced.nodes, pad)
    full = dj.analysis.transient_analysis(structure, values, {"time": t}, dj.analysis.static_analysis(
        structure, tol=TOL), settings=settings, observe={"N": lambda r: jnp.sum(r.contact.force[pad, 1])})
    result = dj.analysis.transient_analysis(reduced, values, {"time": t}, dj.analysis.static_analysis(
        reduced, tol=TOL), settings=settings, observe={"N": lambda r: jnp.sum(r.contact.force[slaves, 1])})
    N_full, N = np.asarray(full.observed["N"]), np.asarray(result.observed["N"])
    assert np.abs(N_full - N_full[0]).max() > 0.1 * abs(N_full[0])           # the fluctuation grown
    assert np.abs(N - N_full).max() < 0.01 * np.abs(N_full).max()

    def rate(N):
        x = np.abs(N - N[0])
        peaks = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])) + 1
        late = peaks[np.asarray(t)[peaks] > 2.0 / sigma]
        assert x[late[-1]] / x[late[0]] > 100.0
        return np.polyfit(np.asarray(t)[late], np.log(x[late]), 1)[0]

    rates = rate(N), rate(N_full)
    assert abs(rates[0] / rates[1] - 1.0) < 0.02, rates
    assert all(abs(r / sigma - 1.0) < 0.02 for r in rates), (rates, sigma)


# ----------------------------------------------------------------------------------------------- derivatives
@pytest.mark.slow
def test_the_derivatives_and_batches_in_the_friction_and_the_gap():
    """The tangential force of the contact on the upper block at the last instant, a function of the friction and of
    a gap (a number added to the field), through 10 steps of 2 ms of the reduced transient (6 modes, the pairs closing
    at about 12 ms): ``jax.grad`` equals the central differences (1e-6) and ``jax.jacfwd`` of the forward mode (1e-8);
    with a complete basis ``jax.grad`` equals that of the full model (1e-8); ``jax.vmap`` over three frictions and gaps
    equals the loop (1e-10)."""
    mesh, structure = two_blocks(drive=None)
    field = np.linspace(0.0, 2e-4, mesh.n_nodes)
    slaves = structure.contact_nodes
    t = jnp.linspace(0.0, 0.02, 11)                        # the pairs close at about 12 ms

    def pull(model, mu, shift, derivatives="reverse"):
        settings = dj.analysis.transient_settings(tol=TOL, derivatives=derivatives)
        result = dj.analysis.transient_analysis(model, {"touch.friction": mu, "touch.gap": field + shift},
                                                {"time": t}, settings=settings)
        nodes = np.arange(mesh.n_nodes) if isinstance(model, dj.model.Structure) else model.nodes
        at = np.searchsorted(nodes, slaves)
        return jnp.sum(result.contact.force[-1, at, 0])

    reduced = reduction(structure, 6)
    mu, shift = 0.3, 5e-5
    grad = jax.grad(pull, argnums=(1, 2))(reduced, mu, shift)
    differences = ((pull(reduced, mu + 1e-6, shift) - pull(reduced, mu - 1e-6, shift)) / 2e-6,
                   (pull(reduced, mu, shift + 1e-9) - pull(reduced, mu, shift - 1e-9)) / 2e-9)
    for g, d in zip(grad, differences):
        assert abs(float(g / d) - 1.0) < 1e-6, (grad, differences)
    forward = jax.jacfwd(lambda m, s: pull(reduced, m, s, "forward"), argnums=(0, 1))(mu, shift)
    np.testing.assert_allclose(np.asarray(forward), np.asarray(grad), rtol=1e-8)
    complete = reduction(structure, complete=True)
    for g, r in zip(jax.grad(pull, argnums=(1, 2))(complete, mu, shift), jax.grad(pull, argnums=(1, 2))(
            structure, mu, shift)):
        assert abs(float(g / r) - 1.0) < 1e-8, (g, r)
    mus, shifts = jnp.array([0.1, 0.3, 0.5]), jnp.array([0.0, 5e-5, 1e-4])
    batch = jax.jit(jax.vmap(pull, in_axes=(None, 0, 0)))(reduced, mus, shifts)
    loop = [float(pull(reduced, m, s)) for m, s in zip(mus, shifts)]
    np.testing.assert_allclose(np.asarray(batch), loop, rtol=1e-10)


# ------------------------------------------------------------------------------ central differences, restart
def column():
    """``(mesh, structure)``: a column of 2 x 2 x 4 hex8 clamped at its bottom, its top given an initial velocity along
    x ("kick"), undamped."""
    mesh = box(2, 2, 4, 0.2, 0.2, 0.8)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("clamp", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.initial_velocity("kick", nodes="z1", x=0.01)
    return mesh, setup.build()


def test_central_differences_against_the_exact_vibration():
    """A reduced model without contact (2 modes and the static responses: K_r = I, M_r) kicked by an initial velocity:
    central differences in steps of at most the stable step of the reduced model give the exact free vibration q(t) =
    sum_k sin(omega_k t) / omega_k phi_k phi_k^T M_r q'(0) (``scipy.linalg.eigh`` of (I, M_r)) to second order (the
    error under 1e-3 of the amplitude, divided by about 4 when the step is halved: a floor of substeps), and
    generalized-alpha at rho_inf = 1 too, with its energy balance exact (the numerical rest at the round-off); the
    initial velocity projected on the basis (M_r q'(0) = B^T M V)."""
    mesh, structure = column()
    reduced = reduction(structure, 2, keep="z1")             # the first two bending modes
    M = np.asarray(reduced._mass)
    w2, phi = sla.eigh(np.eye(reduced.n_dofs), M)              # K_r = I: omega^2, phi^T M_r phi = I
    omega = np.sqrt(w2)
    rate0 = np.linalg.solve(M, np.asarray(reduced._momenta) @ np.array([0.01]))
    period = 2 * np.pi / omega.min()
    t = jnp.linspace(0.0, period, 9)
    modal = phi.T @ M @ rate0
    exact = np.stack([phi @ (np.sin(omega * float(s)) / omega * modal) for s in t])
    exact = exact @ np.asarray(reduced._kept).T
    errors = []
    for substeps in (80, 160):
        settings = dj.analysis.transient_settings(scheme="central-difference", substeps=substeps)
        result = dj.analysis.transient_analysis(reduced, None, {"time": t}, settings=settings)
        assert int(result.steps[1]) >= substeps
        u = np.asarray(result.displacement).reshape(t.size, -1)[:, reduced._host.kept_slots]
        errors.append(np.abs(u - exact).max() / np.abs(exact).max())
    assert errors[0] < 1e-3 and 3.0 < errors[0] / errors[1] < 5.0, errors
    settings = dj.analysis.transient_settings(rho_inf=1.0, substeps=160)
    result = dj.analysis.transient_analysis(reduced, None, {"time": t}, settings=settings)
    u = np.asarray(result.displacement).reshape(t.size, -1)[:, reduced._host.kept_slots]
    assert np.abs(u - exact).max() < 2e-3 * np.abs(exact).max()
    kinetic = float(result.energy["kinetic"][0])
    assert np.abs(np.asarray(result.energy["numerical"])).max() < 1e-12 * kinetic
    np.testing.assert_allclose(kinetic, 0.5 * rate0 @ M @ rate0, rtol=1e-12)


def test_central_differences_from_the_static_and_a_restart():
    """With contact (penalty, friction, a drive), central differences from the static of the reduced model stay at
    the static (1e-12 of its displacement, its pairs sliding steadily); generalized-alpha in two windows, the second
    from the state of the first (its time relative), equals one window (1e-12), and ``observe`` gives the fields of
    the kept nodes."""
    mesh, structure = two_blocks()
    reduced = reduction(structure, 6)
    static = dj.analysis.static_analysis(reduced, tol=TOL)
    settings = dj.analysis.transient_settings(scheme="central-difference")
    result = dj.analysis.transient_analysis(reduced, None, {"time": jnp.linspace(0.0, 0.02, 3)}, static,
                                            settings=settings)
    assert int(result.steps[1]) > 1, result.steps
    drift = np.abs(np.asarray(result.displacement) - np.asarray(static.displacement)).max()
    assert drift < 1e-12 * np.abs(np.asarray(static.displacement)).max(), drift
    np.testing.assert_array_equal(np.asarray(result.contact.status)[1:], 2)
    settings = dj.analysis.transient_settings(tol=TOL)
    whole = dj.analysis.transient_analysis(reduced, None, {"time": TIME}, settings=settings)
    first = dj.analysis.transient_analysis(reduced, None, {"time": TIME[:11]}, settings=settings)
    state = jax.tree.map(lambda a: a[-1], first.state)
    second = dj.analysis.transient_analysis(reduced, None, {"time": TIME[10:] - TIME[10]}, state, settings=settings)
    assert worst(second.displacement, whole.displacement[10:]) < 1e-12
    assert worst(second.contact.force, whole.contact.force[10:]) < 1e-12
    tip = int(np.searchsorted(reduced.nodes, mesh.node_sets["upper_x1"][0]))
    observed = dj.analysis.transient_analysis(reduced, None, {"time": TIME}, settings=settings,
                                              observe={"tip": lambda r: r.displacement[tip]})
    np.testing.assert_array_equal(np.asarray(observed.observed["tip"]), np.asarray(whole.displacement[:, tip]))


# ------------------------------------------------------------------------------------------------ the refusals
def test_the_refusals():
    """What the transient of a reduced model refuses, with the way out: a correction, a mass, a preconditioner or a
    backend, a solver of Diffrax with a contact that has a history (friction and a drive here; since task TR2 a solver
    of Diffrax takes the frictionless penalty: ``test_reduced_adaptive.py``) or with a support moving along samples, a
    start from data or from the static of the structure, a state of another model, a value of K, M or C, an initial
    velocity that is a field (in the analysis, or at the build: then not projected, the static of the model taking
    it), the augmented Lagrangian and a moving support in central differences, steps of another size (an uneven
    path)."""
    mesh, structure = two_blocks()
    reduced = reduction(structure, 4)
    path = {"time": TIME[:3]}
    with raises(ValueError, "a reduced model takes no correction"):
        dj.analysis.transient_analysis(reduced, None, path, correction=lambda t, u, v: jnp.zeros_like(u))
    with raises(ValueError, "the mass of a reduced model is that of its build"):
        dj.analysis.transient_analysis(reduced, None, path, settings=dj.analysis.transient_settings(mass="lumped"))
    with raises(ValueError, "a reduced model is solved densely in JAX: preconditioner and backend"):
        dj.analysis.transient_analysis(reduced, None, path, settings=dj.analysis.transient_settings(
            preconditioner="jacobi"))
    with raises(ValueError, "the model has contacts ['touch'] with a history (friction, large sliding, the augmented "
                            "Lagrangian or Lagrange multipliers): a solver of Diffrax (scheme='Tsit5')"):
        dj.analysis.transient_analysis(reduced, None, path, settings=dj.analysis.transient_settings(scheme="Tsit5"))
    with raises(TypeError, "a reduced model starts from None, a StaticResult of the reduced model or a "
                           "TransientState"):
        dj.analysis.transient_analysis(reduced, None, path, {"displacement": 0.0, "velocity": 0.0})
    with raises(ValueError, "a reduced model starts from a static of the reduced model"):
        dj.analysis.transient_analysis(reduced, None, path, dj.analysis.static_analysis(structure))
    other = dj.analysis.transient_analysis(reduction(structure, 2), None, path)
    with raises(ValueError, "the TransientState start is not that of this reduced model"):
        dj.analysis.transient_analysis(reduced, None, path, jax.tree.map(lambda a: a[-1], other.state))
    with raises(ValueError, "'upper.E' is a value of the material 'upper'"):
        dj.analysis.transient_analysis(reduced, {"upper.E": 600.0}, path)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.contact("touch", slave="upper_z0", master="lower_z1", method="augmented")
    augmented = reduction(setup.build(), 2)
    with raises(ValueError, "central differences take the contacts of method 'penalty'"):
        dj.analysis.transient_analysis(augmented, None, path,
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    with raises(ValueError, "the imposed displacements ['press.z'] move along the path: central differences"):
        dj.analysis.transient_analysis(reduced, None, {**path, "press.z": -1e-3 * jnp.ones(3)},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    _, frictionless = two_blocks(friction=None, drive=None)
    with raises(ValueError, "the imposed displacements ['press.z'] move along the path: a solver of Diffrax on a "
                            "reduced model (scheme='Dopri5') does not see the accelerations of their samples"):
        dj.analysis.transient_analysis(reduction(frictionless, 2), None, {**path, "press.z": -1e-3 * jnp.ones(3)},
                                       settings=dj.analysis.transient_settings(scheme="Dopri5"))
    with raises(Exception, "the steps of a reduced model are of one size"):
        dj.analysis.transient_analysis(reduced, None, {"time": jnp.array([0.0, 1e-3, 3e-3])})
    _, kicked = column()
    with raises(ValueError, "the initial velocity 'kick.x' of a reduced model is a number"):
        dj.analysis.transient_analysis(reduction(kicked, 2), {"kick.x": jnp.ones(kicked.dofmap.n_nodes)}, path)
    mesh = box(2, 2, 4, 0.2, 0.2, 0.8)                  # a field at the build: no projection, the static takes it
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("clamp", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.force("push", nodes="z1", x=1.0, total=True)
    setup.initial_velocity("kick", nodes="z1", x=np.linspace(0.0, 0.01, mesh.n_nodes))
    fielded = reduction(setup.build(), 2)
    assert fielded._host.velocities == ()
    dj.analysis.static_analysis(fielded)
    with raises(ValueError, "the initial velocity 'kick.x' of a reduced model is a number at its build"):
        dj.analysis.transient_analysis(fielded, None, path)
