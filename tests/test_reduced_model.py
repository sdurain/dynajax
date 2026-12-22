"""The reduction of a structure with contact and the static of its reduced model: ``dj.reduction.static_basis``,
``concatenate_basis``, ``reduce(basis, structure)`` and ``static_analysis(reduced, ...)`` (task RB1, decision
``docs/decisions/2026-12-03-reduction-basis.md``; the static of step R1 of the plan
``docs/plans/2026-11-27-pin-disc.md``, decision ``docs/decisions/2026-11-27-pin-disc.md``, section "Step R1").

The model: two hex8 bodies in one mesh, a block pressed by its top (an imposed displacement) and pulled along its side
(a force) onto a wider block held by its bottom; the bottom of the block the slave of a node-to-facet contact on the
top of the other (Coulomb's friction, a drive of the matter of the master, a gap field), the two materials and
dampings different. The references are independent of the reduced model:

* the global basis of the thesis, written here with SciPy on the dense K and M of the whole structure (its lowest
  modes, K^-1 G^T and the static responses to the loads of `Structure.load`), against the chain: the same subspace,
  by its principal angles (1e-10);
* the full model (`static_analysis` of the structure): a complete basis (every free dof) gives it again, a basis of
  a few modes with its static modes too, as the solution lies in it (1e-10), orthonormal in K or in M;
* the projections B^T K B, B^T M B, B^T C B, G B, B^T F with the dense matrices of the structure (1e-10);
* central finite differences and the derivatives of the full model for ``jax.grad`` in the friction and the gap, the
  loop for ``jax.vmap``.
"""
import logging
import os
import pickle
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla

import dyna_jax as dj
from box import box
from dyna_jax.model import contact as _contact
from helpers import reduction, stack

#: on the CPU (the factorization of the full model) also with DYNA_JAX_GPU=1 (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
TOL = 1e-12


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def two_blocks(*, drive=(1.0, 2.0, 0.0), friction=0.3, gap=True, loads=False, damping=True):
    """``(mesh, structure)``: the upper block (1 x 0.6 x 0.4, 3 x 2 x 2 hex8, "upper": E 500, nu 0.25, rho 2) pressed
    by 1e-3 by its top ("press") and pulled along its side x1 ("pull") onto the lower block (1.2 x 0.8 x 0.3, 4 x 3 x
    2 hex8, "lower": E 1000, nu 0.3, rho 1) held by its bottom ("base"); the contact "touch" of the bottom of the upper
    block on the top of the lower one (``friction``, ``drive``, a gap field growing along the nodes); ``loads``: a
    pressure on the top of the lower block and a gravity too; ``damping``: the damping of each block in its material."""
    lower = box(4, 3, 2, 1.2, 0.8, 0.3, origin=(-0.1, -0.1, -0.3))
    upper = box(3, 2, 2, 1.0, 0.6, 0.4)
    mesh = stack(lower, upper)
    split = lower.n_cells
    setup = dj.model.Setup(mesh)
    lower_damping = {"damping_mass": 2.0, "damping_stiffness": 1e-3} if damping else {}
    upper_damping = {"damping_mass": 0.5, "damping_stiffness": 4e-3} if damping else {}
    setup.material("lower", E=1000.0, nu=0.3, rho=1.0, **lower_damping)
    setup.assign("lower", cells=np.arange(split))
    setup.material("upper", E=500.0, nu=0.25, rho=2.0, **upper_damping)
    setup.assign("upper", cells=np.arange(split, mesh.n_cells))
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.force("pull", nodes="upper_x1", x=0.05, y=0.02, total=True)
    if loads:
        setup.pressure("rain", facets="lower_y0", p=0.02)
        setup.gravity("weight", z=-0.05)
    setup.contact("touch", slave="upper_z0", master="lower_z1", friction=friction, drive=drive,
                  gap=np.linspace(0.0, 2e-4, mesh.n_nodes) if gap else None)
    return mesh, setup.build()


def on_rigid(drive=(2.0, 1.0, 0.0)):
    """``(mesh, structure)``: one hex8 block (4 x 3 x 2) pressed by 1e-3 by its top onto the rigid plane "belt" (z = 0)
    whose matter runs at ``drive``, its bottom the slave of "touch" (mu 0.3)."""
    mesh = box(4, 3, 2, 1.0, 0.6, 0.4)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("belt", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="belt", friction=0.3, drive=drive)
    return mesh, setup.build()


def chain(structure, modes, what=None, *, orthonormal="K"):
    """``(basis, static)`` of the chain on ``structure``: its lowest ``modes`` (``modal_analysis``), the static basis
    of ``what`` (every contact and the loads by default), side by side, orthonormalized in K, in M, or not (None)."""
    K, M = structure.stiffness(), structure.mass()
    what = [p.contact for p in structure.topology.contacts] + ["loads"] if what is None else what
    static = dj.reduction.static_basis(structure, what)
    blocks = ([dj.analysis.modal_analysis(K, M, modes).modes] if modes else []) + [static]
    return dj.reduction.concatenate_basis(blocks, orthonormal={"K": K, "M": M, None: None}[orthonormal]), static


def worst(a, b) -> float:
    """max |a - b| / max |b|."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), np.finfo(float).tiny))


def against_full(reduced, full, result) -> dict:
    """The largest relative differences of a static of the reduced model to that of the full one, at the kept nodes:
    the displacements, the contact forces, and the gaps, pressures, tractions, slips and normal and tangential forces
    of the pairs (relative to their largest value), the statuses alike."""
    nodes = reduced.nodes
    out = {"displacement": worst(result.displacement, np.asarray(full.displacement)[..., nodes, :]),
           "force": worst(result.contact.force, np.asarray(full.contact.force)[..., nodes, :])}
    for name in ("gap", "pressure", "traction", "slip", "energy", "normal", "tangential"):
        out[name] = worst(getattr(result.contact, name), getattr(full.contact, name))
    assert np.array_equal(np.asarray(result.contact.status), np.asarray(full.contact.status))
    return out


def messages(caplog, logger, text):
    return [r.getMessage() for r in caplog.records if r.name == logger and text in r.getMessage()]


# ----------------------------------------------------------------------------------------------------- the basis
def test_the_chain_is_the_global_basis_of_the_thesis():
    """The global basis of the thesis written here with SciPy on the dense K and M (the 16 lowest modes, K^-1 G^T, the
    static responses K^-1 F to the unit loads of each load value) against the chain: the columns of ``static_basis``
    are K^-1 G^T and K^-1 F, in the order of their sources (measured 2.3e-15, tolerance 1e-10); the basis of
    ``concatenate_basis(..., orthonormal=K)`` spans the same subspace with the same dimension, 62 (principal angles
    measured 3.2e-13, tolerance 1e-10), B^T K B = I (measured 5.0e-13, tolerance 1e-10), and the reduced model takes K_r
    as the identity."""
    mesh, structure = two_blocks(loads=True)
    B, static = chain(structure, 16)
    K = structure.stiffness().to_scipy().toarray()
    M = structure.mass().to_scipy().toarray()
    _, phi = sla.eigh(K, M, subset_by_index=[0, 15])
    G = _contact._relative_rows(structure).toarray()[:, structure.dofmap.free]
    keys = [k for k in structure.values if k.split(".")[0] in ("press", "base", "pull", "rain", "weight")]
    zero = {k: 0.0 for k in keys}
    F = np.stack([np.asarray(structure.load({**zero, k: 1.0})) for k in keys], axis=1)
    psi = np.linalg.solve(K, np.concatenate([G.T, F], axis=1))
    assert static.sources[:4] == ("touch[0].x", "touch[0].y", "touch[0].z", "touch[1].x")
    assert static.sources[36:] == tuple(keys) == ("base.x", "base.y", "base.z", "press.x", "press.y", "press.z",
                                                  "pull.x", "pull.y", "rain.p", "weight.z")
    assert static.shape == (192, 46) and static.constraint == ()
    assert repr(static) == "StaticBasis(46 columns on 192 free dofs: 36 of the contact 'touch', 10 load values)"
    assert worst(np.asarray(static), psi) < 1e-10, worst(np.asarray(static), psi)
    X = np.concatenate([phi, psi], axis=1)
    assert B.shape == (192, 62) and np.linalg.matrix_rank(X) == 62
    angles = sla.subspace_angles(B, X)
    assert angles.max() < 1e-10, angles.max()
    np.testing.assert_allclose(B.T @ K @ B, np.eye(62), rtol=0, atol=1e-10)
    reduced = dj.reduction.reduce(B, structure)
    assert reduced._stiffness is None and repr(reduced).startswith("ReducedModel(62 dofs, K_r I: 36 rows of pairs")


def test_the_reduced_operators_are_the_projections_of_those_of_the_structure():
    """A basis not orthonormalized (``orthonormal=None``: 8 modes and the static modes side by side, B = X exactly),
    every node kept: K_r = B^T K B (kept dense), M_r = B^T M B, C_r = B^T C B (two regions of damping), the rows of
    the pairs G B, the loads B^T f of each load value (a force, a pressure, a gravity, the imposed displacements: B^T
    K L in them), the coupling of the prescribed dofs B^T (M L)_f and B^T (C L)_f and the rows of B at the kept dofs,
    against the dense matrices of the structure (measured 2.1e-16 at most, tolerance 1e-10); ``reduce(basis, K)``
    gives K_r too."""
    mesh, structure = two_blocks(loads=True)
    K, M = structure.stiffness(), structure.mass()
    modes = np.asarray(dj.analysis.modal_analysis(K, M, 8).modes)
    static = dj.reduction.static_basis(structure, ["touch", "loads"])
    B = dj.reduction.concatenate_basis([modes, static], orthonormal=None)
    np.testing.assert_array_equal(B, np.concatenate([modes, np.asarray(static)], axis=1))
    reduced = dj.reduction.reduce(B, structure, keep="all")
    params = structure.values
    for name, A in (("_stiffness", K.to_scipy().toarray()), ("_mass", M.to_scipy().toarray()),
                    ("_damping", structure._damping(params).to_scipy().toarray())):
        assert worst(getattr(reduced, name), B.T @ A @ B) < 1e-10, name
    assert worst(dj.reduction.reduce(B, K), B.T @ K.to_scipy().toarray() @ B) < 1e-10
    G = _contact._relative_rows(structure).toarray()[:, structure.dofmap.free]
    assert worst(reduced._rows, G @ B) < 1e-10
    loads = reduced._host.loads
    assert loads == static.sources[36:]
    zero = {k: 0.0 for k in loads}
    for column, key in enumerate(loads):
        f = np.asarray(structure.load({**zero, key: 1.0}))
        assert worst(np.asarray(reduced._loads)[:, column], B.T @ f) < 1e-10, key
    lifting = np.asarray(structure._lifting({**params, **zero, "press.z": 1.0}))
    inertia = np.asarray(structure.dofmap.restrict(structure._inertia(params, lifting)))
    damped = np.asarray(structure.dofmap.restrict(structure._damping_force(params, lifting)))
    column = reduced._host.lifts.index("press.z")
    np.testing.assert_allclose(np.asarray(reduced._inertia)[:, column], B.T @ inertia, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(np.asarray(reduced._damped)[:, column], B.T @ damped, rtol=1e-10, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(reduced._kept), B[reduced._host.kept_dofs])


def test_the_contracts_of_concatenate_basis(caplog):
    """``orthonormal=None`` only puts the columns side by side (exactly, nothing dropped, said by INFO);
    ``orthonormal=M`` gives B^T M B = I (measured 5.1e-13, tolerance 1e-10), M_r = I in the reduced model (the same)
    and K_r dense; a column that is a combination of the others and a zero column are dropped and said (INFO: 2
    dropped, 1 of no energy, 1 dependent), the basis left B^T K B = I (measured 5.6e-16, tolerance 1e-10); a looser
    ``tol`` drops more."""
    mesh, structure = two_blocks()
    K, M = structure.stiffness(), structure.mass()
    modes = np.asarray(dj.analysis.modal_analysis(K, M, 6).modes)
    logger = "dyna_jax.reduction.basis"
    with caplog.at_level(logging.INFO, logger=logger):
        caplog.clear()
        side = dj.reduction.concatenate_basis([modes[:, :2], jnp.asarray(modes[:, 2:])], orthonormal=None)
    np.testing.assert_array_equal(side, modes)
    assert messages(caplog, logger, "side by side, not orthonormalized") != []
    B = dj.reduction.concatenate_basis([modes, dj.reduction.static_basis(structure, "touch")], orthonormal=M)
    Md = M.to_scipy().toarray()
    np.testing.assert_allclose(B.T @ Md @ B, np.eye(B.shape[1]), rtol=0, atol=1e-10)
    reduced = dj.reduction.reduce(B, structure)
    np.testing.assert_allclose(np.asarray(reduced._mass), np.eye(B.shape[1]), rtol=0, atol=1e-10)
    assert reduced._stiffness is not None and "K_r dense" in repr(reduced)
    extra = np.stack([modes[:, 0] - 3.0 * modes[:, 4], np.zeros(modes.shape[0])], axis=1)
    with caplog.at_level(logging.INFO, logger=logger):
        caplog.clear()
        B = dj.reduction.concatenate_basis([modes, extra], orthonormal=K)
    assert B.shape == (192, 6)
    assert messages(caplog, logger, "8 columns (6 + 2), orthonormalized in the matrix given: 6 directions kept, 2 "
                                    "dropped (1 columns of no energy, 1 dependent below tol 1e-12)") != []
    np.testing.assert_allclose(B.T @ K.to_scipy().toarray() @ B, np.eye(6), rtol=0, atol=1e-10)
    assert dj.reduction.concatenate_basis([modes, modes[:, :1] + 1e-5 * modes[:, 1:2]], orthonormal=K,
                                          tol=1e-6).shape == (192, 6)


def test_a_pure_modal_basis_without_contact():
    """A column clamped at its bottom and pulled at its top (no contact, no static mode): its 10 lowest modes alone,
    orthonormalized in K or not (M-normalized: K_r = diag(omega^2), dense), give the static u = sum_j phi_j phi_j^T f
    / omega_j^2 of the modes of SciPy (measured 1.1e-12, tolerance 1e-10), at the declared force and at another
    one."""
    setup = dj.model.Setup(box(2, 2, 4, 0.2, 0.2, 0.8))
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("clamp", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.force("pull", nodes="z1", x=0.3, y=0.1, z=0.2, total=True)
    structure = setup.build()
    K, M = structure.stiffness(), structure.mass()
    omega2, phi = sla.eigh(K.to_scipy().toarray(), M.to_scipy().toarray(), subset_by_index=[0, 9])
    modes = dj.analysis.modal_analysis(K, M, 10).modes
    free = structure.dofmap.free
    for orthonormal in (K, None):
        reduced = dj.reduction.reduce(dj.reduction.concatenate_basis([modes], orthonormal=orthonormal), structure,
                                      keep="all")
        assert (reduced._stiffness is None) == (orthonormal is K) and reduced._rows.shape == (0, 10)
        for values in (None, {"pull.x": -0.5, "pull.z": 0.4}):
            f = np.asarray(structure.load(values))
            u = np.zeros(structure.dofmap.n_nodes * 3)
            u[free] = phi @ ((phi.T @ f) / omega2)
            result = dj.analysis.static_analysis(reduced, values)
            assert worst(np.asarray(result.displacement).reshape(-1), u) < 1e-10


# ------------------------------------------------------------------------------------------------- the static
@pytest.mark.parametrize("drive", [(1.0, 2.0, 0.0), None])
def test_a_complete_basis_is_the_full_model(drive):
    """The identity on the free dofs and the static modes (then dependent, dropped): the static with friction, with
    and without a drive (steady sliding; pairs stuck and sliding), equals that of the full model at the kept nodes
    (every node), measured 3.6e-13 with the drive and 8.2e-12 without (the tangential forces), tolerance 1e-10:
    displacements, contact forces, gaps, pressures, tractions, slips, energy, statuses."""
    mesh, structure = two_blocks(drive=drive)
    reduced = reduction(structure, keep="all", complete=True)
    assert reduced.n_dofs == structure.dofmap.n_free == 192
    full = dj.analysis.static_analysis(structure, tol=TOL)
    result = dj.analysis.static_analysis(reduced, tol=TOL)
    differences = against_full(reduced, full, result)
    assert max(differences.values()) < 1e-10, differences
    statuses = np.bincount(np.asarray(result.contact.status), minlength=3)
    assert statuses[2] > 0 and (drive is not None or statuses[1] > 0), statuses
    assert result.reactions is None and result.displacement.shape == (mesh.n_nodes, 3)


def test_a_complete_basis_on_a_rigid_belt_moved_by_its_values():
    """A block on a rigid belt (its translation in the law of the pairs, live): the complete basis equals the full model
    (measured 1.4e-14, tolerance 1e-10) at the declared belt and at a belt raised by 2e-4 and turned (its point and
    its drive given)."""
    mesh, structure = on_rigid()
    reduced = reduction(structure, keep="all", complete=True)
    for values in (None, {"belt.point": jnp.array([0.0, 0.0, 2e-4]), "touch.drive": jnp.array([0.0, 3.0, 0.0])}):
        full = dj.analysis.static_analysis(structure, values, tol=TOL)
        result = dj.analysis.static_analysis(reduced, values, tol=TOL)
        differences = against_full(reduced, full, result)
        assert max(differences.values()) < 1e-10, differences


def test_a_body_whose_every_dof_is_imposed():
    """The upper block held on every node and pushed down by 1e-3 (a body of no free dof, no basis: its pairs move by
    the lifting alone, G L v): the reduced model of the lower block alone, complete, equals the full model (measured
    1.1e-11, tolerance 1e-10)."""
    lower = box(4, 3, 2, 1.2, 0.8, 0.3, origin=(-0.1, -0.1, -0.3))
    upper = box(3, 2, 2, 1.0, 0.6, 0.4)
    mesh = stack(lower, upper)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("punch", nodes=np.arange(lower.n_nodes, mesh.n_nodes), x=0.0, y=2e-4, z=-1e-3)
    setup.contact("touch", slave="upper_z0", master="lower_z1", friction=0.3)
    structure = setup.build()
    reduced = reduction(structure, keep="all", complete=True)
    assert reduced.n_dofs == structure.dofmap.n_free == 120
    full = dj.analysis.static_analysis(structure, tol=TOL)
    differences = against_full(reduced, full, dj.analysis.static_analysis(reduced, tol=TOL))
    assert max(differences.values()) < 1e-10, differences


@pytest.mark.parametrize("orthonormal", ["K", "M", None])
def test_a_few_modes_with_the_static_modes_and_the_liftings_are_exact_in_statics(orthonormal):
    """Three modes, the static modes of the contact and of the loads, the imposed displacements by their liftings,
    orthonormalized in K (K_r = I), in M or not at all (K_r dense: the shifted equation): the static equals the full
    one (measured 5.0e-12 at most, along the path, in each of the three; tolerance 1e-10) at the kept nodes (the
    support of the contact, the nodes of the force and of the pressure, and keep=), at the declared values and at
    others (a deeper press, a turned pull, another pressure and gravity), and along a load path whose friction carries
    its history (four increments of the press)."""
    mesh, structure = two_blocks(drive=None, loads=True)
    reduced = reduction(structure, 3, keep="upper_z1", orthonormal=orthonormal)
    assert reduced.n_dofs == 3 + 3 * 12 + 10 and (reduced._stiffness is None) == (orthonormal == "K")
    expected = np.unique(np.concatenate([structure.mesh.node_sets[name] for name in
                                         ("upper_z0", "lower_z1", "upper_x1", "lower_y0", "upper_z1")]))
    np.testing.assert_array_equal(reduced.nodes, expected)
    for values in (None, {"press.z": -1.5e-3, "pull.y": -0.03, "rain.p": 0.05, "weight.z": 0.02}):
        full = dj.analysis.static_analysis(structure, values, tol=TOL)
        differences = against_full(reduced, full, dj.analysis.static_analysis(reduced, values, tol=TOL))
        assert max(differences.values()) < 1e-10, differences
    path = {"press.z": -1e-3 * jnp.linspace(0.25, 1.0, 4), "pull.x": jnp.array([0.0, 0.05, 0.1, -0.05])}
    full = dj.analysis.static_analysis(structure, None, path, tol=TOL)
    result = dj.analysis.static_analysis(reduced, None, path, tol=TOL)
    differences = against_full(reduced, full, result)
    assert max(differences.values()) < 1e-10, differences
    assert result.displacement.shape == (4, reduced.nodes.size, 3) and result.path.keys() == path.keys()
    assert np.asarray(result.state.coordinates).shape == (4, reduced.n_dofs)


@pytest.mark.parametrize("orthonormal", ["K", "M"])
def test_the_derivatives_and_batches_in_the_friction_and_the_gap(orthonormal):
    """The tangential force of the contact on the upper block, as a function of the friction and of a gap (a number
    added to the field), the basis orthonormal in K (K_r = I) or in M (K_r dense): ``jax.grad`` equals that of the
    full model (measured 1.0e-11 in K, 3.1e-12 in M; tolerance 1e-8) and central differences (measured 4.4e-7 and
    9.2e-9; tolerance 1e-6), ``jax.jacfwd`` equals ``jax.grad`` (measured 2.7e-11; tolerance 1e-9), the second
    derivative in mu that of the full model (measured 2.1e-12; tolerance 1e-6), and ``jax.vmap`` over three frictions
    and gaps equals the loop (measured 5.2e-13; tolerance 1e-10: the batched LU of the Woodbury steps rounds
    otherwise), under ``jax.jit`` with the reduced model an argument."""
    mesh, structure = two_blocks(drive=None)
    reduced = reduction(structure, 6, orthonormal=orthonormal)
    field = np.linspace(0.0, 2e-4, mesh.n_nodes)
    slaves = structure.contact_nodes

    def pull(model, mu, shift):
        result = dj.analysis.static_analysis(model, {"touch.friction": mu, "touch.gap": field + shift}, tol=TOL)
        nodes = np.arange(mesh.n_nodes) if isinstance(model, dj.model.Structure) else model.nodes
        at = np.searchsorted(nodes, slaves)
        return jnp.sum(result.contact.force[at, 0]) + 2.0 * jnp.sum(result.contact.force[at, 1])

    mu, shift = 0.3, 5e-5
    grad = jax.grad(pull, argnums=(1, 2))(reduced, mu, shift)
    reference = jax.grad(pull, argnums=(1, 2))(structure, mu, shift)
    for g, r in zip(grad, reference):
        assert abs(float(g / r) - 1.0) < 1e-8, (grad, reference)
    differences = ((pull(reduced, mu + 1e-6, shift) - pull(reduced, mu - 1e-6, shift)) / 2e-6,
                   (pull(reduced, mu, shift + 1e-9) - pull(reduced, mu, shift - 1e-9)) / 2e-9)
    for g, d in zip(grad, differences):
        assert abs(float(g / d) - 1.0) < 1e-6, (grad, differences)
    forward = jax.jacfwd(pull, argnums=(1, 2))(reduced, mu, shift)
    np.testing.assert_allclose(np.asarray(forward), np.asarray(grad), rtol=1e-9)
    second = jax.jacfwd(jax.grad(pull, argnums=1), argnums=1)(reduced, mu, shift)
    second_full = jax.jacfwd(jax.grad(pull, argnums=1), argnums=1)(structure, mu, shift)
    assert abs(float(second / second_full) - 1.0) < 1e-6, (second, second_full)
    mus, shifts = jnp.array([0.1, 0.3, 0.5]), jnp.array([0.0, 5e-5, 1e-4])
    batch = jax.jit(jax.vmap(pull, in_axes=(None, 0, 0)))(reduced, mus, shifts)
    loop = [float(pull(reduced, m, s)) for m, s in zip(mus, shifts)]
    np.testing.assert_allclose(np.asarray(batch), loop, rtol=1e-10)


def test_the_static_basis_and_the_reduced_model_are_pytrees():
    """`StaticBasis` and `ReducedModel` pass ``jax.jit`` (the identity: the same arrays, the same static parts),
    ``jax.vmap`` (two static bases stacked: their sums, and the repr of a basis mapped, its leaf then [n] per case;
    the static of a reduced model with its frictions batched), ``jax.eval_shape`` (their shapes) and ``repr`` (exact
    strings); pickled and loaded back, the reduced model gives
    the same static exactly, the basis kept on disk with it."""
    mesh, structure = two_blocks()
    static = dj.reduction.static_basis(structure, ["touch", "loads"])
    back = jax.jit(lambda s: s)(static)
    assert back.sources == static.sources and np.array_equal(np.asarray(back), np.asarray(static))
    stacked = jax.tree.map(lambda x: jnp.stack([x, 2.0 * x]), static)
    sums = jax.vmap(lambda s: jnp.sum(s.vectors))(stacked)
    np.testing.assert_allclose(np.asarray(sums), np.array([1.0, 2.0]) * np.asarray(static).sum(), rtol=1e-12)
    said = []
    jax.vmap(lambda s: said.append(repr(s)) or jnp.sum(s.vectors), in_axes=1)(static)
    assert said[0].startswith("StaticBasis(44 columns, vectors [192]: 36 of the contact 'touch', 8 load values)"), said
    shape = jax.eval_shape(lambda s: s, static)
    assert shape.shape == (192, 44) and shape.sources == static.sources
    assert repr(shape) == repr(static) == "StaticBasis(44 columns on 192 free dofs: 36 of the contact 'touch', " \
                                          "8 load values)"
    reduced = reduction(structure, 4)
    assert repr(reduced) == "ReducedModel(48 dofs, K_r I: 36 rows of pairs, 8 load values; 38 kept nodes)"
    again = jax.jit(lambda r: r)(reduced)
    assert again._host is reduced._host and repr(again) == repr(reduced)
    assert repr(jax.eval_shape(lambda r: r, reduced)) == repr(reduced)
    shapes = jax.eval_shape(lambda r: dj.analysis.static_analysis(r).displacement, reduced)
    assert shapes.shape == (38, 3)
    batch = jax.vmap(lambda mu: dj.analysis.static_analysis(reduced, {"touch.friction": mu}).displacement)(
        jnp.array([0.2, 0.3]))
    np.testing.assert_allclose(np.asarray(batch[1]), np.asarray(dj.analysis.static_analysis(reduced).displacement),
                               rtol=1e-12, atol=1e-18)
    loaded = pickle.loads(pickle.dumps(reduced))
    np.testing.assert_array_equal(np.asarray(dj.analysis.static_analysis(loaded).displacement),
                                  np.asarray(dj.analysis.static_analysis(reduced).displacement))
    assert repr(loaded) == repr(reduced)


def compiled(caplog, call) -> list:
    """The programs that XLA compiles while ``call()`` runs (the messages "Compiling" of ``jax.log_compiles``)."""
    caplog.clear()
    with jax.log_compiles(True), caplog.at_level(logging.WARNING, logger="jax"):
        jax.block_until_ready(call())
    return [r.getMessage().split(" with ")[0] for r in caplog.records if "Compiling" in r.getMessage()]


def test_a_second_call_compiles_nothing_again(caplog):
    """The analyses of a reduced model called again outside ``jax.jit``, at other values of the same shapes, run the
    program of their first call (task RB2, the trap ``statique-reduite-recompile``; decision
    ``docs/decisions/2026-12-15-reduced-static-jit.md``): under ``jax.log_compiles`` no message "Compiling" (measured:
    none) for the static of one increment (the press and the friction changed), of a load path of 4 increments, of a
    path from a static of the reduced model and of a path of the clamped beam reduced to 4 modes (no contact), for a
    transient (generalized-alpha, 2 steps) and for `linearize` about another static. On main df18a25 each of these
    statics compiled again (measured: the ``scan`` of a path, 1 program; one increment, 3 programs: the
    ``while_loop`` and the two ``cond`` of its Newton steps); the transient and `linearize` did not. On one socket, the
    pressed block of `helpers.pressed_block` reduced to 26 coordinates (load 117 to 121 on 40 CPUs): the calls after
    the first, median 2.8 ms for the path instead of 7.4 s on main, 1.8 ms for one increment instead of 7.7 s
    (decision). The path gives the same bits
    outside and under a ``jax.jit`` that takes the reduced model and the path as arguments (closed in the function,
    they would be constants of its program, which XLA folds: other roundings)."""
    from helpers import clamped_beam, pressed_block

    block = reduction(pressed_block(friction=0.3, rho=1000.0)[1], 6)
    beam = reduction(clamped_beam()[1], 4)
    assert block.n_dofs == 26
    ramp = jnp.linspace(0.25, 1.0, 4)
    t = jnp.linspace(0.0, 2e-4, 3)
    first = dj.analysis.static_analysis(block, None, {"press.y": -0.5e-3 * ramp})
    statics = {scale: dj.analysis.static_analysis(block, {"press.y": -1e-3 * scale}) for scale in (1.0, 1.2, 0.8)}

    def calls(scale):
        return {"one increment": lambda: dj.analysis.static_analysis(
                    block, {"press.y": -1e-3 * scale, "touch.friction": 0.3 * scale}).displacement,
                "a path": lambda: dj.analysis.static_analysis(block, None, {"press.y": -1e-3 * scale * ramp}).contact,
                "from a static": lambda: dj.analysis.static_analysis(
                    block, None, {"press.y": -1e-3 * scale * ramp}, first).state,
                "linear": lambda: dj.analysis.static_analysis(beam, None, {"tip.z": -1e3 * scale * ramp}).displacement,
                "transient": lambda: dj.analysis.transient_analysis(
                    block, None, {"time": t, "press.y": -1e-3 * scale * t / t[-1]}).displacement,
                "linearize": lambda: dj.analysis.linearize(block, statics[scale]).stiffness}

    for name, call in calls(1.0).items():
        call()
        assert compiled(caplog, calls(1.2)[name]) == [], name
        assert compiled(caplog, calls(0.8)[name]) == [], name
    path = {"press.y": -1.2e-3 * ramp}
    outside = dj.analysis.static_analysis(block, None, path)
    inside = jax.jit(lambda model, p: dj.analysis.static_analysis(model, None, p))(block, path)
    for a, b in zip(jax.tree.leaves(outside), jax.tree.leaves(inside)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ------------------------------------------------------------------------------------------------ the refusals
def test_the_refusals():
    """What a reduced model refuses, with the way out: a value of K, M or C (reduce again), a load value that is a
    field, a contact in large sliding or of the Lagrange multipliers, its static as the start of a transient analysis of
    the structure, the solvers of a structure, a body that its displacements do not hold, a material without density, a
    basis that is not [n_free, m], values or keep= with a matrix, a basis or values under a trace; a Newton that runs
    out of steps raises its message. What ``static_basis`` and ``concatenate_basis`` refuse: an unknown name in
    ``what``, a name twice, the contacts out of their order, ``"loads"`` before a contact, a backend of the GPU, blocks
    of other rows, a block that is not [n, k], an ``orthonormal`` of another size. (Its transient:
    `tests/test_reduced_transient.py`.)"""
    mesh, structure = two_blocks()
    B, _ = chain(structure, 4)
    reduced = dj.reduction.reduce(B, structure)
    with raises(ValueError, "'upper.E' is a value of the material 'upper', which enters K, M or C: frozen in the "
                            "reduced model, reduced with it; reduce again at that value, dj.reduction.reduce(basis, "
                            "structure, values)"):
        dj.analysis.static_analysis(reduced, {"upper.E": 600.0})
    with raises(ValueError, "'lower.damping_mass' is a value of the material 'lower'"):
        dj.analysis.static_analysis(reduced, {"lower.damping_mass": 1.0})
    with raises(ValueError, "the load value 'press.z' of a reduced model is a number"):
        dj.analysis.static_analysis(reduced, {"press.z": jnp.full(mesh.n_nodes, -1e-3)})
    with raises(ValueError, "reduce: the load value 'press.z' is a field"):
        dj.reduction.reduce(B, structure, {"press.z": jnp.full(mesh.n_nodes, -1e-3)})
    with raises(ValueError, "static_basis: the load value 'press.z' is a field"):
        dj.reduction.static_basis(structure, "loads", {"press.z": jnp.full(mesh.n_nodes, -1e-3)})
    with raises(ValueError, "a reduced model is solved densely in JAX: preconditioner and backend have no use"):
        dj.analysis.static_analysis(reduced, preconditioner="jacobi")
    with raises(ValueError, "transient_analysis: this StaticResult is that of a reduced model"):
        dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 1e-3, 3)},
                                       dj.analysis.static_analysis(reduced))
    with raises(Exception, "static_analysis (a reduced model): no equilibrium within max_steps=1 Newton steps"):
        loose = two_blocks(drive=None)[1]
        dj.analysis.static_analysis(dj.reduction.reduce(chain(loose, 4)[0], loose), max_steps=1)
    with raises(ValueError, "reduce: the basis of a structure is [n_free, m], one column per vector on its 192 free "
                            "dofs (those of structure.stiffness()), got [191, 48]"):
        dj.reduction.reduce(B[1:], structure)
    with raises(ValueError, "reduce: values and keep reduce a structure"):
        dj.reduction.reduce(B, structure.stiffness(), keep="all")
    with raises(ValueError, "reduce: the reduced model of a structure is built on the host from a concrete basis"):
        jax.jit(lambda b: dj.reduction.reduce(b, structure).n_dofs)(B)
    with raises(ValueError, "reduce: the reduced model of a structure is built on the host from a concrete basis and "
                            "concrete values: call it outside jax.jit"):
        jax.vmap(lambda E: dj.reduction.reduce(B, structure, {"upper.E": E}).n_dofs)(jnp.array([600.0, 700.0]))
    with raises(ValueError, "static_basis: 'loads' comes last in what (the columns follow its order: the contacts, "
                            "then the loads), got ['loads', 'touch']"):
        dj.reduction.static_basis(structure, ["loads", "touch"])
    with raises(ValueError, "static_basis: ['rub'] in what are neither contacts of the structure ['touch'] nor "
                            "'loads'"):
        dj.reduction.static_basis(structure, ["rub", "loads"])
    with raises(ValueError, "static_basis: what names a contact or 'loads' twice: ['loads', 'loads']"):
        dj.reduction.static_basis(structure, ["loads", "loads"])
    with raises(ValueError, "static_basis: what is a list of the names of contacts ['touch'] and 'loads'"):
        dj.reduction.static_basis(structure, [])
    with raises(TypeError, "static_basis: takes a Structure (setup.build()), got SparseMatrix"):
        dj.reduction.static_basis(structure.stiffness(), "loads")
    if "cudss" in dj.linalg.backend_names():
        with raises(ValueError, "static_basis: backend='cudss' is a backend of the GPU, but the static modes are "
                                "computed on the host"):
            dj.reduction.static_basis(structure, "touch", backend="cudss")
    with raises(ValueError, "concatenate_basis: the blocks are on the same dofs, got 192 rows for the block 0 and 191 "
                            "for the block 1"):
        dj.reduction.concatenate_basis([B, B[1:]], orthonormal=None)
    with raises(ValueError, "concatenate_basis: the block 0 is a real [n, k] array (one column per vector), got "
                            "float64 [192]"):
        dj.reduction.concatenate_basis([B[:, 0]], orthonormal=None)
    with raises(ValueError, "concatenate_basis: orthonormal is a matrix [n, n] on the dofs of the blocks (192)"):
        dj.reduction.concatenate_basis([B], orthonormal=np.eye(3))
    with raises(TypeError, "concatenate_basis: blocks is a list of [n, k] arrays or StaticBasis"):
        dj.reduction.concatenate_basis(B, orthonormal=None)
    for keyword, text in ((dict(sliding="large"), "(sliding='large'): a reduced model takes the contacts whose"),
                          (dict(method="lagrange"), "is of method 'lagrange': the Lagrange multipliers of a reduced "
                                                    "model are deferred")):
        setup = dj.model.Setup(mesh)
        setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
        setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
        setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
        setup.contact("touch", slave="upper_z0", master="lower_z1", **keyword)
        other = setup.build()
        with raises(ValueError, f"static_basis: the contact 'touch' {text}"):
            dj.reduction.static_basis(other, ["touch"])
        with raises(ValueError, f"reduce: the contact 'touch' {text}"):
            dj.reduction.reduce(B, other)
        dj.reduction.static_basis(other, "loads")                     # the loads alone: the contact not named
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.contact("touch", slave="upper_z0", master="lower_z1")
    with raises(ValueError, "static_basis: a body of"):
        dj.reduction.static_basis(setup.build(), "touch")
    with raises(ValueError, "reduce: a body of"):
        dj.reduction.reduce(B, setup.build())
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1000.0, nu=0.3)
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.contact("touch", slave="upper_z0", master="lower_z1")
    with raises(ValueError, "reduce: the materials ['steel'] have no rho"):
        dj.reduction.reduce(B, setup.build())


# ----------------------------------------------------------------------------------------------- the pin-disc
@pytest.mark.slow
def test_the_pairs_of_the_pin_disc_sit_on_the_nodes_of_the_track():
    """The node-to-facet contact of the pin-disc of the thesis (``HYTWIN_PINDISC``: the deck, ``model_info.npz``,
    ``full/pn.npz``): the 441 nodes of the pad face (CONTACTNODE) on the 400 quad4 facets of the disc track (the 441
    contact_disc nodes). Each pad node projects on a node of the track, at the corner of up to four facets: one shape
    function exactly 1 and the others exactly 0, so that its row of G is that node whatever the facet chosen, and the
    normals of the facets around that node are equal (a flat track: exactly) and (0, 0, 1): the projection has no
    ambiguity and no jump. That node is the disc node of its pair in the thesis (pn), for the 441."""
    import scipy.sparse as sp
    from dyna_jax.model._regions import regions_of
    root = os.environ.get("HYTWIN_PINDISC")
    needed = ("ansys/model.cdb", "model_info.npz", "full/pn.npz")
    if not root or not all((Path(root) / name).is_file() for name in needed):
        pytest.skip(f"real data absent: set HYTWIN_PINDISC to the folder holding {', '.join(needed)}")
    root = Path(root)
    deck = dj.exchange.read_deck(root / "ansys" / "model.cdb", units="m")
    info = np.load(root / "model_info.npz")
    mesh = dj.model.Mesh.from_deck(deck).with_sets(node_sets={"TRACK": info["contact_disc"]})
    tree = dj.model.ProductTree.from_deck(deck)
    setup = dj.model.Setup(mesh, tree)
    setup.material("all", E=1e9, nu=0.3)
    setup.contact("rub", slave="CONTACTNODE", master="TRACK", friction=0.4)
    structure = setup.build()
    pairs = structure.topology.contacts[0]
    N = np.asarray(pairs.N)
    assert N.shape == (441, 4)
    assert ((N == 1.0).sum(axis=1) == 1).all() and ((N == 0.0).sum(axis=1) == 3).all()
    master = pairs.master[np.arange(441), np.argmax(N, axis=1)]
    _, facets, _ = _contact._facet_surface(mesh.cells, regions_of(mesh, tree).facets("TRACK"), "rub", "master")
    assert facets.shape == (400, 4)
    x = mesh.nodes[facets]
    normals = np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    around = [np.flatnonzero((facets == node).any(axis=1)) for node in master]
    assert max(len(a) for a in around) == 4 and sum(len(a) == 4 for a in around) == 361
    assert max(np.abs(normals[a] - normals[a[0]]).max() for a in around) == 0.0
    np.testing.assert_allclose(np.asarray(structure.contact_geometry[0].normal), np.tile([0.0, 0.0, 1.0], (441, 1)),
                               rtol=0, atol=1e-15)
    G = _contact._relative_rows(structure).tocsr()
    G.eliminate_zeros()
    assert (np.diff(G.indptr) == 2).all()
    pn = sp.load_npz(root / "full" / "pn.npz").tocoo()
    pin = dict(zip((pn.col[pn.data < 0] // 3).tolist(), pn.row[pn.data < 0].tolist()))
    disc = dict(zip(pn.row[pn.data > 0].tolist(), (pn.col[pn.data > 0] // 3).tolist()))
    np.testing.assert_array_equal(master, [disc[pin[int(s)]] for s in pairs.slave])
