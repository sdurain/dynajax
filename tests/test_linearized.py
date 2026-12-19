"""The equations of motion linearized about a static equilibrium, contact included (`analysis.linearize`, task T02.4;
decision ``docs/decisions/2026-12-03-linearized-system.md``): the prestressed tangent K_T, M_T and C_T on the free
dofs, its modes.

The references are independent of the library:

* the tangent written by hand in NumPy: K + sum k n n^T over the closed pairs (k = c E w / h, written by hand as in
  `test_contact_drive.py`), + k (I - n n^T) where they stick, + mu k s n^T where they slide under a drive;
* the bonded contact (methods ``"lagrange"`` and ``"augmented"``): the block whose bottom is held instead
  (``pressed_block(..., held=True)``), and the projection of NumPy on the kernel of the bonded rows
  (``scipy.linalg.null_space``; Petrov-Galerkin with the rows of the forces under a drive);
* the limit of the penalty as it grows (the bonded contact), central finite differences for the derivatives, the loop
  for ``jax.vmap``, the CPU for the GPU.
"""
import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import linearized as module
from dyna_jax.model import contact as model_contact
from helpers import POLYMER, pressed_block, reduction, stack

#: on the CPU (the factorization of the statics) also with DYNA_JAX_GPU=1 (conftest): the exact cases to round-off
pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU = POLYMER["E"], POLYMER["nu"]
RHO = 1e-3
STATUS = {name: k for k, name in enumerate(model_contact.STATUSES)}
#: the belt of `test_contact_drive.py::test_a_mode_coupling_instability_against_eig`
MU, SPEED = 0.2, 1e3


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def dense(matrix):
    return np.array(matrix.todense())


def relative(a, b) -> float:
    """max |a - b| / max |b|."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def static(structure, values=None):
    return dj.analysis.static_analysis(structure, values, tol=1e-12)


def by_hand(structure, nodes, k, rows) -> np.ndarray:
    """K dense of ``structure`` plus, per slave node of ``nodes``, its stiffness ``k`` times the block ``rows`` [d, d]
    (row: the force, column: the motion) on its own dofs: the tangent of a contact on a rigid plane, in NumPy."""
    tangent = dense(structure.stiffness())
    d = structure.dofmap.dofs_per_node
    for node, stiffness in zip(nodes, k):
        dofs = np.asarray(structure.dofmap.index[d * node + np.arange(d)])
        tangent[np.ix_(dofs, dofs)] += stiffness * rows
    return tangent


def floor_stiffness(mesh, nodes, cell, c=model_contact.PENALTY):
    """k = c E w / h of the slave nodes ``nodes`` of a row of square cells of size ``cell`` on a rigid plane: w the
    length of their facets (cell / 2 at both ends of the row), h = cell (the cell of the slave facet)."""
    x = mesh.nodes[nodes, 0]
    return c * E / cell * np.where(np.isin(x, (x.min(), x.max())), cell / 2, cell)


def free_rows(structure, nodes, components) -> np.ndarray:
    """The rows [len(nodes) * len(components), n_free] of the components ``components`` [d] vectors of the slave nodes
    ``nodes`` on a rigid plane (a row per node and per vector: the bonded rows of NumPy)."""
    d, n = structure.dofmap.dofs_per_node, structure.dofmap.n_free
    rows = []
    for node in nodes:
        dofs = np.asarray(structure.dofmap.index[d * node + np.arange(d)])
        for vector in components:
            row = np.zeros(n)
            row[dofs[dofs >= 0]] = np.asarray(vector)[dofs >= 0]
            rows.append(row)
    return np.array(rows)


def belt(method="penalty", damping=False, mu=MU):
    """``(mesh, structure)``: the square of 2 x 2 quad4 (1 x 1, plane strain, rho 1e-9) pressed by 1e-3 by its top (x
    held) onto the rigid belt y = 0 that moves at 1e3 along +x, its bottom the slave of "touch" (``method``, mu 0.2):
    the model of `test_contact_drive.py::test_a_mode_coupling_instability_against_eig`; with ``damping``, Rayleigh's
    "damp" (mass 1e3 /s, stiffness 1e-8 s)."""
    mesh = rectangle(2, 2, 1.0, 1.0)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=1e-9)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="belt", friction=mu, drive=(SPEED, 0.0), method=method)
    if damping:
        setup.damping(mass=1e3, stiffness=1e-8)
    return mesh, setup.build()


def solid_belt(method="penalty"):
    """``(mesh, structure)``: a hex8 block 1 x 0.6 x 0.4 of 2 x 2 x 1 cells (rho 1e-3) pressed by 1e-3 by its top (x
    and y held) onto the rigid belt z = 0 moving along (1, 2, 0), its bottom the slave of "touch" (``method``, mu
    0.3)."""
    mesh = box(2, 2, 1, 1.0, 0.6, 0.4)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=RHO)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("belt", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="belt", friction=0.3, drive=(1.0, 2.0, 0.0), method=method)
    return mesh, setup.build()


def state_form(K, M, C=None) -> np.ndarray:
    """The eigenvalues lambda of M x'' + C x' + K x = 0 by ``scipy.linalg.eig`` of its first-order form [[0, I], [-M^-1
    K, -M^-1 C]] (as in `test_contact_drive.py`: the pencil [[0, I], [-K, -C]], [[I, 0], [0, M]] of the small masses
    of the belt, rho 1e-9, is badly scaled, its eigenvalues within 1e-9 only)."""
    n = K.shape[0]
    C = np.zeros_like(K) if C is None else C
    return sla.eigvals(np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]]))


def matched(got, want) -> float:
    """The largest distance from each of ``want`` to the closest of ``got``, over max |want|."""
    got, want = np.asarray(got), np.asarray(want)
    return float(np.max(np.min(np.abs(got[:, None] - want[None, :]), axis=0)) / np.abs(want).max())


def largest(x) -> float:
    """The 16-norm of ``x`` >= 0 in NumPy (`module.NORM`): the scale of the spurious modes."""
    top = np.max(x)
    return float(top * np.sum((x / top) ** 16) ** (1 / 16))


def at_rest(structure):
    """A `StaticResult` of ``structure`` at rest built by hand (no analysis): zero displacement, the contact state of
    it, the state of the hooks at rest (the multipliers zero): the refusals of the plan come before any value."""
    n = structure.dofmap.n_nodes, structure.dofmap.dofs_per_node
    u = jnp.zeros(n)
    params = structure._merged({}, "test")[0]
    return dj.analysis.StaticResult(u, u, structure.contact_state(u), jnp.zeros((), int), {}, {},
                                    model_contact._rest_states(structure, params))


def closed(structure, status=STATUS["sliding"]):
    """`at_rest`, every pair of status ``status`` and closed for the trial of its law (its contact of method
    ``"lagrange"``, its normal multiplier k times 1 m: g - L / k < 0): the statuses of an equilibrium given by hand."""
    rest = at_rest(structure)
    params = structure._merged({}, "test")[0]
    d = structure.dofmap.dofs_per_node
    multipliers = tuple(model_contact._Multipliers(k * 1.0, None if p.friction is None else jnp.zeros((k.size, d)))
                        for p, k in zip(structure.topology.contacts, model_contact._stiffnesses(structure, params)))
    n_pairs = int(structure.contact_nodes.size)
    return rest._replace(contact=rest.contact._replace(status=jnp.full(n_pairs, status)),
                         state=model_contact._Lagrange(rest.state.pairs, multipliers))


# -------------------------------------------------------------------------------------------- without contact
def test_without_contact_the_matrices_of_the_structure():
    """Without a contact, `linearize` gives K, M and C of the structure bit for bit (a hex8 cantilever, its density
    and a Rayleigh damping; consistent and lumped): no geometric stiffness in small strains. ``values`` replace the
    density and the damping (M and C those of the structure at these values, bit for bit); ``free_dofs`` is the
    identity; ``symmetric`` True."""
    mesh = box(6, 2, 3, 0.6, 0.1, 0.15)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3, rho=7800.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    setup.damping(mass=2.0, stiffness=1e-5)
    structure = setup.build()
    start = static(structure)
    for lumped in (False, True):
        system = dj.analysis.linearize(structure, start, lumped=lumped)
        assert system.symmetric
        for got, want in ((system.stiffness, structure.stiffness()), (system.mass, structure.mass(lumped=lumped)),
                          (system.damping, structure.damping(lumped=lumped))):
            assert got.pattern is want.pattern
            np.testing.assert_array_equal(np.asarray(got.values), np.asarray(want.values))
    values = {"steel.rho": 7000.0, "damping.stiffness": 2e-5}
    system = dj.analysis.linearize(structure, start, values)
    np.testing.assert_array_equal(np.asarray(system.mass.values), np.asarray(structure.mass(values).values))
    np.testing.assert_array_equal(np.asarray(system.damping.values), np.asarray(structure.damping(values).values))
    assert system.values["steel.rho"] == 7000.0
    q = jnp.arange(structure.dofmap.n_free * 2.0).reshape(-1, 2)
    np.testing.assert_array_equal(np.asarray(system.free_dofs(q)), np.asarray(q))


# ---------------------------------------------------------------------------------------------- the penalty
def test_the_penalty_without_friction():
    """The block pressed on a rigid plane (quad4, plane strain, rho 1e-3), the penalty without friction, every pair
    closed: K_T = K + sum k n n^T over the bottom nodes (k = c E w / h by hand) within 1e-14 relative (measured 0);
    the prestressed modes, ``modal_analysis(K_T, M_T, 6)``, against ``scipy.linalg.eigh`` of the NumPy tangent within
    1e-10 (measured 5e-15)."""
    mesh, structure, bottom = pressed_block(rho=RHO)
    start = static(structure)
    assert (np.asarray(start.contact.status) == STATUS["sliding"]).all()      # closed, without friction
    system = dj.analysis.linearize(structure, start)
    assert system.symmetric
    k = floor_stiffness(mesh, bottom, 0.125)
    tangent = by_hand(structure, bottom, k, np.array([[0.0, 0.0], [0.0, 1.0]]))
    assert relative(dense(system.stiffness), tangent) < 1e-14
    M = dense(structure.mass())
    modes = dj.analysis.modal_analysis(system.stiffness, system.mass, 6)
    expected = sla.eigh(tangent, M, eigvals_only=True)[:6]
    assert relative(modes.eigenvalues, expected) < 1e-10


def test_the_penalty_stuck_and_a_pair_that_slid_without_a_drive():
    """With friction and no drive, a closed pair is stuck: K_T = K + sum k I (k n n^T + k (I - n n^T)) within 1e-14
    (measured 0), symmetric (1e-15, measured 1e-17); the same at mu 0.05, where 8 of the 9 pairs slide at the end of
    the static (on Coulomb's limit): small vibrations about an equilibrium do not slide, the pairs are linearized
    stuck."""
    for mu, sliding in ((0.5, 0), (0.05, 8)):
        mesh, structure, bottom = pressed_block(friction=mu, rho=RHO)
        start = static(structure)
        status = np.asarray(start.contact.status)
        assert (status != STATUS["open"]).all() and (status == STATUS["sliding"]).sum() == sliding
        system = dj.analysis.linearize(structure, start)
        assert system.symmetric
        tangent = by_hand(structure, bottom, floor_stiffness(mesh, bottom, 0.125), np.eye(2))
        assert relative(dense(system.stiffness), tangent) < 1e-14
        assert relative(dense(system.stiffness).T, dense(system.stiffness)) < 1e-15


def test_the_penalty_in_steady_sliding_under_a_drive():
    """The square on the belt of `test_contact_drive.py` (mu 0.2, V 1e3 along +x), every pair sliding: K_T = K + sum
    k n n^T + mu k s n^T (the tangent by hand of that test) within 1e-14 (measured 0), ``symmetric`` False; the
    eigenvalues of the first-order form of (K_T, M_T) equal those of the NumPy tangent within 1e-10 (measured 1.2e-15),
    one pair of them growing (sigma / omega 0.033, the mode coupling of that test)."""
    mesh, structure = belt()
    start = static(structure)
    assert (np.asarray(start.contact.status) == STATUS["sliding"]).all()
    system = dj.analysis.linearize(structure, start)
    assert not system.symmetric
    bottom = mesh.node_sets["y0"]
    tangent = by_hand(structure, bottom, floor_stiffness(mesh, bottom, 0.5), np.array([[0.0, MU], [0.0, 1.0]]))
    assert relative(dense(system.stiffness), tangent) < 1e-14
    M = dense(structure.mass())
    got, want = state_form(dense(system.stiffness), dense(system.mass)), state_form(tangent, M)
    assert matched(got, want) < 1e-10
    growing = want[want.real > 1e-6 * np.abs(want).max()]
    assert growing.size == 2
    assert abs(growing[0].real / abs(growing[0].imag) - 0.033) < 1e-3


# ------------------------------------------------------------------------------------------ the bonded contact
def test_lagrange_without_friction():
    """The block pressed on a rigid plane with ``method="lagrange"``, every pair closed (bonded along the normal): the
    6 lowest eigenvalues of (K_T, M_T) (``modal_analysis``) against those of the block whose bottom is held along y
    (``pressed_block(held=True)``) within 1e-10 (measured 7e-16); every physical eigenvalue (``scipy.linalg.eig`` of
    the dense K_T, M_T) against ``scipy.linalg.eigh`` of the projection of NumPy on ``null_space`` of the bonded rows
    within 1e-10 (measured 2.4e-15); the 9 spurious ones at s = 1e3 times the 16-norm of diag K / diag M (1.31 times its
    max here) within 1e-14 (measured 0), their
    vectors on the eliminated dofs alone (the other components 0, measured); ``free_dofs`` of the modes satisfies the
    bonds, |C u| < 1e-14 |u| (measured 0)."""
    _, structure, bottom = pressed_block(method="lagrange", rho=RHO)
    start = static(structure)
    assert (np.asarray(start.contact.status) == STATUS["sliding"]).all()
    system = dj.analysis.linearize(structure, start)
    assert system.symmetric
    _, held, _ = pressed_block(held=True, rho=RHO)
    reference = dj.analysis.modal_analysis(held.stiffness(), held.mass(), 6).eigenvalues
    modes = dj.analysis.modal_analysis(system.stiffness, system.mass, 6)
    assert relative(modes.eigenvalues, reference) < 1e-10

    K, M = dense(structure.stiffness()), dense(structure.mass())
    bonds = free_rows(structure, bottom, [(0.0, 1.0)])
    T = sla.null_space(bonds)
    physical = sla.eigh(T.T @ K @ T, T.T @ M @ T, eigvals_only=True)
    values, vectors = sla.eig(dense(system.stiffness), dense(system.mass))
    order = np.argsort(values.real)
    values, vectors = values[order], vectors[:, order]
    assert np.abs(values.imag).max() == 0.0
    assert relative(values.real[:physical.size], physical) < 1e-10
    s = module.SPURIOUS * largest(np.diag(K) / np.diag(M))
    spurious = values.real[physical.size:]
    assert spurious.size == bottom.size and np.abs(spurious / s - 1.0).max() < 1e-14
    eliminated = np.flatnonzero(np.abs(bonds).sum(axis=0))
    others = np.delete(vectors[:, physical.size:], eliminated, axis=0)
    assert np.abs(others).max() == 0.0
    u = np.asarray(system.free_dofs(np.real(vectors[:, :physical.size])))
    assert np.abs(bonds @ u).max() < 1e-14 * np.abs(u).max()
    np.testing.assert_array_equal(np.asarray(system.free_dofs(vectors[:, physical.size:])), 0.0)


@pytest.mark.filterwarnings("ignore:repeated eigenvalues")             # the symmetric block: modes of equal frequency
def test_lagrange_stuck():
    """The hex8 block pressed on a rigid plane, ``method="lagrange"``, mu 0.5 without a drive, every pair stuck (bonded
    in every direction): the 6 lowest eigenvalues against those of the block whose bottom is held in every direction
    (``pressed_block("hex8", friction=0.5, held=True)``) within 1e-10 (measured 1.8e-15), every physical one against the
    projection of NumPy on ``null_space`` of the bonded rows (1e-10, measured 3.3e-15); 60 spurious modes (3 per slave
    node)."""
    _, structure, bottom = pressed_block("hex8", friction=0.5, method="lagrange", rho=RHO)
    start = static(structure)
    assert (np.asarray(start.contact.status) == STATUS["stuck"]).all()
    system = dj.analysis.linearize(structure, start)
    _, held, _ = pressed_block("hex8", friction=0.5, held=True, rho=RHO)
    reference = dj.analysis.modal_analysis(held.stiffness(), held.mass(), 6).eigenvalues
    assert relative(dj.analysis.modal_analysis(system.stiffness, system.mass, 6).eigenvalues, reference) < 1e-10
    K, M = dense(structure.stiffness()), dense(structure.mass())
    T = sla.null_space(free_rows(structure, bottom, np.eye(3)))
    physical = sla.eigh(T.T @ K @ T, T.T @ M @ T, eigvals_only=True)
    values = np.sort(sla.eigvals(dense(system.stiffness), dense(system.mass)).real)
    assert values.size - physical.size == 3 * bottom.size
    assert relative(values[:physical.size], physical) < 1e-10


def test_lagrange_in_steady_sliding_under_a_drive():
    """The square on the belt with ``method="lagrange"`` and a Rayleigh damping, every pair sliding: bonded along the
    normal, the force of the bond along b = n + mu s; the eigenvalues of the first-order form of (K_T, C_T, M_T)
    against those of the Petrov-Galerkin projection of NumPy (T = null_space(C), W = null_space(B): W^T K T, W^T C T,
    W^T M T) within 1e-10 (measured 2.6e-15); the others the spurious ones, +-i sqrt(s) (undamped); M_T is not
    symmetric (the projected mass of the thesis)."""
    mesh, structure = belt("lagrange", damping=True)
    start = static(structure)
    assert (np.asarray(start.contact.status) == STATUS["sliding"]).all()
    system = dj.analysis.linearize(structure, start)
    assert not system.symmetric
    bottom = mesh.node_sets["y0"]
    K, M, C = (dense(m) for m in (structure.stiffness(), structure.mass(), structure.damping()))
    T = sla.null_space(free_rows(structure, bottom, [(0.0, 1.0)]))
    W = sla.null_space(free_rows(structure, bottom, [(MU, 1.0)]))
    want = state_form(W.T @ K @ T, W.T @ M @ T, W.T @ C @ T)
    got = state_form(*(dense(m) for m in (system.stiffness, system.mass, system.damping)))
    assert matched(got, want) < 1e-10
    s = module.SPURIOUS * largest(np.diag(K) / np.diag(M))
    rest = got[np.min(np.abs(got[:, None] - want[None, :]), axis=1) > 1e-6 * np.abs(want).max()]
    assert rest.size == 2 * bottom.size and np.abs(np.abs(rest) / np.sqrt(s) - 1.0).max() < 1e-12
    assert np.abs(rest.real).max() < 1e-12 * np.sqrt(s)
    assert np.abs(dense(system.mass) - dense(system.mass).T).max() > 0.01 * np.abs(M).max()


def test_the_penalty_tends_to_the_bonds():
    """The frequencies of the penalty without friction tend to those of Lagrange as the penalty grows (c 10, 100,
    1000): the largest relative gap of the 6 lowest 2.5e-2, 2.5e-3, 2.5e-4, falling as 1 / c (the slope of log gap
    against log c measured -0.998, between -1.1 and -0.9)."""
    _, lagrange, _ = pressed_block(method="lagrange", rho=RHO)
    bonded = dj.analysis.linearize(lagrange, static(lagrange))
    target = np.asarray(dj.analysis.modal_analysis(bonded.stiffness, bonded.mass, 6).frequencies)
    _, structure, _ = pressed_block(rho=RHO)
    penalties = np.array([10.0, 100.0, 1000.0])
    gaps = []
    for c in penalties:
        system = dj.analysis.linearize(structure, static(structure, {"touch.penalty": c}))
        frequencies = np.asarray(dj.analysis.modal_analysis(system.stiffness, system.mass, 6).frequencies)
        gaps.append(np.max(np.abs(frequencies - target) / target))
    slope = np.polyfit(np.log(penalties), np.log(gaps), 1)[0]
    assert -1.1 < slope < -0.9


def test_the_augmented_lagrangian_is_linearized_as_lagrange():
    """The augmented Lagrangian, at the same statuses as Lagrange: K_T and M_T equal those of Lagrange within 1e-12
    (measured: the stuck block 0, the belt 0): its equilibrium converged its multipliers."""
    for build in (lambda method: pressed_block(friction=0.5, method=method, rho=RHO)[1],
                  lambda method: belt(method)[1]):
        systems = []
        for method in ("lagrange", "augmented"):
            structure = build(method)
            start = static(structure)
            systems.append((np.asarray(start.contact.status), dj.analysis.linearize(structure, start)))
        (status, lagrange), (again, augmented) = systems
        np.testing.assert_array_equal(status, again)
        assert relative(augmented.stiffness.values, lagrange.stiffness.values) < 1e-12
        assert relative(augmented.mass.values, lagrange.mass.values) < 1e-12


def test_linear_relations_off_the_contact():
    """With a linear relation off the contact (the x of two nodes of the left side equal to that of the node between
    them, `Setup.constraint`), the matrices are on the independent dofs: with the penalty, K_T = T^T K T + sum k n n^T
    (``structure.stiffness()`` plus the springs by hand) within 1e-14 (measured 0); with Lagrange, the physical
    eigenvalues against the projection of NumPy on ``null_space`` of the bonded rows of T^T K T, T^T M T within 1e-10
    (measured 2.4e-15). A relation whose slave is a node of a pair is refused."""
    mesh = rectangle(8, 4, 1.0, 0.5)
    left = mesh.node_sets["x0"]
    side = left[np.argsort(mesh.nodes[left, 1])][1:4]                  # y 0.125, 0.25, 0.375

    def block(method, slave=side[[0, 2]], master=side[1]):
        setup = dj.model.Setup(mesh)
        setup.material("polymer", E=E, nu=NU, rho=RHO)
        setup.elements("bodies", formulation="plane_strain")
        setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
        setup.contact("touch", slave="y0", master="floor", method=method)
        setup.constraint("tie", [(slave, "x", 1.0), ([master], "x", -1.0)])
        return setup.build()

    bottom = mesh.node_sets["y0"]
    structure = block("penalty")
    assert structure.dofmap._relations is not None
    system = dj.analysis.linearize(structure, static(structure))
    tangent = by_hand(structure, bottom, floor_stiffness(mesh, bottom, 0.125), np.array([[0.0, 0.0], [0.0, 1.0]]))
    assert relative(dense(system.stiffness), tangent) < 1e-14
    structure = block("lagrange")
    system = dj.analysis.linearize(structure, static(structure))
    K, M = dense(structure.stiffness()), dense(structure.mass())
    T = sla.null_space(free_rows(structure, bottom, [(0.0, 1.0)]))
    physical = sla.eigh(T.T @ K @ T, T.T @ M @ T, eigvals_only=True)
    values = np.sort(sla.eigvals(dense(system.stiffness), dense(system.mass)).real)
    assert relative(values[:physical.size], physical) < 1e-10
    corner = bottom[np.argmin(mesh.nodes[bottom, 0])]
    tied = block("lagrange", slave=[corner], master=side[0])
    with raises(ValueError, f"linearize: the node {corner} of a pair of the contact 'touch' has a dof that a linear "
                            "relation determines"):
        dj.analysis.linearize(tied, at_rest(tied))


# -------------------------------------------------------------------------------------------- the derivatives
@pytest.mark.parametrize("method", ["penalty", "lagrange"])
def test_the_derivatives_against_finite_differences(method):
    """The values of K_T and M_T through ``static_analysis`` and `linearize` (the hex8 block on the belt moving along
    (1, 2, 0), mu 0.3, every pair sliding): their forward derivatives (``jax.jvp``) in ``"polymer.E"``,
    ``"touch.friction"``, ``"touch.penalty"`` (method ``"penalty"``), ``"touch.drive"`` (across the drive) and the
    normal of the belt, against central differences (relative step 1e-6) within 1e-8 of the largest derivative
    (measured 8e-11 at most with the penalty, 6e-10 with Lagrange); ``jax.grad`` of a scalar of them equal to the
    forward derivatives (1e-12); in the coordinates (``Structure.with_nodes``, a random direction, step 1e-6 of the
    cell), within 1e-8 (measured 4e-11 and 8e-10: the scale of the spurious modes is smooth where dofs tie)."""
    mesh, structure = solid_belt(method)
    base = {"polymer.E": jnp.asarray(E), "touch.friction": jnp.asarray(0.3),
            "touch.drive": jnp.array([1.0, 2.0, 0.0]), "belt.normal": jnp.array([0.0, 0.0, 1.0])}
    directions = {"polymer.E": 1.0, "touch.friction": 1.0, "touch.drive": jnp.array([-2.0, 1.0, 0.0]),
                  "belt.normal": jnp.array([1.0, -0.5, 0.0])}
    if method == "penalty":
        base["touch.penalty"], directions["touch.penalty"] = jnp.asarray(10.0), 1.0

    def matrices(values):
        start = static(structure, values)
        assert (np.asarray(start.contact.status) == STATUS["sliding"]).all()
        system = dj.analysis.linearize(structure, start)
        return jnp.concatenate([system.stiffness.values, 1e9 * system.mass.values])

    weights = jnp.asarray(np.random.default_rng(0).standard_normal(matrices(base).size))
    gradient = jax.grad(lambda values: weights @ matrices(values))(base)
    for key, direction in directions.items():
        direction = jnp.asarray(direction, float)
        tangent = {k: direction if k == key else jnp.zeros_like(v) for k, v in base.items()}
        _, forward = jax.jvp(matrices, (base,), (tangent,))
        h = 1e-6 * float(jnp.max(jnp.abs(base[key])))
        plus, minus = ({**base, key: base[key] + sign * h * direction} for sign in (1.0, -1.0))
        differences = (matrices(plus) - matrices(minus)) / (2.0 * h)
        assert relative(forward, differences) < 1e-8, key
        assert abs(float(jnp.sum(gradient[key] * direction)) / float(weights @ forward) - 1.0) < 1e-12, key

    nodes = jnp.asarray(mesh.nodes)
    shift = 0.01 * jnp.asarray(np.random.default_rng(1).standard_normal(nodes.shape))

    def moved(x):
        shaped = structure.with_nodes(x)
        system = dj.analysis.linearize(shaped, static(shaped))
        return jnp.concatenate([system.stiffness.values, 1e9 * system.mass.values])

    _, forward = jax.jvp(moved, (nodes,), (shift,))
    h = 1e-4
    assert relative(forward, (moved(nodes + h * shift) - moved(nodes - h * shift)) / (2.0 * h)) < 1e-8


def test_the_derivative_of_the_first_prestressed_frequency():
    """The first prestressed frequency of the block pressed on the rigid plane (the penalty without friction), through
    ``static_analysis``, `linearize` and ``modal_analysis``: ``jax.grad`` in E against central differences (step 1e-3)
    within 1e-6 (measured 2e-10)."""
    _, structure, _ = pressed_block(rho=RHO)

    def first(E):
        system = dj.analysis.linearize(structure, static(structure, {"polymer.E": E}))
        return dj.analysis.modal_analysis(system.stiffness, system.mass, 2).frequencies[0]

    h = 1e-3
    differences = (first(E + h) - first(E - h)) / (2.0 * h)
    assert abs(float(jax.grad(first)(E)) / float(differences) - 1.0) < 1e-6


def test_vmap_jit_and_no_compilation_again():
    """``jax.vmap`` of `linearize` over three penalties (through the static) equals the loop within 1e-14 (measured
    2e-16), ``jax.vmap(linearize, in_axes=(None, 0))`` over static results too; ``jax.jit`` of it equals the call; a new
    value compiles nothing again (the cache of the compiled values, ``_linearized._cache_size``)."""
    _, structure, _ = pressed_block(friction=0.5, method="lagrange", rho=RHO)

    def one(c):
        return dj.analysis.linearize(structure, static(structure, {"touch.penalty": c, "polymer.E": 900.0 + c}))

    penalties = jnp.array([1.0, 2.0, 4.0])
    batch = jax.vmap(one)(penalties)
    for i, c in enumerate(penalties):
        alone = one(c)
        for got, want in ((batch.stiffness, alone.stiffness), (batch.mass, alone.mass)):
            assert relative(got.values[i], want.values) < 1e-14
    statics = jax.vmap(lambda c: static(structure, {"touch.penalty": c, "polymer.E": 900.0 + c}))(penalties)
    mapped = jax.vmap(dj.analysis.linearize, in_axes=(None, 0))(structure, statics)
    np.testing.assert_array_equal(np.asarray(mapped.stiffness.values), np.asarray(batch.stiffness.values))
    q = jnp.ones((structure.dofmap.n_free, 2))
    shapes = jax.vmap(lambda system: system.free_dofs(q))(mapped)
    assert relative(shapes[1], one(penalties[1]).free_dofs(q)) < 1e-14
    start = static(structure)
    compiled = jax.jit(lambda start: dj.analysis.linearize(structure, start))(start)
    assert relative(compiled.stiffness.values, dj.analysis.linearize(structure, start).stiffness.values) < 1e-14
    size = module._linearized._cache_size()
    one(8.0)
    jax.vmap(one)(penalties * 3.0)
    dj.analysis.linearize(structure, start, {"polymer.rho": 2e-3})
    assert module._linearized._cache_size() == size


def test_the_values_the_path_and_the_lumped_mass():
    """``values``: the density scales M_T (2 rho, 2 M_T within 1e-15), K_T unchanged (bit for bit); a static result
    on a load path is linearized at its last increment (equal to the static at that load, 1e-12 measured 0); without
    mass (rho 0) K_T stays invertible (its spurious entries of a unit mass) and its derivative in E finite;
    ``lumped=True`` takes the lumped mass (M_T diagonal off the bonds)."""
    _, structure, _ = pressed_block(friction=0.5, method="lagrange", rho=RHO)
    start = static(structure)
    system = dj.analysis.linearize(structure, start)
    heavy = dj.analysis.linearize(structure, start, {"polymer.rho": 2 * RHO})
    np.testing.assert_array_equal(np.asarray(heavy.stiffness.values), np.asarray(system.stiffness.values))
    assert relative(heavy.mass.values, 2 * system.mass.values) < 1e-15
    assert heavy.values["polymer.rho"] == 2 * RHO
    path = dj.analysis.static_analysis(structure, None, {"press.y": jnp.array([-5e-4, -1e-3])}, tol=1e-12)
    last = dj.analysis.linearize(structure, path)
    assert relative(last.stiffness.values, system.stiffness.values) < 1e-12
    assert float(last.values["press.y"]) == -1e-3
    massless = dense(dj.analysis.linearize(structure, start, {"polymer.rho": 0.0}).stiffness)
    assert np.linalg.matrix_rank(massless) == massless.shape[0]                # the spurious entries of a unit mass
    slope = jax.grad(lambda E: dj.analysis.linearize(structure, static(structure, {"polymer.E": E}),
                                                     {"polymer.rho": 0.0}).stiffness.values.sum())(E)
    assert np.isfinite(float(slope))
    lumped = dense(dj.analysis.linearize(structure, start, lumped=True).mass)
    diagonal = dense(structure.mass(lumped=True))
    kept = np.diag(lumped) == np.diag(diagonal)
    assert kept.sum() > 0.5 * kept.size
    assert np.abs(lumped[np.ix_(kept, kept)] - np.diag(np.diag(diagonal)[kept])).max() == 0.0


# ------------------------------------------------------------------------------------------------ the refusals
def test_the_refusals():
    """Each refusal by its text: the static of a structure given with a reduced model (the other refusals of a reduced
    model: tests/test_cea.py), not a structure, not a static result, a result of ``jax.vmap``, a
    result of another structure, ``lumped`` not a bool, a value that changes the equilibrium, a density with a
    gravity, large sliding, quadratic facets; for the bonds (method ``"lagrange"``): a slave node of two bonded pairs,
    a slave node in the master facet of a bonded pair, a prescribed slave dof that its master moves (with friction),
    a slave node whose every dof is prescribed, a pivot below 0.1 times its row (at the run, a prescribed dof along
    the normal); a pair closed in the statuses of the start that its law finds open there (at the run)."""
    _, structure, _ = pressed_block(method="lagrange", rho=RHO)
    start = static(structure)
    reduced = reduction(pressed_block(rho=RHO)[1], 4)
    with raises(ValueError, "linearize: start is not a static result of a reduced model: linearize the reduced model "
                            "at static_analysis(reduced, values)"):
        dj.analysis.linearize(reduced, start)
    with raises(TypeError, "linearize: structure is a model.Structure (Setup.build), got dict"):
        dj.analysis.linearize({}, start)
    with raises(TypeError, "linearize: start is a StaticResult of static_analysis(structure, ...), got tuple"):
        dj.analysis.linearize(structure, tuple(start))
    statics = jax.vmap(lambda c: static(structure, {"touch.penalty": c}))(jnp.array([1.0, 2.0]))
    with raises(ValueError, "this StaticResult holds cases of a jax.vmap: map the linearization over them, "
                            "jax.vmap(linearize, in_axes=(None, 0))(structure, statics)"):
        dj.analysis.linearize(structure, statics)
    _, other, _ = pressed_block("hex8", method="lagrange", rho=RHO)
    with raises(ValueError, "linearize: start is not a static result of this structure"):
        dj.analysis.linearize(other, start)
    with raises(TypeError, "linearize: lumped is True or False, got 1"):
        dj.analysis.linearize(structure, start, lumped=1)
    with raises(ValueError, "linearize: the value 'polymer.E': it changes the equilibrium: give it to "
                            "static_analysis, then linearize its result"):
        dj.analysis.linearize(structure, start, {"polymer.E": 2000.0})

    mesh = rectangle(4, 2, 1.0, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=RHO)
    setup.elements("bodies", formulation="plane_strain")
    setup.gravity("weight", y=-9.81)
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor")
    heavy = setup.build()
    with raises(ValueError, "linearize: the value 'polymer.rho': it loads the gravity"):
        dj.analysis.linearize(heavy, static(heavy), {"polymer.rho": 2 * RHO})

    lower, upper = rectangle(5, 2, 1.4, 0.4, origin=(-0.2, -0.4)), rectangle(8, 3, 1.0, 0.5)

    def stacked(*contacts, held=None, sliding="small"):
        setup = dj.model.Setup(stack(lower, upper))
        setup.material("polymer", E=E, nu=NU, rho=RHO)
        setup.elements("bodies", formulation="plane_strain")
        setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
        if held is not None:
            setup.displacement("held", nodes=held[0], **held[1])
        for name, slave, master, keywords in contacts:
            setup.contact(name, slave=slave, master=master, sliding=sliding, **keywords)
        return setup.build()

    large = stacked(("touch", "upper_y0", "lower_y1", {}), sliding="large")
    with raises(ValueError, "linearize: the contact 'touch' is in large sliding: the linearization of large sliding "
                            "is not in dyna_jax: take sliding='small'"):
        dj.analysis.linearize(large, at_rest(large))
    _, quadratic, _ = pressed_block("quad8", rho=RHO)
    with raises(ValueError, "linearize: the contact 'touch' pairs facets line3 against a rigid"):
        dj.analysis.linearize(quadratic, at_rest(quadratic))

    side = stack(rectangle(2, 2, 0.5, 0.5), rectangle(2, 2, 0.5, 0.5, origin=(0.5, 0.0)))

    def beside(*contacts):
        setup = dj.model.Setup(side)
        setup.material("polymer", E=E, nu=NU, rho=RHO)
        setup.elements("bodies", formulation="plane_strain")
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
        for name, slave, master in contacts:
            setup.contact(name, slave=slave, master=master, method="lagrange")
        return setup.build()

    twice = beside(("left", "lower_y0", "floor"), ("right", "upper_y0", "floor"), ("side", "upper_x0", "lower_x1"))
    with raises(ValueError, "is the slave of two bonded pairs (contacts of method 'lagrange' or 'augmented')"):
        dj.analysis.linearize(twice, at_rest(twice))
    master = beside(("left", "lower_y0", "floor"), ("side", "upper_x0", "lower_x1"))
    with raises(ValueError, "is the slave of a bonded pair and a node of the master facet of a pair of the contact "
                            "'side'"):
        dj.analysis.linearize(master, at_rest(master))
    moved = stacked(("touch", "upper_y0", "lower_y1", {"method": "lagrange", "friction": 0.5}),
                    held=("upper_x0", {"x": 0.0}))
    with raises(ValueError, "has its dof x prescribed while its master facet moves in that direction"):
        dj.analysis.linearize(moved, at_rest(moved))
    pinned = stacked(("touch", "upper_y0", "lower_y1", {"method": "lagrange"}), held=("upper_x0", {"x": 0, "y": 0}))
    with raises(ValueError, "(method 'lagrange' or 'augmented') has every dof prescribed"):
        dj.analysis.linearize(pinned, at_rest(pinned))

    mesh = rectangle(8, 4, 1.0, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=RHO)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.displacement("pin", nodes=mesh.node_sets["y0"][:1], y=0.0)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", method="lagrange")
    along = setup.build()
    start = closed(along)
    with raises(Exception, "a bonded pair (method 'lagrange' or 'augmented') has a pivot below 0.1 times its row"):
        jax.block_until_ready(dj.analysis.linearize(along, start).stiffness.values)

    mesh = rectangle(4, 2, 1.0, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=RHO)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=0.0)
    setup.rigid("floor", point=(0.0, -0.01), normal=(0.0, 1.0))                # 0.01 under the block: open
    setup.contact("touch", slave="y0", master="floor")
    lifted = setup.build()
    rest = at_rest(lifted)
    start = rest._replace(contact=rest.contact._replace(status=jnp.full(5, STATUS["sliding"])))
    with raises(Exception, "linearize: a pair closed in start.contact.status is open for its law at the displacement "
                           "and the state of start"):
        jax.block_until_ready(dj.analysis.linearize(lifted, start).stiffness.values)


# ------------------------------------------------------------------------------------------------------ the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """`linearize` on the GPU (the statics on the CPU, put on the card) against the CPU: the belt with the penalty and
    with Lagrange (cases 4 and 7), K_T and M_T within 1e-13 (measured 2.5e-18 and 6e-17, the scatter-adds of the
    deterministic GPU)."""
    from devices import gpu_equals_cpu

    for method in ("penalty", "lagrange"):
        _, structure = belt(method)
        start = static(structure)

        def matrices(structure, start):
            system = dj.analysis.linearize(structure, start)
            return system.stiffness.values, system.mass.values

        gpu_equals_cpu(matrices, structure, start, rtol=1e-13)


# ---------------------------------------------------------------------------------------------- the pin-disc
@pytest.mark.slow
def test_the_pin_disc():
    """The pin-disc of the thesis (``HYTWIN_PINDISC``: its deck, its materials and supports as in notebook 13;
    337 074 free dofs), its pad bonded on the track (``method="lagrange"``, mu 0.466, the rotation at 200 rpm), the
    441 pairs closed and sliding by a static result built for the test (no static of the whole model: task T02.5):
    the plan and the values of `linearize` timed, the pattern of K_T against that of K (the fill of the bonds), K_T
    not symmetric, 441 dofs eliminated. Measured (03/12, socket 1, load 9.5): K 23 962 788 entries, K_T 24 096 744
    (+133 956, 0.56 %); the plan 5.8 s (once per structure), the first call 2.0 s, then 0.96 s (K and M alone
    0.66 s); on the V100S 0.024 s (K and M 0.017 s). 23 s in all."""
    import time

    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    deck = dj.exchange.read_deck(Path(root) / "ansys" / "model.cdb", units="m")
    mesh = dj.model.Mesh.from_deck(deck)
    setup = dj.model.Setup(mesh, dj.model.ProductTree.from_deck(deck))
    setup.material("disc", E=130e9, nu=0.21, rho=7110.0)
    setup.assign("disc", cells="model/DISC")
    setup.material("rest", E=77e9, nu=0.32, rho=2760.0)
    setup.assign("rest", cells=["model/LAME", "model/MASS", "model/PATIN"])
    setup.displacement("clamp", "CL_DISC", x=0.0, y=0.0, z=0.0)
    setup.displacement("ends", ["BC_ENTRE", "BC_SORTI"], x=0.0, y=0.0, z=-1.4e-4)
    setup.contact("rub", slave="CONTACTNODE", master="TARGETNODE", friction=0.46576008, method="lagrange",
                  drive="rotation", omega=-2.0 * np.pi * 200.0 / 60.0, axis="z")
    structure = setup.build()
    p = structure.topology.contacts[0]
    assert p.slave.size == 441
    start = closed(structure)
    clock = time.perf_counter()
    plan = module._plan(structure)
    planned = time.perf_counter() - clock
    system = jax.block_until_ready(dj.analysis.linearize(structure, start))
    first = time.perf_counter() - clock - planned
    clock = time.perf_counter()
    jax.block_until_ready(dj.analysis.linearize(structure, start))
    warm = time.perf_counter() - clock
    n, nnz, base = structure.dofmap.n_free, plan.pattern.nnz, structure.assembler.pattern.nnz
    print(f"n_free {n}, K {base} entries, K_T {nnz} (+{nnz - base}), plan {planned:.1f} s, first call {first:.1f} s, "
          f"warm {warm:.2f} s")
    assert not system.symmetric and system.stiffness.pattern is plan.pattern is system.mass.pattern
    assert plan.bonded.pairs.size == 441 and nnz > base
    keep = np.asarray(system._keep)
    assert (keep == 0.0).sum() == 441
    jax.clear_caches()
