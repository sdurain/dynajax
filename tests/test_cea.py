"""The complex eigenvalue analysis (CEA) of a contact that slides with friction under a drive (task T02.5; decision
``docs/decisions/2026-12-03-complex-eigenvalue-analysis.md``): the chain of the public entries

    static = static_analysis(structure, values)            # friction= and drive= on the contact
    system = linearize(structure, static)                  # K_T, M_T, C_T, not symmetric
    cea = modal_analysis(system.stiffness, system.mass, n, C=system.damping, settings=modal_settings(symmetric=False))

whose modes of Re lambda > 0 grow (the squeal), its sign convention, its threshold, its derivatives, a reduced model
(`analysis.ReducedModel`), the pin-disc of the author's thesis.

The references are independent of the library:

* the tangent written by hand in NumPy of `test_contact_drive.py` (K + sum k n n^T + mu k s n^T over the sliding pairs,
  k = c E w / h written by hand), the eigenvalues of its first-order form by ``scipy.linalg.eig``;
* the growth of the envelope of a transient from the static equilibrium (generalized-alpha), the protocol of
  `test_contact_drive.py::test_a_mode_coupling_instability_against_eig`;
* the projection of Petrov-Galerkin written in NumPy (``scipy.linalg.null_space`` of the bonded rows n and of the rows
  of the forces n + mu s, s the direction of the drive);
* the formula of the thesis, T^T (I + mu H / 2) (M u'' + C u' + K u) = 0, H = pt^T pn, pn pn^T = 2 I, written in NumPy
  on a contact node to node (`simulation/pindisc/macro/cea.py` of the thesis, read only);
* central finite differences for the derivatives, the loop for ``jax.vmap``, the CPU for the GPU;
* the CEA of the thesis on case 48 of the pin-disc (its `cea.npz`, ``HYTWIN_PINDISC_REFERENCE``), the growth rate
  that the transient of notebook 13 measured on case 736 (E1), and that of the modal coordinate of its transients, the
  disc 100 times faster (`bench/bench_cea_case736.py`: the CEA omits the damping of the direction of the slip, which
  the speed removes).
"""
import os
import re
from pathlib import Path

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla

import dyna_jax as dj
from box import box, rectangle, ring
from dyna_jax.model import contact as model_contact
from helpers import reduction, stack

#: on the CPU (the factorization of the statics) also with DYNA_JAX_GPU=1 (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU, C = 1000.0, 0.3, 10.0
STATUS = {name: k for k, name in enumerate(model_contact.STATUSES)}
#: the belt of `test_contact_drive.py::test_a_mode_coupling_instability_against_eig`
MU, SPEED = 0.2, 1e3
GENERAL = dj.analysis.modal_settings(symmetric=False)
DENSE = dj.analysis.modal_settings(symmetric=False, method="dense")


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def dense(matrix):
    return np.array(matrix.todense())


def matched(got, want) -> float:
    """The largest distance from each of ``want`` to the closest of ``got``, over max |want|."""
    got, want = np.asarray(got), np.asarray(want)
    return float(np.max(np.min(np.abs(got[:, None] - want[None, :]), axis=0)) / np.abs(want).max())


def state_form(K, M, C=None) -> np.ndarray:
    """The eigenvalues lambda of M x'' + C x' + K x = 0, Im lambda >= 0, by ``scipy.linalg.eig`` of its first-order
    form [[0, I], [-M^-1 K, -M^-1 C]] (well scaled for the small masses of the belt, rho 1e-9)."""
    n = K.shape[0]
    C = np.zeros_like(K) if C is None else C
    lam = sla.eigvals(np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]]))
    return lam[lam.imag >= -1e-9 * np.abs(lam).max()]


def belt(method="penalty", *, mu=MU, speed=SPEED, damping=None, slope=0.0, kick=None):
    """``(mesh, structure)``: the square of 2 x 2 quad4 (1 x 1, plane strain, E, nu, rho 1e-9) pressed by 1e-3 by its
    top (x held) onto the rigid belt y = 0 that moves at ``speed`` along +x, its bottom the slave of "touch"
    (``method``, ``mu``): the model of `test_contact_drive.py::test_a_mode_coupling_instability_against_eig`; with
    ``slope``, its top inclined (y scaled by 1 + slope x: no mirror symmetry); ``damping`` (mass, stiffness) Rayleigh's
    "damp"; ``kick`` [n_nodes, 2], an initial velocity of every node ("kick")."""
    mesh = rectangle(2, 2, 1.0, 1.0)
    if slope:
        nodes = np.array(mesh.nodes)
        nodes[:, 1] *= 1.0 + slope * nodes[:, 0]
        mesh = dj.model.Mesh(nodes, mesh.cells, mesh.node_sets)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=1e-9)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    if kick is not None:
        setup.initial_velocity("kick", nodes=np.arange(mesh.n_nodes), x=kick[:, 0], y=kick[:, 1])
    setup.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="belt", friction=mu, drive=(speed, 0.0), method=method)
    if damping is not None:
        setup.damping(mass=damping[0], stiffness=damping[1])
    return mesh, setup.build()


def by_hand(mesh, structure, mu, sign=1.0) -> np.ndarray:
    """The tangent of the belt in steady sliding written by hand: K + sum over its bottom nodes k (n n^T + sign mu s
    n^T), n = (0, 1), s = (1, 0), k = c E w / h (w h / 2 at both ends of the row, h = 0.5)."""
    dofmap = structure.dofmap
    tangent = dense(structure.stiffness())
    bottom = mesh.node_sets["y0"]
    cell = 0.5
    k = C * E / cell * np.where(np.isin(mesh.nodes[bottom, 0], (0.0, 1.0)), cell / 2, cell)
    for node, stiffness in zip(bottom, k):
        x, y = dofmap.index[2 * node], dofmap.index[2 * node + 1]
        tangent[y, y] += stiffness                       # k n n^T
        tangent[x, y] += sign * mu * stiffness           # mu k s n^T: t = mu N along the belt
    return tangent


def free_rows(structure, nodes, vector) -> np.ndarray:
    """The rows [len(nodes), n_free] of ``vector`` [d] on the free dofs of each node of ``nodes``."""
    d, n = structure.dofmap.dofs_per_node, structure.dofmap.n_free
    rows = np.zeros((len(nodes), n))
    for i, node in enumerate(nodes):
        dofs = np.asarray(structure.dofmap.index[d * node + np.arange(d)])
        rows[i, dofs[dofs >= 0]] = np.asarray(vector)[dofs >= 0]
    return rows


def chain(structure, values=None, n_modes=6, settings=GENERAL):
    """The CEA by the public entries: ``(static, system, cea)``."""
    static = dj.analysis.static_analysis(structure, values, tol=1e-12)
    system = dj.analysis.linearize(structure, static)
    cea = dj.analysis.modal_analysis(system.stiffness, system.mass, n_modes, C=system.damping, settings=settings)
    return static, system, cea


# ------------------------------------------------------------------------------------- the penalty by hand
def test_the_penalty_against_the_tangent_by_hand():
    """The belt (mu 0.2, V 1e3, the penalty): its CEA by the chain (Arnoldi, 11 modes, and the dense method, every
    mode) against ``scipy.linalg.eig`` of the first-order form of the tangent by hand, within 1e-10 (measured
    9.8e-16 and 9.6e-16): one pair grows, sigma / omega 0.0329 at 3.740 times the first frequency; the other modes
    are undamped (|Re| below 1e-12 |lambda|) but the decaying partner of the coupled pair, Re = -sigma (1e-10)."""
    mesh, structure = belt()
    static, system, cea = chain(structure, n_modes=11)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    assert not system.symmetric and system.damping is None
    want = state_form(by_hand(mesh, structure, MU), dense(structure.mass()))
    every = dj.analysis.modal_analysis(system.stiffness, system.mass, system.stiffness.n, settings=DENSE)
    gaps = matched(want, cea.eigenvalues), max(matched(every.eigenvalues, want), matched(want, every.eigenvalues))
    lam = np.asarray(cea.eigenvalues)
    j = np.argmax(lam.real)
    print(f"the penalty by hand: Arnoldi {gaps[0]:.1e}, dense {gaps[1]:.1e}; sigma / omega "
          f"{lam[j].real / lam[j].imag:.4f} at {lam[j].imag / lam[0].imag:.3f} times the first frequency")
    assert max(gaps) < 1e-10                                    # each of the 11 among those by hand; every mode
    growing = lam.real > 1e-6 * np.abs(lam).max()
    assert growing.sum() == 1
    assert abs(lam[j].real / lam[j].imag - 0.033) < 0.001 and abs(lam[j].imag / lam[0].imag - 3.74) < 0.01
    partner = np.argmin(lam.real)                        # the decaying member of the coupled pair: -sigma
    assert abs(lam[partner].real / lam[j].real + 1.0) < 1e-10 and abs(lam[partner].imag / lam[j].imag - 1.0) < 1e-10
    rest = np.delete(lam, [j, partner])
    assert np.abs(rest.real).max() < 1e-12 * np.abs(lam).max()    # the others undamped


def test_the_growth_of_a_transient_from_the_static():
    """The belt kicked along the velocity of its unstable mode (the mode of the chain, its first block; 1e-8), the
    transient from the static (generalized-alpha, rho_inf 0.5, 50 steps per period, 8 / sigma), every pair sliding:
    the envelope of the motion of a bottom corner (its peaks after 2 / sigma, a growth by about 400) grows at the
    sigma of the chain within 2 % (measured -0.6 %, as with the tangent by hand of `test_contact_drive.py`)."""
    mesh, structure = belt()
    static, system, cea = chain(structure, n_modes=11)
    lam = np.asarray(cea.eigenvalues)
    j = np.argmax(lam.real)
    sigma, omega = lam[j].real, lam[j].imag
    mode = np.asarray(system.free_dofs(cea.modes[:, j]))
    mode = mode / mode[np.argmax(np.abs(mode))]
    kick = np.asarray(structure.dofmap.expand(np.real(lam[j] * mode))) * 1e-8 / np.abs(lam[j])
    _, kicked = belt(kick=kick)
    h = 2 * np.pi / omega / 50
    t = jnp.arange(int(round(8.0 / sigma / h)) + 1) * h
    result = dj.analysis.transient_analysis(kicked, None, {"time": t}, static,
                                            settings=dj.analysis.transient_settings(tol=1e-12))
    assert result.status == dfx.RESULTS.successful
    np.testing.assert_array_equal(np.asarray(result.contact.status[1:]), STATUS["sliding"])
    bottom = mesh.node_sets["y0"]
    signal = np.abs(np.asarray(result.displacement[:, bottom[0], 0] - static.displacement[bottom[0], 0]))
    peaks = np.flatnonzero((signal[1:-1] > signal[:-2]) & (signal[1:-1] >= signal[2:])) + 1
    late = peaks[np.asarray(t)[peaks] > 2.0 / sigma]
    assert signal[late[-1]] / signal[late[0]] > 100.0
    rate = np.polyfit(np.asarray(t)[late], np.log(signal[late]), 1)[0]
    print(f"sigma {sigma:.6g}, the growth of the envelope {rate:.6g} ({rate / sigma - 1:+.2%})")
    assert abs(rate / sigma - 1.0) < 0.02


# ------------------------------------------------------------------------------- the bonds of Lagrange by hand
def test_lagrange_against_the_projection_by_hand():
    """The belt with ``method="lagrange"`` and Rayleigh's damping, every pair sliding (bonded along the normal, the
    force of the bond along n + mu s): the 6 lowest modes of the chain against those of the projection of
    Petrov-Galerkin of NumPy (T = null_space of the rows n, W = null_space of the rows n + mu s; W^T K T, W^T C T,
    W^T M T), within 1e-10 (measured 3.6e-14)."""
    mesh, structure = belt("lagrange", damping=(1e3, 1e-8))
    static, system, cea = chain(structure, n_modes=6)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    bottom = mesh.node_sets["y0"]
    K, M, C_ = (dense(m) for m in (structure.stiffness(), structure.mass(), structure.damping()))
    T = sla.null_space(free_rows(structure, bottom, (0.0, 1.0)))
    W = sla.null_space(free_rows(structure, bottom, (MU, 1.0)))
    want = state_form(W.T @ K @ T, W.T @ M @ T, W.T @ C_ @ T)
    lowest = want[np.argsort(want.imag)][:6]
    gap = max(matched(want, cea.eigenvalues), matched(cea.eigenvalues, lowest))
    print(f"lagrange against Petrov-Galerkin: {gap:.1e}")
    assert gap < 1e-10


# -------------------------------------------------------------------- the nominal problem without the friction
def test_without_the_friction_the_penalty_by_hand():
    """``linearize(..., friction=False)`` (the nominal of the method ``"homotopy"``, task T02.11) on the belt sliding
    (the penalty, mu 0.2): K_T equals the tangent by hand at mu = 0, K + sum k n n^T, within 1e-12 of its largest
    entry (measured 0), symmetric (``system.symmetric``), M_T = M within 1e-14 (measured 1.2e-16: the symmetrized
    mass); the statuses those of the friction (every pair sliding)."""
    mesh, structure = belt()
    static = dj.analysis.static_analysis(structure, tol=1e-12)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    system = dj.analysis.linearize(structure, static, friction=False)
    want = by_hand(mesh, structure, 0.0)
    gap = np.abs(dense(system.stiffness) - want).max() / np.abs(want).max()
    print(f"without the friction, the penalty by hand: {gap:.1e}")
    assert gap < 1e-12 and system.symmetric
    np.testing.assert_allclose(dense(system.mass), dense(structure.mass()), rtol=1e-14, atol=0.0)


def test_without_the_friction_lagrange_by_hand(caplog):
    """``linearize(..., friction=False)`` on the belt sliding with ``method="lagrange"`` and Rayleigh's damping: the
    bonds along n alone on both sides (P_W = P_T): K_T and M_T symmetric (1e-14 of their largest entry, measured
    1.4e-17), their 6 lowest modes against the projection of NumPy (T = null_space of the rows n; T^T K T, T^T C T,
    T^T M T), within 1e-10 (measured 5.2e-14); refused with ``slip_damping=True``."""
    mesh, structure = belt("lagrange", damping=(1e3, 1e-8))
    static = dj.analysis.static_analysis(structure, tol=1e-12)
    with caplog.at_level("INFO", logger="dyna_jax.analysis.linearized"):
        system = dj.analysis.linearize(structure, static, friction=False)
    assert "without the friction of 'touch' (friction=False: symmetric)" in caplog.text
    K_T, M_T = dense(system.stiffness), dense(system.mass)
    asymmetry = max(np.abs(A - A.T).max() / np.abs(A).max() for A in (K_T, M_T))
    cea = dj.analysis.modal_analysis(system.stiffness, system.mass, 6, C=system.damping, settings=GENERAL)
    K, M, C_ = (dense(m) for m in (structure.stiffness(), structure.mass(), structure.damping()))
    T = sla.null_space(free_rows(structure, mesh.node_sets["y0"], (0.0, 1.0)))
    want = state_form(T.T @ K @ T, T.T @ M @ T, T.T @ C_ @ T)
    lowest = want[np.argsort(want.imag)][:6]
    gap = max(matched(want, cea.eigenvalues), matched(cea.eigenvalues, lowest))
    print(f"without the friction, lagrange against the projection: {gap:.1e}; asymmetry {asymmetry:.1e}")
    assert gap < 1e-10 and asymmetry < 1e-14 and system.symmetric
    with raises(ValueError, "linearize: slip_damping=True is the damping of the friction across the sliding"):
        dj.analysis.linearize(structure, static, slip_damping=True, friction=False)


def pad_on_a_belt(mu=MU, damping=(1e3, 1e-8)):
    """``(mesh, structure)``: a pad of 2 x 2 quad4 (1 x 1) pressed by 1e-3 by its top (x held) on a belt, a strip of 5
    x 1 quad4 (2.5 x 0.25, x from -0.5: no mirror symmetry) held at its bottom, their meshes aligned (each node of the
    bottom of the pad on a node of the top of the belt: the pairs of the thesis, node to node), plane strain, E, nu,
    rho 1e-9; the belt's matter moves at 1e3 along +x; "touch" (the bottom of the pad on the top of the belt) of
    method ``"lagrange"``, ``mu``; Rayleigh's ``damping``."""
    mesh = stack(rectangle(5, 1, 2.5, 0.25, origin=(-0.5, -0.25)), rectangle(2, 2, 1.0, 1.0))
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=1e-9)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("ground", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", friction=mu, drive=(SPEED, 0.0), method="lagrange")
    setup.damping(mass=damping[0], stiffness=damping[1])
    return mesh, setup.build()


def test_the_formula_of_the_thesis_node_to_node():
    """A pad on a deformable belt, node to node, every pair sliding: the 6 lowest modes of the chain against the CEA of
    the thesis written in NumPy (`simulation/pindisc/macro/cea.py`): its rows pn (n = (0, -1) on the node of the pad,
    -n on that of the belt) and pt (t = (1, 0), the direction of the drive), pn pn^T = 2 I and pn pt^T = 0, T =
    null_space(pn), the equations T^T (I + mu H / 2) (M u'' + C u' + K u) = 0, H = pt^T pn: the same eigenvalues within
    1e-10 (measured 6.8e-13), as the decision proves ((I + mu H / 2)^T T spans the kernel of the forces of the bonds,
    pn^T - mu pt^T). The sign of the first version of the dataset, (I - mu H / 2), gives others (by 4.1e-3 of the
    largest, more than 1e7 times the tolerance)."""
    mesh, structure = pad_on_a_belt()
    static, system, cea = chain(structure, n_modes=6)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    p = structure.topology.contacts[0]
    np.testing.assert_allclose(np.abs(np.asarray(p.N)).max(axis=1), 1.0)            # on a node of the belt
    pads, belts = mesh.node_sets["upper_y0"], mesh.node_sets["lower_y1"]
    pairs = [(a, belts[np.argmin(np.abs(mesh.nodes[belts] - mesh.nodes[a]).sum(axis=1))]) for a in pads]
    n, t = np.array([0.0, -1.0]), np.array([1.0, 0.0])
    pn = np.array([free_rows(structure, [a], n)[0] - free_rows(structure, [b], n)[0] for a, b in pairs])
    pt = np.array([free_rows(structure, [a], t)[0] - free_rows(structure, [b], t)[0] for a, b in pairs])
    np.testing.assert_allclose(pn @ pn.T, 2.0 * np.eye(len(pairs)))
    np.testing.assert_allclose(pn @ pt.T, 0.0)
    K, M, C_ = (dense(m) for m in (structure.stiffness(), structure.mass(), structure.damping()))
    T = sla.null_space(pn)
    H = pt.T @ pn

    def thesis(sign):
        left = T.T @ (np.eye(H.shape[0]) + sign * MU / 2 * H)
        return state_form(left @ K @ T, left @ M @ T, left @ C_ @ T)

    want, first = thesis(1.0), thesis(-1.0)
    lowest = want[np.argsort(want.imag)][:6]
    gap = max(matched(want, cea.eigenvalues), matched(cea.eigenvalues, lowest))
    other = matched(first, cea.eigenvalues)
    print(f"the formula of the thesis: {gap:.1e}; its first sign {other:.1e}")
    assert gap < 1e-10 and other > 1e3 * 1e-10


# ---------------------------------------------------------------------------------------------------- the sign
def test_the_sign_of_the_drive():
    """The sign convention: ``drive=V`` is the velocity of the matter of the master, the sliding slave is dragged by it,
    t = +mu N s, s = PV / |PV|. On a block without mirror symmetry (its top inclined, y scaled by 1 + x / 2), bonded
    by Lagrange on the belt: the 6 lowest modes of the chain, with V and with -V, each against the projection of NumPy
    with the force rows n + mu s (within 1e-10, measured 3.2e-14 and 2.2e-14); those of the opposite sign, n - mu s,
    are others (by 4.2e-2 and 4.2e-2 of the largest), and so are the CEA with V and with -V (by 4.2e-2): the test
    tells the two conventions apart."""
    results = {}
    for sign in (1.0, -1.0):
        mesh, structure = belt("lagrange", speed=sign * SPEED, slope=0.5, damping=(1e3, 1e-8))
        static, _, cea = chain(structure, n_modes=6)
        np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
        bottom = mesh.node_sets["y0"]
        K, M, C_ = (dense(m) for m in (structure.stiffness(), structure.mass(), structure.damping()))
        T = sla.null_space(free_rows(structure, bottom, (0.0, 1.0)))
        projected = {}
        for drag in (1.0, -1.0):                         # the slave dragged along s, or against it
            W = sla.null_space(free_rows(structure, bottom, (drag * sign * MU, 1.0)))
            projected[drag] = state_form(W.T @ K @ T, W.T @ M @ T, W.T @ C_ @ T)
        lowest = projected[1.0][np.argsort(projected[1.0].imag)][:6]
        gap = max(matched(projected[1.0], cea.eigenvalues), matched(cea.eigenvalues, lowest))
        opposite = matched(projected[-1.0], cea.eigenvalues)
        print(f"V {sign:+.0f}: t = +mu N s {gap:.1e}, the opposite sign {opposite:.1e}")
        assert gap < 1e-10 and opposite > 100 * 1e-10
        results[sign] = np.asarray(cea.eigenvalues)
    apart = matched(results[-1.0], results[1.0])
    print(f"V against -V: {apart:.1e}")
    assert apart > 100 * 1e-10


# ------------------------------------------------------------------------------------------------ the threshold
#: Rayleigh's damping of the belt of the threshold: mass 1e3 1/s, stiffness 1e-8 s
RAYLEIGH = (1e3, 1e-8)


def growth_by_hand(mesh, structure, mu) -> float:
    """The largest Re lambda of the damped belt at ``mu``: the tangent by hand, C = alpha M + beta K."""
    K, M = dense(structure.stiffness()), dense(structure.mass())
    return float(state_form(by_hand(mesh, structure, mu), M, RAYLEIGH[0] * M + RAYLEIGH[1] * K).real.max())


def test_the_threshold_of_stability():
    """The damped belt (Rayleigh, mass 1e3 1/s, stiffness 1e-8 s): sigma(mu), the largest growth rate of the chain
    (static, linearize, the dense complex modes), by ``jax.vmap`` over 20 frictions from 0 to 0.4, equal to the loop
    (1e-12, measured 0) and to the tangent by hand (1e-10 |lambda|, measured 3.9e-16); the friction mu_c where the
    mode-coupling pair becomes unstable (sigma = 0), by bisection on the chain, against that of the tangent by hand
    (``scipy.optimize.brentq``): within 1e-6 (measured 6.4e-15), at mu_c = 0.148354434911; beyond it, sigma grows
    with mu."""
    from scipy.optimize import brentq

    mesh, structure = belt(damping=RAYLEIGH)
    every = structure.dofmap.n_free

    def sigma(mu):
        _, _, cea = chain(structure, {"touch.friction": mu}, n_modes=every, settings=DENSE)
        return jnp.max(cea.eigenvalues.real)

    mus = jnp.linspace(0.0, 0.4, 20)
    batch = np.asarray(jax.vmap(sigma)(mus))
    loop = np.array([float(sigma(mu)) for mu in mus])
    hand = np.array([growth_by_hand(mesh, structure, float(mu)) for mu in mus])
    scale = np.abs(state_form(by_hand(mesh, structure, MU), dense(structure.mass()))).max()
    print(f"vmap against the loop {np.abs(batch - loop).max():.1e}; against the hand "
          f"{np.abs(batch - hand).max() / scale:.1e} of |lambda|")
    np.testing.assert_allclose(batch, loop, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(batch, hand, rtol=0, atol=1e-10 * scale)
    k = np.flatnonzero(batch > 0.0)[0]                    # the first unstable friction
    assert (batch[:k] < 0.0).all()
    low, high = float(mus[k - 1]), float(mus[k])
    fast = jax.jit(sigma)
    for _ in range(45):                                  # bisection on the chain
        middle = 0.5 * (low + high)
        low, high = (middle, high) if float(fast(middle)) < 0.0 else (low, middle)
    found = 0.5 * (low + high)
    want = brentq(lambda mu: growth_by_hand(mesh, structure, mu), float(mus[k - 1]), float(mus[k]), xtol=1e-15)
    print(f"mu_c {found:.12f} by bisection on the chain, {want:.12f} by hand: {found / want - 1:.1e}")
    assert abs(found / want - 1.0) < 1e-6
    assert (np.diff(batch[k - 1:]) > 0.0).all()


# ---------------------------------------------------------------------------------------------- the derivatives
def solid_belt(method="penalty"):
    """``(mesh, structure)``: a hex8 block 1 x 0.6 x 0.4 of 2 x 2 x 1 cells (rho 1e-3) pressed by 1e-3 by its top (x
    and y held) onto the rigid belt z = 0 moving along (1, 2, 0) ("touch.drive"), its bottom the slave of "touch"
    (``method``, mu 0.3), Rayleigh's "damp" (mass 10 1/s, stiffness 1e-5 s)."""
    mesh = box(2, 2, 1, 1.0, 0.6, 0.4)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=1e-3)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("belt", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="belt", friction=0.3, drive=(1.0, 2.0, 0.0), method=method)
    setup.damping(mass=10.0, stiffness=1e-5)
    return mesh, setup.build()


@pytest.mark.slow
@pytest.mark.parametrize("method", ["penalty", "lagrange"])
def test_the_derivatives_at_fixed_statuses(method):
    """The growth rate sigma and the frequency f of the least stable mode of the 3D block on the belt, through the
    static, `linearize` and the dense complex modes, at fixed statuses (every pair sliding), in mu, the angle of the
    drive, E, the penalty and the mass damping: ``jax.jacrev`` against central differences (steps 1e-4 x, by
    ``jax.vmap``; the errors times x, over the largest |d / d ln x|) within 1e-5 (measured 1.3e-9 with the penalty,
    1.2e-9 with Lagrange), ``jax.jvp`` equal to the reverse within 1e-10 (measured 3.3e-16).
    A change of status is a discontinuity of the linearization: the derivatives are those of the statuses fixed."""
    mesh, structure = solid_belt(method)
    every = structure.dofmap.n_free                     # with Lagrange, the physical modes: not the spurious ones
    every -= structure.contact_nodes.size if method == "lagrange" else 0
    names = ("touch.friction", "angle", "polymer.E", "touch.penalty", "damping.mass")
    x0 = jnp.array([0.3, np.arctan2(2.0, 1.0), E, C, 10.0])

    def eigenvalue(x):
        values = {"touch.friction": x[0], "touch.drive": jnp.stack([jnp.cos(x[1]), jnp.sin(x[1]), 0.0]),
                  "polymer.E": x[2], "touch.penalty": x[3], "damping.mass": x[4]}
        static = dj.analysis.static_analysis(structure, values, tol=1e-12)
        system = dj.analysis.linearize(structure, static)
        cea = dj.analysis.modal_analysis(system.stiffness, system.mass, every, C=system.damping, settings=DENSE)
        return cea.eigenvalues, static.contact.status

    lam, status = eigenvalue(x0)
    np.testing.assert_array_equal(np.asarray(status), STATUS["sliding"])
    j = int(np.argmax(np.asarray(lam).real))

    def output(x):                                      # (sigma, f) of the least stable mode
        z = eigenvalue(x)[0][j]
        return jnp.stack([jnp.real(z), jnp.imag(z) / (2 * jnp.pi)])

    gradients = np.asarray(jax.jacrev(output)(x0))                       # [2, 5]
    steps = 1e-4 * np.abs(np.asarray(x0))
    shifted = np.asarray(x0) + np.concatenate([np.diag(steps), -np.diag(steps)])     # [10, 5]: + then -
    values = np.asarray(jax.vmap(output)(jnp.asarray(shifted)))                       # [10, 2]
    fds = ((values[:len(names)] - values[len(names):]) / (2 * steps[:, None])).T      # [2, 5]
    direction = jnp.array([0.3, -0.7, 0.2, 0.5, -0.4]) * jnp.abs(x0)
    forwards = np.asarray(jax.jvp(output, (x0,), (direction,))[1])
    at = np.asarray(output(x0))
    for k, label in enumerate(("sigma", "f")):
        gradient, fd = gradients[k], fds[k]
        scaled = np.abs(gradient * np.asarray(x0))       # d output / d ln x: the errors over the largest of them
        worst = float(np.max(np.abs(gradient - fd) * np.abs(np.asarray(x0))) / scaled.max())
        forward, reverse = float(forwards[k]), float(gradient @ np.asarray(direction))
        print(f"{method} {label} = {at[k]:.6g}: grad {dict(zip(names, gradient.round(8)))}, against central "
              f"differences {worst:.1e}, jvp against grad {abs(forward / reverse - 1):.1e}")
        assert worst < 1e-5 and abs(forward / reverse - 1.0) < 1e-10



# ------------------------------------------------------------------------------------------- a reduced model
def block_on_a_belt(method="penalty"):
    """``(mesh, structure)``: a hex8 block 1 x 0.6 x 0.4 of 3 x 2 x 2 cells (rho 1e-3) pressed by 1e-3 by its top
    onto the rigid belt z = 0 moving along (1, 2, 0), "touch" (``method``, mu 0.3), Rayleigh's "damp" (mass 1 1/s,
    stiffness 1e-5 s): 72 free dofs."""
    mesh = box(3, 2, 2, 1.0, 0.6, 0.4)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=1e-3)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("belt", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="belt", friction=0.3, drive=(1.0, 2.0, 0.0), method=method)
    setup.damping(mass=1.0, stiffness=1e-5)
    return mesh, setup.build()


@pytest.fixture(scope="module")
def reduced_block():
    """``(structure, reduced, statics)``: the block on the belt, its reduced model on every free mode (a complete
    basis: the structure again), its statics at mu 0.2 and 0.3 (the second at the values of the build)."""
    _, structure = block_on_a_belt()
    reduced = reduction(structure, complete=True)
    statics = [dj.analysis.static_analysis(reduced, {"touch.friction": mu}, tol=1e-12) for mu in (0.2, 0.3)]
    return structure, reduced, statics


def test_a_reduced_model_with_a_complete_basis(reduced_block):
    """`linearize` of a `ReducedModel` (its static, every pair sliding): K_T = K_r - W^T blockdiag(D) W, M_r and C_r,
    dense [m, m]. With a complete basis (every free mode: the full model again), the 10 lowest complex modes of the
    reduced model equal those of the structure within 1e-11 (measured 8.9e-14), the same statuses; ``free_dofs`` gives
    the motion of the kept nodes [n_kept, 3, k], equal to the modes of the structure there up to their phase (1e-9,
    measured 3.2e-12)."""
    structure, reduced, (_, pressed) = reduced_block
    static, system, cea = chain(structure, n_modes=10, settings=DENSE)
    np.testing.assert_array_equal(np.asarray(pressed.contact.status), np.asarray(static.contact.status))
    shrunk = dj.analysis.linearize(reduced, pressed)
    assert not shrunk.symmetric and isinstance(shrunk.stiffness, jax.Array)
    assert shrunk.stiffness.shape == shrunk.mass.shape == shrunk.damping.shape == (reduced.n_dofs,) * 2
    small = dj.analysis.modal_analysis(shrunk.stiffness, shrunk.mass, 10, C=shrunk.damping, settings=DENSE)
    lam, want = np.asarray(small.eigenvalues), np.asarray(cea.eigenvalues)
    gap = max(matched(lam, want), matched(want, lam))      # matched: the order of a coupled pair may swap
    moved = np.asarray(shrunk.free_dofs(small.modes))                    # [n_kept, 3, 10]
    assert moved.shape == (reduced.nodes.size, 3, 10)
    full = np.asarray(structure.dofmap.expand(system.free_dofs(cea.modes).T))[:, reduced.nodes]   # [10, n_kept, 3]
    worst = 0.0
    for k in range(10):
        a, b = moved[..., k].ravel(), full[int(np.argmin(np.abs(want - lam[k])))].ravel()
        phase = np.vdot(a, b) / np.vdot(a, a)                            # b = phase a
        worst = max(worst, float(np.abs(phase * a - b).max() / np.abs(b).max()))
    print(f"the reduced model with a complete basis: eigenvalues {gap:.1e}, modes at the kept nodes {worst:.1e}")
    assert gap < 1e-11 and worst < 1e-9


def test_the_refusals_of_a_reduced_model(reduced_block):
    """`linearize` of a reduced model refuses, each with its text: ``lumped=True`` (the mass of the build), values
    (frozen or changing the equilibrium; not a dict), a static result of the structure, a reduced static given to the
    structure, a static without its contact state, the cases of a ``jax.vmap`` (map `linearize` over them: equal to
    each case within 1e-12, measured 0), a contact of method ``"augmented"`` (its bonds need the slave dofs of a
    structure). Two systems of the reduced model have one tree structure (stacked by ``jax.tree.map``)."""
    structure, reduced, statics = reduced_block
    pressed = statics[1]
    with raises(ValueError, "linearize: a reduced model keeps the consistent mass of its build"):
        dj.analysis.linearize(reduced, pressed, lumped=True)
    with raises(ValueError, "linearize: a reduced model takes no values"):
        dj.analysis.linearize(reduced, pressed, {"damping.mass": 2.0})
    with raises(TypeError, "linearize: values is a dict of named values or None, got ArrayImpl"):
        dj.analysis.linearize(reduced, pressed, jnp.array([1.0, 2.0]))
    with raises(ValueError, "linearize: the StaticResult start has no contact state, but the reduced model has"):
        dj.analysis.linearize(reduced, pressed._replace(contact=None))
    with raises(ValueError, "linearize: start is not a static result of a reduced model"):
        dj.analysis.linearize(reduced, dj.analysis.static_analysis(structure, tol=1e-12))
    with raises(ValueError, "linearize: this StaticResult is that of a reduced model"):
        dj.analysis.linearize(structure, pressed)
    batch = jax.tree.map(lambda *x: jnp.stack(x), *statics)              # the cases of a jax.vmap
    with raises(ValueError, "linearize: this StaticResult holds cases of a jax.vmap"):
        dj.analysis.linearize(reduced, batch)
    systems = jax.vmap(dj.analysis.linearize, in_axes=(None, 0))(reduced, batch)
    gap = 0.0
    for i, static in enumerate(statics):
        one = dj.analysis.linearize(reduced, static)
        for got, want in ((systems.stiffness[i], one.stiffness), (systems.damping[i], one.damping)):
            gap = max(gap, float(jnp.abs(got - want).max() / jnp.abs(want).max()))
    print(f"jax.vmap of linearize against each case: {gap:.1e}")
    assert gap < 1e-12
    pair = [dj.analysis.linearize(reduced, static) for static in statics]
    assert jax.tree.structure(pair[0]) == jax.tree.structure(pair[1])
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *pair)
    np.testing.assert_array_equal(np.asarray(stacked.stiffness[1]), np.asarray(pair[1].stiffness))
    _, augmented = block_on_a_belt("augmented")
    other = reduction(augmented, 10)
    with raises(ValueError, "linearize: the contact 'touch' of the reduced model is of method 'augmented'"):
        dj.analysis.linearize(other, pressed)


# ---------------------------------------------------------------------------------------------- a small brake
#: The small brake: its friction, and the speed of its disc [rad/s] (clockwise seen from +z)
BRAKE_MU, BRAKE_OMEGA = 0.4, 2.0 * np.pi * 10.0


def small_brake(mu=BRAKE_MU, damping=None, kick=False, held="lower_inner", method="penalty"):
    """``(mesh, structure)``: a disc of light alloy (E 70 GPa, nu 0.3, rho 2700), the annulus of radii 50 and 120 mm,
    8 mm thick (`ring`, 2 x 36 x 2 hex8), clamped at its hub ("hub", the inner cylinder), turning at 10 rev/s
    clockwise seen from +z, under a pad (E 2 GPa, nu 0.25, rho 2500; 30 x 30 x 12 mm, 3 x 3 x 2 hex8, centred at r
    = 85 mm on the x axis) pressed by 20 um by its top (x and y held); "rub" the bottom of the pad on the top of the
    disc (the penalty, ``mu``): 744 free dofs; with ``damping`` (mass, stiffness) Rayleigh's "damp"; with ``kick``,
    an initial velocity of every node, zero until given ("kick.x", "kick.y", "kick.z"): the brake of notebook 15;
    ``held`` the set of the nodes of the disc clamped ("lower_z0": its bottom face, not its hub); ``method`` that of the
    contact ("lagrange": its 16 pairs bonded, 728 physical dofs)."""
    disc = ring(2, 36, 2, 0.05, 0.12, 0.008)
    pad = box(3, 3, 2, 0.03, 0.03, 0.012, origin=(0.07, -0.015, 0.008))
    mesh = stack(disc, pad)
    mesh = mesh.with_sets(element_sets={"disc": np.arange(disc.n_cells), "pad": disc.n_cells + np.arange(pad.n_cells)})
    setup = dj.model.Setup(mesh)
    setup.material("alloy", E=70e9, nu=0.3, rho=2700.0)
    setup.assign("alloy", cells="disc")
    setup.material("lining", E=2e9, nu=0.25, rho=2500.0)
    setup.assign("lining", cells="pad")
    setup.displacement("hub", nodes=held, x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-2e-5)
    setup.contact("rub", slave="upper_z0", master="lower_z1", friction=mu, drive="rotation", omega=-BRAKE_OMEGA,
                  axis="z", method=method)
    if damping is not None:
        setup.damping(mass=damping[0], stiffness=damping[1])
    if kick:
        setup.initial_velocity("kick", nodes=np.arange(mesh.n_nodes), x=0.0, y=0.0, z=0.0)
    return mesh, setup.build()


@pytest.mark.slow
def test_a_small_brake_in_3d():
    """The small brake (744 free dofs), every pair sliding: Arnoldi (the default on the CPU) equals the dense method on
    its 20 lowest complex modes, each matched to the closest of the other method, within 1e-9 (measured 1.1e-12; not
    in order: the two modes of the coupled pair have the same Im lambda to the round-off, and their order swapped
    once in a check of 03/12); undamped, no mode grows without friction (Re within
    1e-9 |lambda|), one pair grows at mu 0.4 (sigma 683.0 1/s at 11 752 Hz, sigma / omega 9.25e-3), and sigma grows
    with mu (181, 362, 683, 910, 980 1/s at mu 0.1, 0.2, 0.4, 0.6, 0.8). Above these 20 (up to 15 kHz), modes of
    the pad at 40 to 65 kHz grow faster (notebook 15)."""
    mesh, structure = small_brake()
    assert structure.dofmap.n_free == 744
    static, system, cea = chain(structure, n_modes=20)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    every = dj.analysis.modal_analysis(system.stiffness, system.mass, 20, C=system.damping, settings=DENSE)
    lam, want = np.asarray(cea.eigenvalues), np.asarray(every.eigenvalues)
    gap = max(matched(lam, want), matched(want, lam))
    j = np.argmax(lam.real)
    print(f"the small brake: Arnoldi against dense {gap:.1e}; sigma {lam[j].real:.1f} at {lam[j].imag / 2 / np.pi:.1f} "
          f"Hz, sigma / omega {lam[j].real / lam[j].imag:.2e}")
    assert gap < 1e-9 and lam[j].real > 1e-3 * lam[j].imag
    still = chain(structure, {"rub.friction": 0.0}, n_modes=20)[2]
    assert np.abs(np.asarray(still.eigenvalues).real).max() < 1e-9 * np.abs(np.asarray(still.eigenvalues)).max()
    rates = [float(np.asarray(chain(structure, {"rub.friction": mu}, n_modes=20)[2].eigenvalues).real.max())
             for mu in (0.1, 0.2, 0.4, 0.6, 0.8)]
    print("sigma(mu)", np.round(rates, 2))
    assert (np.diff(rates) > 0.0).all()


@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """The chain on the GPU (the static on the CPU, put on the card; `linearize` and the dense complex modes on the
    GPU) against the CPU, on the small brake with the penalty: the 20 lowest eigenvalues, each matched to the closest
    of the other device, within 1e-10 of the largest (measured 7.7e-13). Matched, not compared in order: the two
    modes of the coupled pair (+-683 + 73 842 i 1/s) have the same Im lambda to the round-off, and their order (by Im
    lambda, then Re) swapped once between the devices (a check of 03/12). Measured (03/12, the V100S shared, load
    26): 0.63 s warm on the GPU (2.6 s the first call), 15.4 s on the CPU (24.2 s). The same with the damping of the
    slip (``slip_damping=True``, task T02.10): within 1e-10 (measured 2.0e-12, and 1.5e-12 without, 04/12 under the
    bench lock, load 65: 0.68 s warm on the GPU)."""
    from devices import run_on

    _, structure = small_brake()
    static = dj.analysis.static_analysis(structure, tol=1e-12)

    def eigenvalues(structure, static, slip):
        system = dj.analysis.linearize(structure, static, slip_damping=slip)
        return dj.analysis.modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                                          settings=DENSE).eigenvalues

    for slip in (False, True):
        times = {name: run_on(name, eigenvalues, structure, static, slip) for name in ("cpu", "gpu")}
        cpu, gpu = (times[name].result for name in ("cpu", "gpu"))
        assert isinstance(gpu, jax.Array) and {d.platform for d in gpu.devices()} == {"gpu"}
        gap = max(matched(gpu, cpu), matched(cpu, gpu))
        print(f"slip_damping={slip}: the GPU against the CPU {gap:.1e}; "
              + ", ".join(f"{name} first {t.first_s:.1f} s, warm {t.warm_s:.2f} s" for name, t in times.items()))
        assert gap < 1e-10


# ------------------------------------------------------------------------------------- the pin-disc of the thesis
#: The complex modes of case 48 by the formula of the thesis, T^T (I + mu H / 2) (M u'' + C u' + K u) = 0, on the
#: whole constrained basis T (no projection on real modes): the K and M of ANSYS, the C per cell, SciPy alone
#: (`bench/bench_cea_pindisc.py`, its ``"untruncated"``; 03/12): lambda = Re + i Im, 1/s.
CASE_48 = np.array([
    -18.593730647724442 + 4841.76988286552j, -20.21566246481234 + 5094.730652338172j,
    -19.513808565071486 + 5100.086415917225j, -31.300849665364694 + 6936.789865958707j,
    -30.919712432514643 + 6984.392471990595j, -72.90240093800458 + 11451.130201468632j,
    -73.64250160568008 + 11577.668766127426j, -132.8523509951965 + 14601.499803982837j,
    -571.8008488514442 + 18349.382220214968j, 205.22794447532488 + 18354.30940131373j,
    -194.5035981745923 + 18964.315891178525j, -212.67490551312494 + 20305.24008369481j])
#: The unstable mode of the CEA of the thesis on its 200 real modes, with the C per cell (`bench_damping_regions.py`)
#: and with its C dof-wise (its dataset, cea.npz): Hz, 1/s.
THESIS_200 = {"per cell": (2937.5794, 132.5141), "dof-wise": (2937.5605, 132.437)}


def pin_disc_48(root: Path, reference: Path):
    """``(structure, start)``: the pin-disc of the thesis for case 48 (its deck, materials, supports and the C per
    part of notebook 13; its pad bonded on the track, ``method="lagrange"``, mu of the case, the disc turning at 200
    rpm clockwise seen from +z), and a static result built by hand at the active set of the static of the thesis
    (157 pairs sliding, the others open; no static of the whole model, TASK §8)."""
    import json

    from test_linearized import closed

    deck = dj.exchange.read_deck(root / "ansys" / "model.cdb", units="m")
    info = np.load(root / "model_info.npz")
    mesh = dj.model.Mesh.from_deck(deck).with_sets(node_sets={"TRACK": info["contact_disc"]})
    setup = dj.model.Setup(mesh, dj.model.ProductTree.from_deck(deck))
    damped = {"damping_stiffness": 1e-6}                     # the C per part: alpha in each material, beta 1e-6 s
    setup.material("disc", E=130e9, nu=0.21, rho=7110.0, damping_mass=13.0, **damped)
    setup.assign("disc", cells="model/DISC")
    setup.material("blade", E=77e9, nu=0.32, rho=2760.0, damping_mass=38.0, **damped)
    setup.assign("blade", cells="model/LAME")
    setup.material("mass", E=210e9, nu=0.30, rho=7850.0, damping_mass=13.0, **damped)
    setup.assign("mass", cells="model/MASS")
    E_pad = {"x": 2.0e9, "y": 1.7e9, "z": 2.0e9}
    setup.material("pad", law="orthotropic_elastic", rho=2400.0, Ex=E_pad["x"], Ey=E_pad["y"],
                   Ez=E_pad["z"], nu_xy=0.15 * E_pad["x"] / E_pad["y"], nu_yz=0.15 * E_pad["y"] / E_pad["z"],
                   nu_xz=0.15 * E_pad["x"] / E_pad["z"], G_xy=2.0e9 / 2.3, G_yz=1.7e9 / 2.3, G_xz=2.0e9 / 2.3,
                   damping_mass=350.0, **damped)
    setup.assign("pad", cells="model/PATIN")
    setup.elements("all", integration="bbar")
    setup.displacement("clamp", "CL_DISC", x=0.0, y=0.0, z=0.0)
    setup.displacement("ends", ["BC_ENTRE", "BC_SORTI"], x=0.0, y=0.0, z=0.0)
    mu = json.loads((reference / "results/macro/case_00048/parameters.json").read_text())["mu"]
    setup.contact("rub", slave="CONTACTNODE", master="TRACK", friction=mu, method="lagrange", drive="rotation",
                  omega=-2.0 * np.pi * 200.0 / 60.0, axis="z")
    structure = setup.build()
    pairs = np.load(reference / "case48_reference.npz")["pair_pin"]
    active = np.load(reference / "results/macro/case_00048/static.npz")["active_idx"]
    slaves = np.asarray(structure.contact_nodes)
    assert np.isin(pairs[active], slaves).all() and np.unique(slaves).size == slaves.size
    status = np.where(np.isin(slaves, pairs[active]), STATUS["sliding"], STATUS["open"])
    start = closed(structure)
    return structure, start._replace(contact=start.contact._replace(status=jnp.asarray(status)))


@pytest.mark.slow
def test_case_48_of_the_pin_disc():
    """Case 48 of the pin-disc of the author's thesis (``HYTWIN_PINDISC``, ``HYTWIN_PINDISC_REFERENCE``; 337 074 free
    dofs), at the active set of the static of the thesis: `linearize` (the bonds of Lagrange) and Arnoldi at the shift
    -1 kHz x 2 pi, 12 modes. Against the formula of the thesis on its whole constrained basis (`CASE_48`: ANSYS's K
    and M, SciPy), every eigenvalue within 1e-8 (measured 1.3e-10): the unstable mode 2921.1791 Hz, Re 205.2279 1/s,
    its partner 2920.3949 Hz, Re -571.80. Reported, not compared: the CEA of the thesis on 200 real modes (C per cell
    2937.5794 Hz and 132.5141 1/s: -0.56 % and +55 %; its dataset, C dof-wise, 2937.5605 and 132.437), the gap of its
    projection: `bench/bench_cea_pindisc.py` projects on 100, 200, 400 and 800 real modes, Re 74.9, 132.5, 157.2 and
    179.2 1/s (2942.9 to 2929.3 Hz), towards 205.2; the modes below 3 kHz against its cea.npz (5.7e-3). Measured
    (03/12, socket 1, load ~25): 2 min 49 s, 13.6 GB."""
    import time

    root, reference = (os.environ.get(name) for name in ("HYTWIN_PINDISC", "HYTWIN_PINDISC_REFERENCE"))
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    if not reference or not (Path(reference) / "case48_reference.npz").is_file():
        pytest.skip("the reference of the thesis absent: set HYTWIN_PINDISC_REFERENCE to the folder holding "
                    "case48_reference.npz")
    began = time.perf_counter()
    structure, start = pin_disc_48(Path(root), Path(reference))
    assert int((start.contact.status > 0).sum()) == 157
    system = dj.analysis.linearize(structure, start)
    settings = dj.analysis.modal_settings(symmetric=False, sigma=-2.0 * np.pi * 1000.0)
    cea = dj.analysis.modal_analysis(system.stiffness, system.mass, 12, C=system.damping, settings=settings)
    lam = np.asarray(cea.eigenvalues)
    seconds = time.perf_counter() - began
    gap = max(matched(CASE_48, lam), matched(lam, CASE_48))
    j = int(np.argmax(lam.real))
    f, re = lam[j].imag / (2 * np.pi), lam[j].real
    thesis = np.load(Path(reference) / "results/macro/case_00048/cea.npz")
    low = thesis["freq_hz"][(thesis["freq_hz"] > 0.1) & (thesis["freq_hz"] < 3000.0)]
    modes = max(np.abs(lam.imag / (2 * np.pi) - x).min() / x for x in low)
    print(f"case 48: the unstable mode {f:.4f} Hz, Re {re:.4f} 1/s; against the thesis without projection {gap:.1e}; "
          + "; ".join(f"against its CEA on 200 modes ({name}) {f / a - 1:+.2e}, Re {re / b - 1:+.2%}"
                      for name, (a, b) in THESIS_200.items())
          + f"; its modes below 3 kHz {modes:.1e}; {seconds:.0f} s")
    assert gap < 1e-8
    jax.clear_caches()


#: Case 736: the frequency (Hz) and the growth rate (1/s) of the modal coordinate of the mode of the squeal in the
#: transients of `bench/bench_cea_case736.py` with the disc 100 times faster (03/12), at each force (N).
TRANSIENTS_736 = {202.07: (2671.4661, 509.0013), 200.0: (2629.8465, 162.7725)}


@pytest.mark.slow
def test_case_736_of_notebook_13():
    """The CEA of the reduced model of notebook 13 (``HYTWIN_PINDISC``: case 736, the penalty, 50 modes, 1379 dofs),
    pressed at 202.07 N and 200 N (the Newton on "ends.z" of its cell 22), its dense complex modes: the mode of the
    squeal against the growth of its transients (`TRANSIENTS_736`). At 202.07 N: 2671.55 Hz and sigma 509.14 1/s,
    against E1's transient (01/12: 2672.2 Hz, -2.4e-4, within 1e-3; 501.9 1/s, +1.4 %, within 3 %). At both forces,
    against the modal coordinate of the transient with the disc 100 times faster (`bench/bench_cea_case736.py`): sigma
    within 1 % (measured +0.03 % and +0.08 %), the frequency within 1e-3 (3e-5 and 2e-5). At the disc's 200 rpm the
    transient grows 1.4 % and 4.2 % slower: the damping of the direction of the slip, which the CEA omits (the
    decision); E1's "about 190" at 200 N was a fit of the envelope of N, the modal coordinate gives 156.0. ``jax.vmap``
    of the chain over both descents equals the loop within 1e-8 of |lambda| (measured 0, then 3.5e-10 and 2.1e-10 on
    other runs: the rounding of the batched products, amplified by the eigenvalues of a non-normal matrix). Measured
    (03/12, the chain of task RB1, one socket of 10 cores): 4.4 min in all (its basis about 3.4 min: 204 s in notebook
    13), a CEA 15 to 18 s on the CPU."""
    from test_reduced_cache import pin_disc, pressing

    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    reduced = reduction(pin_disc(Path(root)).build(), 50)
    assert reduced.n_dofs == 1379

    def squeal(z):
        static = dj.analysis.static_analysis(reduced, {"ends.z": z})
        system = dj.analysis.linearize(reduced, static)
        lam = dj.analysis.modal_analysis(system.stiffness, system.mass, 40, C=system.damping,
                                         settings=DENSE).eigenvalues
        f = lam.imag / (2 * jnp.pi)
        k = jnp.argmax(jnp.where((f > 2.4e3) & (f < 2.9e3), lam.real, -jnp.inf))
        return lam[k]

    z = jnp.array([pressing(reduced, force)[0] for force in (202.07, 200.0)])
    one = np.array([complex(squeal(x)) for x in z])
    both = np.asarray(jax.vmap(squeal)(z))
    f, sigma = one.imag / (2 * np.pi), one.real
    print(f"case 736: 202.07 N {f[0]:.2f} Hz, sigma {sigma[0]:.2f} 1/s; 200 N {f[1]:.2f} Hz, sigma {sigma[1]:.2f} "
          f"1/s; vmap against the loop {np.abs(both - one).max() / np.abs(one).max():.1e}")
    assert abs(f[0] / 2672.2 - 1.0) < 1e-3 and abs(sigma[0] / 501.9 - 1.0) < 0.03          # E1
    for k, force in enumerate((202.07, 200.0)):
        hz, growth = TRANSIENTS_736[force]
        assert abs(f[k] / hz - 1.0) < 1e-3 and abs(sigma[k] / growth - 1.0) < 0.01, (force, f[k], sigma[k])
    assert np.abs(both - one).max() < 1e-8 * np.abs(one).max()
    jax.clear_caches()


# --------------------------------------------------------------------- the damping of the slip (task T02.10)
#: The drive of the block in the tests of the damping of the slip: along the belt (P V = (1, 2, 0)) and across it (3,
#: along the normal: it does not turn the sliding)
SLANTED = (1.0, 2.0, 3.0)


def slip_chain(structure, values=None, n_modes=6, settings=GENERAL):
    """The CEA by the public entries with the damping of the slip (``slip_damping=True``): ``(static, system, cea)``."""
    static = dj.analysis.static_analysis(structure, values, tol=1e-12)
    system = dj.analysis.linearize(structure, static, slip_damping=True)
    cea = dj.analysis.modal_analysis(system.stiffness, system.mass, n_modes, C=system.damping, settings=settings)
    return static, system, cea


def slip_by_hand(mu, N, V, n) -> np.ndarray:
    """C_i = mu N_i / |P V_i| (P_i - s_i s_i^T) [p, d, d] in NumPy, the damping of the slip of pairs of normal forces N
    [p], drives V [p, d] and normals n [p, d]: P = I - n n^T, s = PV / |PV|."""
    P = np.eye(V.shape[1]) - n[:, :, None] * n[:, None, :]
    PV = np.einsum("pij,pj->pi", P, V)
    size = np.linalg.norm(PV, axis=1)
    s = PV / size[:, None]
    return (mu * N / size)[:, None, None] * (P - s[:, :, None] * s[:, None, :])


def on_the_nodes(structure, nodes, blocks) -> np.ndarray:
    """The matrix [n_free, n_free] of the blocks [len(nodes), d, d] on the free dofs of each node of ``nodes``."""
    d, n = structure.dofmap.dofs_per_node, structure.dofmap.n_free
    out = np.zeros((n, n))
    for node, block in zip(nodes, blocks):
        dofs = np.asarray(structure.dofmap.index[d * node + np.arange(d)])
        free = dofs >= 0
        out[np.ix_(dofs[free], dofs[free])] += block[np.ix_(free, free)]
    return out


def test_the_damping_of_the_slip_by_hand():
    """The block on the belt (3D, a rigid master, the penalty), its drive slanted (1, 2, 3), every pair sliding:
    ``slip_damping=True`` adds to C, on the dofs of each slave node, C_i = mu N_i / |PV| (P - s s^T), N_i the normal
    component of ``static.contact.force`` at the node, P = I - e_z e_z^T, s = PV / |PV| (`slip_by_hand`, NumPy):
    within 1e-12 of the largest (measured 1.8e-16); K_T and M_T are unchanged (bit for bit). The formula is minus
    the derivative of the friction of a transient, mu N P(V - r') / |P(V - r')| in the velocity r' of the slave node:
    against its central differences (NumPy, steps 1e-4 |V|), within 1e-7 of the largest (measured 1.4e-8)."""
    mesh, structure = block_on_a_belt()
    values = {"touch.drive": jnp.array(SLANTED)}
    static = dj.analysis.static_analysis(structure, values, tol=1e-12)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    off = dj.analysis.linearize(structure, static)
    on = dj.analysis.linearize(structure, static, slip_damping=True)
    for got, want in ((on.stiffness, off.stiffness), (on.mass, off.mass)):
        np.testing.assert_array_equal(np.asarray(got.values), np.asarray(want.values))
    bottom = mesh.node_sets["z0"]
    N = np.asarray(static.contact.force)[bottom, 2]
    V = np.broadcast_to(np.array(SLANTED), (bottom.size, 3))
    n = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (bottom.size, 3))
    blocks = slip_by_hand(0.3, N, V, n)
    want = on_the_nodes(structure, bottom, blocks)
    got = dense(on.damping) - dense(off.damping)
    gap = np.abs(got - want).max() / np.abs(want).max()

    def friction(i, rate):
        slip = (np.eye(3) - np.outer(n[i], n[i])) @ (V[i] - rate)
        return 0.3 * N[i] * slip / np.linalg.norm(slip)

    h = 1e-4 * np.linalg.norm(SLANTED)
    worst = 0.0
    for i in range(bottom.size):
        fd = -np.stack([(friction(i, h * e) - friction(i, -h * e)) / (2 * h) for e in np.eye(3)], axis=1)
        worst = max(worst, float(np.abs(fd - blocks[i]).max() / np.abs(blocks).max()))
    print(f"the damping of the slip by hand: {gap:.1e}; the formula against the differences of the friction "
          f"{worst:.1e}")
    assert gap < 1e-12 and worst < 1e-7


def free_columns(structure, G):
    """The rows G [n_pairs d, n_nodes d] (every dof) on the free dofs [n_pairs d, n_free] (dense)."""
    index = np.asarray(structure.dofmap.index)
    out = np.zeros((G.shape[0], structure.dofmap.n_free))
    out[:, index[index >= 0]] = G.toarray()[:, index >= 0]
    return out


def test_the_damping_of_the_slip_on_a_deformable_master():
    """The small brake (744 free dofs, the pad on the disc, no damping declared), every pair sliding: with
    ``slip_damping=True`` its damping C_T (None without) is G^T blockdiag(C_i) G, G the rows of the pairs
    (`_relative_rows`, the slave node minus the nodes of its master facet), C_i = mu N_i / |PV_i| (P - s_i s_i^T), V_i =
    omega e_z x x_i the matter of the disc under slave node i, N_i the normal component of ``static.contact.force``
    there, P = I - e_z e_z^T, in NumPy: within 1e-12 of the largest (measured 2.2e-16). A translation of the pad
    and the disc together moves no pair: C_T times it is zero, within 1e-12 of |C_T| (measured 1.7e-16), the disc
    held at its bottom face (at its hub, the clamped inner nodes of the facets of the pairs from r = 50 to 85 mm do
    not move with the others)."""
    mesh, structure = small_brake()
    static = dj.analysis.static_analysis(structure, tol=1e-12)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    assert dj.analysis.linearize(structure, static).damping is None
    system = dj.analysis.linearize(structure, static, slip_damping=True)
    got = dense(system.damping)
    slaves = np.asarray(structure.contact_nodes)
    x = mesh.nodes[slaves]
    V = -BRAKE_OMEGA * np.stack([-x[:, 1], x[:, 0], np.zeros(slaves.size)], axis=1)
    n = np.broadcast_to(np.array([0.0, 0.0, 1.0]), x.shape)
    blocks = slip_by_hand(BRAKE_MU, np.asarray(static.contact.force)[slaves, 2], V, n)
    G = free_columns(structure, model_contact._relative_rows(structure))
    want = G.T @ sla.block_diag(*blocks) @ G
    gap = np.abs(got - want).max() / np.abs(want).max()
    _, bottom = small_brake(held="lower_z0")
    across = dense(dj.analysis.linearize(bottom, dj.analysis.static_analysis(bottom, tol=1e-12),
                                         slip_damping=True).damping)
    moved = 0.0
    for j in range(3):
        u = np.zeros((mesh.n_nodes, 3))
        u[:, j] = 1.0
        u = np.asarray(bottom.dofmap.restrict(jnp.asarray(u)))
        moved = max(moved, float(np.abs(across @ u).max() / (np.abs(across).max() * np.abs(u).max())))
    print(f"the damping of the slip on the disc: against G^T blockdiag(C_i) G {gap:.1e}; a translation {moved:.1e}")
    assert gap < 1e-12 and moved < 1e-12


def test_the_damping_of_the_slip_with_lagrange():
    """The block bonded on the belt (``method="lagrange"``, Rayleigh's damping), its drive slanted (1, 2, 3), every
    pair sliding, ``slip_damping=True``: every mode of the chain (the dense method) against the projection of
    Petrov-Galerkin of NumPy (T = null_space of the rows n, W = null_space of the rows n + mu s; W^T K T, W^T M T and
    W^T (C + C_slip) T, C_slip the blocks mu N_i / |PV| (P - s s^T) on the slave nodes, N_i the multiplier, the normal
    component of ``static.contact.force``), the physical ones (the lowest |lambda|, as many as the projection has),
    each to the closest of the other, both ways: within 1e-10 (measured 6.8e-15); without the option, others (by
    1.0 of the largest). On this light block (rho 1e-3, 72 free dofs) the slip damps 4 modes beyond their critical
    damping: 8 real eigenvalues, as in the projection (their order against Im lambda = 0 is arbitrary: matched, not
    sorted)."""
    mesh, structure = block_on_a_belt("lagrange")
    static, system, _ = slip_chain(structure, {"touch.drive": jnp.array(SLANTED)}, n_modes=6)
    np.testing.assert_array_equal(np.asarray(static.contact.status), STATUS["sliding"])
    bottom = mesh.node_sets["z0"]
    K, M, C_ = (dense(m) for m in (structure.stiffness(), structure.mass(), structure.damping()))
    N = np.asarray(static.contact.force)[bottom, 2]
    V = np.broadcast_to(np.array(SLANTED), (bottom.size, 3))
    n = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (bottom.size, 3))
    slip = on_the_nodes(structure, bottom, slip_by_hand(0.3, N, V, n))
    s = np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)
    T = sla.null_space(free_rows(structure, bottom, (0.0, 0.0, 1.0)))
    W = sla.null_space(free_rows(structure, bottom, 0.3 * s + np.array([0.0, 0.0, 1.0])))
    want = state_form(W.T @ K @ T, W.T @ M @ T, W.T @ (C_ + slip) @ T)
    every = dj.analysis.modal_analysis(system.stiffness, system.mass, system.stiffness.n, C=system.damping,
                                       settings=DENSE)
    lam = np.asarray(every.eigenvalues)
    physical = lam[np.argsort(np.abs(lam))][:want.size]            # the spurious modes of the bonds far above
    gap = max(matched(want, physical), matched(physical, want))
    without = state_form(W.T @ K @ T, W.T @ M @ T, W.T @ C_ @ T)
    apart = matched(without, physical)
    real = int(np.sum(np.abs(want.imag) < 1e-9 * np.abs(want).max()))
    print(f"the damping of the slip with lagrange: every mode against Petrov-Galerkin {gap:.1e} ({want.size} "
          f"eigenvalues, {real} real); without the option {apart:.1e}")
    assert gap < 1e-10 and apart > 1e3 * 1e-10


def test_the_damping_of_the_slip_its_properties(caplog):
    """The block on the belt with ``slip_damping=True``: (a) the drive 1e-6 times smaller (the same static: the
    sliding is steady), the damping of the slip C_T - C 1e6 times larger, within 1e-12 (measured 3.5e-16); (b) a drive
    zero or along the normal: the pairs stuck, no term (C_T = C, bit for bit), no NaN, the derivative of sum C_T in the
    drive by ``jax.grad`` finite; (c) in plane (the belt) the term is zero (P - s s^T = 0) and not added: C_T is C
    bit for bit with Rayleigh's damping, None without a damping (a zero C_T would take the state space of 2n), the
    INFO message says so; (d) ``slip_damping=False`` is the default, bit for bit; without a drive, C_T = C, and
    without a contact the matrices of the structure, no refusal; the INFO message says whether the term is taken;
    (e) a ``slip_damping`` that is not True or False is refused (a structure, a reduced model); (f) the system with
    the option passes ``jax.eval_shape`` (the shapes of the system itself) and ``repr``."""
    mesh, structure = block_on_a_belt()

    def term(drive):
        static = dj.analysis.static_analysis(structure, {"touch.drive": jnp.asarray(drive)}, tol=1e-12)
        on = dj.analysis.linearize(structure, static, slip_damping=True)
        off = dj.analysis.linearize(structure, static)
        return static, on, off, dense(on.damping) - dense(off.damping)

    _, _, _, unit = term(SLANTED)
    _, _, _, slow = term(1e-6 * np.array(SLANTED))
    scaled = np.abs(slow - 1e6 * unit).max() / np.abs(1e6 * unit).max()
    for drive in ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
        static, on, off, _ = term(drive)
        assert not (np.asarray(static.contact.status) == STATUS["sliding"]).all()
        np.testing.assert_array_equal(np.asarray(on.damping.values), np.asarray(off.damping.values))

        def total(drive):
            static = dj.analysis.static_analysis(structure, {"touch.drive": drive}, tol=1e-12)
            return jnp.sum(dj.analysis.linearize(structure, static, slip_damping=True).damping.values)

        slope = np.asarray(jax.grad(total)(jnp.asarray(drive)))
        assert np.isfinite(np.asarray(on.damping.values)).all() and np.isfinite(slope).all(), (drive, slope)
    print(f"the damping of the slip: the drive 1e-6 times {scaled:.1e}")
    assert scaled < 1e-12
    _, plane = belt(damping=RAYLEIGH)
    static = dj.analysis.static_analysis(plane, tol=1e-12)
    with caplog.at_level("INFO", logger="dyna_jax.analysis.linearized"):
        flat = dj.analysis.linearize(plane, static, slip_damping=True)
    assert "slip_damping=True: in plane the damping of the slip is zero (P - s s^T = 0), C_T is C" in caplog.text
    np.testing.assert_array_equal(np.asarray(flat.damping.values),
                                  np.asarray(dj.analysis.linearize(plane, static).damping.values))
    _, plane = belt()
    assert dj.analysis.linearize(plane, dj.analysis.static_analysis(plane, tol=1e-12), slip_damping=True).damping \
        is None
    caplog.clear()
    static = dj.analysis.static_analysis(structure, tol=1e-12)
    default = dj.analysis.linearize(structure, static)
    off = dj.analysis.linearize(structure, static, slip_damping=False)
    for name in ("stiffness", "mass", "damping"):
        np.testing.assert_array_equal(np.asarray(getattr(default, name).values), np.asarray(getattr(off, name).values))
    _, rubbed = solid_belt()                                           # mu and a drive, then neither
    setup_free = dj.model.Setup(box(2, 2, 1, 1.0, 0.6, 0.4))
    setup_free.material("polymer", E=E, nu=NU, rho=1e-3)
    setup_free.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup_free.rigid("belt", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup_free.contact("touch", slave="z0", master="belt", friction=0.3)
    setup_free.damping(mass=10.0, stiffness=1e-5)
    undriven = setup_free.build()
    held = dj.analysis.static_analysis(undriven, tol=1e-12)
    with caplog.at_level("INFO", logger="dyna_jax.analysis.linearized"):
        on = dj.analysis.linearize(undriven, held, slip_damping=True)
    assert "slip_damping=True: no contact with friction and a drive, no damping of the slip" in caplog.text
    np.testing.assert_array_equal(np.asarray(on.damping.values),
                                  np.asarray(dj.analysis.linearize(undriven, held).damping.values))
    caplog.clear()
    with caplog.at_level("INFO", logger="dyna_jax.analysis.linearized"):
        dj.analysis.linearize(rubbed, dj.analysis.static_analysis(rubbed, tol=1e-12), slip_damping=True)
    assert "the damping of the slip in C_T (slip_damping=True: mu N / |PV| across the sliding of each pair)" \
        in caplog.text
    bare_setup = dj.model.Setup(rectangle(2, 2, 1.0, 1.0))
    bare_setup.material("polymer", E=E, nu=NU, rho=1e-9)
    bare_setup.elements("bodies", formulation="plane_strain")
    bare_setup.displacement("hold", nodes="y0", x=0.0, y=0.0)
    alone = bare_setup.build()
    system = dj.analysis.linearize(alone, dj.analysis.static_analysis(alone), slip_damping=True)
    assert system.damping is None and system.symmetric
    with raises(TypeError, "linearize: slip_damping is True or False, got 1"):
        dj.analysis.linearize(structure, static, slip_damping=1)
    from functools import partial

    system = dj.analysis.linearize(structure, static, slip_damping=True)
    shapes = jax.eval_shape(partial(dj.analysis.linearize, slip_damping=True), structure, static)
    assert jax.tree.map(lambda a: (a.shape, a.dtype), shapes) == jax.tree.map(lambda a: (a.shape, a.dtype), system)
    assert repr(system).startswith("LinearizedSystem(")
    reduced = reduction(structure, complete=True)
    with raises(TypeError, "linearize: slip_damping is True or False, got 'yes'"):
        dj.analysis.linearize(reduced, dj.analysis.static_analysis(reduced, tol=1e-12), slip_damping="yes")


def test_the_damping_of_the_slip_of_a_reduced_model(reduced_block):
    """`linearize` of a reduced model with ``slip_damping=True``: C_r + W^T blockdiag(C_i) W. With a complete basis,
    its 10 lowest complex modes equal those of the structure with the option within 1e-11 (measured 9.6e-15), and
    differ from those without it (by 1.0 of the largest)."""
    structure, reduced, (_, pressed) = reduced_block
    _, _, cea = slip_chain(structure, n_modes=10, settings=DENSE)
    shrunk = dj.analysis.linearize(reduced, pressed, slip_damping=True)
    small = dj.analysis.modal_analysis(shrunk.stiffness, shrunk.mass, 10, C=shrunk.damping, settings=DENSE)
    lam, want = np.asarray(small.eigenvalues), np.asarray(cea.eigenvalues)
    gap = max(matched(lam, want), matched(want, lam))
    plain = dj.analysis.linearize(reduced, pressed)
    without = dj.analysis.modal_analysis(plain.stiffness, plain.mass, 10, C=plain.damping, settings=DENSE).eigenvalues
    apart = matched(np.asarray(without), lam)
    print(f"the damping of the slip of a reduced model, a complete basis: {gap:.1e}; without the option {apart:.1e}")
    assert gap < 1e-11 and apart > 1e3 * 1e-11


@pytest.mark.slow
def test_the_damping_of_the_slip_its_derivatives():
    """The small brake with ``slip_damping=True``: sigma, the largest Re lambda of its 20 lowest modes (Arnoldi; the
    pair of the disc, 291.21 1/s at mu 0.4 and 10 rev/s against 683.0 without the option), in mu
    ("rub.friction"), the speed of the disc ("rub.omega") and the descent of the pad ("press.z": sigma depends on the
    pressing now, by N), at fixed statuses (every pair sliding): ``jax.jacrev`` against central differences (steps
    1e-4 x, by ``jax.vmap``; the errors times x, over the largest |d sigma / d ln x|) within 1e-5 (measured 1.8e-7),
    ``jax.jvp`` equal to it within 1e-10 (measured 4.6e-14). sigma(omega) over 4 speeds by ``jax.vmap`` (the option
    closed by ``functools.partial``) equals the loop within 1e-10 of the largest (measured
    2.6e-11: 185.53, 291.21, 444.90 and 569.45 1/s at 5, 10, 20 and 40 rev/s)."""
    from functools import partial

    _, structure = small_brake()
    names = ("rub.friction", "rub.omega", "press.z")
    x0 = jnp.array([BRAKE_MU, -BRAKE_OMEGA, -2e-5])
    linearize = partial(dj.analysis.linearize, slip_damping=True)

    def sigma(x):
        static = dj.analysis.static_analysis(structure, dict(zip(names, x)), tol=1e-12)
        system = linearize(structure, static)
        lam = dj.analysis.modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                                         settings=GENERAL).eigenvalues
        return jnp.max(lam.real), static.contact.status

    at, status = sigma(x0)
    np.testing.assert_array_equal(np.asarray(status), STATUS["sliding"])

    def rate(x):
        return sigma(x)[0]

    gradient = np.asarray(jax.jacrev(rate)(x0))
    steps = 1e-4 * np.abs(np.asarray(x0))
    shifted = np.asarray(x0) + np.concatenate([np.diag(steps), -np.diag(steps)])
    values = np.asarray(jax.vmap(rate)(jnp.asarray(shifted)))
    fd = (values[:len(names)] - values[len(names):]) / (2 * steps)
    scaled = np.abs(gradient * np.asarray(x0))
    worst = float(np.max(np.abs(gradient - fd) * np.abs(np.asarray(x0))) / scaled.max())
    direction = jnp.array([0.3, -0.7, 0.2]) * jnp.abs(x0)
    forward = float(jax.jvp(rate, (x0,), (direction,))[1])
    reverse = float(gradient @ np.asarray(direction))
    omegas = -BRAKE_OMEGA * jnp.array([0.5, 1.0, 2.0, 4.0])
    batch = np.asarray(jax.vmap(lambda w: rate(x0.at[1].set(w)))(omegas))
    loop = np.array([float(rate(x0.at[1].set(w))) for w in omegas])
    apart = float(np.abs(batch - loop).max() / np.abs(loop).max())
    print(f"the damping of the slip, its derivatives: sigma {float(at):.2f} 1/s, grad {dict(zip(names, gradient))}, "
          f"against central differences {worst:.1e}, jvp against grad {abs(forward / reverse - 1):.1e}; "
          f"sigma(omega) {np.round(loop, 2).tolist()}, vmap against the loop {apart:.1e}")
    assert worst < 1e-5 and abs(forward / reverse - 1.0) < 1e-10 and apart < 1e-10


@pytest.mark.slow
def test_the_damping_of_the_slip_against_the_transient_of_the_brake():
    """The brake of notebook 15 (the small brake, Rayleigh's mass damping 600 1/s), its fastest mode (41.94 kHz, sigma
    12 728.9 1/s without the option): kicked along it (Re(lambda phi), 0.1 mm/s at most), the transient from the
    static (60 steps per period, 6 / sigma), its modal coordinate eta = psi^T ((lambda M + C) u + M v), lambda and psi
    of the CEA **with** the option (``slip_damping=True``), its rate fitted where sigma t >= 1, at the disc's 10 rev/s
    and at 1000 rev/s (the static of each speed, the start of its transient): sigma of the option within 1 % of the
    rate (measured 11 855.1 against 11 817.9 1/s, +0.32 %, and 12 714.5 against 12 657.1, +0.45 %), against +7.71 %
    and +0.57 % without it (T02.5: the transient -7.4 % and -0.6 % below sigma, the rest at 1000 rev/s the error of
    the steps); at 10 rev/s the option removes more than half the gap. omega tau = omega mu N / (k |PV|), the Maxwell
    element of the slip and the tangential penalty, at most 1.0e-3 and 1.0e-5 (below 1e-2: the dashpot alone holds)."""
    mesh, brake = small_brake(damping=(600.0, 0.0), kick=True)
    n = brake.dofmap.n_free
    slaves = np.asarray(brake.contact_nodes)
    k = np.asarray(jnp.concatenate(model_contact._stiffnesses(brake, brake.values)))
    radius = np.linalg.norm(mesh.nodes[slaves, :2], axis=1)
    settings = dj.analysis.transient_settings(tol=1e-12)
    restrict = jax.vmap(brake.dofmap.restrict)                   # [steps, nodes, 3] -> [steps, n]
    gaps, report = {}, []
    for speed in (10.0, 1000.0):
        values = {"rub.omega": -2.0 * np.pi * speed}
        static = dj.analysis.static_analysis(brake, values, tol=1e-12)
        sigmas = {}
        for option in (False, True):
            system = dj.analysis.linearize(brake, static, slip_damping=option)
            every = dj.analysis.modal_analysis(system.stiffness, system.mass, n, C=system.damping, settings=DENSE)
            sigmas[option] = float(np.asarray(every.eigenvalues).real.max())
        lam = np.asarray(every.eigenvalues)
        j = int(np.argmax(lam.real))
        sigma = lam[j].real
        shape = np.asarray(brake.dofmap.expand(system.free_dofs(every.modes[:, j])))
        velocity = np.real(lam[j] * shape)
        velocity *= 1e-4 / np.abs(velocity).max()
        kick = {f"kick.{c}": velocity[:, i] for i, c in enumerate("xyz")}
        period = 2.0 * np.pi / lam[j].imag
        t = jnp.arange(int(6.0 / sigma / (period / 60)) + 1) * period / 60
        run = dj.analysis.transient_analysis(brake, {**kick, **values}, {"time": t}, static, settings=settings)
        np.testing.assert_array_equal(np.asarray(run.contact.status)[1:], STATUS["sliding"])
        u = restrict(run.displacement - static.displacement).T
        v = restrict(run.velocity).T
        psi = every.left_modes[:, j]
        eta = np.asarray(psi @ (lam[j] * (system.mass @ u) + system.damping @ u + system.mass @ v))
        time = np.asarray(t)
        fit = time * sigma >= 1.0
        rate = np.polyfit(time[fit], np.log(np.abs(eta[fit])), 1)[0]
        gaps[speed] = (sigmas[True] / rate - 1.0, sigmas[False] / rate - 1.0)
        tau = 0.4 * np.asarray(static.contact.force)[slaves, 2] / (k * 2.0 * np.pi * speed * radius)
        report.append(f"{speed:g} rev/s: the transient {rate:.1f} 1/s, sigma with the option {sigmas[True]:.1f} "
                      f"({gaps[speed][0]:+.2%}), without {sigmas[False]:.1f} ({gaps[speed][1]:+.2%}); omega tau at "
                      f"most {lam[j].imag * tau.max():.1e}")
        assert lam[j].imag * tau.max() < 1e-2
    print("the damping of the slip against the transient of the brake: " + "; ".join(report))
    assert all(abs(with_option) < 0.01 for with_option, _ in gaps.values())
    assert abs(gaps[10.0][0]) < 0.5 * abs(gaps[10.0][1])


#: Case 736: the frequency (Hz) and the growth rate (1/s) of the modal coordinate of the mode of the squeal in the
#: transients of `bench/bench_cea_case736.py` at the disc's 200 rpm (03/12), at each force (N).
TRANSIENTS_200_RPM = {202.07: (2672.1898, 502.1853), 200.0: (2632.7504, 156.0236)}


@pytest.mark.slow
def test_the_damping_of_the_slip_on_case_736():
    """The reduced model of notebook 13 (``HYTWIN_PINDISC``: case 736, the penalty, 50 modes, 1379 dofs) pressed at
    202.07 N and 200 N, with ``slip_damping=True``: the mode of the squeal against the modal coordinate of the
    transients of `bench/bench_cea_case736.py` at the disc's 200 rpm (`TRANSIENTS_200_RPM`): sigma within 0.5 %
    (measured -0.009 % and +0.17 %, against +1.39 % and +4.42 % without the option), the frequency within 1e-3
    (measured 4.5e-5 and 2.2e-4); with the disc 100 times faster ("rub.drive" x 100), against those of
    `TRANSIENTS_736` within 1 % (measured +0.010 % and +0.005 %, the frequency 3.5e-5 and 3.6e-5). Measured: 700 s in
    all (socket 1 of a machine loaded at 65, 04/12; its basis about 3.5 min), `linearize` of the reduced model 61 ms
    warm with the option, 32 ms without."""
    from test_reduced_cache import pin_disc, pressing

    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    import time

    began = time.perf_counter()
    reduced = reduction(pin_disc(Path(root)).build(), 50)
    assert reduced.n_dofs == 1379
    drive = jnp.asarray(reduced.structure.values["rub.drive"])

    def squeal(values):
        static = dj.analysis.static_analysis(reduced, values)
        system = dj.analysis.linearize(reduced, static, slip_damping=True)
        lam = dj.analysis.modal_analysis(system.stiffness, system.mass, 40, C=system.damping,
                                         settings=DENSE).eigenvalues
        f = lam.imag / (2 * jnp.pi)
        k = jnp.argmax(jnp.where((f > 2.4e3) & (f < 2.9e3), lam.real, -jnp.inf))
        return complex(lam[k])

    report = []
    for force in (202.07, 200.0):
        z = jnp.asarray(pressing(reduced, force)[0])
        for times, reference, tolerance in ((1.0, TRANSIENTS_200_RPM, 0.005), (100.0, TRANSIENTS_736, 0.01)):
            lam = squeal({"ends.z": z, "rub.drive": times * drive})
            f, sigma = lam.imag / (2 * np.pi), lam.real
            hz, growth = reference[force]
            report.append(f"{force} N, the disc x{times:g}: sigma {sigma:.2f} 1/s ({sigma / growth - 1:+.3%}), "
                          f"{f:.2f} Hz ({f / hz - 1:+.1e})")
            assert abs(f / hz - 1.0) < 1e-3 and abs(sigma / growth - 1.0) < tolerance, report[-1]
    print("the damping of the slip on case 736: " + "; ".join(report)
          + f"; {time.perf_counter() - began:.0f} s")
    jax.clear_caches()
