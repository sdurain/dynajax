"""Linear relations between dofs (`model.Setup.constraint`, task T05.1) and the support driven by a force
(``Setup.displacement(..., z_force=)``, task E5): the master-slave elimination u = T q + u_0 through the assembly, the
static analysis (penalty, augmented Lagrangian, Lagrange multipliers), the modes, the implicit and explicit transient
analyses, the harmonic analysis and the reduced model.

The oracles are independent of the relations: the same geometry meshed in one piece (conformal: shared nodes, no
relation), T^T K T written by hand in NumPy from the equations, a rotated block on an ordinary support, the closed form
of bars of nu = 0, the imposed descent of today for the support driven by a force (its reaction the force), finite
differences, and for the Lagrange multipliers the augmented Lagrangian; the pin-disc of notebook 13 (``--slow``,
``HYTWIN_PINDISC``) against the Newton of its cell 22.
"""
import json
import logging
import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box, rectangle
from disc import combine
from dyna_jax.analysis import _explicit
from dyna_jax.assembly import Assembler
from devices import run_on
from helpers import STEEL, reduction

E_ZERO = {"E": 210e9, "nu": 0.0, "rho": 7850.0}       # nu = 0: the bars in uniaxial stress exactly
RAYLEIGH = {"mass": 5.0, "stiffness": 1e-6}            # alpha (1/s) and beta (s): the damping of the harmonic tests
PHASE = 0.7                                             # radians: the phase of their loads


def relative(a, b) -> float:
    """max |a - b| / max |b|."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def matched(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """For each point of ``src``, the index of the point of ``dst`` at the same place (to 1e-9)."""
    index = np.array([int(np.argmin(np.linalg.norm(dst - p, axis=1))) for p in src])
    assert np.abs(dst[index] - src).max() < 1e-9
    return index


# ------------------------------------------------------------------------------------- two bars tied together
def tied_bars(material=STEEL, value=None, contact=False):
    """``(tied, conformal, node_map)``: two hex8 bars 1 x 0.25 x 0.25 of 4 cells, end to end (`meshes/disc.py::
    combine`: their interface nodes coincide, not shared), each node of the face x = 1 of the second ("b.x0", the
    slave) tied to its coincident node of the first ("a.x1") by 3 equations u_b - u_a = 0 (one declaration per pair,
    ``value`` the second member of those along x when given); and the same geometry as one bar of 8 cells (shared
    nodes, no relation). Both clamped at x = 0 and pulled at x = 2 by "pull" (1 kN along -y); ``node_map`` the node of
    the conformal mesh at each node of the tied one. Setups, not built."""
    a = box(4, 1, 1, 1.0, 0.25, 0.25)
    b = box(4, 1, 1, 1.0, 0.25, 0.25, origin=(1.0, 0.0, 0.0))
    tied_mesh = combine({"a": a, "b": b})
    ia = tied_mesh.node_sets["a.x1"]
    ib = tied_mesh.node_sets["b.x0"][matched(tied_mesh.nodes[ia], tied_mesh.nodes[tied_mesh.node_sets["b.x0"]])]
    tied = dj.model.Setup(tied_mesh)
    tied.material("steel", **material)
    tied.displacement("clamp", nodes="a.x0", x=0.0, y=0.0, z=0.0)
    for k, (na, nb) in enumerate(zip(ia, ib)):
        for c in "xyz":
            kw = {"value": value} if (value is not None and c == "x") else {}
            tied.constraint(f"tie{k}{c}", [([int(nb)], c, 1.0), ([int(na)], c, -1.0)], **kw)
    tied.force("pull", nodes="b.x1", y=-1000.0)
    one = box(8, 1, 1, 2.0, 0.25, 0.25)
    conformal = dj.model.Setup(one)
    conformal.material("steel", **material)
    conformal.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    conformal.force("pull", nodes="x1", y=-1000.0)
    return tied, conformal, matched(tied_mesh.nodes, one.nodes)


@pytest.fixture(scope="module")
def bars():
    """The built `tied_bars`: ``(tied, conformal, node_map)``."""
    tied, conformal, node_map = tied_bars()
    return tied.build(), conformal.build(), node_map


def test_tied_bars_equal_the_conformal_mesh(bars):
    """Test 1 of T05.1: the bars tied by 48 equations (16 pairs, 3 components) against one bar of shared nodes: the
    displacements, the reactions and the reduced stiffness (its free dofs mapped onto those of the conformal mesh:
    the masters of the ties are the nodes of "a.x1") equal to 1e-12 relative (measured 1.1e-13, 1.6e-13 and
    2e-15)."""
    tied, conformal, node_map = bars
    assert tied.dofmap.n_free == conformal.dofmap.n_free == 3 * (conformal.dofmap.n_nodes - 4)
    static = [dj.analysis.static_analysis(s) for s in (tied, conformal)]
    u, u1 = (np.asarray(r.displacement) for r in static)
    assert relative(u, u1[node_map]) < 1e-12
    assert relative(static[0].reactions, np.asarray(static[1].reactions)[node_map]) < 1e-12
    free = tied.dofmap.free
    mapped = conformal.dofmap.index[3 * node_map[free // 3] + free % 3]
    assert (mapped >= 0).all() and np.unique(mapped).size == mapped.size
    K, K1 = (s.stiffness().to_scipy().toarray() for s in (tied, conformal))
    assert relative(K, K1[np.ix_(mapped, mapped)]) < 1e-12


def test_without_relations_the_assembly_is_that_of_today(bars):
    """Test 13 of T05.1: without relation the assembler has no weights (the code of today runs, bit for bit); with
    relations, a weight per assembled term."""
    tied, conformal, _ = bars
    assert conformal.assembler.weights is None and conformal.dofmap._relations is None
    assert tied.assembler.weights is not None
    assert isinstance(tied.assembler, Assembler)


# -------------------------------------------------------------------------------- T^T K T written by hand
def small_block(relations: bool, harmonic: bool = False):
    """A hex8 block 1 x 0.5 x 0.5 of 2 x 1 x 1 cells clamped at x = 0, pushed by "push" on x = 1 (y = 1 kN); with
    ``relations``: u_y = u_z / 2 at each node of x = 1 ("slope", 4 equations) and 2 u_x(5) + u_x(2) = 1e-4
    ("offset": node 5 is at x = 1, y = 0.5, z = 0, node 2 at x = 1, y = 0, z = 0; the slave u_x(5)); with
    ``harmonic``, Rayleigh's damping `RAYLEIGH` and "push" of phase `PHASE`."""
    mesh = box(2, 1, 1, 1.0, 0.5, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("push", nodes="x1", y=1000.0, **({"phase": PHASE} if harmonic else {}))
    if harmonic:
        setup.damping(**RAYLEIGH)
    if relations:
        setup.constraint("slope", [("x1", "y", 1.0), ("x1", "z", -0.5)])
        setup.constraint("offset", [([5], "x", 2.0), ([2], "x", 1.0)], value=1e-4)
    return mesh, setup.build()


def by_hand(plain, related):
    """T [n_free plain, n_free related] and u_0 [n_free plain] of the relations of `small_block`, written in NumPy from
    the equations: identity on the free dofs, u_s = (v - sum c_k u_k) / c_s on each slave."""
    mesh = box(2, 1, 1, 1.0, 0.5, 0.5)
    x1 = mesh.node_sets["x1"]
    equations = [([(3 * n + 1, 1.0), (3 * n + 2, -0.5)], 0.0) for n in x1]
    equations.append(([(3 * 5 + 0, 2.0), (3 * 2 + 0, 1.0)], 1e-4))
    at_plain = plain.dofmap.index
    at_related = related.dofmap.index
    T = np.zeros((plain.dofmap.n_free, related.dofmap.n_free))
    u0 = np.zeros(plain.dofmap.n_free)
    for g in related.dofmap.free:
        T[at_plain[g], at_related[g]] = 1.0
    for terms, value in equations:
        (slave, c_s), others = terms[0], terms[1:]
        for g, c in others:
            T[at_plain[slave], at_related[g]] = -c / c_s
        u0[at_plain[slave]] = value / c_s
    return T, u0


def test_the_reduced_operators_are_those_written_by_hand():
    """Test 2 of T05.1: T^T K T, T^T M T and T^T (f - K u_0) of the structure without relation, T and u_0 written in
    NumPy from the equations (`by_hand`), against ``stiffness()``, ``mass()`` and ``load()`` of the structure with
    relations: 1e-13 relative (measured 4e-16, 3e-16 and 2e-16)."""
    _, plain = small_block(False)
    _, related = small_block(True)
    T, u0 = by_hand(plain, related)
    K, M, f = (np.asarray(a) for a in (plain.stiffness().to_scipy().toarray(), plain.mass().to_scipy().toarray(),
                                       plain.load()))
    assert relative(related.stiffness().to_scipy().toarray(), T.T @ K @ T) < 1e-13
    assert relative(related.mass().to_scipy().toarray(), T.T @ M @ T) < 1e-13
    assert relative(related.load(), T.T @ (f - K @ u0)) < 1e-13


def test_the_modes_are_those_of_the_reduced_matrices_written_by_hand(bars):
    """Test 7 of T05.1: the 6 lowest frequencies of `small_block` with relations by ``modal_analysis`` against SciPy's
    ``eigh`` of T^T K T and T^T M T written by hand (1e-10 relative, measured 2e-15); those of the tied bars against
    the conformal mesh (1e-10, measured 4e-15); ``dofmap.expand`` of a mode satisfies the homogeneous relations."""
    _, plain = small_block(False)
    _, related = small_block(True)
    T, _ = by_hand(plain, related)
    K, M = (plain.stiffness().to_scipy().toarray(), plain.mass().to_scipy().toarray())
    expected = np.sqrt(scipy.linalg.eigh(T.T @ K @ T, T.T @ M @ T, eigvals_only=True)[:6]) / (2 * np.pi)
    modes = dj.analysis.modal_analysis(related.stiffness(), related.mass(), 6)
    assert relative(modes.frequencies, expected) < 1e-10
    shape = np.asarray(related.dofmap.expand(modes.modes[:, 0]))
    x1 = box(2, 1, 1, 1.0, 0.5, 0.5).node_sets["x1"]
    assert np.abs(shape[x1, 1] - 0.5 * shape[x1, 2]).max() < 1e-12 * np.abs(shape).max()
    tied, conformal, _ = bars
    pair = [dj.analysis.modal_analysis(s.stiffness(), s.mass(), 6).frequencies for s in (tied, conformal)]
    assert relative(*pair) < 1e-10


def test_the_complex_modes_are_those_of_the_reduced_matrices_written_by_hand():
    """The complex modes (task T02.3, merged into main while E5 was in progress) of the damped `small_block` with its
    relations: ``structure.damping()`` is T^T C T (C = alpha M + beta K of the block without relation, T written by
    hand), and the 4 lowest eigenvalues of ``modal_analysis(K_q, M_q, 4, C=C_q)`` are the closed form of Rayleigh's
    damping, lambda = -xi omega + i omega sqrt(1 - xi^2), xi = alpha / (2 omega) + beta omega / 2, omega^2 those of
    SciPy's ``eigh`` of T^T K T, T^T M T (QZ on the unbalanced state pencil of these steel matrices is 4e-7 off);
    ``dofmap.expand`` of a complex mode satisfies the homogeneous relations. Tolerance 1e-10 (measured 3e-15; C_q
    1e-16)."""
    _, plain = small_block(False, harmonic=True)
    _, related = small_block(True, harmonic=True)
    T, _ = by_hand(plain, related)
    K, M = plain.stiffness().to_scipy().toarray(), plain.mass().to_scipy().toarray()
    C = RAYLEIGH["mass"] * M + RAYLEIGH["stiffness"] * K
    Kq, Mq, Cq = T.T @ K @ T, T.T @ M @ T, T.T @ C @ T
    assert relative(related.damping().to_scipy().toarray(), Cq) < 1e-13
    omega = np.sqrt(scipy.linalg.eigh(Kq, Mq, eigvals_only=True)[:4])
    xi = RAYLEIGH["mass"] / (2 * omega) + RAYLEIGH["stiffness"] * omega / 2
    expected = -xi * omega + 1j * omega * np.sqrt(1 - xi ** 2)
    modes = dj.analysis.modal_analysis(related.stiffness(), related.mass(), 4, C=related.damping())
    found = np.asarray(modes.eigenvalues)
    assert relative(found[np.argsort(found.imag)], expected) < 1e-10
    shape = np.asarray(related.dofmap.expand(modes.modes[:, 0]))
    x1 = box(2, 1, 1, 1.0, 0.5, 0.5).node_sets["x1"]
    assert np.abs(shape[x1, 1] - 0.5 * shape[x1, 2]).max() < 1e-12 * np.abs(shape).max()


# ------------------------------------------------------------------------------------------- an oblique support
def test_an_oblique_support_equals_the_rotated_block():
    """Test 3 of T05.1: a block whose face x = 0 slides on the plane of normal (cos a, sin a, 0) (the relation cos a
    u_x + sin a u_y = 0 at each of its nodes, a = 30 degrees), held at x = 1 and along z at z = 0, loaded on x = 0;
    against the same block rotated by -a (its normal then e_x) on the ordinary support u_x = 0 under the rotated load,
    its displacements rotated back: 1e-11 relative (measured 4e-15)."""
    a = np.deg2rad(30.0)
    R = np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])    # R n = e_x
    mesh = box(2, 2, 2, 1.0, 1.0, 1.0)
    rotated = dj.model.Mesh(mesh.nodes @ R.T, mesh.cells, mesh.node_sets)
    load = np.array([2e6, -1e6, 5e5])
    results = []
    for m, oblique in ((mesh, True), (rotated, False)):
        setup = dj.model.Setup(m)
        setup.material("steel", **STEEL)
        if oblique:
            setup.constraint("slide", [("x0", "x", np.cos(a)), ("x0", "y", np.sin(a))])
            f = load
        else:
            setup.displacement("slide", nodes="x0", x=0.0)
            f = R @ load
        setup.displacement("hold", nodes="x1", x=0.0, y=0.0, z=0.0)
        setup.displacement("floor", nodes="z0", z=0.0)
        setup.force("push", nodes="x0", x=f[0], y=f[1], z=f[2])
        results.append(np.asarray(dj.analysis.static_analysis(setup.build()).displacement))
    assert relative(results[0], results[1] @ R) < 1e-11


# ----------------------------------------------------------------------------------- a second member: two bars
def bars_in_series(delta=1e-4):
    """Two hex8 bars of nu = 0 (1 x 0.25 x 0.25 each, 4 cells), on rollers (x = 0 at the free ends, y = 0 and z = 0 on
    their faces y = 0 and z = 0), the 4 nodes of the face x = 1 of the second tied to those of the first by u_x(b) -
    u_x(a) = delta ("gap0" to "gap3", ``delta`` their second member): built, with the nodes of the end x = 0."""
    a = box(4, 1, 1, 1.0, 0.25, 0.25)
    b = box(4, 1, 1, 1.0, 0.25, 0.25, origin=(1.0, 0.0, 0.0))
    mesh = combine({"a": a, "b": b})
    ia = mesh.node_sets["a.x1"]
    ib = mesh.node_sets["b.x0"][matched(mesh.nodes[ia], mesh.nodes[mesh.node_sets["b.x0"]])]
    setup = dj.model.Setup(mesh)
    setup.material("steel", **E_ZERO)
    setup.displacement("ends", nodes=["a.x0", "b.x1"], x=0.0)
    setup.displacement("y0", nodes=["a.y0", "b.y0"], y=0.0)
    setup.displacement("z0", nodes=["a.z0", "b.z0"], z=0.0)
    for k, (na, nb) in enumerate(zip(ia, ib)):
        setup.constraint(f"gap{k}", [([int(nb)], "x", 1.0), ([int(na)], "x", -1.0)], value=delta)
    return setup.build(), mesh.node_sets["a.x0"]


def test_a_second_member_and_its_derivatives():
    """Test 4 of T05.1: bars in series tied by u_x(b) - u_x(a) = delta: the axial force at their ends E A delta / (L_a +
    L_b) (the closed form, nu = 0) to 1e-12 (measured 1e-15); ``jax.grad`` of that reaction in the second members
    against centred finite differences (1e-8, measured 3e-11), ``jax.jvp`` equal to ``grad`` (1e-12), ``jax.vmap``
    over 4 values equal to the loop (1e-13), and new values compile nothing again."""
    structure, end = bars_in_series()
    keys = [f"gap{k}.value" for k in range(4)]
    E, A, L = E_ZERO["E"], 0.25 ** 2, 1.0

    def reaction(delta):
        result = dj.analysis.static_analysis(structure, {key: delta for key in keys})
        return jnp.sum(result.reactions[end, 0])

    delta = 1e-4
    force = float(reaction(delta))
    assert abs(abs(force) - E * A * delta / (2 * L)) < 1e-12 * E * A * delta / (2 * L)
    slope = float(jax.grad(reaction)(delta))
    eps = 1e-6
    fd = (float(reaction(delta + eps)) - float(reaction(delta - eps))) / (2 * eps)
    assert abs(slope - fd) < 1e-8 * abs(fd)
    _, tangent = jax.jvp(reaction, (delta,), (1.0,))
    assert abs(float(tangent) - slope) < 1e-12 * abs(slope)
    deltas = jnp.array([1e-4, 2e-4, -1e-4, 5e-5])
    swept = np.asarray(jax.vmap(reaction)(deltas))
    loop = np.array([float(reaction(d)) for d in deltas])
    assert np.abs(swept - loop).max() < 1e-13 * np.abs(loop).max()


def test_new_second_members_compile_nothing(caplog):
    """A new value of a second member compiles nothing again (counted by ``jax.log_compiles``)."""
    structure, _ = bars_in_series()
    dj.analysis.static_analysis(structure, {"gap0.value": 2e-4})
    caplog.clear()
    with jax.log_compiles(), caplog.at_level(logging.DEBUG, logger="jax"):
        dj.analysis.static_analysis(structure, {"gap0.value": 3e-4})
    assert not [r for r in caplog.records if "Compiling jit(_equilibrium)" in r.getMessage()]


# ------------------------------------------------------------------------------------------ chains and refusals
def column(chain: bool):
    """A hex8 column of 1 x 1 x 3 cells clamped at its base, its top pushed along y; u_x of the 4 nodes of the top
    (z = 3, nodes 12 to 15: c) and of node 9 (b, at z = 2) equal to that of node 8 (a, at z = 2): by the chain c = b,
    b = a (``chain``), or directly c = a, b = a."""
    mesh = box(1, 1, 3, 1.0, 1.0, 3.0)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("base", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.force("push", nodes="z1", y=1e6)
    top, a, b = [12, 13, 14, 15], 8, 9
    if chain:
        setup.constraint("c=b", [(top, "x", 1.0), ([b], "x", -1.0)])
        setup.constraint("b=a", [([b], "x", 1.0), ([a], "x", -1.0)])
    else:
        setup.constraint("c=a", [(top, "x", 1.0), ([a], "x", -1.0)])
        setup.constraint("b=a", [([b], "x", 1.0), ([a], "x", -1.0)])
    return setup


def test_chains_are_solved_and_cycles_refused():
    """Test 5 of T05.1: the chain u_c = u_b, u_b = u_a solved (its slaves follow u_a: equal to the direct relations to
    1e-13, measured 0); a cycle u_a = u_b, u_b = u_a refused as singular, and a cycle singular to round-off only
    (0.1 u_a = 0.3 u_b, u_b = u_a / 3: a pivot of 1e-17, a scaled condition number of 2e16); a dof slave of two
    equations refused; a prescribed slave refused (their messages name the declarations)."""
    chain, direct = (np.asarray(dj.analysis.static_analysis(column(c).build()).displacement) for c in (True, False))
    assert relative(chain, direct) < 1e-13
    setup = column(False)
    setup.constraint("cycle1", [([4], "y", 1.0), ([5], "y", -1.0)])
    setup.constraint("cycle2", [([5], "y", 1.0), ([4], "y", -1.0)])
    with pytest.raises(ValueError, match="cycle1.*cycle2|singular"):
        setup.build()
    setup = column(False)
    setup.constraint("near1", [([4], "y", 0.1), ([5], "y", -0.3)])
    setup.constraint("near2", [([5], "y", 1.0), ([4], "y", -1 / 3)])
    with pytest.raises(ValueError, match="near1.*near2.*singular to round-off"):
        setup.build()
    setup = column(False)
    setup.constraint("again", [([9], "x", 1.0), ([4], "x", -1.0)])
    with pytest.raises(ValueError, match="is the slave of an equation of"):
        setup.build()
    setup = column(False)
    setup.displacement("held", nodes=[9], x=0.0)
    with pytest.raises(ValueError, match="is prescribed by the displacement 'held'"):
        setup.build()


def test_a_long_chain_is_solved_by_sparse_products(monkeypatch):
    """A chain of slaves without cycle takes no factorization of C_S (`assembly.dofs._chained_inverse`, the finite sum
    of the powers of its nilpotent part): 20,000 slaves equal to the slave u_0 of one equation u_0 = 2 u_h (the
    master of a support driven by a force, itself a slave) have T_S = 2 on u_h and V_S = C_S^-1 of 2 m - 1 entries,
    exactly; the factorization, which would solve C_S^-1 by dense blocks of 20,000 rows, is not called."""
    from dyna_jax.assembly import dofs

    def refused(C_S):
        raise AssertionError("the factorization of C_S for a chain")

    monkeypatch.setattr(dofs, "_cycle_inverse", refused)
    m = 20_000
    n_dofs = m + 2                                       # the slaves 0..m-1, u_h = m, a dof m + 1 left free
    rows = np.concatenate([np.arange(m), np.arange(1, m), [0]])
    cols = np.concatenate([np.arange(m), np.zeros(m - 1, dtype=np.int64), [m]])
    vals = np.concatenate([np.ones(m), -np.ones(m - 1), [-2.0]])
    C = dofs.sp.csr_matrix((vals, (rows, cols)), shape=(m, n_dofs))
    index = np.full(n_dofs, -1)
    index[m:] = [0, 1]
    dependent = dofs._Dependent.solved(C, np.arange(m), np.zeros(n_dofs, dtype=bool), index)
    assert np.array_equal(dependent.cols, np.zeros(m, dtype=np.int64)) and np.all(dependent.vals == 2.0)
    assert dependent.value_vals.size == 2 * m - 1 and set(dependent.value_vals.tolist()) == {1.0}


def test_a_deep_chain_and_a_scaled_cycle_are_solved():
    """A chain of 100 slaves u_i = 2 u_(i+1), u_99 = u_h (no cycle at any depth: the sum, its entries 2^(99 - i)
    exactly), and a cycle u_0 = 1e7 u_1 + u_h, u_1 = 1e-8 u_0 (determined: u_0 = u_h / 0.9; the condition number of
    C_S 1e14, 5 once its rows and columns are scaled: not refused), T_S to 1e-14."""
    from dyna_jax.assembly import dofs

    def solved(rows, cols, vals, m):
        C = dofs.sp.csr_matrix((vals, (rows, cols)), shape=(m, m + 1))
        index = np.full(m + 1, -1)
        index[m] = 0
        dependent = dofs._Dependent.solved(C, np.arange(m), np.zeros(m + 1, dtype=bool), index)
        T = np.zeros(m)
        T[dependent.rows] = dependent.vals
        return T

    m = 100
    chain = solved(np.r_[np.arange(m), np.arange(m - 1), m - 1], np.r_[np.arange(m), np.arange(1, m), m],
                   np.r_[np.ones(m), -2.0 * np.ones(m - 1), -1.0], m)
    assert np.array_equal(chain, 2.0 ** (m - 1 - np.arange(m)))
    cycle = solved(np.array([0, 0, 0, 1, 1]), np.array([0, 1, 2, 1, 0]), np.array([1.0, -1e7, -1.0, 1.0, -1e-8]), 2)
    assert relative(cycle, np.array([1 / 0.9, 1e-8 / 0.9])) < 1e-14


def test_the_refusals_at_the_line():
    """The refusals of ``constraint`` at its line: fewer than two terms, a component z in plane or unknown, a zero or
    not finite coefficient, a dof twice in one equation, two regions of several nodes that differ, a first term of one
    node with another of several (its dof the slave of every equation)."""
    setup = dj.model.Setup(box(1, 1, 1))
    with pytest.raises(ValueError, match="at least two"):
        setup.constraint("one", [("x0", "x", 1.0)])
    with pytest.raises(ValueError, match="component"):
        setup.constraint("w", [("x0", "w", 1.0), ("x1", "x", 1.0)])
    for bad in (0.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="coefficient"):
            setup.constraint("zero", [("x0", "x", bad), ("x1", "x", 1.0)])
    with pytest.raises(ValueError, match="twice|setdiff1d"):
        setup.constraint("twice", [([0], "x", 1.0), ([0], "x", 2.0)])
    with pytest.raises(ValueError, match="one equation per pair"):
        setup.constraint("sets", [("x0", "x", 1.0), ("x1", "x", -1.0)])
    with pytest.raises(ValueError, match="'avg': its first term .the slave. has one node and another term 4"):
        setup.constraint("avg", [([0], "z", 1.0), ("x1", "z", -1.0)])
    plane = dj.model.Setup(rectangle(1, 1))
    with pytest.raises(ValueError, match="component"):
        plane.constraint("z", [([0], "z", 1.0), ([1], "z", -1.0)])


# --------------------------------------------------------------------------------------- a node of no cell
def handle_block():
    """A hex8 block 1 x 1 x 2 of nu = 0 on rollers (x = 0 on x0, y = 0 on y0, z = 0 on z0), and a node HANDLE of no cell
    above it (z = 2.5), held along x and y; u_z of each node of the top equal to u_z(HANDLE) ("drive", TOP first:
    its slaves); built by the caller (a force or a displacement on HANDLE)."""
    grid = box(2, 2, 4, 1.0, 1.0, 2.0)
    handle = grid.n_nodes
    mesh = dj.model.Mesh(np.vstack([grid.nodes, [[0.5, 0.5, 2.5]]]), grid.cells,
                         {**grid.node_sets, "HANDLE": np.array([handle])})
    setup = dj.model.Setup(mesh)
    setup.material("steel", **E_ZERO)
    setup.displacement("rx", nodes="x0", x=0.0)
    setup.displacement("ry", nodes="y0", y=0.0)
    setup.displacement("rz", nodes="z0", z=0.0)
    setup.displacement("guide", nodes="HANDLE", x=0.0, y=0.0)
    setup.constraint("drive", [("z1", "z", 1.0), ("HANDLE", "z", -1.0)])
    return mesh, setup


def test_a_node_of_no_cell_drives_a_face(caplog):
    """Test 6 of T05.1: the face z = 2 of a block of nu = 0 follows u_z of the node HANDLE (of no cell): a force F on
    HANDLE compresses the block uniformly, u_z(HANDLE) = F L / (E A) to 1e-12 (measured 2e-15); its component along y,
    where HANDLE has no dof, is said at INFO level and left out (the same displacements); a displacement delta
    imposed on HANDLE: its reaction E A delta / L (the term B_S^T r_S: without it, zero) to 1e-12 (measured 1e-15);
    the force of each equation (``Structure._relation_forces``) sums to the force of the bar."""
    E, A, L, F, delta = E_ZERO["E"], 1.0, 2.0, -1e6, -1e-5
    mesh, setup = handle_block()
    setup.force("press", nodes="HANDLE", z=F)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    handle = mesh.node_sets["HANDLE"][0]
    assert abs(float(result.displacement[handle, 2]) - F * L / (E * A)) < 1e-12 * abs(F * L / (E * A))
    mesh, setup = handle_block()                  # along y HANDLE has no dof (no cell, no relation): said, left out
    setup.force("press", nodes="HANDLE", y=1e3, z=F)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.structure"):
        aside = dj.analysis.static_analysis(setup.build())
    assert "force 'press': 1 of its nodes are in no cell and no relation names their y: left out along y" in \
        caplog.text
    assert np.array_equal(np.asarray(aside.displacement), np.asarray(result.displacement))
    mesh, setup = handle_block()
    setup.displacement("lower", nodes="HANDLE", z=delta)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    reaction = float(result.reactions[handle, 2])
    assert abs(reaction - E * A * delta / L) < 1e-12 * abs(E * A * delta / L)
    r = structure._internal_force(structure.values, result.displacement) - structure._external(structure.values)
    forces = np.asarray(structure._relation_forces(r))
    assert forces.size == mesh.node_sets["z1"].size
    assert abs(forces.sum() + reaction) < 1e-10 * abs(reaction)


# ---------------------------------------------------------------------------------------------- the transient
def test_the_transient_of_tied_bars_equals_the_conformal_mesh(bars):
    """Tests 8 and 9 of T05.1: the tied bars under the force "pull" from rest, 20 steps of 0.1 ms, generalized-alpha
    (lumped and consistent mass) and central differences (lumped, T^T M T diagonal: each slave has one master), against
    the conformal mesh: the histories of the displacements equal to 1e-10 of their largest (measured 6e-16, 1e-15 and
    0)."""
    tied, conformal, node_map = bars
    time = {"time": np.linspace(0.0, 2e-3, 21)}
    for settings in (dj.analysis.transient_settings(mass="lumped"), dj.analysis.transient_settings(),
                     dj.analysis.transient_settings(scheme="central-difference")):
        runs = [dj.analysis.transient_analysis(s, None, time, settings=settings) for s in (tied, conformal)]
        u, u1 = (np.asarray(r.displacement) for r in runs)
        assert relative(u, u1[:, node_map]) < 1e-10, settings


def test_a_second_member_on_a_time_path_keeps_the_energy_balance():
    """Test 8 of T05.1: the second members of the bars in series ramped on a path of 10 ms (generalized-alpha,
    rho_inf = 1): the energy balance closed, the numerical energy below 1e-6 of the work of the relations (measured
    3e-9): the work of their forces is that of their second members (`_StructureSystem._applied`)."""
    structure, _ = bars_in_series()
    keys = [f"gap{k}.value" for k in range(4)]
    time = np.linspace(0.0, 1e-2, 101)
    ramp = 1e-4 * np.minimum(time / 5e-3, 1.0)
    path = {"time": time, **{key: ramp for key in keys}}
    result = dj.analysis.transient_analysis(structure, None, path,
                                            settings=dj.analysis.transient_settings(rho_inf=1.0))
    energy = {k: np.asarray(v) for k, v in result.energy.items()}
    print({k: float(v[-1]) for k, v in energy.items()})
    assert np.abs(energy["external"]).max() > 0.0
    assert np.abs(energy["numerical"]).max() < 1e-6 * np.abs(energy["external"]).max()


def two_masters():
    """A hex8 bar of 4 cells clamped at x = 0, pushed along -y at x = 1 by a step force; u_y of the node 6 (x = 0.5, y
    = 0.25, z = 0: between nodes 5 and 7 along x) the mean of theirs ("mean": a slave of two masters, T^T M T not
    diagonal)."""
    mesh = box(4, 1, 1, 1.0, 0.25, 0.25)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("pull", nodes="x1", y=-1000.0)
    setup.constraint("mean", [([7], "y", 1.0), ([6], "y", -0.5), ([8], "y", -0.5)])
    return setup


def test_central_differences_with_a_slave_of_two_masters():
    """Test 9 of T05.1: a slave of two masters (T^T M_L T not diagonal: its conjugate gradient): central differences
    against generalized-alpha, both at 50 steps per interval (1e-4 of the largest displacement, measured 3e-5); their
    stable step under Irons' bound: omega_max of (T^T K T, T^T M_L T) below the bound of the cells (measured 0.91 of
    it). Its refusals: `test_the_explicit_schemes_refuse_what_they_do_not_take`."""
    structure = two_masters().build()
    assert not structure.dofmap._diagonal_lumping
    time = {"time": np.linspace(0.0, 1e-3, 11)}
    explicit = dj.analysis.transient_analysis(structure, None, time, settings=dj.analysis.transient_settings(
        scheme="central-difference", substeps=50))
    implicit = dj.analysis.transient_analysis(structure, None, time,
                                              settings=dj.analysis.transient_settings(mass="lumped", substeps=50,
                                                                                      rho_inf=1.0))
    print(relative(explicit.displacement, implicit.displacement))
    assert relative(explicit.displacement, implicit.displacement) < 1e-4
    K = structure.stiffness().to_scipy().toarray()
    M = structure.mass(lumped=True).to_scipy().toarray()
    largest = np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True)[-1])                  # omega_max of (K_q, M_q)
    bound = float(_explicit._highest(structure, structure.values, lumped=True))          # Irons' bound of the cells
    print(largest / bound)
    assert largest <= bound


# ---------------------------------------------------------------------------------------------- the harmonic
def test_the_harmonic_response_is_that_written_by_hand():
    """The harmonic analysis with relations (main gained it with task T02.1 while E5 was in progress): the damped
    `small_block` with its relations against Z_q = T^T Z T, Z = K - omega^2 M + i omega (alpha M + beta K) of the
    block without relation, T and u_0 written by hand (`by_hand`), q = Z_q^-1 T^T (f e^{i phase} - Z u_0) and u = T q +
    u_0 (the second member in phase), at 4 frequencies around the first two natural ones, consistent and lumped mass
    (T^T M_L T); and each input alone (``inputs=``: the force "push", the second member of "offset", "slope" whose
    second member is zero). Tolerance 1e-11 (measured 3.5e-14 with the consistent mass, 6.5e-15 lumped; the inputs
    summed, the loads together: 5e-16)."""
    _, plain = small_block(False, harmonic=True)
    _, related = small_block(True, harmonic=True)
    T, u0 = by_hand(plain, related)
    f = np.asarray(plain.load()) * np.exp(1j * PHASE)                 # the force alone: plain has no lifting
    free = plain.dofmap.free
    K = plain.stiffness().to_scipy().toarray()
    natural = np.sqrt(scipy.linalg.eigh(related.stiffness().to_scipy().toarray(),
                                        related.mass().to_scipy().toarray(), eigvals_only=True)[:2]) / (2 * np.pi)
    frequency = np.array([0.5 * natural[0], 0.98 * natural[0], natural[1] * 1.03, 2.0 * natural[1]])
    for lumped in (False, True):
        M = plain.mass(lumped=lumped).to_scipy().toarray()
        settings = dj.analysis.harmonic_settings(mass="lumped" if lumped else None)
        result = dj.analysis.harmonic_analysis(related, None, {"frequency": frequency},
                                               inputs=("push", "offset", "slope"), settings=settings)
        for k, fk in enumerate(frequency):
            w = 2 * np.pi * fk
            Z = K - w**2 * M + 1j * w * (RAYLEIGH["mass"] * M + RAYLEIGH["stiffness"] * K)
            Zq = T.T @ Z @ T
            for j, (load, lift) in enumerate(((f, 0.0 * u0), (0.0 * f, u0), (0.0 * f, 0.0 * u0))):
                expected = T @ np.linalg.solve(Zq, T.T @ (load - Z @ lift)) + lift
                u = np.asarray(result.displacement[k, j]).reshape(-1)[free]
                if j == 2:
                    assert not u.any()
                else:
                    assert relative(u, expected) < 1e-11
        together = dj.analysis.harmonic_analysis(related, None, {"frequency": frequency}, settings=settings)
        assert relative(together.displacement, result.displacement.sum(axis=1)) < 1e-13


def test_a_base_excitation_and_a_force_driven_support_through_relations():
    """The block of `handle_block` (nu = 0, damped): (1) a displacement of phase 0.4 imposed on HANDLE, a node of no
    cell that the top face follows, against the same block whose top face has that displacement imposed (the lifting
    B_S u_P with its phase): the displacements and, at HANDLE, the reaction (r_P + B_S^T r_S, complex) the sum of
    those of the top face; (2) the top face driven by a force of phase 0.4 (``z_force=``, its master the first node of
    the face) against the force on HANDLE: the same displacements; ``jax.grad`` of |u_z|^2 at the top in the force,
    2 |u_z|^2 / F (linear). At 3 frequencies; tolerance 1e-11 (measured: 0 on u, 5e-17 on the reaction, 5e-16
    driven, the derivative exact)."""
    frequency = jnp.array([50.0, 400.0, 1500.0])
    delta, F, phase = -1e-5, -1e6, 0.4
    mesh, setup = handle_block()
    setup.displacement("lower", nodes="HANDLE", z=delta, phase=phase)
    setup.damping(**RAYLEIGH)
    through = dj.analysis.harmonic_analysis(setup.build(), None, {"frequency": frequency})
    grid = box(2, 2, 4, 1.0, 1.0, 2.0)
    direct = dj.model.Setup(grid)
    direct.material("steel", **E_ZERO)
    direct.displacement("rx", nodes="x0", x=0.0)
    direct.displacement("ry", nodes="y0", y=0.0)
    direct.displacement("rz", nodes="z0", z=0.0)
    direct.displacement("lower", nodes="z1", z=delta, phase=phase)
    direct.damping(**RAYLEIGH)
    imposed = dj.analysis.harmonic_analysis(direct.build(), None, {"frequency": frequency})
    n, handle, top = grid.n_nodes, mesh.node_sets["HANDLE"][0], grid.node_sets["z1"]
    assert relative(through.displacement[:, :n], imposed.displacement) < 1e-11
    np.testing.assert_allclose(np.asarray(through.displacement[:, handle, 2]), delta * np.exp(1j * phase), rtol=1e-14)
    reaction = np.asarray(through.reactions[:, handle, 2])
    assert relative(reaction, np.asarray(imposed.reactions[:, top, 2]).sum(axis=1)) < 1e-11
    assert np.abs(reaction).min() > 1e3                                   # not the reaction of HANDLE alone (zero)
    mesh, setup = handle_block()
    setup.force("press", nodes="HANDLE", z=F, phase=phase)
    setup.damping(**RAYLEIGH)
    pushed = dj.analysis.harmonic_analysis(setup.build(), None, {"frequency": frequency})
    driven = dj.model.Setup(grid)
    driven.material("steel", **E_ZERO)
    driven.displacement("rx", nodes="x0", x=0.0)
    driven.displacement("ry", nodes="y0", y=0.0)
    driven.displacement("rz", nodes="z0", z=0.0)
    driven.displacement("press", nodes="z1", z_force=F, phase=phase)
    driven.damping(**RAYLEIGH)
    structure = driven.build()
    result = dj.analysis.harmonic_analysis(structure, None, {"frequency": frequency}, inputs=("press",))
    assert relative(result.displacement[:, 0], pushed.displacement[:, :n]) < 1e-11

    def power(force):
        r = dj.analysis.harmonic_analysis(structure, {"press.z_force": force}, {"frequency": frequency[1:2]})
        return jnp.abs(r.displacement[0, top[0], 2]) ** 2

    assert abs(float(jax.grad(power)(F)) - 2 * float(power(F)) / F) < 1e-11 * abs(2 * float(power(F)) / F)


@pytest.mark.gpu
def test_the_gpu_equals_the_cpu(bars):
    """Test 12 of T05.1: the static of the tied bars (test 1) on the GPU (``preconditioner="jacobi"``: the conjugate
    gradient on T^T K T) against the CPU (its factorization): 1e-8 relative (measured 3e-13); central differences on the
    slave of two masters (test 9: the conjugate gradient of T^T M_L T) on both: 1e-10 (measured 6e-16). Times on the
    V100S (the first call, compilation included, then the second): the static 2.7 s and 9 ms on the CPU, 5.2 s and
    19 ms on the GPU; the explicit 7.5 s and 35 ms, 14 s and 0.21 s (500 steps of 300 dofs: the GPU idle)."""
    tied, _, _ = bars
    cpu = run_on("cpu", lambda: dj.analysis.static_analysis(tied).displacement)
    gpu = run_on("gpu", lambda: dj.analysis.static_analysis(tied, preconditioner="jacobi").displacement)
    assert {d.platform for d in gpu.result.devices()} == {"gpu"}
    print("static", relative(gpu.result, cpu.result), cpu.first_s, cpu.warm_s, gpu.first_s, gpu.warm_s)
    assert relative(gpu.result, cpu.result) < 1e-8
    structure = two_masters().build()
    settings = dj.analysis.transient_settings(scheme="central-difference", substeps=50)
    explicit = lambda: dj.analysis.transient_analysis(structure, None, {"time": np.linspace(0.0, 1e-3, 11)},
                                                      settings=settings).displacement
    cpu, gpu = run_on("cpu", explicit), run_on("gpu", explicit)
    assert {d.platform for d in gpu.result.devices()} == {"gpu"}
    print("explicit", relative(gpu.result, cpu.result), cpu.first_s, cpu.warm_s, gpu.first_s, gpu.warm_s)
    assert relative(gpu.result, cpu.result) < 1e-10


def test_the_explicit_schemes_refuse_what_they_do_not_take():
    """The two refusals of the explicit schemes (T05.1 §5.5): a second member on the path of central differences,
    and with central differences a contact with T^T M T not diagonal (its stable step bounds the springs on diagonal
    masses); a solver of Diffrax takes that contact (third review: it was refused as well)."""
    structure, _ = bars_in_series()
    time = np.linspace(0.0, 1e-3, 3)
    with pytest.raises(ValueError, match="generalized-alpha"):
        dj.analysis.transient_analysis(structure, None, {"time": time, "gap0.value": 1e-4 * time},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    setup = two_masters()
    setup.rigid("floor", point=(0.0, -0.5, 0.0), normal=(0.0, 1.0, 0.0))
    setup.contact("touch", slave="y0", master="floor")
    structure = setup.build()
    with pytest.raises(ValueError, match="two masters"):
        dj.analysis.transient_analysis(structure, None, {"time": time},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    result = dj.analysis.transient_analysis(structure, None, {"time": np.array([0.0, 1e-7])},
                                            settings=dj.analysis.transient_settings(scheme="Tsit5", mass="lumped"))
    assert np.isfinite(np.asarray(result.displacement)).all()


# ------------------------------------------------------------------------------------------------- the contact
def stacked_block(method, tied: bool, extra=False, value=None, one=False):
    """A plane-strain block 1 x 0.5 (quad4, 8 x 4 cells) pressed by 1e-3 onto the rigid line y = 0 (the contact
    "touch" of ``method`` on its bottom); ``tied``: two blocks 1 x 0.25 stacked (8 x 2 cells each), the bottom of
    the upper one tied to the top of the lower one (u_up - u_low = 0, along x and y, ``value`` the second member of
    those along y); else one block of shared nodes. ``extra``: u_y of the bottom node at x = 0.5 equal to that of the
    node above it ("lock": the slave a slave node of the contact, its rows G T in the bordered system). ``one``: tied
    by the x of one node only (the lower block then not held)."""
    if tied:
        low = rectangle(8, 2, 1.0, 0.25)
        up = rectangle(8, 2, 1.0, 0.25, origin=(0.0, 0.25))
        mesh = combine({"low": low, "up": up})
        bottom, top = "low.y0", "up.y1"
    else:
        mesh = rectangle(8, 4, 1.0, 0.5)
        bottom, top = "y0", "y1"
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3)
    setup.elements("plane", formulation="plane_strain")
    setup.displacement("press", nodes=top, x=0.0, y=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave=bottom, master="floor", method=method)
    if tied:
        il = mesh.node_sets["low.y1"]
        iu = mesh.node_sets["up.y0"][matched(mesh.nodes[il], mesh.nodes[mesh.node_sets["up.y0"]])]
        for k, (nl, nu) in enumerate(zip(il, iu)):
            setup.constraint(f"tie{k}x", [([int(nu)], "x", 1.0), ([int(nl)], "x", -1.0)])
            if one:
                break
            setup.constraint(f"tie{k}y", [([int(nu)], "y", 1.0), ([int(nl)], "y", -1.0)],
                             **({} if value is None else {"value": value}))
    if extra:
        x = mesh.nodes
        slave = int(np.flatnonzero((np.abs(x[:, 0] - 0.5) < 1e-9) & (np.abs(x[:, 1]) < 1e-9))[0])
        above = [int(n) for n in np.flatnonzero((np.abs(x[:, 0] - 0.5) < 1e-9) & (np.abs(x[:, 1] - 0.125) < 1e-9))]
        setup.constraint("lock", [([slave], "y", 1.0), (above[:1], "y", -1.0)])
    return mesh, setup


def test_a_body_tied_by_one_equation_to_a_held_one_is_not_held():
    """The bodies stay those of the cells (third review): the lower block of `stacked_block` tied to the upper one,
    which the press holds, by the x of one node only is not held (its y and its rotation free, 2 of the 6 modes of the
    two bodies): said at the build (``topology.unheld``) and raised by `static_analysis`, where the bodies merged by
    their equations passed and the factorization met a singular K_q. Tied along x and y at every node of the interface,
    held (the static of `test_a_tied_block_in_contact_equals_the_conformal_mesh`)."""
    _, setup = stacked_block("penalty", tied=True, one=True)
    structure = setup.build()
    assert structure.topology.unheld.startswith(
        "2 bodies of 54 nodes that linear relations link (e.g. [0, 1, 2, 3, 4]) are not held by their displacements "
        "and those relations: 2 of their 6 rigid-body modes")
    with pytest.raises(ValueError, match="are not held by their displacements and those relations"):
        dj.analysis.static_analysis(structure)
    _, setup = stacked_block("penalty", tied=True)
    assert setup.build().topology.unheld is None


@pytest.mark.parametrize("method", ["penalty", "augmented"])
def test_a_tied_block_in_contact_equals_the_conformal_mesh(method):
    """Test 10 of T05.1: a block pressed on a rigid line whose two halves are tied (20 equations) against the conformal
    mesh: the displacements and the reactions equal to 1e-10 (measured 1e-14, 1e-13), penalty and augmented
    Lagrangian."""
    meshes, results = [], []
    for tied in (True, False):
        mesh, setup = stacked_block(method, tied)
        meshes.append(mesh)
        results.append(dj.analysis.static_analysis(setup.build()))
    node_map = matched(meshes[0].nodes, meshes[1].nodes)
    assert relative(results[0].displacement, np.asarray(results[1].displacement)[node_map]) < 1e-10
    assert relative(results[0].reactions, np.asarray(results[1].reactions)[node_map]) < 1e-10


def test_lagrange_multipliers_with_relations():
    """Test 10 of T05.1, the Lagrange multipliers: the tied block with the relation "lock" whose slave is a slave
    node of the contact (its rows G T in the bordered system, the colouring on the free dofs) against the conformal
    mesh with the same relation (1e-10, measured 3e-14), and against the augmented Lagrangian at contact_tol 1e-10
    (1e-6, measured 1e-9)."""
    results, meshes = {}, {}
    for method, tied in (("lagrange", True), ("lagrange", False), ("augmented", True)):
        mesh, setup = stacked_block(method, tied, extra=True)
        meshes[tied] = mesh
        results[method, tied] = dj.analysis.static_analysis(setup.build(), contact_tol=1e-10)
    node_map = matched(meshes[True].nodes, meshes[False].nodes)
    u = np.asarray(results["lagrange", True].displacement)
    assert relative(u, np.asarray(results["lagrange", False].displacement)[node_map]) < 1e-10
    assert relative(u, results["augmented", True].displacement) < 1e-6


def test_the_derivative_of_a_reaction_in_a_second_member_with_contact():
    """Test 10 of T05.1: ``jax.grad`` of the reaction of the press in the second members of the ties along y (the
    upper block lifted off the lower one by delta) against centred finite differences: 1e-7 relative (measured
    2e-9)."""
    mesh, setup = stacked_block("penalty", True, value=0.0)
    structure = setup.build()
    keys = [key for key in structure.values if key.endswith("y.value")]
    top = mesh.node_sets["up.y1"]

    def reaction(delta):
        result = dj.analysis.static_analysis(structure, {key: delta for key in keys})
        return jnp.sum(result.reactions[top, 1])

    delta, eps = 2e-4, 1e-6
    slope = float(jax.grad(reaction)(delta))
    fd = (float(reaction(delta + eps)) - float(reaction(delta - eps))) / (2 * eps)
    print(slope, fd)
    assert abs(slope - fd) < 1e-7 * abs(fd)


# ------------------------------------------------------------------------------------------------- the mapping
def test_to_mapping_and_back_through_json():
    """Test 11 of T05.1: ``to_mapping`` then ``from_mapping`` through JSON gives the same structure (its values and its
    static result equal), the terms of the relations and the forces of a driven support kept."""
    mesh, setup = handle_block()
    setup.force("press", nodes="HANDLE", z=-1e6)
    setup.displacement("side", nodes="y1", y_force=1e3)
    again = dj.model.Setup.from_mapping(json.loads(json.dumps(setup.to_mapping())), mesh)
    one, two = setup.build(), again.build()
    assert sorted(one.values) == sorted(two.values)
    assert np.array_equal(np.asarray(dj.analysis.static_analysis(one).displacement),
                          np.asarray(dj.analysis.static_analysis(two).displacement))


# ------------------------------------------------------------------------------- the support driven by a force
def cantilever(force=None, descent=None):
    """A hex8 beam 1 x 0.1 x 0.1 of 10 x 1 x 1 cells clamped at x = 0, its end x = 1 ("tip": x = y = 0) driven along -z
    by the total force ``force`` (``z_force``) or by the imposed descent ``descent``: held by its clamp, linear."""
    mesh = box(10, 1, 1, 1.0, 0.1, 0.1)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    if force is not None:
        setup.displacement("tip", nodes="x1", x=0.0, y=0.0, z_force=-force)
    else:
        setup.displacement("tip", nodes="x1", x=0.0, y=0.0, z=-descent)
    return mesh, setup.build()


def test_a_support_driven_by_a_force_is_the_imposed_descent():
    """E5, on a beam held by its clamp: the force F on the common dof z of its end (``z_force``) gives its descent d
    (the displacement of every node of the end, its master the first); with d imposed, the displacements equal to
    1e-12 of the largest (measured 2e-15) and the total reaction of the end F to 1e-12 (measured 1e-15). The value is
    the named ``"tip.z_force"``; ``jax.grad`` of the descent in the force against centred finite differences (1e-8,
    measured 1e-10: linear) and ``jax.vmap`` over 3 forces equal to the loop (1e-12; measured 2.2e-13 on the runner
    of GitHub, whose processor rounds otherwise)."""
    F = 2e3
    mesh, structure = cantilever(force=F)
    assert "tip.z_force" in structure.values
    result = dj.analysis.static_analysis(structure)
    end = mesh.node_sets["x1"]
    descent = -np.asarray(result.displacement)[end, 2]
    assert np.ptp(descent) == 0.0 and descent[0] > 0.0
    _, imposed = cantilever(descent=float(descent[0]))
    oracle = dj.analysis.static_analysis(imposed)
    assert relative(result.displacement, oracle.displacement) < 1e-12
    assert abs(-float(jnp.sum(oracle.reactions[end, 2])) - F) < 1e-12 * F

    def lowered(force):
        return -dj.analysis.static_analysis(structure, {"tip.z_force": -force}).displacement[end[0], 2]

    eps = 1.0
    slope = float(jax.grad(lowered)(F))
    fd = (float(lowered(F + eps)) - float(lowered(F - eps))) / (2 * eps)
    assert abs(slope - fd) < 1e-8 * abs(fd)
    forces = jnp.array([1e3, 2e3, 3.5e3])
    swept = np.asarray(jax.vmap(lowered)(forces))
    loop = np.array([float(lowered(f)) for f in forces])
    assert np.abs(swept - loop).max() <= 1e-12 * np.abs(loop).max()


def pressed(force=None, descent=None, method="penalty", tie=False):
    """A hex8 block 1 x 0.6 x 0.4 (4 x 3 x 2 cells) of a polymer pressed on the rigid plane z = 0 (the contact "touch"
    of ``method`` on its bottom, every pair touching at rest) by its top ("press": x = y = 0), driven by the total
    force ``force`` along -z (``z_force``: the force and the contact alone hold the block along z) or by the imposed
    descent ``descent``. ``tie``: u_z of the node X inside the block (0.5, 0.2, 0.2) equal to that of the
    first node of the top, the master of the support (with ``force``, that master the slave of "tie": its free dof
    u_z(X); with ``descent``, X the slave)."""
    mesh = box(4, 3, 2, 1.0, 0.6, 0.4)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3, rho=1.0)
    if force is not None:
        setup.displacement("press", nodes="z1", x=0.0, y=0.0, z_force=-force)
    else:
        setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-descent)
    if tie:
        middle = [int(np.flatnonzero(np.all(np.abs(mesh.nodes - [0.5, 0.2, 0.2]) < 1e-9, axis=1))[0])]
        master = [int(mesh.node_sets["z1"][0])]
        terms = [(master, "z", 1.0), (middle, "z", -1.0)]
        setup.constraint("tie", terms if force is not None else terms[::-1])
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="floor", method=method)
    return mesh, setup.build()


@pytest.mark.parametrize("method", ["penalty", "augmented"])
def test_a_block_that_the_force_and_the_contact_hold(method):
    """E5: a block pressed on a rigid plane by the force F on the common dof of its top, which the force and the contact
    alone hold along z: the static of the full structure refuses it (K singular) and names the reduced model; that of
    its reduced model (8 modes; its master held in the static basis, its constraint mode of no stiffness, orthonormal
    in M) gives the descent d whose imposed static (the full structure, the oracle) has the same displacements at the
    kept nodes to 1e-10 of the largest (measured 1e-14 and 1e-13) and the reaction F to 1e-10 (measured 2e-14), its
    nodes kept (``reduced.rows("z1")``)."""
    F = 0.3
    mesh, structure = pressed(force=F, method=method)
    assert structure.topology.drive_holds
    with pytest.raises(ValueError, match="reduced model"):
        dj.analysis.static_analysis(structure)
    reduced = reduction(structure, 8, orthonormal="M")
    result = dj.analysis.static_analysis(reduced, contact_tol=1e-12)
    descent = -np.asarray(result.displacement)[reduced.rows("z1"), 2]
    assert np.ptp(descent) == 0.0 and descent[0] > 0.0
    _, imposed = pressed(descent=float(descent[0]), method=method)
    oracle = dj.analysis.static_analysis(imposed, contact_tol=1e-12)
    assert relative(result.displacement, np.asarray(oracle.displacement)[reduced.nodes]) < 1e-10
    assert abs(-float(jnp.sum(oracle.reactions[mesh.node_sets["z1"], 2])) - F) < 1e-10 * F


def test_the_master_of_the_support_the_slave_of_another_relation():
    """E5: the master of the support driven by a force is the slave of another relation (its u_z that of the node X in
    the block, "tie"): the reduced model holds the free dof it reaches, u_z(X) (`assembly.DofMap._reached`), and
    its static equals the imposed descent of the full model with the same relation (X its slave) to 1e-10 of the
    largest displacement (measured 2e-14)."""
    F = 0.3
    mesh, structure = pressed(force=F, tie=True)
    assert structure.topology.drive_holds
    reduced = reduction(structure, 8, orthonormal="M")
    result = dj.analysis.static_analysis(reduced, contact_tol=1e-12)
    descent = -np.asarray(result.displacement)[reduced.rows("z1"), 2]
    assert np.ptp(descent) == 0.0 and descent[0] > 0.0
    _, imposed = pressed(descent=float(descent[0]), tie=True)
    oracle = dj.analysis.static_analysis(imposed, contact_tol=1e-12)
    assert relative(result.displacement, np.asarray(oracle.displacement)[reduced.nodes]) < 1e-10


def test_a_basis_of_constraint_modes_written_and_read_back(tmp_path, caplog):
    """E5 with the files of ``cache=`` (task RB1): the static basis of the block that the force and the contact hold
    (its constraint mode last, the motion of the master with the rest free), written then read back by a build of the
    same setup (an INFO "read from"), keeps that mode: the reduced model, orthonormal in M (K_r dense: the mode has no
    stiffness), gives the static of the model built bit for bit, and the force of the contact is that of the support
    (1e-12, measured 1e-15). Orthonormal in K, the constraint mode is refused, with the way out."""
    def chain(structure):
        K, M = structure.stiffness(), structure.mass()
        modal = dj.analysis.modal_analysis(K, M, 8, cache=tmp_path / "modes.npz")
        static = dj.reduction.static_basis(structure, ["touch", "loads"], cache=tmp_path / "static.npz")
        basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=M)
        return dj.reduction.reduce(basis, structure), static

    _, structure = pressed(force=0.3)
    first, static = chain(structure)
    assert static.constraint == (static.shape[1] - 1,) and static.sources[-1] == "press.z_force: constraint mode"
    assert first._stiffness is not None
    built = dj.analysis.static_analysis(first)
    _, again = pressed(force=0.3)
    with caplog.at_level(logging.INFO, logger="dyna_jax.reduction.basis"):
        reduced, back = chain(again)
    assert any(" read from " in r.getMessage() for r in caplog.records)
    assert back.constraint == static.constraint and back.sources == static.sources
    read = dj.analysis.static_analysis(reduced)
    assert np.array_equal(np.asarray(read.displacement), np.asarray(built.displacement))
    force = np.asarray(read.contact.force)[reduced.rows("z0"), 2].sum()
    assert abs(force - 0.3) < 1e-12 * 0.3
    with pytest.raises(ValueError, match=re.escape("orthonormalize by the mass, orthonormal=M (structure.mass()), or "
                                                   "give orthonormal=None")):
        dj.reduction.concatenate_basis([static], orthonormal=structure.stiffness())


def test_the_reduced_force_is_differentiable_swept_and_held_in_time():
    """E5, the block of `pressed` reduced: ``jax.grad`` of the descent in the force against centred finite differences
    (1e-6, measured 1e-9), ``jax.vmap`` over 3 forces equal to the loop (1e-12), and its transient from the static, 10
    steps under the same force, stays at the static (1e-8 of the largest displacement, measured 1e-12): the force is
    a load of the reduced transient, its master moves with its mass."""
    mesh, structure = pressed(force=0.3)
    reduced = reduction(structure, 8, orthonormal="M")
    master = reduced.rows("z1")[0]

    def descent(F):
        return -dj.analysis.static_analysis(reduced, {"press.z_force": -F}).displacement[master, 2]

    F, eps = 0.3, 1e-5
    slope = float(jax.grad(descent)(F))
    fd = (float(descent(F + eps)) - float(descent(F - eps))) / (2 * eps)
    assert abs(slope - fd) < 1e-6 * abs(fd)
    forces = jnp.array([0.2, 0.3, 0.45])
    swept = np.asarray(jax.vmap(descent)(forces))
    loop = np.array([float(descent(f)) for f in forces])
    assert np.abs(swept - loop).max() <= 1e-12 * np.abs(loop).max()
    static = dj.analysis.static_analysis(reduced)
    motion = dj.analysis.transient_analysis(reduced, None, {"time": np.linspace(0.0, 1e-3, 11)}, static)
    assert relative(motion.displacement[-1], static.displacement) < 1e-8


def test_the_refusals_of_a_support_driven_by_a_force():
    """A component given both as a displacement and as a force is refused; ``z_force`` in plane; a node of the driven
    region prescribed along that component by another declaration; its master, or the only dof of a force, the slave
    of a relation whose masters are prescribed (the force would go to the reactions alone)."""
    setup = dj.model.Setup(box(1, 1, 1))
    with pytest.raises(ValueError, match="both given"):
        setup.displacement("both", nodes="z1", z=0.0, z_force=1.0)
    plane = dj.model.Setup(rectangle(1, 1))
    with pytest.raises(ValueError, match="z_force"):
        plane.displacement("press", nodes="y1", z_force=1.0)
    setup = dj.model.Setup(box(1, 1, 1))
    setup.material("steel", **STEEL)
    setup.displacement("base", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="z1", z_force=-1.0)
    setup.displacement("pin", nodes=[4], z=0.0)
    with pytest.raises(ValueError, match="press"):
        setup.build()
    mesh = box(2, 1, 1)                   # third review: its master tied to a clamped dof, its force lost: refused
    clamped, master = int(mesh.node_sets["x0"][0]), int(mesh.node_sets["x1"][0])
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.constraint("pin", [([master], "z", 1.0), ([clamped], "z", -1.0)])
    setup.displacement("press", nodes="x1", z_force=-200.0)
    with pytest.raises(ValueError, match=f"displacement 'press': the master of its support driven by a force \\(node "
                                         f"{master}, z\\) reaches no free dof"):
        setup.build()
    setup = dj.model.Setup(mesh)          # a force on that slave alone goes to the reactions only: refused
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.constraint("pin", [([master], "z", 1.0), ([clamped], "z", -1.0)])
    setup.force("push", nodes=[master], z=10.0)
    with pytest.raises(ValueError, match="force 'push': every dof it loads is the slave of linear relations whose "
                                         "masters are prescribed"):
        setup.build()


# ----------------------------------------------------------------------------------------- the pin-disc, case 736
#: The Newton of cell 22 of notebook 13 (the executed copy of the main clone, 03/12): ends.z = -145.3293 um at 202.07 N.
NEWTON_DESCENT = -145.3293e-6


@pytest.mark.slow
def test_the_pin_disc_pressed_by_its_force():
    """E5: the pin-disc of notebook 13 (``HYTWIN_PINDISC``; its deck, materials, supports and contact of case 736),
    the ends of the blade driven by the force 202.07 N (``z_force``) in place of the descent: its reduced model (a new
    basis, factorized by the default of the host: PARDISO with Intel MKL; the static modes of the contact and of the
    force: the static of the full model) gives the descent of the Newton of cell 22 of the notebook to 1e-6 relative
    (measured 2e-7: its 4 digits printed, 3.4e-7) and its 80 active pairs (normal force above 0.1 N), without Newton
    written by hand; the force of the contact is that of the support to 1e-9 (measured 7.4e-11; 6.1e-7 without the
    steps of `_reduced._refined`)."""
    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    from test_contact_rotation import topography
    deck = dj.exchange.read_deck(Path(root) / "ansys" / "model.cdb", units="m")
    mesh = dj.model.Mesh.from_deck(deck)
    setup = dj.model.Setup(mesh, dj.model.ProductTree.from_deck(deck))
    setup.material("disc", E=130e9, nu=0.21, rho=7110.0)
    setup.assign("disc", cells="model/DISC")
    setup.material("blade", E=77e9, nu=0.32, rho=2760.0)
    setup.assign("blade", cells="model/LAME")
    setup.material("mass", E=210e9, nu=0.30, rho=7850.0)
    setup.assign("mass", cells="model/MASS")
    E_pad, p = {"x": 2.0e9, "y": 1.7e9, "z": 2.0e9}, 0.15
    setup.material("pad", law="orthotropic_elastic", rho=2400.0, Ex=E_pad["x"], Ey=E_pad["y"],
                   Ez=E_pad["z"], nu_xy=p * E_pad["x"] / E_pad["y"], nu_yz=p * E_pad["y"] / E_pad["z"],
                   nu_xz=p * E_pad["x"] / E_pad["z"], G_xy=2.0e9 / 2.3, G_yz=1.7e9 / 2.3, G_xz=2.0e9 / 2.3)
    setup.assign("pad", cells="model/PATIN")
    setup.elements("all", integration="bbar")
    setup.displacement("clamp", "CL_DISC", x=0.0, y=0.0, z=0.0)
    setup.displacement("ends", ["BC_ENTRE", "BC_SORTI"], x=0.0, y=0.0, z_force=-202.07)      # the force of the bench
    x = mesh.nodes
    pad = mesh.node_sets["CONTACTNODE"]
    topo = topography(x[pad, 0], x[pad, 1], -38.292836e-6, -6.6683656e-6, -64.010271e-6)
    gap = np.zeros(mesh.n_nodes)
    gap[pad] = topo.max() - topo
    omega = 2.0 * np.pi * 200.0 / 60.0
    drive = omega * np.stack([x[:, 1], -x[:, 0], np.zeros(mesh.n_nodes)], axis=1)
    setup.contact("rub", slave="CONTACTNODE", master="TARGETNODE", penalty=10.0, friction=0.46576008, gap=gap,
                  drive=drive)
    reduced = reduction(setup.build(), orthonormal="M")       # the default of the host: PARDISO with MKL
    pressed = dj.analysis.static_analysis(reduced)
    ends = reduced.rows(["BC_ENTRE", "BC_SORTI"])
    descent = np.asarray(pressed.displacement)[ends, 2]
    force = np.asarray(pressed.contact.force)[reduced.rows("CONTACTNODE"), 2]
    print(f"descent {1e6 * descent[0]:.6f} um (Newton {1e6 * NEWTON_DESCENT:.4f}, "
          f"{descent[0] / NEWTON_DESCENT - 1:.2g}), N = {force.sum():.9f} N ({force.sum() / 202.07 - 1:.2g}), "
          f"{int((force > 0.1).sum())} active pairs")
    assert np.ptp(descent) == 0.0
    assert abs(descent[0] - NEWTON_DESCENT) < 1e-6 * abs(NEWTON_DESCENT)
    assert abs(force.sum() - 202.07) < 1e-9 * 202.07
    assert int((force > 0.1).sum()) == 80
