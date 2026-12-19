"""The motion of the pairs relative to their masters as rows of the displacements, r = G u, and the law of the pairs
(`model.contact._relative_rows`, `_pair_law`, `_pair_tangent`; step C of the plan ``docs/plans/2026-11-27-pin-disc.md``,
decision ``docs/decisions/2026-11-27-pin-disc.md``): in small sliding on the linear facets (line2, tri3, quad4),
against a rigid and between two meshes.

The references:

* the relative motion of the code before this step, u_s - sum_a N_a(xi) u_a (the slave alone against a rigid master,
  whose translation comes from its values), written here from the pairs of the build; and, independent of the
  pairing, the displacement of the master interpolated by hand at the vertical projection of the slave node (a flat
  master: linear along a line, bilinear on a grid of quad4, barycentric on the tri3 of the faces of the tet4);
* the path that the quadratic facets and large sliding keep, the pullback of the kinematics in u (the hooks with
  `model.contact._on_rows` patched to False): the forces, the trial, the update, the multipliers and the
  `ContactState` of the three methods with friction and a drive, in a static (steady sliding) and a transient law;
* the tangent of the law in closed form, pair by pair: stuck -k I, open 0, sliding by Coulomb's radial return
  -k n n^T - mu k s n^T - mu N / |e| (P - s s^T) (s = t / |t|, P = I - n n^T), sliding steadily on a drive
  -k n n^T - mu k s n^T; its blocks against the dense Jacobian (``jax.jacfwd``), and G^T times them the derivative of
  the nodal forces.
"""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

import dyna_jax as dj
from box import box, rectangle
from helpers import stack
from dyna_jax.model import contact as model_contact

E, NU, MU = 1000.0, 0.3, 0.3
STATUS = {name: k for k, name in enumerate(model_contact.STATUSES)}
#: the slave facets and the master (a facet type, None for a rigid) of the cases of the rows
CASES = (("line2", None), ("line2", "line2"), ("tri3", None), ("quad4", None), ("tri3", "tri3"), ("quad4", "quad4"),
         ("tri3", "quad4"), ("quad4", "tri3"))
CELL = {"line2": "quad4", "tri3": "tet4", "quad4": "hex8"}


def two_bodies(slave, master, *, friction=MU, method="penalty", drive=None, sliding="small", degree=1, gap=None):
    """``(structure, mesh)``: the bottom of a body of ``slave`` facets (in plane, line2: a rectangle 0.8 x 0.5 of 5 x 2
    quad4 at (0.1, 0.5); in 3D a box 0.8 x 0.7 x 0.5 of 4 x 5 x 2 hex8 (quad4) or tet4 (tri3) at (0.1, 0.15, 0.5)),
    the slave of the contact "touch" against ``master``: the top of a body below it of these facets (a rectangle 1 x
    0.5 of 4 x 2 quad4, a box 1 x 1 x 0.5 of 3 x 3 x 2 cells), the meshes not coincident, or (None) the rigid plane
    "floor", tilted, below the slave (``gap`` 0.0 puts every pair on it); ``degree`` 2 makes both bodies quadratic."""
    planar = slave == "line2"
    if planar:
        upper = rectangle(5, 2, 0.8, 0.5, origin=(0.1, 0.5))
        lower = rectangle(4, 2, 1.0, 0.5)
    else:
        upper = box(4, 5, 2, 0.8, 0.7, 0.5, origin=(0.1, 0.15, 0.5), cell_type=CELL[slave])
        lower = box(3, 3, 2, 1.0, 1.0, 0.5, cell_type=CELL[master or "quad4"])
    mesh = stack(lower, upper) if master is not None else upper
    mesh = mesh.with_degree(degree)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    if planar:
        setup.elements("bodies", formulation="plane_strain")
    face = "y0" if planar else "z0"
    if master is None:
        setup.rigid("floor", point=(0.0, 0.4) if planar else (0.0, 0.0, 0.3),
                    normal=(0.1, 1.0) if planar else (0.1, -0.2, 1.0))
        slave_set, master_set = face, "floor"
    else:
        slave_set, master_set = f"upper_{face}", "lower_y1" if planar else "lower_z1"
    setup.contact("touch", slave=slave_set, master=master_set, friction=friction, method=method, drive=drive,
                  sliding=sliding, gap=gap)
    return setup.build(), mesh


def interpolated(mesh, master, u, points):
    """The displacement [s, D] of the top face of the lower body of `two_bodies` at the points [s, D] of its plane, by
    hand: linear along the top line of the rectangle, bilinear on the grid of the top face of a box of hex8 (the quad4
    shape functions on rectangles), barycentric on the triangles of the top faces of its tet4."""
    top = mesh.node_sets["lower_y1" if master == "line2" else "lower_z1"]
    x = mesh.nodes[top]
    if master == "line2":
        order = np.argsort(x[:, 0])
        return np.stack([np.interp(points[:, 0], x[order, 0], u[top[order], i]) for i in range(2)], axis=1)
    if master == "quad4":
        xs, ys = np.unique(x[:, 0]), np.unique(x[:, 1])
        grid = np.zeros((xs.size, ys.size, 3))
        grid[np.searchsorted(xs, x[:, 0]), np.searchsorted(ys, x[:, 1])] = u[top]
        return RegularGridInterpolator((xs, ys), grid)(points[:, :2])
    on_top = np.isin(mesh.cells["tet4"], top)
    faces = [cell[on] for cell, on in zip(mesh.cells["tet4"], on_top) if on.sum() == 3]   # the tri3 of the top
    out = np.zeros((points.shape[0], 3))
    for i, y in enumerate(points[:, :2]):
        best = None
        for face in faces:
            a, b, c = mesh.nodes[face, :2]
            lam = np.linalg.solve(np.array([b - a, c - a]).T, y - a)
            weights = np.array([1.0 - lam.sum(), lam[0], lam[1]])
            if best is None or weights.min() > best[0].min():
                best = (weights, face)
        assert best[0].min() > -1e-12
        out[i] = best[0] @ u[best[1]]
    return out


@pytest.mark.parametrize("slave, master", CASES)
def test_the_rows_are_the_motion_of_the_pairs_relative_to_their_master(slave, master):
    """G u (`_relative_rows`, host) is the relative motion of the code before this step, u_s - sum N_a(xi) u_a, to
    the round-off (u_s alone against a rigid), and the slave motion minus that of the master interpolated by hand at
    the vertical projection of the slave node to 1e-12 (on these flat masters, independent of the pairing); its rows
    hold the slave node and the nodes of its master facet (2, 3 or 4), their weights sum to 0 (a translation of both
    bodies moves no pair relative to its master; the slave alone against a rigid); `_moved`, the G of the hooks in
    JAX, is the same."""
    structure, mesh = two_bodies(slave, master)
    p, = structure.topology.contacts
    d = 2 if slave == "line2" else 3
    assert model_contact._on_rows(structure)
    u = np.random.default_rng(3).normal(size=(mesh.n_nodes, d))
    G = model_contact._relative_rows(structure)
    pairs = structure.contact_nodes
    assert G.shape == (d * pairs.size, d * mesh.n_nodes)
    r = (G @ u.ravel()).reshape(-1, d)
    before = u[pairs] if master is None else u[pairs] - np.einsum("pa,pai->pi", p.N, u[p.master])
    np.testing.assert_allclose(r, before, rtol=0.0, atol=1e-14 * np.abs(u).max())
    width = 1 if master is None else 1 + {"line2": 2, "tri3": 3, "quad4": 4}[master]
    np.testing.assert_array_equal(np.diff(G.indptr), width)
    translation = np.tile(np.arange(1.0, d + 1.0), mesh.n_nodes)
    moved = np.broadcast_to(np.arange(1.0, d + 1.0) * (master is None), (pairs.size, d))
    np.testing.assert_allclose((G @ translation).reshape(-1, d), moved, rtol=0.0, atol=1e-14)
    if master is not None:
        by_hand = u[pairs] - interpolated(mesh, master, u, mesh.nodes[pairs])
        np.testing.assert_allclose(r, by_hand, rtol=0.0, atol=1e-12 * np.abs(u).max())
    np.testing.assert_allclose(model_contact._moved(structure, jnp.asarray(u)), r, rtol=0.0,
                               atol=1e-14 * np.abs(u).max())


@pytest.mark.parametrize("planar", (True, False))
def test_a_rigid_master_moves_the_pairs_by_its_values_not_by_the_rows(planar):
    """G holds the slave alone against a rigid master (the selection of its dofs, no value in it); the law of the
    pairs takes the translation of the rigid from its values (`_pair_motion`): a plane moved by c gives the gap and
    the elastic slip of the slave moved by -c, the gap minus n . c (exact for a plane)."""
    structure, mesh = two_bodies("line2" if planar else "quad4", None)
    p, = structure.topology.contacts
    g, = structure.contact_geometry
    d = 2 if planar else 3
    rng = np.random.default_rng(4)
    c, r, anchor = rng.normal(size=d), rng.normal(size=(p.slave.size, d)), rng.normal(size=(p.slave.size, d))
    point = np.asarray(structure.values["floor.point"])
    moved = structure._params({"floor.point": point + c}, "test")
    gap, slip = model_contact._pair_motion(p, g, moved, jnp.asarray(r), jnp.asarray(anchor))
    still = structure._params(None, "test")
    gap_back, slip_back = model_contact._pair_motion(p, g, still, jnp.asarray(r - c), jnp.asarray(anchor))
    normal = np.asarray(structure.values["floor.normal"])
    normal = normal / np.linalg.norm(normal)
    np.testing.assert_allclose(gap, gap_back, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(slip, slip_back, rtol=0.0, atol=1e-14)
    gap_rest = model_contact._pair_motion(p, g, still, jnp.asarray(r), jnp.asarray(anchor))[0]
    np.testing.assert_allclose(gap, gap_rest - normal @ c, rtol=0.0, atol=1e-14)
    selection = np.zeros((d * p.slave.size, d * mesh.n_nodes))
    selection[np.arange(d * p.slave.size), (d * p.slave[:, None] + np.arange(d)).ravel()] = 1.0
    np.testing.assert_array_equal(model_contact._relative_rows(structure).toarray(), selection)


def random_state(structure, params, hook, rng, u, scale=1e-3):
    """A state of the hook at random: the plastic slips of half the pairs their relative motion at ``u`` plus a tenth
    of ``scale`` times a normal law (stuck where they are closed), of the others ``scale`` times a normal law; the
    multipliers of methods "augmented" and "lagrange" k ``scale`` times a normal law (the normal ones positive, the
    tangential ones of the first half a tenth of it)."""
    rest = hook.rest(structure, params)
    k = model_contact._stiffnesses(structure, params)[0]
    pairs, multipliers = model_contact._split(rest)
    near = np.arange(structure.contact_nodes.size) % 2 == 0
    r = np.asarray(model_contact._moved(structure, u))
    pairs = tuple(np.where(near[:, None], r + 0.1 * scale * rng.normal(size=s.shape), scale * rng.normal(size=s.shape))
                  for s in pairs)
    if multipliers is None:
        return pairs
    m, = multipliers
    if m is not None:
        tangential = None if m.tangential is None else k[:, None] * scale * np.where(
            near[:, None], 0.1, 1.0) * rng.normal(size=m.tangential.shape)
        m = model_contact._Multipliers(k * scale * np.abs(rng.normal(size=m.normal.shape)), tangential)
    return model_contact._Lagrange(pairs, (m,))


def evaluated(structure, params, hook, u, at, state, steady):
    """What the hooks give at ``u``: the forces, the trial at ``at`` (with a trial), the update, the multipliers of the
    outer map (method "augmented") and the `ContactState`."""
    out = {"forces": hook.forces(structure, params, u, state), "update": hook.update(structure, params, u, state),
           "state": model_contact._state(structure, params, u, state, steady=steady)}
    if hook.trial is not None:
        out["trial"] = hook.trial(structure, params, u, state, at)
    if hook.uzawa is not None:
        out["uzawa"] = hook.uzawa(structure, params, u, state)
    return jax.tree.map(np.asarray, out)


@pytest.mark.parametrize("method", model_contact.METHODS)
@pytest.mark.parametrize("master", (None, "quad4"))
def test_the_nodal_forces_are_g_transposed_times_the_law_of_the_pairs(method, master, monkeypatch):
    """On rows, the hooks take the law of the pairs at r = G u and G^T times its forces (`_pair_law`): the forces, the
    trial, the update, the multipliers and the `ContactState` equal those of the pullback of the kinematics in u (the
    path of the quadratic facets and of large sliding, `_on_rows` patched to False) to 1e-12 of their largest entry,
    the statuses exactly, with friction and a drive, in a static (steady sliding) and a transient law; open, stuck
    and sliding pairs among them."""
    structure, mesh = two_bodies("quad4", master, method=method, drive=(1.0, 2.0, 0.0),
                                 gap=0.0 if master is None else None)
    params = structure._params(None, "test")
    rng = np.random.default_rng(5)
    u = jnp.asarray(1e-3 * rng.normal(size=(mesh.n_nodes, 3)))
    at = jnp.asarray(1e-3 * rng.normal(size=(mesh.n_nodes, 3)))
    for steady in (False, True):
        hook = model_contact._hook(structure, steady=steady)
        state = random_state(structure, params, hook, rng, u)
        rows = evaluated(structure, params, hook, u, at, state, steady)
        with monkeypatch.context() as patch:
            patch.setattr(model_contact, "_on_rows", lambda structure: False)
            pulled = evaluated(structure, params, hook, u, at, state, steady)
        assert jax.tree.structure(rows) == jax.tree.structure(pulled)
        for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(rows), jax.tree.leaves(pulled)):
            if a.dtype.kind == "i":
                np.testing.assert_array_equal(a, b, err_msg=str(path))
            else:
                np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12 * max(np.abs(b).max(), 1e-300),
                                           err_msg=str(path))
        statuses = np.bincount(rows["state"].status, minlength=3)
        assert statuses[STATUS["open"]] > 0 and statuses[STATUS["sliding"]] > 0
        assert steady or statuses[STATUS["stuck"]] > 0


def closed_form(n, k, N, t, e, mu, status, along=None):
    """The tangent d f / d r [d, d] of one pair by hand: stuck -k I, open 0, sliding by Coulomb's radial return
    -k n n^T - mu k s n^T - mu N / |e| (P - s s^T) with s = t / |t|, sliding steadily along ``along`` -k n n^T -
    mu k s n^T with s = along."""
    d = n.size
    if status == STATUS["open"]:
        return np.zeros((d, d))
    if status == STATUS["stuck"]:
        return -k * np.eye(d)
    P = np.eye(d) - np.outer(n, n)
    s = along if along is not None else t / np.linalg.norm(t)
    D = -k * np.outer(n, n) - mu * k * np.outer(s, n)
    return D if along is not None else D - mu * N / np.linalg.norm(e) * (P - np.outer(s, s))


@pytest.mark.parametrize("steady", (False, True))
def test_the_tangent_of_the_law_is_block_diagonal(steady):
    """The tangent of the law of the pairs (`_pair_tangent`, d forward derivatives) is that of each pair alone: the
    dense Jacobian of the forces in r (``jax.jacfwd``) is zero off its diagonal blocks and equal to them on it to
    1e-12; each block the closed form of its status to 1e-10 (stuck, open, sliding by the radial return; on a drive,
    sliding steadily); G^T times them, the Jacobian of the nodal forces in u (dense) to 1e-12."""
    structure, mesh = two_bodies("quad4", None, drive=(1.0, 2.0, 0.0), gap=0.0)
    params = structure._params(None, "test")
    hook = model_contact._hook(structure, steady=steady)
    rng = np.random.default_rng(6)
    u = jnp.asarray(1e-3 * rng.normal(size=(mesh.n_nodes, 3)))
    state = random_state(structure, params, hook, rng, u)
    r = model_contact._moved(structure, u)
    D = np.asarray(model_contact._pair_tangent(structure, params, r, state, steady))
    J = np.asarray(jax.jacfwd(lambda x: model_contact._pair_law(structure, params, x, state, steady).force)(r))
    n_pairs = r.shape[0]
    diagonal = J[np.arange(n_pairs), :, np.arange(n_pairs), :]                    # [p, d, d]
    off = J.copy()
    off[np.arange(n_pairs), :, np.arange(n_pairs), :] = 0.0
    np.testing.assert_array_equal(off, 0.0)
    scale = np.abs(D).max()
    np.testing.assert_allclose(D, diagonal, rtol=0.0, atol=1e-12 * scale)
    found = model_contact._pair_law(structure, params, r, state, steady)
    (gap, e), = found.motion
    k, N, t, _, _ = (np.asarray(a) for a in found.laws[0])
    status = np.asarray(model_contact._state(structure, params, u, state, steady=steady).status)
    normal = np.asarray(structure.values["floor.normal"])
    n = normal / np.linalg.norm(normal)
    P = np.eye(3) - np.outer(n, n)
    drive = P @ np.array([1.0, 2.0, 0.0])
    along = drive / np.linalg.norm(drive) if steady else None
    for i in range(n_pairs):
        np.testing.assert_allclose(D[i], closed_form(n, k[i], N[i], t[i], np.asarray(e)[i], MU, status[i], along),
                                   rtol=0.0, atol=1e-10 * scale)
    assert len(set(status.tolist())) == (2 if steady else 3)
    G = model_contact._relative_rows(structure).toarray()
    block = np.zeros((3 * n_pairs, 3 * n_pairs))
    for i in range(n_pairs):
        block[3 * i:3 * i + 3, 3 * i:3 * i + 3] = D[i]
    nodal = np.asarray(jax.jacfwd(lambda v: hook.forces(structure, params, v, state))(u)).reshape(3 * mesh.n_nodes, -1)
    np.testing.assert_allclose(nodal, G.T @ block @ G, rtol=0.0, atol=1e-12 * scale)


@pytest.mark.parametrize("case", ("large sliding", "hex20", "tet10", "line3"))
def test_large_sliding_and_quadratic_facets_keep_the_pullback_of_their_kinematics(case):
    """The pairs of large sliding, of the quadratic facets of a solid (points shared between pairs) and of a line3 are
    no rows (`_Pairs.rows` None): the hooks take the pullback of their kinematics in u, and `_relative_rows`,
    `_moved` and `_pair_law` refuse them by a message that says why."""
    if case == "large sliding":
        structure, _ = two_bodies("quad4", "quad4", sliding="large")
        why = "sliding='large'"
    elif case == "hex20":
        structure, _ = two_bodies("quad4", "quad4", degree=2)
        why = "facets quad8 against quad8"
    elif case == "line3":
        structure, _ = two_bodies("line2", None, degree=2)
        why = "facets line3 against a rigid"
    else:
        structure, _ = two_bodies("tri3", "tri3", degree=2)
        why = "facets tri6 against tri6"
    assert not model_contact._on_rows(structure)
    refused = pytest.raises(ValueError, match=re.escape(f"contact 'touch': its pairs are not constant rows of the "
                                                        f"displacements ({why})"))
    zero = jnp.zeros((structure.dofmap.n_nodes, structure.dofmap.dofs_per_node))
    params = structure._params(None, "test")
    for refusing in (lambda: model_contact._relative_rows(structure), lambda: model_contact._moved(structure, zero),
                     lambda: model_contact._pair_law(structure, params, zero[:structure.contact_nodes.size], ())):
        with refused:
            refusing()
