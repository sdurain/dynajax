"""Coulomb's friction of the penalty contact (`model.Setup.contact(..., friction=)`), in small sliding, solved by
`analysis.static_analysis` (step F of the plan ``docs/plans/2026-11-24-contact.md``; decision
``docs/decisions/2026-11-25-coulomb-friction.md``).

The references are independent of the solver: the law written by hand; full sliding, where every closed pair carries
mu times its normal force, so that Q = mu P exactly whatever the penalty; every pair stuck, the equilibrium of the
springs k I of the pairs solved densely by NumPy; a path of a block pressed, dragged, dragged back, lifted and pressed
again, against the recursion of the radial return solved densely by a semi-smooth Newton in NumPy; Cattaneo and
Mindlin's partial slip of a cylinder on an elastic block of the same material (the ``block`` case of
`test_hertz.py`, whole); finite differences.
"""
import logging

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from disc import block, combine, disc, mirrored
from dyna_jax.analysis import static

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest), but for the tests marked gpu: the exact cases
#: hold to 1e-10, which Jacobi, taken by ``auto`` on the GPU, does not reach (its Newton stops at tol)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU, C, MU = 1000.0, 0.3, 100.0, 0.3
STATUS = {name: k for k, name in enumerate(dj.model.contact.STATUSES)}


def setup_of(mesh, hypothesis="plane_strain", nu=NU):
    """The setup of ``mesh``: the material "polymer" (E, nu), the elements "bodies" of a planar mesh."""
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=nu)
    if hypothesis is not None:
        setup.elements("bodies", formulation=hypothesis)
    return setup


def planar_block(nx=8, ny=4, friction=MU, hypothesis="plane_strain", cell="quad4", penalty=C, delta=1e-3):
    """``(mesh, structure)``: a block 1 x 0.5 on the rigid line y = 0 ("floor"), its top driven by the displacement
    "press" (``"press.x"`` 0, ``"press.y"`` -delta), its bottom the slave of the contact "touch" (``friction``)."""
    mesh = rectangle(nx, ny, 1.0, 0.5, cell_type="tri3" if cell in ("tri3", "tri6") else "quad4")
    mesh = mesh.with_degree(2) if cell in ("quad8", "tri6") else mesh
    setup = setup_of(mesh, hypothesis)
    setup.displacement("press", nodes="y1", x=0.0, y=-delta)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", penalty=penalty, friction=friction)
    return mesh, setup.build()


def solid_block(cell="hex8", friction=MU, nu=NU):
    """``(mesh, structure)``: a block 1 x 0.6 x 0.4 of 4 x 3 x 2 cells on the rigid plane z = 0, its top driven by
    "press" (x, y 0, z -1e-3), its bottom the slave of "touch"."""
    mesh = box(4, 3, 2, 1.0, 0.6, 0.4, cell_type="tet4" if cell in ("tet4", "tet10") else "hex8")
    mesh = mesh.with_degree(2) if cell in ("hex20", "tet10") else mesh
    setup = setup_of(mesh, None, nu)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="floor", penalty=C, friction=friction)
    return mesh, setup.build()


def totals(structure, state):
    """(P, Q): the normal and the tangential force of the contact on the slave nodes, from ``state.force``."""
    force = np.asarray(state.force)[..., structure.contact_nodes, :]
    return force[..., -1].sum(axis=-1), force[..., :-1].sum(axis=-2)


# ----------------------------------------------------------------------------------------------- the law
def test_the_law_is_the_radial_return_on_the_disc():
    """`elements.contact.coulomb`: inside the disc the trial force (stuck), outside it on the disc along the trial
    force (sliding); an open pair (limit 0) has no force and no tangent, a zero trial force a finite derivative."""
    law = dj.elements.contact
    trial = jnp.array([[0.3, 0.4], [3.0, 4.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    limit = jnp.array([1.0, 1.0, 0.0, 0.0, 2.0])
    t, sliding = law.coulomb(trial, limit)
    np.testing.assert_allclose(t, [[0.3, 0.4], [0.6, 0.8], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(sliding, [False, True, True, True, False])
    jac = jax.jacfwd(lambda a: law.coulomb(a, limit)[0])(trial)                 # [p, 2, p, 2]
    blocks = np.stack([np.asarray(jac[i, :, i, :]) for i in range(5)])
    np.testing.assert_allclose(blocks[0], np.eye(2))                            # stuck: the trial force
    n = np.array([0.6, 0.8])
    np.testing.assert_allclose(blocks[1], (np.eye(2) - np.outer(n, n)) / 5.0, atol=1e-15)   # mu N / |t*| (I - n n)
    np.testing.assert_array_equal(blocks[2], 0.0)                               # open
    np.testing.assert_array_equal(blocks[3], 0.0)
    np.testing.assert_allclose(blocks[4], np.eye(2))                            # stuck at a zero trial force
    dlimit = jax.jacfwd(lambda b: law.coulomb(trial, b)[0])(limit)
    np.testing.assert_allclose(dlimit[1, :, 1], n)                              # on the disc: along the trial force
    assert np.all(np.isfinite(np.asarray(jax.grad(lambda a: law.coulomb(a, limit)[0].sum())(trial))))


# -------------------------------------------------------------------------------------- full sliding
@pytest.mark.parametrize("cell", ("quad4", "tri3", "quad8"))
def test_full_sliding_gives_mu_p_whatever_the_penalty(cell):
    """A block pressed by 1e-3 and dragged by 0.05 at once (one increment from rest): every closed pair slides, so that
    the tangential force of the contact is mu times its normal force, Q = mu P, for penalties from 1 to 1000 (P
    changing by a fifth), on the contact forces to 1e-12 and on the reactions of the top to 1e-9; each pair on its
    disc, the traction mu times the pressure along -x (a corner of the quad8 lifted: open); ``jax.vmap`` over the
    penalty equals the loop to the tolerance."""
    mesh, structure = planar_block(cell=cell)
    top = mesh.node_sets["y1"]
    penalties = jnp.array([1.0, 10.0, 100.0, 1000.0])

    def one(c):
        result = dj.analysis.static_analysis(structure, {"touch.penalty": c, "press.x": 0.05})
        return result.contact, result.reactions[top].sum(axis=0), result.iterations

    state, reaction, iterations = jax.vmap(one)(penalties)
    P, Q = totals(structure, state)
    assert np.ptp(P) > 0.2 * P.max()                                    # the penalty matters to P
    np.testing.assert_allclose(Q[:, 0], -MU * P, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(reaction[:, 0]) / -np.asarray(reaction[:, 1]), MU, rtol=1e-9)
    closed = np.asarray(state.gap) < 0
    assert closed.mean() > 0.8
    np.testing.assert_array_equal(np.asarray(state.status), np.where(closed, STATUS["sliding"], STATUS["open"]))
    traction = np.asarray(state.traction)
    weighted = np.asarray(state.pressure) > 0
    np.testing.assert_allclose(traction[..., 0][weighted], -MU * np.asarray(state.pressure)[weighted], rtol=1e-12)
    np.testing.assert_array_equal(traction[..., 1], 0.0)
    assert np.all(np.asarray(iterations) <= 12)
    for k, c in enumerate(penalties):
        alone = one(c)[0]
        np.testing.assert_allclose(alone.force, state.force[k], rtol=0, atol=1e-8 * np.abs(alone.force).max())


def test_full_sliding_of_a_field_of_friction_and_of_a_deformable_master():
    """Full sliding with mu one value per node (0.1 to 0.5 along x): Q = sum mu_i N_i to 1e-12; a block dragged on a
    block (a deformable master, non-coincident meshes): the force through the contact Q = mu P to 1e-12, and the slave
    and master forces opposite."""
    mesh, structure = planar_block()
    mu = 0.1 + 0.4 * mesh.nodes[:, 0]
    state = dj.analysis.static_analysis(structure, {"touch.friction": mu, "press.x": 0.05}).contact
    force = np.asarray(state.force)[structure.contact_nodes]
    np.testing.assert_allclose(force[:, 0].sum(), -np.sum(mu[structure.contact_nodes] * force[:, 1]), rtol=1e-12)

    lower = rectangle(5, 2, 1.4, 0.4, origin=(-0.2, -0.4))
    upper = rectangle(8, 3, 1.0, 0.5)
    from helpers import stack
    mesh = stack(lower, upper)
    setup = setup_of(mesh)
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.05, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", penalty=C, friction=MU)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    force = np.asarray(result.contact.force)
    slave = structure.contact_nodes
    np.testing.assert_allclose(force[slave, 0].sum(), -MU * force[slave, 1].sum(), rtol=1e-12)
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-12 * np.abs(force).max())
    np.testing.assert_array_equal(np.asarray(result.contact.status), STATUS["sliding"])


@pytest.mark.parametrize("cell", ("hex8", "tet4", "hex20"))
def test_full_sliding_in_3d_along_the_drag(cell):
    """A block in 3D pressed and dragged along (1, 2, 0) / sqrt(5) on the rigid plane z = 0: every pair slides, its
    tangential force mu times its normal one, so that on the slave nodes of the linear faces (one pair each) the sum
    of the norms of the tangential forces is mu P to 1e-12; the tangential force of the contact against the drag
    within 1e-3 of mu P (the deformation of the block turns the slips: the force of the pairs does not add up along
    one line), the slips in the plane along the drag within 1e-2; on hex20, the pairs take the mean of the points
    of the quadratic facets, their tractions mu times their pressures within 1e-3."""
    mesh, structure = solid_block(cell)
    direction = np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)
    drag = 0.05 * direction
    result = dj.analysis.static_analysis(structure, {"press.x": drag[0], "press.y": drag[1]})
    state = result.contact
    P, Q = totals(structure, state)
    closed = np.asarray(state.gap) < 0                               # hex20: the mean gaps of corners lifted
    assert closed.mean() > 0.8
    np.testing.assert_array_equal(np.asarray(state.status), np.where(closed, STATUS["sliding"], STATUS["open"]))
    force = np.asarray(state.force)[structure.contact_nodes]
    if cell != "hex20":
        np.testing.assert_allclose(np.linalg.norm(force[:, :2], axis=1), MU * force[:, 2], rtol=1e-12)
    np.testing.assert_allclose(Q, -MU * P * direction[:2], rtol=0, atol=1e-3 * MU * P)
    slip = np.asarray(state.slip)
    np.testing.assert_allclose(slip[:, 2], 0.0, atol=1e-15)
    np.testing.assert_allclose(slip / np.linalg.norm(slip, axis=1)[:, None], np.broadcast_to(direction, slip.shape),
                               atol=1e-2)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(state.traction), axis=1), MU * np.asarray(state.pressure),
                               rtol=1e-3 if cell == "hex20" else 1e-12)
    assert int(result.iterations) <= 12


# ---------------------------------------------------------------------------------- every pair stuck
def nodal_weights(mesh, nodes, hypothesis):
    """The consistent weights int N_a dS of ``nodes`` on the bottom y = 0 of a planar block of line2 facets (by hand:
    L/2 per end of each segment; in axisymmetry int N_a 2 pi r dr, L (2 r_a + r_b) / 6 2 pi)."""
    x = np.sort(mesh.nodes[nodes, 0])
    w = np.zeros(x.size)
    for i in range(x.size - 1):
        a, b = x[i], x[i + 1]
        if hypothesis == "axisymmetric":
            w[i] += 2 * np.pi * (b - a) * (2 * a + b) / 6
            w[i + 1] += 2 * np.pi * (b - a) * (a + 2 * b) / 6
        else:
            w[i] += (b - a) / 2
            w[i + 1] += (b - a) / 2
    return w[np.argsort(np.argsort(mesh.nodes[nodes, 0]))]


@pytest.mark.parametrize("hypothesis", ("plane_strain", "plane_stress", "axisymmetric"))
def test_every_pair_stuck_is_the_equilibrium_of_bonded_springs(hypothesis):
    """mu = 10: a block pressed and dragged a little (x = 2e-4, the radial expansion in axisymmetry) sticks
    everywhere, so each pair is a spring k I on its slave node (k = c E / h times its weight, written by hand): the
    displacements equal the dense solve of K + the springs (NumPy) to 1e-10, every pair stuck, the energy 1/2 k |u|^2
    of the springs, the tangential force below mu P."""
    mesh, structure = planar_block(nx=6, ny=3, friction=10.0, hypothesis=hypothesis)
    drag = 0.0 if hypothesis == "axisymmetric" else 2e-4
    values = {"press.x": drag}
    result = dj.analysis.static_analysis(structure, values, tol=1e-12)
    slave = structure.contact_nodes
    k = C * E / (1.0 / 6) * nodal_weights(mesh, slave, hypothesis)
    dofmap = structure.dofmap
    K = np.asarray(structure.stiffness().todense())
    springs = np.zeros((mesh.n_nodes, 2))
    springs[slave] = k[:, None]
    D = np.asarray(dofmap.restrict(jnp.asarray(springs)))
    lifted = np.asarray(structure._lifting(structure._params(values, "test")))
    f = np.asarray(structure.load(values)) - np.asarray(dofmap.restrict(jnp.asarray(springs * lifted)))
    u = np.asarray(dofmap.expand(jnp.asarray(np.linalg.solve(K + np.diag(D), f)))) + lifted
    np.testing.assert_allclose(result.displacement, u, rtol=0, atol=1e-10 * np.abs(u).max())
    state = result.contact
    np.testing.assert_array_equal(np.asarray(state.status), STATUS["stuck"])
    np.testing.assert_allclose(state.energy, 0.5 * np.sum(k[:, None] * u[slave] ** 2), rtol=1e-9)
    P, Q = totals(structure, state)
    assert np.abs(Q[0]) < 10.0 * P
    np.testing.assert_allclose(np.asarray(state.slip), 0.0, atol=1e-15)


def test_every_pair_stuck_in_3d_and_a_rigid_that_drags():
    """A hex8 block stuck (mu = 10) on the rigid plane dragged by its point (``"floor.point"`` moved by (a, b, 0)),
    its top held: the same deformation as the block dragged by (-a, -b) on the plane held, to 1e-10 (the rigid moves
    by the translation of its point); dragged 100 times farther with mu = 0.1, every pair slides, |t| = mu N (1e-12),
    and the force of the contact on the block follows the rigid (1e-3: the expansion of the block turns the slips a
    little)."""
    mesh, structure = solid_block("hex8", friction=10.0)
    shift = np.array([3e-4, -2e-4, 0.0])
    moved = dj.analysis.static_analysis(structure, {"floor.point": jnp.asarray(shift)}, tol=1e-12)
    dragged = dj.analysis.static_analysis(structure, {"press.x": -shift[0], "press.y": -shift[1]}, tol=1e-12)
    np.testing.assert_allclose(moved.displacement - shift, dragged.displacement, rtol=0,
                               atol=1e-10 * np.abs(dragged.displacement).max())
    np.testing.assert_array_equal(np.asarray(moved.contact.status), STATUS["stuck"])
    np.testing.assert_allclose(moved.contact.force, dragged.contact.force, rtol=0,
                               atol=1e-10 * np.abs(dragged.contact.force).max())
    sliding = dj.analysis.static_analysis(structure, {"floor.point": jnp.asarray(100 * shift), "touch.friction": 0.1})
    state = sliding.contact
    np.testing.assert_array_equal(np.asarray(state.status), STATUS["sliding"])
    np.testing.assert_allclose(np.linalg.norm(np.asarray(state.traction), axis=1), 0.1 * np.asarray(state.pressure),
                               rtol=1e-12)
    P, Q = totals(structure, state)
    np.testing.assert_allclose(np.linalg.norm(Q), 0.1 * P, rtol=1e-3)        # nu: the directions differ a little
    np.testing.assert_allclose(Q / np.linalg.norm(Q), shift[:2] / np.linalg.norm(shift), atol=1e-3)


#: The fields of a `ContactState` that hold arrays (``contacts``, the last, is static: task TR1).
ARRAYS = tuple(name for name in dj.model.ContactState._fields if name != "contacts")


def test_stuck_against_sliding_pair_by_pair():
    """Partial slip, a block pressed and dragged at once by amounts that leave pairs stuck, sliding and open (a
    lifted corner): each pair obeys Coulomb's law at the equilibrium, |t| < mu N where it is stuck, |t| = mu N where
    it slides (1e-12), no force where it is open; its slip moved only where it slides; ``contact_state`` of the
    displacement equals the result (one increment from rest)."""
    mesh, structure = planar_block()
    seen = set()
    for mu, drag in ((0.3, 1e-3), (0.5, 1e-3), (0.8, 3e-3), (0.05, 1e-4)):
        values = {"touch.friction": mu, "press.x": drag}
        result = dj.analysis.static_analysis(structure, values)
        state = result.contact
        status = np.asarray(state.status)
        seen.update(status.tolist())
        force = np.asarray(state.force)[structure.contact_nodes]
        N, t = force[:, 1], force[:, 0]
        stuck, sliding, open_ = (status == STATUS[s] for s in ("stuck", "sliding", "open"))
        assert np.all(np.abs(t[stuck]) < mu * N[stuck])
        np.testing.assert_allclose(np.abs(t[sliding]), mu * N[sliding], rtol=1e-12)
        np.testing.assert_array_equal(force[open_], 0.0)
        assert np.all(np.asarray(state.gap)[open_] >= 0)
        np.testing.assert_allclose(np.asarray(state.slip)[stuck], 0.0, atol=1e-15)
        assert np.all(np.abs(np.asarray(state.slip)[sliding, 0]) > 0)
        again = structure.contact_state(result.displacement, values)
        assert again.contacts == state.contacts                     # static: the names and slices of the pairs
        for name in ARRAYS:
            a, b = np.asarray(getattr(again, name)), np.asarray(getattr(state, name))
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * max(np.abs(b).max(), 1.0))
        assert int(result.iterations) <= 40
    assert seen == {0, 1, 2}


def test_friction_zero_is_the_frictionless_contact():
    """``friction=0.0`` (a value, the damped Newton and BiCGStab) and ``friction=None`` (no value, Newton's full steps
    and the conjugate gradient) give the same equilibrium to 1e-10; the frictionless state has no traction, the
    tangential motion of its pairs as slip and its closed pairs sliding."""
    mesh, zero = planar_block(friction=0.0)
    _, none = planar_block(friction=None)
    assert "touch.friction" in zero.values and "touch.friction" not in none.values
    values = {"press.x": 3e-3}
    a = dj.analysis.static_analysis(zero, values)
    b = dj.analysis.static_analysis(none, values)
    for name in ("displacement", "reactions"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=0,
                                   atol=1e-10 * np.abs(getattr(b, name)).max())
    assert a.contact.contacts == b.contact.contacts
    for name in ARRAYS:
        x, y = np.asarray(getattr(a.contact, name)), np.asarray(getattr(b.contact, name))
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-9 * max(np.abs(y).max(), 1e-30))
    np.testing.assert_array_equal(np.asarray(b.contact.traction), 0.0)
    np.testing.assert_array_equal(np.asarray(b.contact.status), np.where(np.asarray(b.contact.gap) < 0, 2, 0))
    u = np.asarray(b.displacement)[none.contact_nodes]
    np.testing.assert_allclose(np.asarray(b.contact.slip), u * [1.0, 0.0], rtol=0, atol=1e-15)


# ----------------------------------------------------------------------------- a path: the recursion
def enumerated_recursion(mesh, structure, path, mu, k):
    """The equilibria of ``path`` on the planar block of `planar_block` (pairs on the rigid line y = 0, its normal
    force k <-u_y>, its tangential force the radial return of -k (u_x - s) on mu N), each increment by the enumeration
    of the statuses of its pairs (open, stuck, sliding either way: 4^p linear systems K u_f - f = F(u) solved by NumPy,
    the one whose solution obeys its statuses kept), then s <- s + e + t / k; written apart from the library (its K,
    its load, its lifting and its dof numbering alone). Returns per increment the displacements [n_nodes, 2] and the
    slips [p]."""
    import itertools
    dofmap = structure.dofmap
    slave = structure.contact_nodes
    K = np.asarray(structure.stiffness().todense())
    ix, iy = dofmap.index.reshape(-1, 2)[slave].T
    assert (ix >= 0).all() and (iy >= 0).all()
    s = np.zeros(slave.size)
    out = []
    for step in range(len(path["press.x"])):
        values = {key: value[step] for key, value in path.items()}
        f = np.asarray(structure.load(values))
        lifted = np.asarray(structure._lifting(structure._params(values, "test")))
        found = []
        for statuses in itertools.product(range(4), repeat=slave.size):      # open, stuck, sliding +x, sliding -x
            A, c = K.copy(), f.copy()
            for i, status in enumerate(statuses):
                if status == 0:
                    continue
                A[iy[i], iy[i]] += k[i]                                     # N = -k u_y
                if status == 1:
                    A[ix[i], ix[i]] += k[i]                                 # t = -k (u_x - s)
                    c[ix[i]] += k[i] * s[i]
                else:
                    A[ix[i], iy[i]] += mu * k[i] * (1.0 if status == 2 else -1.0)   # t = -+ mu k u_y
            u_f = np.linalg.solve(A, c)
            uy, ux = u_f[iy], u_f[ix]
            N, trial = -k * uy, -k * (ux - s)
            slack = 1e-9 * max(np.abs(trial).max(), np.abs(N).max())
            closed = np.array(statuses) > 0
            if np.any(uy[~closed] < -1e-12) or np.any(N[closed] < -slack):
                continue
            stuck, plus, minus = (np.array(statuses) == j for j in (1, 2, 3))
            if np.any(np.abs(trial[stuck]) > mu * N[stuck] + slack) or np.any(trial[plus] < mu * N[plus] - slack) \
                    or np.any(-trial[minus] < mu * N[minus] - slack):
                continue
            t = np.where(stuck, trial, np.where(plus, mu * N, np.where(minus, -mu * N, 0.0)))
            found.append((u_f, t, ux))
        assert found, f"no statuses obey the law at increment {step}"
        u_f, t, ux = found[0]
        for other, *_ in found[1:]:                                         # statuses on a border: one solution
            np.testing.assert_allclose(other, u_f, rtol=0, atol=1e-12 * np.abs(u_f).max())
        s = s + (ux - s) + t / k
        out.append((np.asarray(dofmap.expand(jnp.asarray(u_f))) + lifted, s.copy()))
    return out


def test_a_path_equals_the_recursion_of_the_radial_return():
    """A block pressed, dragged forward, dragged back past its start (the reversal of the slip), lifted off the line
    (every pair open: the slip reset) and pressed again, along a path of 9 increments: each increment equals the
    recursion of the radial return solved by the enumeration of the statuses (NumPy) to 1e-10, its displacements and
    its slips; the slip of the pairs remains after the drag back (the history: the block does not come back to its
    pressed state)."""
    mu = 0.4
    mesh, structure = planar_block(nx=4, ny=2, friction=mu)
    x = np.array([0.0, 4e-4, 8e-4, 1.2e-3, 4e-4, -4e-4, -4e-4, 0.0, 0.0])
    y = np.array([-1e-3, -1e-3, -1e-3, -1e-3, -1e-3, -1e-3, 2e-3, -1e-3, -1e-3])
    path = {"press.x": x, "press.y": y}
    history = dj.analysis.static_analysis(structure, None, path, tol=1e-12)
    slave = structure.contact_nodes
    k = C * E / 0.25 * nodal_weights(mesh, slave, "plane_strain")
    reference = enumerated_recursion(mesh, structure, path, mu, k)
    for step, (u, s) in enumerate(reference):
        np.testing.assert_allclose(history.displacement[step], u, rtol=0, atol=1e-10 * np.abs(u).max())
        np.testing.assert_allclose(history.contact.slip[step][:, 0], s, rtol=0, atol=1e-10 * np.abs(s).max())
    status = np.asarray(history.contact.status)
    assert (status[6] == STATUS["open"]).all()                       # lifted: every pair open
    assert (status[1:4] == STATUS["sliding"]).any() and (status[0] == STATUS["stuck"]).any()
    np.testing.assert_allclose(np.asarray(history.contact.slip[6])[:, 0], np.asarray(history.displacement[6])[slave, 0],
                               rtol=1e-12)                           # open: the slip follows the node
    assert np.abs(np.asarray(history.displacement[4]) - np.asarray(history.displacement[1])).max() > 1e-5
    assert np.asarray(history.iterations).max() <= 30


# -------------------------------------------------------------------------------- Cattaneo and Mindlin
#: Cattaneo and Mindlin: the cylinder of radius R pressed by DELTA on a block of the same material, then dragged by
#: DRAGS; b / R about 0.05 at h = b / 10 (`test_hertz.py`)
R, B, DELTA, DRAGS = 1.0, 0.05, 5e-3, 5e-4 * np.arange(1, 7)


@pytest.mark.slow
def test_cattaneo_mindlin_partial_slip():
    """The ``block`` case of `test_hertz.py` whole (the half disc and the block mirrored about the axis, quad4 at
    h = b / 10, c = 100, mu = 0.5): pressed by 5e-3, then dragged by 0.5e-3 to 3e-3 on a path. The materials are
    the same, so the normal and tangential problems do not couple: P stays that of the pressing (1e-5, measured
    1.7e-6), no pair slides while pressed, and the stick zone |x| < c of Cattaneo and Mindlin has c / a =
    sqrt(1 - Q / mu P) (Johnson, *Contact Mechanics*, 1985, section 7.1). c and a are measured by the moments of the
    deficit D = mu N - |T| (the elliptic traction of the stick zone, zero where the pairs slide) and of N: c^2 = 4 sum
    D x^2 / sum D, a^2 = 4 sum N x^2 / sum N. At Q / mu P = 0.75, c / a within 5 % (measured -2.0 %), and within 5 %
    at every drag; the stuck pairs inside |x| < 1.05 c, the sliding ones outside 0.95 c."""
    mu, h = 0.5, B / 10
    mesh = combine({"DISC": mirrored(disc(R, h, fine=1.5 * B)),
                    "BLOCK": mirrored(block(R, R, 1.4 * h, fine=1.5 * B, top=-R))})
    setup = setup_of(mesh)
    setup.displacement("base", nodes="BLOCK.BOTTOM", x=0.0, y=0.0)
    setup.displacement("press", nodes="DISC.TOP", x=0.0, y=-DELTA)
    setup.contact("touch", slave="DISC.ARC", master="BLOCK.TOP", penalty=C, friction=mu)
    structure = setup.build()
    drags = np.concatenate([[0.0], DRAGS])
    path = {"press.x": drags, "press.y": np.full(drags.size, -DELTA)}
    history = dj.analysis.static_analysis(structure, None, path)
    slave = structure.contact_nodes
    x = mesh.nodes[slave, 0]
    force = np.asarray(history.contact.force)[:, slave]
    N, T = force[..., 1], -force[..., 0]
    P, Q = N.sum(axis=1), T.sum(axis=1)
    status = np.asarray(history.contact.status)
    np.testing.assert_allclose(P, P[0], rtol=1e-5)
    assert not (status[0] == STATUS["sliding"]).any()
    a = np.sqrt(4 * np.sum(N * x ** 2, axis=1) / P)
    ratio = Q / (mu * P)
    assert 0.7 < ratio[-1] < 0.8
    for k in range(1, drags.size):
        D = mu * N[k] - T[k]
        c = np.sqrt(4 * np.sum(D * x ** 2) / D.sum())
        assert abs(c / a[k] / np.sqrt(1 - ratio[k]) - 1) < 0.05, (k, ratio[k], c / a[k])
        stuck, sliding = status[k] == STATUS["stuck"], status[k] == STATUS["sliding"]
        assert np.all(np.abs(x[stuck]) < 1.05 * c) and np.all(np.abs(x[sliding]) > 0.95 * c)
    assert np.asarray(history.iterations).max() <= 12


# ------------------------------------------------------------------------------------------- derivatives
@pytest.mark.slow
def test_the_derivatives_in_mu_against_finite_differences(caplog):
    """On a path (pressed, then dragged in two increments; pairs stuck and sliding at its end), the derivatives of the
    tangential reaction of the top at the end in mu (a value), E and the drag (the path) equal central differences at
    the same statuses to 1e-6 (measured 1.8e-9 at most); jacfwd = jacrev to 1e-8 (3e-12); the second derivative in mu
    by forward over reverse (``jax.jacfwd(jax.grad(...))``) equals the differences of the gradient to 1e-6 (4.5e-9);
    in full sliding d(Q / P) / d mu = 1 exactly (1e-9); ``jax.vmap`` over mu equals the loop to 1e-12 and new values
    compile nothing."""
    mesh, structure = planar_block()
    top = mesh.node_sets["y1"]

    def run(p):
        values = {"touch.friction": p[0], "polymer.E": p[1]}
        path = {"press.x": p[2] * jnp.array([0.0, 0.5, 1.0]), "press.y": jnp.full(3, -1e-3)}
        return dj.analysis.static_analysis(structure, values, path, tol=1e-12)

    def reaction(p):
        return jnp.sum(run(p).reactions[-1, top, 0])

    p = jnp.array([0.3, E, 6e-4])
    status = np.asarray(run(p).contact.status[-1])
    assert {1, 2} <= set(status.tolist())
    gradient = np.asarray(jax.grad(reaction)(p))
    for i, step in enumerate((1e-4, 1e-3, 1e-8)):
        e = jnp.zeros(3).at[i].set(step)
        for sign in (1, -1):
            np.testing.assert_array_equal(np.asarray(run(p + sign * e).contact.status[-1]), status)
        fd = (float(reaction(p + e)) - float(reaction(p - e))) / (2 * step)
        np.testing.assert_allclose(gradient[i], fd, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(reaction)(p)), gradient, rtol=1e-8)
    in_mu = jax.grad(lambda mu: reaction(p.at[0].set(mu)))
    second = float(jax.jacfwd(in_mu)(0.3))
    np.testing.assert_allclose(second, (float(in_mu(0.3 + 1e-4)) - float(in_mu(0.3 - 1e-4))) / 2e-4, rtol=1e-6)

    def ratio(mu):
        state = dj.analysis.static_analysis(structure, {"touch.friction": mu, "press.x": 0.05}).contact
        force = state.force[structure.contact_nodes]
        return -jnp.sum(force[:, 0]) / jnp.sum(force[:, 1])

    np.testing.assert_allclose(jax.grad(ratio)(0.3), 1.0, rtol=1e-9)
    mus = jnp.array([0.1, 0.3, 0.6])
    over = jax.vmap(lambda mu: reaction(p.at[0].set(mu)))
    np.testing.assert_allclose(over(mus), [float(reaction(p.at[0].set(m))) for m in mus], rtol=1e-12)
    caplog.clear()
    with jax.log_compiles(), caplog.at_level(logging.DEBUG, logger="jax"):
        over(mus + 0.05)
    assert sum("Compiling jit(_equilibrium)" in record.getMessage() for record in caplog.records) == 0


# ------------------------------------------------------------------------------------- the declaration
def test_the_declaration_of_friction():
    """``friction=``: None, no value; a number or a field per node, the value ``"<contact>.friction"``, >= 0 on the
    slave nodes (a negative entry elsewhere taken), refused negative, not finite, as a bool or a string, and checked
    when an analysis receives it (not when traced); written by ``to_mapping`` and read back; on a path."""
    mesh = rectangle(4, 2, 1.0, 0.5)
    setup = setup_of(mesh)
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor")
    assert "touch.friction" not in setup.build().values
    field = np.full(mesh.n_nodes, 0.2)
    field[mesh.node_sets["y1"]] = -1.0                                   # not a slave node
    setup.contact("touch", slave="y0", master="floor", friction=field)
    structure = setup.build()
    np.testing.assert_array_equal(structure.values["touch.friction"], field)
    for wrong, error in ((-0.1, ValueError), (np.nan, ValueError), (True, TypeError), ("0.3", TypeError),
                         ([0.1, 0.2], ValueError)):
        with pytest.raises(error, match="friction"):
            setup.contact("touch", slave="y0", master="floor", friction=wrong)
    field[mesh.node_sets["y0"][1]] = -0.5
    with pytest.raises(ValueError, match="friction= is >= 0 on the slave nodes"):
        setup.contact("touch", slave="y0", master="floor", friction=field)
    with pytest.raises(ValueError, match="touch.friction.*>= 0"):
        dj.analysis.static_analysis(structure, {"touch.friction": -0.2})
    with pytest.raises(ValueError, match="touch.friction.*not finite"):
        dj.analysis.static_analysis(structure, {"touch.friction": np.nan})
    with pytest.raises(ValueError, match="touch.friction.*increment 1.*>= 0"):
        dj.analysis.static_analysis(structure, None, {"touch.friction": jnp.array([0.2, -0.2])})
    again = dj.model.Setup.from_mapping(setup.to_mapping(), mesh).build()
    np.testing.assert_array_equal(again.values["touch.friction"], structure.values["touch.friction"])
    history = dj.analysis.static_analysis(structure, None, {"touch.friction": jnp.array([0.2, 0.4])})
    assert history.contact.status.shape == (2, structure.contact_nodes.size)
    assert history.contact.traction.shape == history.contact.slip.shape == (2, structure.contact_nodes.size, 2)
    assert history.contact.status.dtype == jnp.int32


def test_the_scene_of_a_result_with_friction():
    """A frictional result in a scene: its contact, the pressures, tractions and slips of its pairs, their statuses
    stuck or sliding where the pressure is positive (the schema /2 of step V: `tests/test_contact_view.py`)."""
    mesh, structure = planar_block()
    result = dj.analysis.static_analysis(structure, {"press.x": 1e-3})
    scene = dj.view.scene(structure, result)
    contact, = scene.meta["contacts"]
    np.testing.assert_array_equal(contact["slave"], structure.contact_nodes)
    assert contact["friction"] == float(structure.values["touch.friction"])
    nodes = structure.contact_nodes
    pressure = np.asarray(scene.fields["contact_pressure"].values)[0]
    np.testing.assert_array_equal(pressure[nodes], result.contact.pressure)
    np.testing.assert_array_equal(scene.fields["contact_traction"].values[0, nodes], result.contact.traction)
    np.testing.assert_array_equal(scene.fields["contact_slip"].values[0, nodes], result.contact.slip)
    expected = np.where(np.asarray(result.contact.pressure) > 0.0, np.asarray(result.contact.status) + 1, 0)
    np.testing.assert_array_equal(scene.fields["contact_status"].values[0, nodes], expected)


# ---------------------------------------------------------------------------------- the BiCGStab wrapper
def bicgstab(n, preconditioner, rtol=1e-12):
    P = lx.FunctionLinearOperator(preconditioner, jax.ShapeDtypeStruct((n,), jnp.float64), tags=static._SPD)
    M = lx.FunctionLinearOperator(lambda z: z, jax.ShapeDtypeStruct((n,), jnp.float64))
    return static._PreconditionedBiCGStab(rtol, 0.0, 10 * n, P, M)


def test_the_bicgstab_wrapper():
    """`analysis.static._PreconditionedBiCGStab` on a non-symmetric matrix: J z = b to 1e-12 (a dense solve), the
    transposed solve (the adjoint) to 1e-12, 0 for a zero right-hand side (lineax's BiCGStab gives NaN there), also in
    a lane of ``jax.vmap`` beside a nonzero one, and a solve that cannot converge raises."""
    rng = np.random.default_rng(0)
    n = 30
    A = np.eye(n) * 4 + rng.normal(size=(n, n)) * 0.3
    A_inv_diag = 1.0 / np.diag(A)
    operator = lx.MatrixLinearOperator(jnp.asarray(A))
    solver = bicgstab(n, lambda r: jnp.asarray(A_inv_diag) * r)
    b = jnp.asarray(rng.normal(size=n))
    z = lx.linear_solve(operator, b, solver).value
    np.testing.assert_allclose(z, np.linalg.solve(A, b), rtol=0, atol=1e-11)
    transposed = jax.linear_transpose(lambda v: lx.linear_solve(operator, v, solver).value, b)(b)[0]
    np.testing.assert_allclose(transposed, np.linalg.solve(A.T, b), rtol=0, atol=1e-11)
    zero = lx.linear_solve(operator, jnp.zeros(n), solver).value
    np.testing.assert_array_equal(zero, 0.0)
    assert np.isnan(np.asarray(lx.linear_solve(operator, jnp.zeros(n), lx.BiCGStab(rtol=1e-12, atol=1e-12),
                                               throw=False).value)).any()
    lanes = jax.vmap(lambda v: lx.linear_solve(operator, v, solver).value)(jnp.stack([b, jnp.zeros(n)]))
    np.testing.assert_allclose(lanes[0], z, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(lanes[1], 0.0)
    singular = lx.MatrixLinearOperator(jnp.asarray(np.diag(np.r_[np.ones(n - 1), 0.0]) + np.triu(np.ones((n, n)), 1)))
    with pytest.raises(Exception, match="BiCGStab"):
        np.asarray(lx.linear_solve(singular, b, bicgstab(n, lambda r: r)).value)


# ----------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """The partial slip of `test_stuck_against_sliding_pair_by_pair` on the GPU (``preconditioner="auto"``: Jacobi
    BiCGStab) and on the CPU (the factorization): the reactions within 1e-6 of each other at tol 1e-8, and the
    derivative of the tangential reaction in mu within 1e-5."""
    mesh, structure = planar_block()
    top = mesh.node_sets["y1"]

    def reaction(mu):
        result = dj.analysis.static_analysis(structure, {"touch.friction": mu, "press.x": 1e-3}, tol=1e-8)
        return jnp.sum(result.reactions[top, 0])

    gpu = jax.devices("gpu")[0]
    with jax.default_device(gpu):
        on_gpu = jax.value_and_grad(reaction)(jax.device_put(0.3, gpu))
    with jax.default_device(jax.devices("cpu")[0]):
        on_cpu = jax.value_and_grad(reaction)(0.3)
    np.testing.assert_allclose(float(on_gpu[0]), float(on_cpu[0]), rtol=1e-6)
    np.testing.assert_allclose(float(on_gpu[1]), float(on_cpu[1]), rtol=1e-5)
