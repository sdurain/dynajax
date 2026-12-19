"""Large sliding of the penalty contact between two meshed surfaces (`model.Setup.contact(..., sliding="large")`), in
plane and in 3D, along the load paths of `analysis.static_analysis` (step S of the plan
``docs/plans/2026-11-24-contact.md``; decision ``docs/decisions/2026-11-25-large-sliding.md``).

The references are independent of the solver: Coulomb's law pair by pair in full sliding (each closed pair carries mu
times its normal force: "force = mu N") and the balance of the forces at each increment (the contact forces on a body
equal minus the reactions of its supports, those on both bodies sum to zero); the translation invariance of a block
sliding on a uniform base (its normal force the same at every position); small sliding where nothing slides (bodies
whose nodes coincide under a uniform pressure, exact); the closest point of the master found by brute force in NumPy;
free rolling of a cylinder on a block of the same material (no tangential force) against rolling with sliding
(mu P); finite differences.
"""
import gc
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from disc import block, combine, disc, mirrored
from helpers import directional_fd, stack

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU, MU = 1000.0, 0.3, 0.3
STATUS = {name: k for k, name in enumerate(dj.model.contact.STATUSES)}
#: the facets of the base of `sliding_block`, their length
H = 0.05


@pytest.fixture(autouse=True)
def released():
    """The compiled programs released before and after each test (`jax.clear_caches`): XLA's code of an analysis in
    large sliding on the CPU maps about 5000 regions of memory (measured: 800 to 7051 for a 2D block, back to 1687
    once released), and a process may hold 65530 of them (``vm.max_map_count``): a dozen analyses of this module in
    one process, the suite's, would exhaust them."""
    jax.clear_caches()
    gc.collect()
    yield
    jax.clear_caches()
    gc.collect()


def setup_of(mesh, hypothesis="plane_strain"):
    """The setup of ``mesh``: the material "polymer" (E, nu), the elements "bodies" of a planar mesh."""
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    if hypothesis is not None:
        setup.elements("bodies", formulation=hypothesis)
    return setup


def sliding_block(friction=MU, cell="quad4", sliding="large", gap=None):
    """``(mesh, structure)``: a block 1 x 0.5 (8 x 4 cells, "upper") on a base 5 x 0.4 from x = -1 (100 x 4 cells of
    `H`, "lower"), plane strain, the default penalty; the base held at its bottom ("base"), the top of the block
    driven by "press" (x, y); the contact "touch" of the bottom of the block on the top of the base."""
    tri = cell in ("tri3", "tri6")
    lower = rectangle(100, 4, 5.0, 0.4, origin=(-1.0, -0.4), cell_type="tri3" if tri else "quad4")
    upper = rectangle(8, 4, 1.0, 0.5, cell_type="tri3" if tri else "quad4")
    mesh = stack(lower, upper)
    mesh = mesh.with_degree(2) if cell in ("quad8", "tri6") else mesh
    setup = setup_of(mesh)
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", friction=friction, sliding=sliding, gap=gap)
    return mesh, setup.build()


def dragged(drags, press=1e-3):
    """The path of `sliding_block`: pressed by ``press`` (the first increment), then dragged along x by ``drags``."""
    drags = np.concatenate([[0.0], np.asarray(drags, dtype=float)])
    return {"press.x": drags, "press.y": np.full(drags.size, -press)}


def balanced(mesh, structure, result, driven, held):
    """The largest relative imbalance over the increments of ``result``: the contact forces on the slave nodes plus the
    reactions of the ``driven`` nodes (the slave body is held by them alone), the contact forces of both bodies, the
    reactions of ``driven`` and ``held``; relative to the largest normal force."""
    force = np.asarray(result.contact.force)
    reactions = np.asarray(result.reactions)
    slave = structure.contact_nodes
    scale = np.abs(force[:, slave].sum(axis=1)).max()
    imbalance = [force[:, slave].sum(axis=1) + reactions[:, driven].sum(axis=1), force.sum(axis=1),
                 reactions[:, driven].sum(axis=1) + reactions[:, held].sum(axis=1)]
    return max(np.abs(a).max() for a in imbalance) / scale


# ------------------------------------------------------------------------------------------ the declaration
def test_the_declaration_of_large_sliding():
    """``sliding=`` is "small" (the default, not written by ``to_mapping``: the mappings of small sliding as before)
    or "large", a descriptor written and read back; refused unknown, not a string, and against a rigid (a plane, a
    sphere, a name of no region: their values move them, a plane exactly), with what to use instead."""
    mesh, structure = sliding_block()
    assert structure.topology.contacts[0].sliding == "large"
    setup = setup_of(mesh)
    with pytest.raises(ValueError, match=r"sliding= is one of \['small', 'large'\], got 'big'"):
        setup.contact("touch", slave="upper_y0", master="lower_y1", sliding="big")
    with pytest.raises(ValueError, match="sliding= is one of"):
        setup.contact("touch", slave="upper_y0", master="lower_y1", sliding=True)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.rigid("ball", shape="sphere", point=(0.0, 1.0), radius=0.5)
    for rigid in ("floor", "ball", "later"):
        with pytest.raises(ValueError, match="sliding='large' is for two meshed surfaces.*keep sliding='small'"):
            setup.contact("touch", slave="upper_y0", master=rigid, sliding="large")
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    for sliding in ("small", "large"):
        setup.contact("touch", slave="upper_y0", master="lower_y1", sliding=sliding, friction=0.2)
        mapping = setup.to_mapping()
        contact, = [d for d in mapping["declarations"] if d["kind"] == "contact"]
        assert contact.get("sliding") == (None if sliding == "small" else sliding)
        again = dj.model.Setup.from_mapping(mapping, mesh)
        assert again.to_mapping() == mapping
        assert again.build().topology.contacts[0].sliding == sliding


@pytest.mark.slow
def test_the_scene_of_a_result_in_large_sliding():
    """A result in large sliding (one increment from rest, pressed and dragged by a quarter of a facet) in a scene:
    its contact, and the pressures of its pairs; ``Structure.contact_state`` of its displacements equals its
    contact."""
    mesh, structure = sliding_block()
    result = dj.analysis.static_analysis(structure, {"press.x": H / 4})
    scene = dj.view.scene(structure, result)
    contact, = scene.meta["contacts"]
    np.testing.assert_array_equal(contact["slave"], structure.contact_nodes)
    pressure = np.asarray(scene.fields["contact_pressure"].values)[0]
    np.testing.assert_array_equal(pressure[structure.contact_nodes], result.contact.pressure)
    state = structure.contact_state(result.displacement, {"press.x": H / 4})
    for field in ("gap", "pressure", "force", "traction", "slip", "status"):
        np.testing.assert_allclose(np.asarray(getattr(state, field)), np.asarray(getattr(result.contact, field)),
                                   rtol=1e-12, atol=1e-15)


# ------------------------------------------------------------------------------- where nothing slides
@pytest.mark.parametrize("cell", ("quad4", pytest.param("quad8", marks=pytest.mark.slow),
                                  pytest.param("hex8", marks=pytest.mark.slow)))
@pytest.mark.slow
def test_coincident_bodies_under_a_uniform_pressure_as_in_small_sliding(cell):
    """Two bodies of the same material and width whose nodes coincide on their interface, on symmetry planes (rollers:
    a uniaxial compression of both, which expand alike), pressed: the interface stays flat and nothing slides, so
    large sliding gives what small sliding gives (the pairs of the build), to 1e-10: the displacements, the gaps, the
    pressures (uniform) and the forces; the gap at rest is exactly zero."""
    if cell == "hex8":
        mesh = stack(box(4, 3, 2, 1.0, 0.6, 0.4, origin=(0.0, 0.0, -0.4)), box(4, 3, 2, 1.0, 0.6, 0.4))
        setup = setup_of(mesh, None)
        setup.displacement("base", nodes="lower_z0", z=0.0)
        setup.displacement("press", nodes="upper_z1", z=-1e-3)
        for side, component in (("x0", "x"), ("y0", "y")):
            nodes = np.union1d(mesh.node_sets[f"lower_{side}"], mesh.node_sets[f"upper_{side}"])
            setup.displacement(f"symmetry_{side}", nodes=nodes, **{component: 0.0})
        slave, master = "upper_z0", "lower_z1"
    else:
        lower = rectangle(4, 2, 1.0, 0.4, origin=(0.0, -0.4))
        mesh = stack(lower, rectangle(4, 2, 1.0, 0.5))
        mesh = mesh.with_degree(2) if cell == "quad8" else mesh
        setup = setup_of(mesh)
        setup.displacement("base", nodes="lower_y0", y=0.0)
        setup.displacement("press", nodes="upper_y1", y=-1e-3)
        setup.displacement("symmetry", nodes=np.union1d(mesh.node_sets["lower_x0"], mesh.node_sets["upper_x0"]),
                           x=0.0)
        slave, master = "upper_y0", "lower_y1"
    results = {}
    for sliding in ("small", "large"):
        variant = setup.copy()
        variant.contact("touch", slave=slave, master=master, penalty=100.0, sliding=sliding)
        structure = variant.build()
        results[sliding] = (structure, dj.analysis.static_analysis(structure))
    (small_structure, small), (structure, large) = results["small"], results["large"]
    np.testing.assert_array_equal(structure.contact_nodes, small_structure.contact_nodes)
    scale = np.abs(small.displacement).max()
    np.testing.assert_allclose(large.displacement, small.displacement, rtol=0, atol=1e-10 * scale)
    for field in ("gap", "pressure", "force"):
        a, b = np.asarray(getattr(large.contact, field)), np.asarray(getattr(small.contact, field))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * np.abs(b).max())
    rest = structure.contact_state(np.zeros_like(np.asarray(large.displacement)))
    np.testing.assert_array_equal(np.asarray(rest.gap), 0.0)


# --------------------------------------------------------------------------------------- full sliding
@pytest.mark.slow
def test_a_block_slides_over_tens_of_facets_at_mu_n():
    """The block pressed by 1e-3, then dragged by 1.5 in 60 increments: its nodes slide over 30 facets of the base.
    At every increment of the drag every pair is closed and slides, its traction mu times its pressure (Coulomb, to
    1e-12: "force = mu N"); the forces balance (the contact forces on the block and the reactions of its top, those
    on both bodies, the reactions of the top and of the base) to 1e-9; the normal force is the same at every
    position (the base is uniform) within 1e-3, and the tangential force along the drag mu times it within 1e-3 (the
    normal of the deformed base turns the forces a little); the plastic slip of every pair is the drag within 1e-2."""
    mesh, structure = sliding_block()
    drags = np.linspace(0.0, 1.5, 61)[1:]
    result = dj.analysis.static_analysis(structure, None, dragged(drags))
    state = result.contact
    slave = structure.contact_nodes
    force = np.asarray(state.force)[:, slave]
    P, Q = force[..., 1].sum(axis=1), -force[..., 0].sum(axis=1)
    gap, status = np.asarray(state.gap), np.asarray(state.status)
    sliding = slice(2, None)                                   # the first drag sets the block sliding
    assert np.all(gap[sliding] < 0.0) and np.all(status[sliding] == STATUS["sliding"])
    traction = np.linalg.norm(np.asarray(state.traction), axis=-1)
    np.testing.assert_allclose(traction[sliding], MU * np.asarray(state.pressure)[sliding], rtol=1e-12)
    assert balanced(mesh, structure, result, mesh.node_sets["upper_y1"], mesh.node_sets["lower_y0"]) < 1e-9
    np.testing.assert_allclose(P[sliding], P[2], rtol=1e-3)
    np.testing.assert_allclose(Q[sliding] / P[sliding], MU, rtol=1e-3)
    slip = np.asarray(state.slip)[-1]
    np.testing.assert_allclose(slip[:, 0], drags[-1], rtol=1e-2)
    assert np.asarray(result.iterations).max() <= 12


@pytest.mark.slow
def test_the_edge_check_asks_for_more_increments():
    """Dragged by three facets in one increment, a closed pair ends on an edge of its master facet that none of its
    candidates (found around it at the start of the increment) shares: the analysis raises, and says to increase the
    number of increments (`test_a_block_slides_over_tens_of_facets_at_mu_n` drags by half a facet per increment)."""
    mesh, structure = sliding_block()
    with pytest.raises(Exception, match="increase the number of increments"):
        np.asarray(dj.analysis.static_analysis(structure, None, dragged([3 * H])).displacement)


@pytest.mark.slow
def test_the_bound_of_the_tangent_in_large_sliding():
    """The bound of the hook (the round-off floor of the linear solves) bounds the largest entry of |H| z, H the
    Jacobian of minus the contact forces in u, for z >= 0 random, the block slid by 0.6 of a facet from the start of
    the increment (its contact points on other facets than at its start), with and without friction."""
    for friction in (None, MU):
        mesh, structure = sliding_block(friction=friction)
        model = dj.model.contact
        params = structure.values
        hook = model._hook(structure)
        state = hook.rest(structure, params)
        u = np.zeros((mesh.n_nodes, 2))
        upper = np.arange(mesh.n_nodes) >= 505
        u[upper] = [0.6 * H, -1e-3]
        u[upper, 1] += 2e-4 * mesh.nodes[upper, 1]
        H_ = jax.jacfwd(lambda v: -hook.forces(structure, params, v, state).ravel())(jnp.asarray(u)).reshape(
            u.size, u.size)
        z = np.abs(np.random.default_rng(0).normal(size=u.shape))
        bound = np.asarray(hook.bound(structure, params, jnp.asarray(z), state))
        assert np.abs(np.asarray(H_)).dot(z.ravel()).max() <= bound.max()


@pytest.mark.slow
@pytest.mark.parametrize("cell", ("hex8", "tet4"))
def test_a_block_slides_in_3d(cell):
    """A block 0.5 x 0.5 x 0.125 (8 x 8 x 1 cells, the slave the finer surface) on a plate 1.75 x 1.5 x 0.125 (14 x
    12 x 1 cells of 0.125), its nodes on the lines of the plate (where its surface folds under the block): pressed by
    1e-3, then dragged along (2, 1, 0) by 0.375 in 8 increments (its nodes cross 3 facets along x, 2 along y). At every
    increment of the drag every closed pair slides, its traction mu times its pressure (1e-12); the forces balance
    (1e-9); the normal force stays that of the first sliding increment within 3 % (its nodes pass over the facets of
    a coarser master), the tangential one mu times it along the drag within 1e-2; the slips of the pairs are the drag
    within 1e-2."""
    mesh = stack(box(14, 12, 1, 1.75, 1.5, 0.125, origin=(-0.5, -0.5, -0.125), cell_type=cell),
                 box(8, 8, 1, 0.5, 0.5, 0.125, cell_type=cell))
    setup = setup_of(mesh, None)
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.contact("touch", slave="upper_z0", master="lower_z1", friction=MU, sliding="large")
    structure = setup.build()
    direction = np.array([2.0, 1.0, 0.0]) / np.sqrt(5.0)
    s = np.concatenate([[0.0], np.linspace(0.0, 0.375, 9)[1:]])
    path = {"press.x": s * direction[0], "press.y": s * direction[1], "press.z": np.full(s.size, -1e-3)}
    result = dj.analysis.static_analysis(structure, None, path)
    state = result.contact
    slave = structure.contact_nodes
    force = np.asarray(state.force)[:, slave]
    P, Q = force[..., 2].sum(axis=1), -force[..., :2].sum(axis=1)
    closed = np.asarray(state.gap) < 0.0
    sliding = slice(2, None)
    assert closed[sliding].mean() > 0.9
    np.testing.assert_array_equal(np.asarray(state.status)[sliding][closed[sliding]], STATUS["sliding"])
    traction = np.linalg.norm(np.asarray(state.traction), axis=-1)
    np.testing.assert_allclose(traction[sliding][closed[sliding]],
                               MU * np.asarray(state.pressure)[sliding][closed[sliding]], rtol=1e-12)
    assert balanced(mesh, structure, result, mesh.node_sets["upper_z1"], mesh.node_sets["lower_z0"]) < 1e-9
    np.testing.assert_allclose(P[sliding], P[2], rtol=3e-2)
    np.testing.assert_allclose(Q[sliding], MU * P[sliding, None] * direction[:2], rtol=0, atol=1e-2 * MU * P.max())
    slip = np.asarray(state.slip)[-1][closed[-1], :2]
    np.testing.assert_allclose(slip, np.broadcast_to(s[-1] * direction[:2], slip.shape), rtol=0, atol=1e-2 * s[-1])


# ------------------------------------------------------------------------------ a cylinder rolls and slides
#: the cylinder of the ``block`` case of `test_hertz.py`, whole: radius, contact half-width sought, depth
R, B, DELTA = 1.0, 0.05, 5e-3


def cylinder(mu):
    """``(mesh, structure)``: the half disc of radius R on the block, both mirrored about x = 0, quad4 at h = B / 5
    over 2.5 B from the contact point; the block held at its bottom, the disc driven by its top ("press", one value
    per node), its arc the slave of the contact "touch" in large sliding."""
    h = B / 5
    mesh = combine({"DISC": mirrored(disc(R, h, fine=2.5 * B)),
                    "BLOCK": mirrored(block(R, R, 1.4 * h, fine=2.5 * B, top=-R))})
    setup = setup_of(mesh)
    setup.displacement("base", nodes="BLOCK.BOTTOM", x=0.0, y=0.0)
    setup.displacement("press", nodes="DISC.TOP", x=0.0, y=-DELTA)
    setup.contact("touch", slave="DISC.ARC", master="BLOCK.TOP", friction=mu, sliding="large")
    return mesh, setup.build()


def rolled(mesh, d, theta):
    """The path of `cylinder`: its top (the diameter y = 0 through the centre) moved by ``d`` along x and turned by
    ``theta`` about the centre, linearized (x - theta y, y + theta x: strain-free), the centre raised by R (sqrt(1 +
    theta^2) - 1), since the disc so turned is a circle of radius R sqrt(1 + theta^2): its depth stays DELTA."""
    x = mesh.nodes[:, 0]
    lift = -DELTA + R * (np.sqrt(1.0 + theta ** 2) - 1.0)
    return {"press.x": np.repeat(d[:, None], mesh.n_nodes, axis=1), "press.y": lift[:, None] + theta[:, None] * x}


@pytest.mark.slow
def test_a_cylinder_rolls_and_slides():
    """The cylinder pressed by DELTA on the block (mu = 0.5), then moved by B in 10 increments. Rolling (turned by -d
    / R), the material under the contact changes on both surfaces (over 5 cells of the disc and 4 of the block): the
    pairs stick but at the edges of the contact, the tangential force stays below 3 % of mu P (free rolling of bodies
    of one material carries none; the linearized rotation of small strains adds a little, growing as theta^2).
    Rolling while sliding (turned by -d / (2 R)), every closed pair slides, its traction mu times its pressure
    (1e-12), Q = mu P within 1 % (the normals of the curved contact). In both, the normal force stays that of the
    pressing within 0.5 %, the centre of the pressure follows the disc (its motion that of d within B / 200 once it
    rolls or slides steadily) and the forces balance at every increment (1e-9)."""
    mu = 0.5
    mesh, structure = cylinder(mu)
    d = np.concatenate([[0.0], np.linspace(0.0, B, 11)[1:]])
    slave = structure.contact_nodes
    for turn, rolling in ((-d / R, True), (-d / (2 * R), False)):
        result = dj.analysis.static_analysis(structure, None, rolled(mesh, d, turn))
        state = result.contact
        force = np.asarray(state.force)[:, slave]
        N, T = force[..., 1], -force[..., 0]
        P, Q = N.sum(axis=1), T.sum(axis=1)
        status = np.asarray(state.status)
        closed = np.asarray(state.gap) < 0.0
        np.testing.assert_allclose(P, P[0], rtol=5e-3)
        x = mesh.nodes[slave, 0] + np.asarray(result.displacement)[:, slave, 0]
        centre = np.sum(N * x, axis=1) / P
        np.testing.assert_allclose(centre[2:] - centre[2], d[2:] - d[2], rtol=0, atol=5e-3 * B)
        assert balanced(mesh, structure, result, mesh.node_sets["DISC.TOP"], mesh.node_sets["BLOCK.BOTTOM"]) < 1e-9
        if rolling:
            assert np.abs(Q / (mu * P)).max() < 0.03
            assert (status[1:] == STATUS["stuck"]).sum(axis=1).min() >= 0.8 * closed[1:].sum(axis=1).min()
        else:
            assert np.all(status[2:][closed[2:]] == STATUS["sliding"])
            traction = np.linalg.norm(np.asarray(state.traction), axis=-1)
            np.testing.assert_allclose(traction[2:][closed[2:]], mu * np.asarray(state.pressure)[2:][closed[2:]],
                                       rtol=1e-12)
            np.testing.assert_allclose(Q[2:] / P[2:], mu, rtol=1e-2)


# ------------------------------------------------------------------------- the contact of a displacement
def closest_segment(x, a, b, tolerance):
    """The gaps [s] of the points ``x`` [s, 2] to the line of segments a -> b [m, 2] (their outward normal the tangent
    turned clockwise), by brute force: the nearest segments (within ``tolerance`` of the nearest distance), among them
    one the point projects inside, then the one it faces most; the gap (x - p) . n at the closest point p."""
    edge = b - a
    t = np.einsum("smi,mi->sm", x[:, None] - a, edge) / np.sum(edge * edge, axis=1)
    inside = (t >= -1e-8) & (t <= 1.0 + 1e-8)
    p = a + np.clip(t, 0.0, 1.0)[..., None] * edge
    n = np.stack([edge[:, 1], -edge[:, 0]], axis=1) / np.linalg.norm(edge, axis=1)[:, None]
    distance = np.linalg.norm(x[:, None] - p, axis=-1)
    facing = np.einsum("smi,mi->sm", x[:, None] - p, n)
    near = distance <= distance.min(axis=1, keepdims=True) + tolerance
    key = np.where(near, np.where(inside, 1.0, 0.0) * 1e3 + facing, -np.inf)
    return facing[np.arange(x.shape[0]), np.argmax(key, axis=1)]


def closest_triangle(x, triangles, tolerance):
    """The gaps [s] of the points ``x`` [s, 3] to the triangles [m, 3, 3] (their outward normal by their node order),
    by brute force (the closest point of each triangle: on its plane inside it, else on its nearest edge), with the
    rule of `closest_segment`."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    n = np.cross(b - a, c - a)
    n = n / np.linalg.norm(n, axis=1)[:, None]
    foot = x[:, None] - np.einsum("smi,mi->sm", x[:, None] - a, n)[..., None] * n
    # barycentric coordinates of the foot
    v0, v1, v2 = b - a, c - a, foot - a
    d00, d01, d11 = np.sum(v0 * v0, -1), np.sum(v0 * v1, -1), np.sum(v1 * v1, -1)
    d20, d21 = np.sum(v2 * v0, -1), np.sum(v2 * v1, -1)
    det = d00 * d11 - d01 * d01
    beta, gamma = (d11 * d20 - d01 * d21) / det, (d00 * d21 - d01 * d20) / det
    inside = (beta >= -1e-8) & (gamma >= -1e-8) & (beta + gamma <= 1.0 + 1e-8)
    best, best_distance = foot.copy(), np.full(foot.shape[:2], np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        e = q - p
        t = np.clip(np.einsum("smi,mi->sm", x[:, None] - p, e) / np.sum(e * e, axis=1), 0.0, 1.0)
        point = p + t[..., None] * e
        distance = np.linalg.norm(x[:, None] - point, axis=-1)
        closer = distance < best_distance
        best = np.where(closer[..., None], point, best)
        best_distance = np.where(closer, distance, best_distance)
    point = np.where(inside[..., None], foot, best)
    distance = np.linalg.norm(x[:, None] - point, axis=-1)
    facing = np.einsum("smi,mi->sm", x[:, None] - point, n)
    near = distance <= distance.min(axis=1, keepdims=True) + tolerance
    key = np.where(near, np.where(inside, 1.0, 0.0) * 1e3 + facing, -np.inf)
    return facing[np.arange(x.shape[0]), np.argmax(key, axis=1)]


@pytest.mark.parametrize("dimension", (2, pytest.param(3, marks=pytest.mark.slow)))
@pytest.mark.slow
def test_the_contact_state_of_a_displacement_against_brute_force(dimension):
    """`Structure.contact_state` of a field in which the block has slid far (0.637 in plane, 7 facets of 0.0625 in
    3D) on a wavy base: its candidates searched at that field, the gap of each pair is that of the closest point of
    the deformed master found by brute force in NumPy (every segment, every triangle of a tet4 plate), to 1e-12
    of the facet size."""
    if dimension == 2:
        mesh, structure = sliding_block(friction=None)
        x = mesh.nodes[:, :2]
        lower = x[:, 1] <= 0.0
        u = np.zeros_like(x)
        u[lower, 1] = 1e-3 * np.sin(2.0 * np.pi * x[lower, 0] / 1.3) * (x[lower, 1] + 0.4) / 0.4 - 1e-4
        u[lower, 0] = 2e-4 * np.cos(2.0 * np.pi * x[lower, 0] / 0.9)
        u[~lower] = [0.637, -2e-4]
        u[~lower, 1] += 3e-4 * x[~lower, 0] * (0.5 - x[~lower, 1])
        top = np.sort(mesh.node_sets["lower_y1"])
        top = top[np.argsort(x[top, 0])][::-1]                    # right to left: the outward normal up
        y = x + u
        expected = closest_segment(y[structure.contact_nodes], y[top[:-1]], y[top[1:]], 1e-9)
    else:
        mesh = stack(box(12, 8, 1, 1.5, 1.0, 0.25, origin=(-0.5, -0.25, -0.25), cell_type="tet4"),
                     box(4, 4, 1, 0.5, 0.5, 0.25, cell_type="tet4"))
        setup = setup_of(mesh, None)
        setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
        setup.displacement("press", nodes="upper_z1", z=-1e-3)
        setup.displacement("held", nodes=mesh.node_sets["upper_x0"], x=0.0, y=0.0)
        setup.contact("touch", slave="upper_z0", master="lower_z1", sliding="large")
        structure = setup.build()
        x = mesh.nodes
        lower = np.arange(mesh.n_nodes) < mesh.n_nodes - 75
        u = np.zeros_like(x)
        u[lower, 2] = 1e-3 * np.sin(2.0 * np.pi * x[lower, 0] / 1.3) * np.cos(2.0 * np.pi * x[lower, 1] / 1.1) * (
            x[lower, 2] + 0.25) / 0.25
        u[~lower] = [0.4375, 0.1, -2e-4]
        y = x + u
        p = structure.topology.contacts[0]
        expected = closest_triangle(y[structure.contact_nodes], y[p.surface], 1e-9)
    state = structure.contact_state(u)
    np.testing.assert_allclose(np.asarray(state.gap), expected, rtol=0, atol=1e-12 * 0.125)
    assert (np.asarray(state.gap) < 0).any() and (np.asarray(state.gap) > 0).any()


# ------------------------------------------------------------------------------ the given gap, the free end
@pytest.mark.slow
def test_the_given_gap_stays_with_the_slave_node():
    """A clearance of 4e-4 given to every slave node: the gap at rest is exactly it; pressed by 1e-3 and dragged by
    0.5 (10 facets) without friction, the normal force is the same at every position within 2e-3 (the nodes over the
    facets of the base), and that of the block without clearance pressed by 6e-4 (the clearance an offset of the
    gap: the same contact 4e-4 higher) within 1e-5."""
    mesh, structure = sliding_block(friction=None, gap=4e-4)
    rest = structure.contact_state(np.zeros((mesh.n_nodes, 2)))
    np.testing.assert_array_equal(np.asarray(rest.gap), 4e-4)
    drags = np.linspace(0.0, 0.5, 21)[1:]
    slave = structure.contact_nodes
    P = np.asarray(dj.analysis.static_analysis(structure, None, dragged(drags)).contact.force)[:, slave, 1].sum(axis=1)
    np.testing.assert_allclose(P, P[0], rtol=2e-3)
    mesh, plain = sliding_block(friction=None)
    reference = np.asarray(dj.analysis.static_analysis(plain, {"press.y": -6e-4}).contact.force)[slave, 1].sum()
    np.testing.assert_allclose(P[0], reference, rtol=1e-5)


@pytest.mark.slow
def test_a_block_slides_off_the_end_of_the_master():
    """The block, its nodes on those of a base as long as it (20 facets), dragged without friction by half its length
    beyond the end of the base: its nodes beyond the free end are open, their gap the distance to the end of the
    base (positive), and carry nothing; the others carry the load; the forces balance (1e-9)."""
    lower = rectangle(20, 4, 1.0, 0.4, origin=(0.0, -0.4))
    mesh = stack(lower, rectangle(8, 4, 1.0, 0.5))
    setup = setup_of(mesh)
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", sliding="large")
    structure = setup.build()
    drags = np.linspace(0.0, 0.5, 21)[1:]
    result = dj.analysis.static_analysis(structure, None, dragged(drags))
    slave = structure.contact_nodes
    x = mesh.nodes[slave, 0] + np.asarray(result.displacement)[:, slave, 0]
    gap, status = np.asarray(result.contact.gap), np.asarray(result.contact.status)
    force = np.asarray(result.contact.force)[:, slave]
    end = 1.0 + np.asarray(result.displacement)[:, mesh.node_sets["lower_y1"], 0].max(axis=1)
    beyond = x > end[:, None] + 1e-6
    assert beyond[-1].sum() >= 3
    assert np.all(gap[beyond] > 0.0) and np.all(status[beyond] == STATUS["open"])
    np.testing.assert_array_equal(force[beyond], 0.0)
    corner = np.stack([end, np.zeros_like(end)], axis=1)
    y = np.asarray(result.displacement)[:, slave, 1] + mesh.nodes[slave, 1]
    distance = np.hypot(x - corner[:, :1], y - 0.0)
    assert np.all(np.abs(gap[beyond] - distance[beyond]) < 2e-3)
    assert np.all(force[..., 1].sum(axis=1) > 0.0)
    assert balanced(mesh, structure, result, mesh.node_sets["upper_y1"], mesh.node_sets["lower_y0"]) < 1e-9


# ------------------------------------------------------------------------------------------- derivatives
@pytest.mark.slow
def test_the_derivatives_along_a_sliding_path(caplog):
    """The block pressed, then dragged by 1.5 facets in 3 increments (sliding): the derivatives of the tangential
    reaction of its top at the end in mu, E (values) and the drag (the path) equal central differences at the same
    statuses to 1e-6; ``jax.vmap`` over mu on the path equals the loop within the tolerance of the analysis (1e-7 of
    the reactions: the cases of a ``vmap`` iterate until all of them converge) and new values compile nothing."""
    mesh, structure = sliding_block()
    top = mesh.node_sets["upper_y1"]

    def path(drag):
        return {"press.x": drag * jnp.array([0.0, 0.5, 1.0, 1.5]), "press.y": jnp.full(4, -1e-3)}

    def run(p):
        return dj.analysis.static_analysis(structure, {"touch.friction": p[0], "polymer.E": p[1]}, path(p[2]))

    def reaction(p):
        return jnp.sum(run(p).reactions[-1, top, 0])

    p = jnp.array([MU, E, H])
    status = np.asarray(run(p).contact.status)
    gradient = np.asarray(jax.grad(reaction)(p))
    for i, step in enumerate((1e-5, 1e-2, 1e-7)):
        e = jnp.zeros(3).at[i].set(1.0)
        for sign in (1, -1):
            np.testing.assert_array_equal(np.asarray(run(p + sign * step * e).contact.status), status)
        np.testing.assert_allclose(gradient[i], directional_fd(reaction, p, e, step), rtol=1e-6)
    over = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0, None))
    mus = jnp.array([0.2, 0.3, 0.4])
    swept = over(structure, {"touch.friction": mus, "polymer.E": jnp.full(3, E)}, path(H))
    for case, mu in enumerate(mus):
        alone = run(jnp.array([mu, E, H]))
        np.testing.assert_allclose(swept.reactions[case], alone.reactions, rtol=0,
                                   atol=1e-7 * np.abs(np.asarray(alone.reactions)).max())
    caplog.clear()
    with jax.log_compiles(), caplog.at_level(logging.DEBUG, logger="jax"):
        over(structure, {"touch.friction": mus + 0.05, "polymer.E": jnp.full(3, E)}, path(1.1 * H))
    assert sum("Compiling jit(_equilibrium)" in record.getMessage() for record in caplog.records) == 0


@pytest.mark.slow
def test_a_block_of_quadratic_cells_slides():
    """A hex20 block 0.5 x 0.5 x 0.25 (2 x 2 x 1 cells, its pairs the means of 36 points per facet: step K3) on a
    hex20 plate (4 x 3 x 1 cells of 0.375), pressed by 1e-3, then dragged by one facet of the plate in 4 increments:
    every pair slides, its traction mu times its pressure (1e-6: the field of the positive basis at the nodes); the
    contact forces sum to zero (1e-12), the tangential force is mu P within 1e-3."""
    mesh = stack(box(4, 3, 1, 1.5, 1.125, 0.25, origin=(-0.5, -0.3125, -0.25)),
                 box(2, 2, 1, 0.5, 0.5, 0.25)).with_degree(2)
    setup = setup_of(mesh, None)
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.contact("touch", slave="upper_z0", master="lower_z1", friction=MU, sliding="large")
    structure = setup.build()
    assert structure.topology.contacts[0].points.shape == (144, 2)
    s = np.concatenate([[0.0], np.linspace(0.0, 0.375, 5)[1:]])
    path = {"press.x": s, "press.y": np.zeros(s.size), "press.z": np.full(s.size, -1e-3)}
    result = dj.analysis.static_analysis(structure, None, path)
    state = result.contact
    force = np.asarray(state.force)
    slave = structure.contact_nodes
    P, Q = force[:, slave, 2].sum(axis=1), -force[:, slave, 0].sum(axis=1)
    np.testing.assert_array_equal(np.asarray(state.status)[1:], STATUS["sliding"])
    traction = np.linalg.norm(np.asarray(state.traction), axis=-1)
    np.testing.assert_allclose(traction[1:], MU * np.asarray(state.pressure)[1:], rtol=1e-6)
    np.testing.assert_allclose(force.sum(axis=1), 0.0, rtol=0, atol=1e-12 * P.max())
    np.testing.assert_allclose(Q[1:] / P[1:], MU, rtol=1e-3)
