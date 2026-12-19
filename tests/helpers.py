"""Shared test helpers: small models, finite-difference checks and a reference motion of matrices."""
import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from disc import block, combine, disc, mirrored
from dyna_jax.model import Mesh

#: The values of the material "steel" of `clamped_beam` (SI units).
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
#: The values of the material "polymer" of the exact contact cases (`pressed_block`, `hertz_model`, `contact_cap`).
POLYMER = {"E": 1000.0, "nu": 0.3}
#: The radius of the disc of `hertz_model` and the half-width of contact sought (b / R about 0.05).
HERTZ_R, HERTZ_B = 1.0, 0.05
#: The sparse direct solvers of the tests: SuperLU, and PARDISO when Intel MKL is installed (decision
#: docs/decisions/2026-11-28-pardiso-backend.md).
NEEDS_MKL = pytest.mark.skipif("pardiso" not in dj.linalg.backend_names(), reason="Intel MKL (libmkl_rt) not found")
SPARSE_BACKENDS = ["superlu", pytest.param("pardiso", marks=NEEDS_MKL)]
#: The MKL threads of PARDISO in the tests (MKL takes every core by default, on a shared machine).
PARDISO_THREADS = 4


def with_pardiso_threads(monkeypatch, threads=PARDISO_THREADS):
    """Register ``Pardiso(threads=threads)`` as ``"pardiso"`` for one test (the default one is put back after it)."""
    import dyna_jax.linalg.backends as backends
    monkeypatch.setitem(backends._BACKENDS, "pardiso", dj.linalg.Pardiso(threads=threads))


def clamped_beam(nx=6, ny=2, nz=3, lx=0.6, ly=0.1, lz=0.15):
    """``(mesh, structure)``: a hex8 cantilever clamped on x = 0, rectangular section (its bending frequencies are
    distinct), built by a `model.Setup`: the material "steel" (`STEEL`) on every cell, the displacement "clamp"
    (x0, every component 0) and the force "tip" (x1, z = -1000, split over its nodes). Its named values:
    ``"steel.E"``, ``"steel.nu"``, ``"steel.rho"``, ``"tip.z"``."""
    mesh = box(nx, ny, nz, lx, ly, lz)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    return mesh, setup.build()


def reduction(structure, modes=0, *, keep=None, values=None, orthonormal="K", complete=False):
    """The reduced model of ``structure`` by the chain of ``dj.reduction`` (task RB1): its ``modes`` lowest free modes
    (`analysis.modal_analysis`), the static modes of all its contacts and of its loads (`reduction.static_basis`), side
    by side and orthonormalized in K (``orthonormal="K"``; ``"M"``: in the mass, for the constraint modes of a support
    driven by a force; None: not orthonormalized), reduced at ``values`` with ``keep`` (`reduction.reduce`).
    ``complete``: the unit vectors of every free dof in place of the modes (a complete basis: the full model again,
    the static modes dropped as dependent)."""
    K, M = structure.stiffness(values), structure.mass(values)
    blocks = []
    if complete:
        blocks.append(np.eye(structure.dofmap.n_free))
    elif modes:
        blocks.append(dj.analysis.modal_analysis(K, M, modes).modes)
    blocks.append(dj.reduction.static_basis(structure, [p.contact for p in structure.topology.contacts] + ["loads"],
                                            values))
    basis = dj.reduction.concatenate_basis(blocks, orthonormal={"K": K, "M": M, None: None}[orthonormal])
    return dj.reduction.reduce(basis, structure, values, keep=keep)


def stack(lower, upper):
    """Two bodies in one mesh, the upper one's nodes after the lower one's (sets prefixed lower_, upper_); their cell
    types may differ."""
    n = lower.n_nodes
    cells = {t: [conn] for t, conn in lower.cells.items()}
    for t, conn in upper.cells.items():
        cells.setdefault(t, []).append(conn + n)
    sets = {**{f"lower_{k}": v for k, v in lower.node_sets.items()},
            **{f"upper_{k}": v + n for k, v in upper.node_sets.items()}}
    return Mesh(np.vstack([lower.nodes, upper.nodes]), {t: np.concatenate(c) for t, c in cells.items()}, sets)


def local_edges(cell_type):
    """The local nodes [4 or 3, 2 or 3] of the edges of a planar cell, in the order of ``exchange.FACES``: (start, end),
    counter-clockwise, then the middle of a quadratic cell (`quad8.EDGES`, `tri6.EDGES`, the VTK order). Written here
    from the element modules, independently of the one table of the library (``Mesh.boundary``)."""
    corners, edges = (4, dj.elements.quad8.EDGES) if cell_type.startswith("quad") else (3, dj.elements.tri6.EDGES)
    quadratic = cell_type in ("quad8", "tri6")
    return np.array([(i, j, corners + k) if quadratic else (i, j) for k, (i, j) in enumerate(edges)])


def directional_fd(fun, x, direction, eps):
    """Central difference of ``fun`` at the pytree ``x`` along the pytree ``direction``."""
    plus = jax.tree_util.tree_map(lambda a, d: a + eps * d, x, direction)
    minus = jax.tree_util.tree_map(lambda a, d: a - eps * d, x, direction)
    return (np.asarray(fun(plus)) - np.asarray(fun(minus))) / (2.0 * eps)


def random_like(tree, seed=0):
    """Random pytree with the structure of ``tree`` (standard normal, float64)."""
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    keys = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
    return jax.tree_util.tree_unflatten(
        treedef, [jax.random.normal(k, jnp.shape(leaf), jnp.float64) for k, leaf in zip(keys, leaves)])


def tree_dot(a, b):
    """Sum of the elementwise products of two pytrees."""
    return sum(float(jnp.vdot(x, y)) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def relative_error(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def lane_gap(mixed, sound, alone, lane=1) -> float:
    """The case ``lane`` of the batch ``mixed`` (a ``jax.vmap`` of `analysis.transient_analysis` whose other cases
    fail, ``throw=False``) against the same case in ``sound``, a batch of the same program whose cases all succeed:
    every array of the result equal to the bit (asserted: a failed case changes nothing in the others); returned, its
    largest gap to ``alone``, its run alone, over its displacements, velocities, accelerations and contact forces,
    max |a - b| / max |b| per field: the round-off of ``jax.vmap`` against one case (trap ``vmap-pas-bit-a-bit``),
    whatever the other cases (task T09.6). The other arrays may sit at their round-off (the gaps closed by the
    augmented Lagrangian, 1e-11), where a relative gap says nothing."""
    case, other = (jax.tree.map(lambda a: a[lane], r) for r in (mixed, sound))
    assert jax.tree.structure(case) == jax.tree.structure(other) == jax.tree.structure(alone)
    for a, b in zip(jax.tree.leaves(case), jax.tree.leaves(other)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    fields = [lambda r: r.displacement, lambda r: r.velocity, lambda r: r.acceleration]
    if alone.contact is not None:
        fields.append(lambda r: r.contact.force)
    return max(relative_error(field(case), field(alone)) for field in fields)


def same(a, b) -> bool:
    """Equal content, bit for bit: same types, dtypes, shapes and values (-0.0 differs from 0.0,
    nan equals nan), dict keys in the same order. Dataclasses (``DeckData``, ``ElementBlock``...)
    compare field by field; they compare by identity with ``==``."""
    import dataclasses

    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if dataclasses.is_dataclass(a):
        return all(same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return np.float64(a).tobytes() == np.float64(b).tobytes()
    return a == b


def matrix_motion(K, M, times, load=None, *, C=None, start=None, solver=None, rtol=1e-12, atol=1e-15,
                  controller=None, dt0=1e-4, max_steps=100_000):
    """The displacements [n_t, n] of M a + C v + K u = load(t) at ``times``, from ``start`` = (u0, v0) at times[0]
    (from rest by default), by ``diffrax.diffeqsolve`` on y = (u, v) with dense matrices (`SparseMatrix` or arrays)
    and the inverse of M: ``solver`` (Tsit5 by default), a PID of ``rtol`` and ``atol`` (or ``controller``), the first
    step ``dt0``. The reference of the tests that took ``integrators.Diffrax(K, M)`` before task TR1 (removed: decision
    ``docs/decisions/2026-12-04-one-transient.md``), the same solver and controller written in the tests, without the
    library (its figures held: measured again at the migration)."""
    def dense(A):
        return None if A is None else jnp.asarray(A.todense() if hasattr(A, "todense") else A, jnp.float64)

    K, M, C = dense(K), dense(M), dense(C)
    inverse, n = jnp.linalg.inv(M), K.shape[0]

    def field(t, y, args):
        u, v = y
        forces = -K @ u if C is None else -K @ u - C @ v
        return v, inverse @ (forces if load is None else forces + load(t))

    times = jnp.asarray(times, jnp.float64)
    y0 = (jnp.zeros(n), jnp.zeros(n)) if start is None else tuple(jnp.asarray(x, jnp.float64) for x in start)
    controller = dfx.PIDController(rtol=rtol, atol=atol) if controller is None else controller
    solution = dfx.diffeqsolve(dfx.ODETerm(field), dfx.Tsit5() if solver is None else solver, times[0], times[-1],
                               dt0, y0, saveat=dfx.SaveAt(ts=times), stepsize_controller=controller,
                               max_steps=max_steps)
    return solution.ys[0]


# ------------------------------------------------------------------------------------- exact contact cases
def _polymer(mesh, hypothesis="plane_strain", rho=None):
    """The setup of ``mesh`` with the material "polymer" (`POLYMER`, of density ``rho``: None for none) and the
    elements "bodies" of a planar mesh (``hypothesis`` None: a solid mesh)."""
    setup = dj.model.Setup(mesh)
    setup.material("polymer", **POLYMER, **({} if rho is None else {"rho": rho}))
    if hypothesis is not None:
        setup.elements("bodies", formulation=hypothesis)
    return setup


def pressed_block(cell="quad4", friction=None, hypothesis="plane_strain", method="penalty", held=False, rho=None):
    """``(mesh, structure, bottom)``: a block 1 x 0.5 of 8 x 4 cells (a solid 1 x 0.6 x 0.4 of 4 x 3 x 2 cells for
    hex8 and hex20) whose top ("press") is pushed by 1e-3 towards the rigid line y = 0 (the plane z = 0), the other
    components of the top held; its bottom (``bottom``, a node set) the slave of the contact "touch" (``method``,
    ``friction``, the default penalty); with ``held``, no contact: the bottom held by the displacement "bottom" along
    the normal (every component with ``friction``), the reference of a block that lies on its master exactly; ``rho``
    the density of the polymer (None: none)."""
    solid = cell in ("hex8", "hex20")
    if solid:
        mesh = box(4, 3, 2, 1.0, 0.6, 0.4)
        top, bottom = "z1", "z0"
    else:
        mesh = rectangle(8, 4, 1.0, 0.5, cell_type="tri3" if cell in ("tri3", "tri6") else "quad4")
        top, bottom = "y1", "y0"
    mesh = mesh.with_degree(2) if cell in ("quad8", "tri6", "hex20") else mesh
    setup = _polymer(mesh, None if solid else hypothesis, rho)
    axes = ("x", "y", "z") if solid else ("x", "y")
    held_axes = axes[:-1] if hypothesis != "axisymmetric" else ()          # the axis of revolution is free in r
    setup.displacement("press", nodes=top, **{a: 0.0 for a in held_axes}, **{axes[-1]: -1e-3})
    if held:
        setup.displacement("bottom", nodes=bottom, **{a: 0.0 for a in (axes if friction is not None else axes[-1:])})
    else:
        setup.rigid("floor", point=(0.0,) * len(axes), normal=(0.0,) * (len(axes) - 1) + (1.0,))
        setup.contact("touch", slave=bottom, master="floor", method=method, friction=friction)
    if hypothesis == "axisymmetric":
        setup.displacement("axis", nodes="x0", x=0.0)
    return mesh, setup.build(), mesh.node_sets[bottom]


def penetration(structure, state):
    """The largest penetration over h of the pairs that carry a pressure (per case on a leading axis)."""
    h = np.concatenate([np.asarray(g.length) for g in structure.contact_geometry])
    closed = np.asarray(state.pressure) > 0
    return np.max(np.where(closed, -np.asarray(state.gap) / h, 0.0), axis=-1)


def hertz_model(case, method, cell="quad4", friction=None, penalty=None, whole=False):
    """``(mesh, structure)``: the ``cylinder`` (on a rigid plane) or ``block`` (on a block of the same material) case of
    `test_hertz.py` at h = b / 10 (`HERTZ_R`, `HERTZ_B`), plane strain, the contact "touch" of ``method`` at ``penalty``
    (None: the default of the method); ``whole``: both halves (`mirrored`), the top of the disc ("press") driven along
    x and y, the bottom of the block held ("base")."""
    R, B = HERTZ_R, HERTZ_B
    h = B / 10
    if whole:
        mesh = combine({"DISC": mirrored(disc(R, h, fine=1.5 * B, cell_type=cell)),
                        "BLOCK": mirrored(block(R, R, 1.4 * h, fine=1.5 * B, top=-R, cell_type=cell))})
    elif case == "block":
        mesh = combine({"DISC": disc(R, h, fine=1.5 * B, cell_type=cell),
                        "BLOCK": block(R, R, 1.4 * h, fine=1.5 * B, top=-R, cell_type=cell)})
    else:
        mesh = disc(R, h, fine=1.5 * B, cell_type=cell)
    setup = _polymer(mesh)
    if whole:
        setup.displacement("base", nodes="BLOCK.BOTTOM", x=0.0, y=0.0)
        setup.displacement("press", nodes="DISC.TOP", x=0.0, y=-5e-3)
    elif case == "block":
        setup.displacement("symmetry", nodes=["DISC.AXIS", "BLOCK.AXIS"], x=0.0)
        setup.displacement("press", nodes="DISC.TOP", y=-5e-3)
        setup.displacement("base", nodes="BLOCK.BOTTOM", y=0.0)
    else:
        setup.displacement("symmetry", nodes="AXIS", x=0.0)
        setup.displacement("press", nodes="TOP", y=-5e-3)
        setup.rigid("floor", point=(0.0, -R), normal=(0.0, 1.0))
    master = "floor" if case == "cylinder" else "BLOCK.TOP"
    setup.contact("touch", slave="DISC.ARC" if case == "block" else "ARC", master=master, penalty=penalty,
                  method=method, friction=friction)
    return mesh, setup.build()


def hertz(P, case):
    """b and p0 of Hertz at the load P (per unit length; E* of a rigid plane or of two bodies of `POLYMER`) for the
    disc of `hertz_model`."""
    modulus = POLYMER["E"] / (1 - POLYMER["nu"] ** 2) / (2 if case == "block" else 1)
    b = np.sqrt(4 * P * HERTZ_R / (np.pi * modulus))
    return b, 2 * P / (np.pi * b)


def contact_cap(method, friction=None, nx=16, ny=6):
    """``(mesh, structure)``: a cap [-0.4, 0.4] x [0, 0.6] (quad4 graded towards its centre, plane strain), its
    bottom bent to the circle of radius 1 tangent to the rigid line y = 0 (the slave of "touch", of ``method``, its
    default penalty), its top driven by "drive" (x 0, y -4e-3): the cap of the prototypes of the decision of 24/11."""
    flat = rectangle(nx, ny, 0.8, 0.6, origin=(-0.4, 0.0))
    x, y = flat.nodes[:, 0], flat.nodes[:, 1]
    x = 0.4 * np.sign(x) * np.abs(x / 0.4) ** 1.5
    mesh = Mesh(np.c_[x, y + (1.0 - y / 0.6) * (1.0 - np.sqrt(1.0 - x ** 2))], flat.cells, flat.node_sets)
    setup = _polymer(mesh)
    setup.displacement("drive", nodes="y1", x=0.0, y=-4e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", method=method, friction=friction)
    return mesh, setup.build()
