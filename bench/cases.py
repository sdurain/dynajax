"""The cases of the performance suite (`bench/suite.py`): each builds its model, outside the timed region, and gives
the call that the suite times (`Measured`).

A case is a function ``prepare(n, variant, device) -> Measured`` registered by `case`, with its variants (keywords
passed as they are to the analysis, or the few the case reads itself: ``loop``, ``solver``, ``over``, ``backend``) and
its sizes per device. ``n`` is the size of the case: the cells of the box for the beam and the blocks, the
characteristic length h of the gmsh mesh for the hollow cubes of TensorMesh (a float below 1), the number of cases B
for ``explicit_batch``. A future task adds its variant in one line (``{"preconditioner": "multigrid"}`` in the
variants of ``static``, ``{"backend": "pardiso"}`` in those of ``superlu_factor``).

The models:

* the beam: ``box(4 n, n, n, 4.0, 1.0, 1.0)`` in hex8, steel (``E=210e9``, ``nu=0.3``, ``rho=7850.0``, SI units),
  clamped on ``"x0"``, a total tip force of -1 MN along z on ``"x1"``; the observed node is the node of ``"x1"`` at
  y = z = 0.5 (that of `bench_scaling.py`, which the suite replaces, and of the audit of 28/11);
* the pressed block: ``box(2 n, 2 n, n, 1.0, 1.0, 0.5)`` of polymer (``E=1000.0``, ``nu=0.3``, ``rho=1.2e-9``: mm, N,
  t, s), its face ``"z1"`` pushed by 1e-3 towards the rigid plane z = 0 (``"press"``, its x and y held), its face
  ``"z0"`` the slave of the contact ``"touch"``: `tests/helpers.py`'s ``pressed_block`` in 3D and larger;
* the dropped block: the same block, free, its face z0 1e-3 above the rigid plane z = -1e-3, thrown at -1000 mm/s
  along z (and 500 mm/s along x with friction), its stiffness damped by the beta that the WARNING of central
  differences gives (2 / omega_max);
* the hollow cube of TensorMesh's elasticity benchmark: tet4 from gmsh, E = 1, nu = 0.3, a body force (1, 1, 1), every
  node of its boundary clamped (``bench/data/hollow_cube/README.md``).
* the cantilever of TensorMesh's inverse benchmark (``topology_gradient``, task P8): ``bench/bench_topology.py``'s
  ``problem(n, n // 2)``, n x n/2 quad4 in plane stress, E a field of SIMP densities, its compliance and gradient at
  rho = 0.5 (the decision ``docs/decisions/2026-11-30-topology-benchmark.md``).

The case ``compile_cache`` (task P7, decision ``docs/decisions/2026-11-28-compile-cache.md``) runs another case in
subprocesses of its own: without JAX's persistent compilation cache, then on an empty folder (it writes), then twice
on the warm folder (a second process reads); its ``first_s`` is the first call without the cache, its ``warm_s`` the
first calls of the warm processes (`Measured.timed`). The explicit ones take the probe of their stable step from a
first process (`PROBING`), as the two loops of a case of the suite do.

The speed oracle of the explicit cases is `HandLeapfrog`: the same central differences written by hand in JAX
(``lax.scan``, the lumped mass by row sums, the internal force from the stresses at the Gauss points), outside the
library, an instrument (decision ``docs/decisions/2026-11-28-performance-harness.md``).

Every number of a measure is scalar and stable from a device to the other (``check``), to compare campaigns; the
tests (``tests/test_bench.py``) and the oracles (``Measured.oracle``: finite differences, a residual, the hand loop)
say that it is right.

The cases ``scaling_*`` (the page Performance of the site, ``docs/site/performance.md``) time three phases apart, from
about 1 000 free dofs to the budget or the memory: the setup (a mesh to a `Structure`), the forward analysis and the
backward pass alone, for the gradient of one number with respect to the modulus of every cell (`_scaling`). Their
campaigns are in ``bench/results/scaling/``; a campaign of the suite runs them only when ``--cases`` names them.
"""
from __future__ import annotations

import logging
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(ROOT / "meshes"), str(ROOT)):            # box, then the dyna_jax of this checkout
    if _path not in sys.path:
        sys.path.insert(0, _path)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import dyna_jax as dj  # noqa: E402
from box import box  # noqa: E402

STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
POLYMER = {"E": 1000.0, "nu": 0.3, "rho": 1.2e-9}
TIP_FORCE = -1.0e6
PRESS = -1e-3
#: The steps of a call of the explicit cases (``transient_explicit``, ``explicit_hand``, ``explicit_batch``, the
#: contact): a CPU is 10 to 50 times slower per step than the V100S at the same size (audit of 28/11).
STEPS = {"cpu": 200, "gpu": 1000}
#: The saved instants of an explicit call (the tip observed at each).
N_SAVE = 10
#: The steps of the gradient of ``explicit_grad``, on both devices (the audit of 28/11).
GRAD_STEPS = 1000
#: The meshes of the hollow cube kept in the repository; the others are read from ``$DYNA_JAX_TM_MESHES`` (the
#: folder ``prototypes/warp_audit/tensormesh/meshes`` of the audit).
TM_DATA = ROOT / "bench" / "data" / "hollow_cube"
TM_MESHES = "DYNA_JAX_TM_MESHES"


class Skip(Exception):
    """A measure that cannot be made here (no GPU, a mesh not found): ``"status": "skipped"`` with the reason."""


@dataclass
class Measured:
    """What `bench/suite.py` times: ``run()`` (its result blocked by ``jax.block_until_ready``), the first call with
    its compilation, then the repeats; the readers take that result after the timing.

    free_dofs, nnz : the size of the model (nnz of K on the free dofs, None when it has none)
    check : the value of control (a float): equal between campaigns within ``check_rtol``
    iterations, steps : the Newton steps (or Krylov iterations) and the time steps of the result, summed; None if none
    oracle : an independent check of the result, ``{"value": ..., "reference": ..., "gap": ..., "tol": ...}``: a gap
        above its tolerance marks the measure ``"failed"`` (a performance with a wrong result does not count)
    compiles : False for a computation on the host (a factorization by SciPy): its first call is a repeat too
    extra : the numbers of the case (the steps of a call, the cases of a batch, the model...)
    timed : for a measure made in other processes (``compile_cache``): ``run()`` is called once, and ``timed(result)``
        gives its ``(first_s, warm_s)``, instead of the time of ``run()`` and its repeats
    """

    run: Callable[[], object]
    free_dofs: int
    check: Callable[[object], float]
    nnz: int | None = None
    iterations: Callable[[object], int] | None = None
    steps: Callable[[object], int] | None = None
    check_rtol: float = 1e-8
    oracle: Callable[[object], dict] | None = None
    compiles: bool = True
    extra: dict = field(default_factory=dict)
    timed: Callable[[object], tuple[float, list]] | None = None


@dataclass(frozen=True)
class Case:
    """A registered case: its preparation, its variants, its sizes per device (``sizes``, the campaign without
    ``--quick``) and those of ``--quick`` (the two smallest by default), the devices, ``when``, which skips a
    measure before its subprocess (a reason, or None), and ``stops``: once a size of a variant fails or runs over the
    budget on a device, its larger sizes are skipped, the reason noted; such a case runs only when ``--cases`` names
    it."""

    name: str
    prepare: Callable
    what: str
    size: str
    variants: tuple
    sizes: dict
    quick: dict
    devices: tuple
    when: Callable | None = None
    stops: bool = False

    def plan(self, device: str, quick: bool) -> list:
        return list((self.quick if quick else self.sizes).get(device, ()))


CASES: dict[str, Case] = {}


def case(name, *, what, size="n", variants=({},), sizes, quick=None, devices=("cpu", "gpu"), when=None,
         stops=False):
    """Register ``prepare(n, variant, device) -> Measured`` under ``name``. ``sizes``: a list for both devices or
    ``{"cpu": [...], "gpu": [...]}``; ``quick``: the same, default the first two of each."""
    sizes = sizes if isinstance(sizes, dict) else {d: list(sizes) for d in devices}
    if quick is None:
        quick = {d: list(s[:2]) for d, s in sizes.items()}
    elif not isinstance(quick, dict):
        quick = {d: list(quick) for d in devices}

    def register(prepare):
        CASES[name] = Case(name, prepare, what, size, tuple(variants), sizes, quick, tuple(devices), when, stops)
        return prepare

    return register


# ------------------------------------------------------------------------------------------------- the models
@dataclass
class Model:
    mesh: object
    structure: object
    build_s: float
    observed: int | np.ndarray            # the tip node of the beam, the nodes of "z1" of the blocks

    @property
    def free_dofs(self) -> int:
        return int(self.structure.dofmap.n_free)

    @property
    def nnz(self) -> int:
        return int(self.structure.assembler.pattern.nnz)


def beam(n: int) -> Model:
    """The beam of the suite (module docstring); ``build_s`` the declarations and ``Setup.build``."""
    mesh = box(4 * n, n, n, 4.0, 1.0, 1.0)
    began = time.perf_counter()
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=TIP_FORCE, total=True)
    structure = jax.block_until_ready(setup.build())
    built = time.perf_counter() - began
    return Model(mesh, structure, built, beam_tip(mesh))


def beam_tip(mesh) -> int:
    """The observed node of the beam: the node of ``"x1"`` nearest to y = z = 0.5."""
    nodes = np.asarray(mesh.nodes)
    x1 = np.asarray(mesh.node_sets["x1"])
    return int(x1[np.argmin(np.abs(nodes[x1, 1] - 0.5) + np.abs(nodes[x1, 2] - 0.5))])


def beam_free_dofs(n: int) -> int:
    """The free dofs of the beam of n (the nodes beyond x = 0, three each), without building it."""
    return 3 * 4 * n * (n + 1) ** 2


def block_free_dofs(n: int) -> int:
    """The free dofs of the pressed block of n (its nodes but those of the face z1, held, three each)."""
    return 3 * n * (2 * n + 1) ** 2


def block(n: int, *, friction=None, method="penalty", dropped=False, beta=False) -> Model:
    """The pressed block (``dropped=False``) or the dropped one (module docstring): ``"touch"`` the contact of its
    face z0 with the rigid plane ``"floor"``; with ``beta``, the damping ``"rayleigh"`` of the stiffness, its value
    0 until given (``{"damping.stiffness": beta}``)."""
    mesh = box(2 * n, 2 * n, n, 1.0, 1.0, 0.5)
    began = time.perf_counter()
    setup = dj.model.Setup(mesh)
    setup.material("polymer", **POLYMER)
    if dropped:
        setup.initial_velocity("throw", nodes=np.arange(mesh.n_nodes), z=-1000.0,
                               **({"x": 500.0} if friction is not None else {}))
        setup.rigid("floor", point=(0.0, 0.0, PRESS), normal=(0.0, 0.0, 1.0))
    else:
        setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=PRESS)
        setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    if beta:
        setup.damping(stiffness=0.0)
    setup.contact("touch", slave="z0", master="floor", method=method, friction=friction)
    structure = jax.block_until_ready(setup.build())
    return Model(mesh, structure, time.perf_counter() - began, np.asarray(mesh.node_sets["z1"]))


def tm_mesh_file(h: float) -> Path:
    """The npz of the hollow cube of h: in the repository (h = 0.1 to 0.04), else in ``$DYNA_JAX_TM_MESHES``."""
    name = f"hollow_cube_{h:g}.npz"
    if (TM_DATA / name).exists():
        return TM_DATA / name
    folder = os.environ.get(TM_MESHES)
    if not folder:
        raise Skip(f"{name} is not in bench/data/hollow_cube and {TM_MESHES} is not set (the meshes of the audit: "
                   "~/prototypes/warp_audit/tensormesh/meshes)")
    path = Path(folder).expanduser() / name
    if not path.exists():
        raise Skip(f"{path} not found")
    return path


def hollow_cube(h: float) -> Model:
    """TensorMesh's hollow cube of h (module docstring), the nodes of its walls clamped (``"wall"``)."""
    data = np.load(tm_mesh_file(h))
    wall = np.flatnonzero(data["boundary_mask_full"])
    if wall.size == len(data["points"]):
        raise Skip(f"h = {h:g}: every node is on the boundary (no free dof)")
    mesh = dj.model.Mesh(data["points"], {"tet4": data["tets"].astype(np.int64)}, node_sets={"wall": wall})
    began = time.perf_counter()
    setup = dj.model.Setup(mesh)
    setup.material("solid", E=1.0, nu=0.3, rho=1.0)
    setup.gravity("body", x=1.0, y=1.0, z=1.0)
    setup.displacement("wall", nodes="wall", x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    return Model(mesh, structure, time.perf_counter() - began, wall)


def model_of(size) -> Model:
    """The model of a size of ``superlu_factor``: a float below 1 is the h of a hollow cube, an integer the n of the
    beam."""
    return hollow_cube(float(size)) if float(size) < 1.0 else beam(int(size))


def on(device: str):
    """The JAX device of the measure (``jax.devices(device)[0]``); `Skip` without it."""
    try:
        return jax.devices(device)[0]
    except RuntimeError as err:
        raise Skip(f"no {device}: {err}") from None


def free_part(structure, field_):
    """A nodal field [n_nodes, d] on the free dofs [n_free]."""
    return jnp.asarray(field_).reshape(-1)[np.asarray(structure.dofmap.free)]


def _sum(values) -> int:
    return int(np.asarray(values).sum())


# ------------------------------------------------------------------------------------------------- the hand loop
_REF = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                 [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
_GAUSS = _REF / np.sqrt(3.0)                                       # 2 x 2 x 2 points, weight 1


def _shape(xi):
    """N [8] and dN/dxi [8, 3] of the hex8 at the parent point xi [3]."""
    t = 1.0 + _REF * xi
    dN = np.empty((8, 3))
    dN[:, 0] = 0.125 * _REF[:, 0] * t[:, 1] * t[:, 2]
    dN[:, 1] = 0.125 * _REF[:, 1] * t[:, 0] * t[:, 2]
    dN[:, 2] = 0.125 * _REF[:, 2] * t[:, 0] * t[:, 1]
    return 0.125 * t.prod(axis=1), dN


class HandLeapfrog:
    """Central differences on the hex8 beam written by hand in JAX, the speed oracle of the explicit cases: the
    leapfrog v_n+1/2 = v_n-1/2 + h M^-1 (f - f_int(u_n)), u_n+1 = u_n + h v_n+1/2, started by v_-1/2 = -h/2 M^-1 (f -
    f_int(u_0)) from rest (dyna_jax's velocity Verlet to round-off), the lumped mass by row sums of the consistent
    one, the internal force by an einsum of the stresses at the 2 x 2 x 2 Gauss points and a scatter-add (the
    geometry computed once by NumPy, no assembled matrix). Linear elasticity with E the argument (lam and mu
    proportional to it), nu that of `STEEL`. From the audit of 28/11 (`prototypes/warp_audit/common.py`), Warp
    removed."""

    def __init__(self, model: Model):
        mesh, structure = model.mesh, model.structure
        nodes = np.asarray(mesh.nodes, float)
        self.cells = np.asarray(mesh.cells["hex8"], np.int32)
        self.n_nodes, n_cells = len(nodes), len(self.cells)
        x = nodes[self.cells]                                                  # [C, 8, 3]
        self.dndx = np.empty((n_cells, 8, 8, 3))
        self.wdet = np.empty((n_cells, 8))
        shapes = []
        for g, xi in enumerate(_GAUSS):
            N, dN = _shape(xi)
            shapes.append(N)
            J = np.einsum("cai,aj->cij", x, dN)
            self.dndx[:, g] = np.einsum("aj,cji->cai", dN, np.linalg.inv(J))
            self.wdet[:, g] = np.linalg.det(J)
        lumped = STEEL["rho"] * np.einsum("cg,ga->ca", self.wdet, np.array(shapes))
        self.mass = np.zeros(self.n_nodes)
        np.add.at(self.mass, self.cells, lumped)
        free = np.asarray(structure.dofmap.free)
        mask = np.zeros(3 * self.n_nodes)
        mask[free] = 1.0
        self.mask = mask.reshape(-1, 3)
        load = np.zeros(3 * self.n_nodes)
        load[free] = np.asarray(structure.load())
        self.load = load.reshape(-1, 3)
        self.tip = model.observed
        nu = STEEL["nu"]
        self.lam_per_E, self.mu_per_E = nu / ((1 + nu) * (1 - 2 * nu)), 1.0 / (2 * (1 + nu))

    def runner(self, dt: float, steps_per_save: int, n_save: int):
        """``run(E) -> [n_save]``, the tip deflection at the end of each interval of ``steps_per_save`` steps: a
        function to jit (or to vmap and grad), its arrays on the default device."""
        cells, dndx, wdet = jnp.asarray(self.cells), jnp.asarray(self.dndx), jnp.asarray(self.wdet)
        minv = jnp.asarray((1.0 / self.mass)[:, None] * self.mask)
        load = jnp.asarray(self.load)
        tip, eye = self.tip, jnp.eye(3)
        lam_per_E, mu_per_E, n_nodes = self.lam_per_E, self.mu_per_E, self.n_nodes

        def internal(u, lam, mu):
            grad = jnp.einsum("cai,cgaj->cgij", u[cells], dndx)
            eps = 0.5 * (grad + jnp.swapaxes(grad, 2, 3))
            sig = lam * jnp.trace(eps, axis1=2, axis2=3)[..., None, None] * eye + 2 * mu * eps
            return jnp.zeros_like(u).at[cells].add(jnp.einsum("cg,cgij,cgaj->cai", wdet, sig, dndx))

        def run(E):
            lam, mu = E * lam_per_E, E * mu_per_E
            u0 = jnp.zeros((n_nodes, 3))
            v0 = -0.5 * dt * (load - internal(u0, lam, mu)) * minv

            def step(carry, _):
                u, v = carry
                v = v + dt * (load - internal(u, lam, mu)) * minv
                return (u + dt * v, v), None

            def save(carry, _):
                carry, _ = jax.lax.scan(step, carry, None, length=steps_per_save)
                return carry, carry[0][tip, 2]

            return jax.lax.scan(save, (u0, v0), None, length=n_save)[1]

        return run


# ------------------------------------------------------------------------------------------------- the explicit path
CENTRAL = None


def central():
    """The settings of central differences, one object for every call (a new one would not compile again, but the
    observation must be the same function: `observe_tip`)."""
    global CENTRAL
    if CENTRAL is None:
        CENTRAL = dj.analysis.transient_settings(scheme="central-difference")
    return CENTRAL


def observe_tip(tip: int) -> dict:
    return {"tip": lambda r: r.displacement[tip, 2]}


#: The budget of the measure in seconds (`bench/suite.py` sets it): the subprocesses of ``compile_cache`` share it.
BUDGET = 600.0
#: The probe that `bench/suite.py` gives to a measure (``{"tau": ..., "k": ...}``, read on the measure of the other
#: ``loop`` of the same case, size and device in the same campaign: the loop by hand then makes no probe of
#: dyna_jax); `explicit_path` takes it once. `PROBED` is the last probe made or taken, which the suite reads.
HINT = None
PROBED = None


def explicit_path(structure, observe, values, steps: int, n_save: int, settings=None):
    """The path of ``n_save`` intervals of the same length tau, each taking ``steps // n_save`` stable steps of
    central differences or one or two fewer (the fewest uniform steps of at most the stable step): ``(path, k, dt)``
    with k the steps of an interval and dt = tau / k, those of dyna_jax exactly. Probes of one interval each (one
    compilation): a geometric search, from 1e-12 (the units of the model unknown: 1e-8 s on the polymer block in mm,
    5e-5 s on the steel beam in m), of an interval of 100 to 150 stable steps gives the stable step within 1 %, then
    the last probe the steps of tau. With `HINT` (the same path, probed by another measure), no probe."""
    global HINT, PROBED
    if HINT is not None:
        tau, k = float(HINT["tau"]), int(HINT["k"])
        HINT = None
        PROBED = {"tau": tau, "k": k, "hint": True}
        return {"time": tau * jnp.arange(n_save + 1, dtype=jnp.float64)}, k, tau / k
    settings = central() if settings is None else settings

    def probe(length):
        result = dj.analysis.transient_analysis(structure, values, {"time": jnp.asarray([0.0, length])},
                                                settings=settings, observe=observe)
        return int(np.asarray(result.steps)[-1])

    length = 1e-12
    k = probe(length)
    for _ in range(20):
        if k >= 100:
            break
        length *= 100.0 if k < 2 else 150.0 / k             # k >= 2: the stable step about length / k
        k = probe(length)
    else:
        raise RuntimeError(f"no stable step found: {k} steps over {length:g}")
    tau = (steps // n_save) * (length / k) * 0.999
    k = probe(tau)
    PROBED = {"tau": tau, "k": k}
    return {"time": tau * jnp.arange(n_save + 1, dtype=jnp.float64)}, k, tau / k


def _explicit_steps_check(result, k: int):
    steps = np.asarray(result.steps)[1:]
    if not (steps == k).all():
        raise RuntimeError(f"the steps of the intervals {steps.tolist()} are not the {k} of the probe")


def _iterative(preconditioner, device: str, entry: str) -> bool:
    """Whether the solve of ``preconditioner`` (``"auto"`` resolved on ``device`` by the rule of `linalg._devices`) is
    a conjugate gradient, whose value of control holds to its tolerance only (``check_rtol`` 1e-6)."""
    if preconditioner == "auto":
        from dyna_jax.linalg import _devices
        preconditioner = _devices.DEFAULTS[f"{entry}.preconditioner"][device]
    return preconditioner in ("jacobi", "multigrid")


# ------------------------------------------------------------------------------------------------- the cases
@case("assembly", what="jax.jit of K.values and M.values with E per cell (structure.stiffness, structure.mass)",
      sizes={"cpu": [4, 8, 12, 16, 20], "gpu": [4, 8, 12, 16, 20]})
def _assembly(n, variant, device):
    model = beam(n)
    E = jnp.full(model.structure.n_cells, STEEL["E"])
    assemble = jax.jit(lambda s, E: (s.stiffness({"steel.E": E}).values, s.mass().values))
    structure = model.structure
    return Measured(run=lambda: assemble(structure, E), free_dofs=model.free_dofs, nnz=model.nnz,
                    check=lambda out: float(jnp.sum(out[0])), check_rtol=1e-10,
                    extra={"build_s": model.build_s})


@case("static", what="jax.jit(jax.value_and_grad) of the tip deflection by static_analysis in E",
      variants=({"preconditioner": "auto"}, {"preconditioner": "factorization"}, {"preconditioner": "jacobi"},
                {"preconditioner": "multigrid"}),
      sizes={"cpu": [4, 8, 12, 16], "gpu": [4, 8, 12, 16, 20]})
def _static(n, variant, device):
    model = beam(n)
    tip = model.observed

    def deflection(structure, E):
        result = dj.analysis.static_analysis(structure, {"steel.E": E}, **variant)
        return result.displacement[tip, 2], result.iterations

    solve = jax.jit(jax.value_and_grad(deflection, argnums=1, has_aux=True))
    structure, E = model.structure, jnp.float64(STEEL["E"])
    jacobi = _iterative(variant.get("preconditioner"), device, "static_analysis")
    return Measured(run=lambda: solve(structure, E), free_dofs=model.free_dofs, nnz=model.nnz,
                    check=lambda out: float(out[0][0]), iterations=lambda out: _sum(out[0][1]),
                    check_rtol=1e-6 if jacobi else 1e-8, extra={"build_s": model.build_s})


_CONTACTS = tuple({"friction": f, "method": m} for f in (None, 0.3) for m in ("penalty", "augmented", "lagrange"))


@case("static_contact", what="static_analysis of the pressed block (the reaction of the press along z)",
      variants=_CONTACTS, sizes=[2, 4, 8], quick=[4])
def _static_contact(n, variant, device):
    model = block(n, friction=variant["friction"], method=variant["method"])
    top = model.observed
    solve = jax.jit(lambda s: (lambda r: (r.reactions[top, 2].sum(), r.iterations))(dj.analysis.static_analysis(s)))
    structure = model.structure
    return Measured(run=lambda: solve(structure), free_dofs=model.free_dofs, nnz=model.nnz,
                    check=lambda out: float(out[0]), iterations=lambda out: _sum(out[1]),
                    check_rtol=1e-6 if variant["method"] == "penalty" else 1e-8, extra={"build_s": model.build_s})


@case("modal", what="modal_analysis(K, M, 10) of the beam (the 7th frequency)",
      variants=({"method": None}, {"method": "dense"}, {"method": "lobpcg"}),
      sizes={"cpu": [4, 8, 12, 16], "gpu": [4, 8, 12, 16]},
      when=lambda n, variant, device: (f"n = {n}: {beam_free_dofs(n)} free dofs > DENSE_LIMIT = "
                                       f"{dj.analysis.DENSE_LIMIT}" if variant["method"] == "dense"
                                       and beam_free_dofs(n) > dj.analysis.DENSE_LIMIT else None))
def _modal(n, variant, device):
    model = beam(n)
    K, M = model.structure.stiffness(), model.structure.mass()
    settings = dj.analysis.modal_settings(**variant)
    return Measured(run=lambda: dj.analysis.modal_analysis(K, M, 10, settings=settings).frequencies,
                    free_dofs=model.free_dofs, nnz=model.nnz, check=lambda out: float(out[6]),
                    extra={"build_s": model.build_s})


@case("transient_implicit", what="transient_analysis, generalized-alpha, 50 steps of the beam under its tip force",
      variants=({"preconditioner": "auto"}, {"preconditioner": "factorization"}, {"preconditioner": "jacobi"},
                {"preconditioner": "multigrid"}),
      sizes=[4, 8, 12], quick=[4])
def _transient_implicit(n, variant, device):
    model = beam(n)
    settings = dj.analysis.transient_settings(**variant)
    observe = observe_tip(model.observed)
    structure = model.structure
    path = {"time": jnp.linspace(0.0, 0.02, 51)}

    def run():
        return dj.analysis.transient_analysis(structure, None, path, settings=settings, observe=observe)

    jacobi = _iterative(variant["preconditioner"], device, "transient_analysis")
    return Measured(run=run, free_dofs=model.free_dofs, nnz=model.nnz,
                    check=lambda out: float(out.observed["tip"][-1]), iterations=lambda out: _sum(out.iterations),
                    steps=lambda out: _sum(out.steps), check_rtol=1e-6 if jacobi else 1e-8,
                    extra={"build_s": model.build_s, "instants": 51})


@case("transient_implicit_contact",
      what="transient_analysis, generalized-alpha, the block pressed then half released in 20 steps, friction 0.3",
      variants=({"preconditioner": "auto"}, {"preconditioner": "factorization"}, {"preconditioner": "jacobi"}),
      sizes=[2, 4, 8], quick=[2])
def _transient_implicit_contact(n, variant, device):
    model = block(n, friction=0.3)
    settings = dj.analysis.transient_settings(**variant)
    top = model.observed
    observe = {"press": lambda r: r.reactions[top, 2].sum()}
    structure = model.structure
    ramp = np.concatenate([np.linspace(0.0, 1.0, 11), np.linspace(1.0, 0.5, 11)[1:]])
    path = {"time": jnp.linspace(0.0, 2e-4, 21), "press.z": jnp.asarray(PRESS * ramp)}

    def run():
        return dj.analysis.transient_analysis(structure, None, path, settings=settings, observe=observe)

    return Measured(run=run, free_dofs=model.free_dofs, nnz=model.nnz,
                    check=lambda out: float(out.observed["press"][-1]), iterations=lambda out: _sum(out.iterations),
                    steps=lambda out: _sum(out.steps), check_rtol=1e-6, extra={"build_s": model.build_s})


@case("reduced_transient",
      what="transient_analysis of the reduced block (20 modes and the static modes, orthonormal in K: the chain of "
           "dj.reduction), generalized-alpha, the block pressed then half released in 50 steps, friction 0.3 (step R2)",
      sizes=[4, 8], quick=[4])
def _reduced_transient(n, variant, device):
    model = block(n, friction=0.3)
    began = time.perf_counter()
    structure = model.structure
    K, M = structure.stiffness(), structure.mass()
    static = dj.reduction.static_basis(structure, [p.contact for p in structure.topology.contacts] + ["loads"])
    basis = dj.reduction.concatenate_basis([dj.analysis.modal_analysis(K, M, 20).modes, static], orthonormal=K)
    reduced = dj.reduction.reduce(basis, structure)
    basis_s = time.perf_counter() - began
    slaves = np.searchsorted(reduced.nodes, model.structure.contact_nodes)
    observe = {"press": lambda r: r.contact.force[slaves, 2].sum()}
    ramp = np.concatenate([np.linspace(0.0, 1.0, 26), np.linspace(1.0, 0.5, 26)[1:]])
    path = {"time": jnp.linspace(0.0, 5e-4, 51), "press.z": jnp.asarray(PRESS * ramp)}

    def run():
        return dj.analysis.transient_analysis(reduced, None, path, observe=observe)

    return Measured(run=run, free_dofs=reduced.n_dofs, check=lambda out: float(out.observed["press"][-1]),
                    iterations=lambda out: _sum(out.iterations), steps=lambda out: _sum(out.steps), check_rtol=1e-6,
                    extra={"build_s": model.build_s, "basis_s": basis_s, "rows": int(reduced._rows.shape[0]),
                           "free_dofs_of_the_structure": model.free_dofs})


@case("transient_explicit", what="transient_analysis, central differences, STEPS stable steps of the beam",
      sizes={"cpu": [4, 8, 12], "gpu": [4, 8, 12, 16]}, quick=[4])            # n = 8: explicit_hand's dyna_jax loop
def _transient_explicit(n, variant, device):
    return _dyna_jax_explicit(beam(n), device)


def _dyna_jax_explicit(model: Model, device: str) -> Measured:
    structure = model.structure
    observe = observe_tip(model.observed)
    path, k, dt = explicit_path(structure, observe, None, STEPS[device], N_SAVE)

    def run():
        return dj.analysis.transient_analysis(structure, None, path, settings=central(), observe=observe)

    def check(out):
        _explicit_steps_check(out, k)
        return float(out.observed["tip"][-1])

    return Measured(run=run, free_dofs=model.free_dofs, nnz=model.nnz, check=check, steps=lambda out: _sum(out.steps),
                    extra={"build_s": model.build_s, "dt": dt, "steps_per_call": N_SAVE * k})


@case("transient_explicit_contact",
      what="transient_analysis, central differences, STEPS steps of the dropped block (its momentum along z)",
      variants=({"friction": None}, {"friction": 0.3}), sizes=[2, 4, 8, 12], quick=[2])
def _transient_explicit_contact(n, variant, device):
    model = block(n, friction=variant["friction"], dropped=True, beta=True)
    structure = model.structure
    masses = np.asarray(structure.dofmap.expand(structure.mass(lumped=True).diagonal()))[:, 2]
    observe = {"momentum": lambda r: jnp.sum(masses * r.velocity[:, 2])}
    beta = undamped_beta(structure, observe)
    values = {"damping.stiffness": beta}
    path, k, dt = explicit_path(structure, observe, values, STEPS[device], N_SAVE)

    def run():
        return dj.analysis.transient_analysis(structure, values, path, settings=central(), observe=observe)

    def check(out):
        _explicit_steps_check(out, k)
        return float(out.observed["momentum"][-1])

    return Measured(run=run, free_dofs=model.free_dofs, nnz=model.nnz, check=check, steps=lambda out: _sum(out.steps),
                    check_rtol=1e-6, extra={"build_s": model.build_s, "beta": beta, "dt": dt,
                                            "steps_per_call": N_SAVE * k})


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def undamped_beta(structure, observe) -> float:
    """The beta of the WARNING of central differences with contact and no damping of the stiffness (2 / omega_max):
    said by a call of one short interval with ``"damping.stiffness"`` 0."""
    records = _Records()
    logger = logging.getLogger("dyna_jax")
    logger.addHandler(records)
    try:
        dj.analysis.transient_analysis(structure, {"damping.stiffness": 0.0}, {"time": jnp.asarray([0.0, 1e-9])},
                                       settings=central(), observe=observe)
    finally:
        logger.removeHandler(records)
    for message in records.messages:
        found = re.search(r"beta = ([0-9.eE+-]+) s = 2 / omega_max", message)
        if found:
            return float(found.group(1))
    raise RuntimeError(f"no beta in the WARNINGs of central differences with contact: {records.messages}")


@case("explicit_hand",
      what="central differences of the beam, dyna_jax against the loop by hand (HandLeapfrog), the same steps",
      variants=({"loop": "dyna_jax"}, {"loop": "hand"}), sizes={"cpu": [4, 8, 16, 24], "gpu": [4, 8, 16, 24, 32]},
      quick=[8, 16])
def _explicit_hand(n, variant, device):
    model = beam(n)
    if variant["loop"] == "dyna_jax":
        return _dyna_jax_explicit(model, device)
    structure = model.structure
    path, k, dt = explicit_path(structure, observe_tip(model.observed), None, STEPS[device], N_SAVE)
    run = jax.jit(HandLeapfrog(model).runner(dt, k, N_SAVE))
    E = jnp.float64(STEEL["E"])
    return Measured(run=lambda: run(E), free_dofs=model.free_dofs, nnz=None, check=lambda out: float(out[-1]),
                    extra={"build_s": model.build_s, "dt": dt, "steps_per_call": N_SAVE * k})


@case("explicit_batch",
      what="jax.vmap over B moduli of central differences on the beam of n = 4, dyna_jax (each case its steps, or "
           "with the floor: every case k) and the loop by hand",
      size="B", variants=({"loop": "dyna_jax"}, {"loop": "dyna_jax", "floor": True}, {"loop": "hand"}),
      sizes={"cpu": [1, 16, 64, 256], "gpu": [1, 16, 64, 256, 1024]}, quick={"cpu": [16], "gpu": [16, 256]})
def _explicit_batch(B, variant, device):
    """The moduli ``linspace(0.8, 1.2, B)`` times that of steel (B = 1: the stiffest alone, 1.2 times), the steps k
    per interval of the stiffest: the loop by hand at its stable step for every case; dyna_jax by default each case its
    own (the softer fewer, the loop of the batch as long as the stiffest), with ``floor`` the settings ``substeps=k``
    (task P6): every case k."""
    model = beam(4)
    structure = model.structure
    observe = observe_tip(model.observed)
    E = (jnp.linspace(0.8, 1.2, B) if B > 1 else jnp.asarray([1.2])) * STEEL["E"]
    path, k, dt = explicit_path(structure, observe, {"steel.E": 1.2 * STEEL["E"]}, STEPS[device], N_SAVE)
    if variant["loop"] == "dyna_jax":
        settings = dj.analysis.transient_settings(scheme="central-difference", substeps=k) if variant.get("floor") \
            else central()

        def one(structure, E):
            result = dj.analysis.transient_analysis(structure, {"steel.E": E}, path, settings=settings,
                                                    observe=observe)
            return result.observed["tip"], result.steps

        batch = jax.jit(jax.vmap(one, in_axes=(None, 0)))
        run = lambda: batch(structure, E)                                        # noqa: E731
        check = lambda out: float(jnp.mean(out[0][:, -1]))                       # noqa: E731
        steps = lambda out: _sum(out[1])                                         # noqa: E731
    else:
        batch = jax.jit(jax.vmap(HandLeapfrog(model).runner(dt, k, N_SAVE)))
        run = lambda: batch(E)                                                   # noqa: E731
        check = lambda out: float(jnp.mean(out[:, -1]))                          # noqa: E731
        steps = None
    return Measured(run=run, free_dofs=model.free_dofs, nnz=None, check=check, steps=steps,
                    extra={"build_s": model.build_s, "cases": B, "dt": dt, "steps_per_case": N_SAVE * k,
                           "case_steps_per_call": B * N_SAVE * k})


@case("explicit_grad",
      what="jax.grad of the tip deflection in E through GRAD_STEPS steps of central differences, dyna_jax and by hand",
      variants=({"loop": "dyna_jax"}, {"loop": "hand"}), sizes=[2, 4, 8], quick=[4])
def _explicit_grad(n, variant, device):
    model = beam(n)
    structure = model.structure
    observe = observe_tip(model.observed)
    path, k, dt = explicit_path(structure, observe, None, GRAD_STEPS, 1)
    E0 = jnp.float64(STEEL["E"])
    if variant["loop"] == "dyna_jax":
        def deflection(structure, E):
            return dj.analysis.transient_analysis(structure, {"steel.E": E}, path, settings=central(),
                                                  observe=observe).observed["tip"][-1]

        forward = jax.jit(deflection)
        gradient = jax.jit(jax.grad(deflection, argnums=1))
        run = lambda: gradient(structure, E0)                                    # noqa: E731
        value = lambda E: float(forward(structure, E))                           # noqa: E731
    else:
        hand = HandLeapfrog(model).runner(dt, k, 1)
        forward = jax.jit(lambda E: hand(E)[-1])
        gradient = jax.jit(jax.grad(lambda E: hand(E)[-1]))
        run = lambda: gradient(E0)                                               # noqa: E731
        value = lambda E: float(forward(E))                                      # noqa: E731

    def oracle(out):
        eps = 1e-6
        fd = (value(E0 * (1 + eps)) - value(E0 * (1 - eps))) / (2 * eps * STEEL["E"])
        return {"name": "central finite differences (relative step 1e-6)", "value": float(out), "reference": fd,
                "gap": abs(float(out) - fd) / abs(fd), "tol": 1e-6}

    return Measured(run=run, free_dofs=model.free_dofs, nnz=None, check=lambda out: float(out), oracle=oracle,
                    extra={"build_s": model.build_s, "dt": dt, "steps_per_call": k})


def force_runner(hand: HandLeapfrog, dt: float, steps_per_save: int, n_save: int):
    """``run(structure, params, cells) -> [n_save]``: the leapfrog of `HandLeapfrog` (its lumped mass, load, tip and
    start) with the internal force of dyna_jax, ``Structure._internal_force(params, u, cells)``: the cell matrices
    ``cells`` (``Structure._cell_matrices``) or, with None, the gradient of the strain energy. The structure, its
    values and the cell matrices are arguments of the compiled function, never constants."""
    minv = jnp.asarray((1.0 / hand.mass)[:, None] * hand.mask)
    load = jnp.asarray(hand.load)
    tip = hand.tip

    def run(structure, params, cells):
        def force(u):
            return structure._internal_force(params, u, cells)

        u0 = jnp.zeros_like(load)
        v0 = -0.5 * dt * (load - force(u0)) * minv

        def step(carry, _):
            u, v = carry
            v = v + dt * (load - force(u)) * minv
            return (u + dt * v, v), None

        def save(carry, _):
            carry, _ = jax.lax.scan(step, carry, None, length=steps_per_save)
            return carry, carry[0][tip, 2]

        return jax.lax.scan(save, (u0, v0), None, length=n_save)[1]

    return run


@case("internal_force",
      what="the internal force of dyna_jax alone in the leapfrog by hand, STEPS steps of the beam: the gradient of the "
           "energy or the cell matrices (Structure._internal_force, task P5)",
      variants=({"path": "energy"}, {"path": "cells"}), sizes={"cpu": [4, 8, 16], "gpu": [4, 8, 16, 24, 32]},
      quick=[8, 16])
def _internal_force(n, variant, device):
    from dyna_jax.analysis import _explicit

    model = beam(n)
    structure = model.structure
    params = structure._params(None, "bench")
    dt = float(_explicit._stable_step(structure, params, lumped=True))       # the bound of dyna_jax's step
    k = STEPS[device] // N_SAVE
    hand = HandLeapfrog(model)
    runner = force_runner(hand, dt, k, N_SAVE)
    cells = variant["path"] == "cells"
    # K_e in each call, those of the analyses: since task P12 the isotropic beam's as K_e(1) and E of each cell, its
    # forces E_c (K_e(1) u_e) (`structure._Scaled`), the path of a transient analysis (measured: the same time as the
    # K_e whole of P5 within the noise, 0.108 / 0.361 / 0.834 ms a step on the GPU at n = 16 / 24 / 32)
    compiled = jax.jit(lambda s, p: runner(s, p, s._cell_matrices(p) if cells else None))

    def oracle(out):
        reference = np.asarray(jax.jit(hand.runner(dt, k, N_SAVE))(jnp.float64(STEEL["E"])))
        gap = float(np.abs(np.asarray(out) - reference).max() / np.abs(reference).max())
        return {"name": "the deflection of the loop by hand (HandLeapfrog), the same steps", "value": float(out[-1]),
                "reference": float(reference[-1]), "gap": gap, "tol": 1e-11}

    return Measured(run=lambda: compiled(structure, params), free_dofs=model.free_dofs, nnz=None,
                    check=lambda out: float(out[-1]), oracle=oracle,
                    extra={"build_s": model.build_s, "dt": dt, "steps_per_call": N_SAVE * k, "cells": structure.n_cells,
                           "cell_bytes": structure._cell_matrix_bytes() if cells else 0})


def _tm_skip(h, variant, device):
    if variant["solver"] == "scipy_cg" and device != "cpu":
        return "scipy's conjugate gradient runs on the host: measured on the cpu device"
    if variant.get("preconditioner") == "jacobi" and device != "cpu":
        return "on the GPU the default takes Jacobi: the variant {'solver': 'static_analysis'} measures it"
    return None


@case("tm_static",
      what="TensorMesh's hollow cube (tet4, h): static_analysis end to end, the CG of JAX and of SciPy (solve only)",
      size="h", variants=({"solver": "static_analysis"}, {"solver": "static_analysis", "preconditioner": "multigrid"},
                          {"solver": "static_analysis", "preconditioner": "jacobi"},
                          {"solver": "jax_cg"}, {"solver": "scipy_cg"}),
      sizes={"cpu": [0.1, 0.06, 0.05, 0.04], "gpu": [0.1, 0.06, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.012]},
      when=_tm_skip)
def _tm_static(h, variant, device):
    model = hollow_cube(h)
    structure = model.structure
    load = np.asarray(model.structure.load())
    solver = variant["solver"]
    if solver == "static_analysis":
        settings = {k: v for k, v in variant.items() if k != "solver"}

        def run():
            return dj.analysis.static_analysis(structure, **settings)

        def compliance(out):
            return float(load @ np.asarray(free_part(model.structure, out.displacement)))

        jacobi = _iterative(settings.get("preconditioner", "auto"), device, "static_analysis")
        return Measured(run=run, free_dofs=model.free_dofs, nnz=model.nnz, check=compliance,
                        iterations=lambda out: _sum(out.iterations), check_rtol=1e-6 if jacobi else 1e-8,
                        extra={"build_s": model.build_s, "h": h})
    K = model.structure.stiffness().to_scipy().tocsr()
    residual = lambda x: float(np.linalg.norm(K @ x - load) / np.linalg.norm(load))    # noqa: E731
    if solver == "jax_cg":
        from jax.experimental import sparse as jsparse
        A = jsparse.BCSR.from_scipy_sparse(K)
        dinv, b = jnp.asarray(1.0 / K.diagonal()), jnp.asarray(load)

        @jax.jit
        def cg(A, b, dinv):                         # the matrix an argument: no constant folding of a large constant
            return jax.scipy.sparse.linalg.cg(lambda x: A @ x, b, tol=1e-10, atol=1e-10, M=lambda r: dinv * r,
                                              maxiter=10000)[0]

        return Measured(run=lambda: cg(A, b, dinv), free_dofs=model.free_dofs, nnz=int(K.nnz),
                        check=lambda x: float(load @ np.asarray(x)), check_rtol=1e-6,
                        extra={"build_s": model.build_s, "h": h},
                        oracle=lambda x: {"name": "relative residual", "value": residual(np.asarray(x)),
                                          "gap": residual(np.asarray(x)), "tol": 1e-7})
    import scipy.sparse.linalg as spla
    M = spla.LinearOperator(K.shape, matvec=lambda r: r / K.diagonal(), dtype=float)

    def run():
        count = [0]
        x, info = spla.cg(K, load, rtol=1e-10, atol=1e-10, M=M, maxiter=10000,
                          callback=lambda _: count.__setitem__(0, count[0] + 1))
        if info != 0:
            raise RuntimeError(f"scipy's cg: info {info}")
        return x, count[0]

    return Measured(run=run, free_dofs=model.free_dofs, nnz=int(K.nnz), check=lambda out: float(load @ out[0]),
                    iterations=lambda out: out[1], check_rtol=1e-6, compiles=False,
                    extra={"build_s": model.build_s, "h": h},
                    oracle=lambda out: {"name": "relative residual", "value": residual(out[0]),
                                        "gap": residual(out[0]), "tol": 1e-7})


#: The products chained in one call of ``matvec`` (x <- c K x: one compilation, the dispatch of a call shared by
#: them), and the iterations of its Krylov variants (tolerance 0: every iteration made, by JAX and by SciPy).
PRODUCTS = KRYLOV_ITERATIONS = 100
#: The cases of the ``batch`` variants of ``matvec`` (``jax.vmap`` over the values: K scaled per case).
MATVEC_BATCH = 16


def _matvec_skip(size, variant, device):
    if variant["over"] == "scipy" and device != "cpu":
        return "SciPy runs on the host: measured on the cpu device"
    return None


@case("matvec",
      what="K @ x of the free dofs (dyna_jax's SparseMatrix) chained PRODUCTS times in one call, x [n] or [n, k], or "
           "jax.vmap over MATVEC_BATCH matrices, against SciPy's CSR (host, one thread) and BCOO (jax.experimental."
           "sparse); KRYLOV_ITERATIONS iterations of JAX's CG with Jacobi on dyna_jax's product against SciPy's CG "
           "(tol 0, the same iterations): hollow cubes (h < 1) and beams (n)",
      variants=({"over": "dyna_jax", "k": 1}, {"over": "dyna_jax", "k": 10},
                {"over": "dyna_jax", "k": 1, "batch": True},
                {"over": "bcoo", "k": 1}, {"over": "scipy", "k": 1}, {"over": "scipy", "k": 10},
                {"over": "dyna_jax", "krylov": "cg"}, {"over": "scipy", "krylov": "cg"}),
      sizes={"cpu": [0.06, 8, 0.04, 16, 24], "gpu": [0.06, 8, 0.04, 16, 24, 32]},
      quick={"cpu": [0.04, 8], "gpu": [0.04, 8]}, when=_matvec_skip)
def _matvec(size, variant, device):
    model = model_of(size)
    K = model.structure.stiffness()
    S = K.to_scipy().tocsr()
    over, k = variant["over"], variant.get("k", 1)
    extra = {"build_s": model.build_s, "model": ("hollow cube tet4 h = %g" % size if float(size) < 1
                                                 else "beam hex8 n = %d" % size)}
    common = dict(free_dofs=model.free_dofs, nnz=model.nnz, extra=extra, compiles=over != "scipy")
    if "krylov" in variant:
        return _matvec_krylov(K, S, np.asarray(model.structure.load()), over, common)
    c = 1.0 / float(abs(S).sum(axis=1).max())            # |c K| <= 1 (the infinity norm): the chain stays bounded
    x0 = np.random.default_rng(0).standard_normal(K.n if k == 1 else (K.n, k))
    reference = x0.copy()
    for _ in range(PRODUCTS):
        reference = c * (S @ reference)
    extra["products_per_call"] = PRODUCTS * (MATVEC_BATCH if variant.get("batch") else 1)

    def oracle(out):
        cases_ = (np.asarray(out) / scales[:, None] ** PRODUCTS) if variant.get("batch") else np.asarray(out)[None]
        gap = float(np.abs(cases_ - reference).max() / np.abs(reference).max())          # every case of a batch
        return {"name": f"{PRODUCTS} chained products against SciPy's (max norm, relative)", "value": gap, "gap": gap,
                "tol": 1e-12}

    scales = np.linspace(0.95, 1.05, MATVEC_BATCH)
    if over == "scipy":
        def run():
            z = x0
            for _ in range(PRODUCTS):
                z = c * (S @ z)
            return z

        return Measured(run=run, check=lambda out: float(np.sum(out)), oracle=oracle, **common)
    if over == "bcoo":
        from jax.experimental import sparse as jsparse
        S.sort_indices()
        A = jsparse.BCOO((jnp.asarray(S.data), jnp.asarray(np.stack([np.repeat(np.arange(K.n), np.diff(S.indptr)),
                                                                      S.indices], axis=1), jnp.int32)),
                         shape=S.shape, indices_sorted=True, unique_indices=True)
    else:
        A = K
    chain = jax.jit(lambda A, x: jax.lax.fori_loop(0, PRODUCTS, lambda _, z: c * (A @ z), x))
    x = jnp.asarray(x0)
    if variant.get("batch"):
        batched = jax.jit(jax.vmap(lambda s, A, x: chain(A.with_values(s * A.values), x), in_axes=(0, None, None)))
        s = jnp.asarray(scales)
        return Measured(run=lambda: batched(s, A, x), check=lambda out: float(jnp.sum(out[0])), oracle=oracle,
                        **common)
    return Measured(run=lambda: chain(A, x), check=lambda out: float(jnp.sum(out)), oracle=oracle, **common)


def _matvec_krylov(K, S, load, over, common):
    """KRYLOV_ITERATIONS iterations of the CG preconditioned by the diagonal, from 0, on K u = f: JAX's
    (``jax.scipy.sparse.linalg.cg``, the matrix an argument) on dyna_jax's product, or SciPy's, tol = atol = 0 (the
    same iterations). Its oracle: f . u within 1e-6 of SciPy's after the same iterations."""
    import scipy.sparse.linalg as spla
    diagonal = S.diagonal()
    common["extra"]["iterations_per_call"] = KRYLOV_ITERATIONS
    preconditioner = spla.LinearOperator(S.shape, matvec=lambda r: r / diagonal, dtype=float)

    def scipy_cg():
        return spla.cg(S, load, rtol=0.0, atol=0.0, maxiter=KRYLOV_ITERATIONS, M=preconditioner)[0]

    reference = float(load @ scipy_cg())

    def oracle(out):
        gap = abs(float(load @ np.asarray(out)) - reference) / abs(reference)
        return {"name": f"f . u after {KRYLOV_ITERATIONS} iterations against SciPy's", "value": gap, "gap": gap,
                "tol": 1e-6}

    check = lambda out: float(load @ np.asarray(out))             # noqa: E731
    if over == "scipy":
        return Measured(run=scipy_cg, check=check, oracle=oracle, iterations=lambda out: KRYLOV_ITERATIONS, **common)

    @jax.jit
    def cg(A, b, inverse):
        return jax.scipy.sparse.linalg.cg(lambda x: A @ x, b, tol=0.0, atol=0.0, maxiter=KRYLOV_ITERATIONS,
                                          M=lambda r: inverse * r)[0]

    b, inverse = jnp.asarray(load), jnp.asarray(1.0 / diagonal)
    return Measured(run=lambda: cg(K, b, inverse), check=check, oracle=oracle, check_rtol=1e-6,
                    iterations=lambda out: KRYLOV_ITERATIONS, **common)


@case("superlu_factor",
      what="the factorization of K alone by the backend (SuperLU by default; with ``definite`` as the library does it "
           "for a matrix it knows symmetric positive definite, SuperLU's symmetric mode): hollow cubes (h < 1) and "
           "beams (n)",
      variants=({"backend": "superlu"}, {"backend": "superlu", "definite": True}, {"backend": "pardiso"}),
      sizes={"cpu": [0.05, 8, 0.04, 16, 20]}, quick={"cpu": [0.05, 8]}, devices=("cpu",))
def _superlu_factor(size, variant, device):
    model = model_of(size)
    K = model.structure.stiffness().to_scipy().tocsc()
    load = np.asarray(model.structure.load())
    backend = dj.linalg.get_backend(variant["backend"])
    # definite: the hint of the library (task P2), SuperLU's symmetric mode
    factorize = backend._factorize_definite if variant.get("definite", False) else backend.factorize

    def backward_error(factors):
        x = factors.solve(load)
        r = K @ x - load
        norm_K = float(abs(K).sum(axis=1).max())                                # the infinity norm of K
        return float(np.abs(r).max() / (norm_K * np.abs(x).max() + np.abs(load).max())), x, r

    def check(factors):
        return float(load @ factors.solve(load))

    def oracle(factors):
        error, x, r = backward_error(factors)
        return {"name": "normwise backward error |K x - f| / (|K| |x| + |f|) (infinity norms)", "value": error,
                "gap": error, "tol": 1e-12, "relative_residual": float(np.linalg.norm(r) / np.linalg.norm(load))}

    def fill(factors):
        return getattr(factors, "_factor_nnz", None)

    def fill_of(factors):                       # what `fill` counts: PARDISO's symmetric type stores one triangle
        return "one triangle of L D L^T" if getattr(factors, "mtype", None) == -2 else "L + U"

    def threads(factors):                       # PARDISO's MKL threads (its default for Pardiso(threads=None))
        return getattr(factors, "threads", None)

    return Measured(run=lambda: factorize(K), free_dofs=model.free_dofs, nnz=int(K.nnz), check=check,
                    oracle=oracle, compiles=False,
                    extra={"build_s": model.build_s, "model": ("hollow cube tet4 h = %g" % size if float(size) < 1
                                                               else "beam hex8 n = %d" % size),
                           "fill": fill, "fill_of": fill_of, "threads": threads,
                           "factor_bytes": lambda factors: int(factors.nbytes)})


@case("batch",
      what="jax.vmap of static_analysis over 16 moduli, and doe.run of 64 points (batch_size=16), the mean deflection",
      variants=({"over": "vmap", "preconditioner": "auto"}, {"over": "vmap", "preconditioner": "factorization"},
                {"over": "vmap", "preconditioner": "jacobi"}, {"over": "vmap", "preconditioner": "multigrid"},
                {"over": "doe", "preconditioner": "auto"}),
      sizes=[2, 4, 8], quick=[4])
def _batch(n, variant, device):
    model = beam(n)
    tip = model.observed
    preconditioner = variant["preconditioner"]
    jacobi = _iterative(preconditioner, device, "static_analysis")
    common = dict(free_dofs=model.free_dofs, nnz=model.nnz, check_rtol=1e-6 if jacobi else 1e-8)
    if variant["over"] == "vmap":
        def deflection(structure, E):
            result = dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner=preconditioner)
            return result.displacement[tip, 2], result.iterations

        batch = jax.jit(jax.vmap(deflection, in_axes=(None, 0)))
        structure = model.structure
        E = jnp.linspace(0.8, 1.2, 16) * STEEL["E"]
        return Measured(run=lambda: batch(structure, E), check=lambda out: float(jnp.mean(out[0])),
                        iterations=lambda out: _sum(out[1]), extra={"build_s": model.build_s, "cases": 16}, **common)
    structure = model.structure
    design = dj.doe.lhs({"E": dj.doe.Uniform(0.8 * STEEL["E"], 1.2 * STEEL["E"])}, 64, key=0)
    def point(sample):
        result = dj.analysis.static_analysis(structure, {"steel.E": sample["E"]}, preconditioner=preconditioner)
        return {"tip": result.displacement[tip, 2]}

    return Measured(run=lambda: dj.doe.run(point, design, batch_size=16),
                    check=lambda out: float(np.mean(np.asarray(out.outputs["tip"]))),
                    extra={"build_s": model.build_s, "cases": 64}, **common)


#: The compliance of TensorMesh's SIMP cantilever at rho = 0.5 (60 x 30), by NumPy written by hand (task P8).
TOPOLOGY_C_HALF = 426.67796


def _topology_skip(n, variant, device):
    if device == "cpu" and variant["preconditioner"] == "factorization":
        return "on the CPU 'auto' is the factorization: measured by the variant {'preconditioner': 'auto'}"
    return None


@case("topology_gradient",
      what="jax.jit(jax.value_and_grad) of the compliance of TensorMesh's SIMP cantilever (bench/bench_topology.py) "
           "in its densities at rho = 0.5, n x n/2 quad4 in plane stress",
      variants=({"preconditioner": "auto"}, {"preconditioner": "factorization"}, {"preconditioner": "multigrid"}),
      sizes=[60, 120, 240], quick=[60], when=_topology_skip)
def _topology_gradient(n, variant, device):
    import bench_topology as topology                      # bench/ is on the path of the suite's processes
    model = topology.problem(n, n // 2)
    structure = model.structure
    rho = jnp.full(model.n_cells, topology.VOLUME)
    preconditioner = variant["preconditioner"]
    jacobi = _iterative(preconditioner, device, "static_analysis")

    def run():
        return topology.GRADIENT(structure, rho, preconditioner=preconditioner)

    def oracle(out):
        (C, (u, _)), dC = out
        exact = topology.closed_form(model, np.full(model.n_cells, topology.VOLUME), np.asarray(u))
        gap = float(np.abs(np.asarray(dC) - exact).max() / np.abs(exact).max())
        found = {"name": "jax.grad against the closed form -p rho^(p-1) (E_max - E_min) u_e^T K0_e u_e (max gap over "
                         "max |dC|)", "value": gap, "gap": gap, "tol": 1e-6 if jacobi else 1e-8}
        if n == 60:                                         # and the compliance against NumPy written by hand
            c_gap = abs(float(C) - TOPOLOGY_C_HALF) / TOPOLOGY_C_HALF
            found.update(compliance=float(C), reference=TOPOLOGY_C_HALF, compliance_gap=c_gap, gap=max(gap, c_gap))
        return found

    return Measured(run=run, free_dofs=int(structure.dofmap.n_free), nnz=int(structure.assembler.pattern.nnz),
                    check=lambda out: float(out[0][0]), iterations=lambda out: _sum(out[0][1][1]),
                    check_rtol=1e-6 if jacobi else 1e-8, oracle=oracle,
                    extra={"build_s": model.setup_s["mesh_and_build"], "cells": model.n_cells})


#: The first calls that ``compile_cache`` measures (task P7): each a case of the suite and its variant, the analyses
#: of its sheet (the static by the factorization on the CPU, by Jacobi on the GPU; 50 steps of generalized-alpha;
#: central differences; 10 modes by Lanczos; doe.run of 64 points by 16; the gradient through 1000 explicit steps).
CACHED = {"static": {"preconditioner": "auto"}, "transient_implicit": {"preconditioner": "auto"},
          "transient_explicit": {}, "modal": {"method": None}, "batch": {"over": "doe", "preconditioner": "auto"},
          "explicit_grad": {"loop": "dyna_jax"}}
#: The variables of the cache in the processes that use it: every program written, as tests/conftest.py sets it.
CACHE_MIN_COMPILE_S = "0"
#: The processes on the warm folder: ``warm_s`` has one first call each.
WARM_PROCESSES = 2
#: The cases of `CACHED` that probe the stable step in their preparation (`explicit_path`): a first process, not
#: measured, makes the probe, and the measured ones take it (``"hint"``), so that none compiles the probe's programs
#: before its first call.
PROBING = ("transient_explicit", "explicit_grad")


def _compile_cache_when(n, variant, device):
    """Skipped beyond the largest size of the case measured (its own campaign goes no further on that device)."""
    largest = max(CASES[variant["of"]].sizes.get(device) or [0])
    return None if n <= largest else f"{variant['of']} is measured up to n = {largest} on the {device}"


@case("compile_cache",
      what="the first call of the case `of` in fresh processes: without JAX's persistent compilation cache "
           "(first_s), on an empty folder (it writes), then on the warm folder (warm_s: the first call of each)",
      variants=tuple({"of": name} for name in CACHED), sizes=[4, 16], quick={}, when=_compile_cache_when)
def _compile_cache(n, variant, device):
    import shutil
    import tempfile

    import suite
    inner = {"case": variant["of"], "variant": CACHED[variant["of"]], "n": n, "device": device, "repeats": 0,
             "repeat_s": 60.0, "budget": BUDGET / (WARM_PROCESSES + 4)}         # the probe, off, cold, warm

    def one(cache):
        line, tail = suite.spawn(inner, device, inner["budget"], cache)
        if line is None or line["status"] != "ok":
            raise RuntimeError(f"{variant['of']} {'with' if cache else 'without'} the cache: "
                               f"{line['reason'] if line else tail}")
        return line

    def run():
        folder = Path(tempfile.mkdtemp(prefix="dyna_jax_compile_cache_"))
        cache = {"JAX_ENABLE_COMPILATION_CACHE": "true", "JAX_COMPILATION_CACHE_DIR": str(folder),
                 "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": CACHE_MIN_COMPILE_S}
        probe = None
        try:
            if variant["of"] in PROBING:
                probe = one(None)["extra"]["probe"]
                inner["hint"] = {"tau": probe["tau"], "k": probe["k"]}
            off = one(None)
            cold = one(cache)
            files = [p for p in folder.rglob("*") if p.is_file()]
            written = {"entries": sum(p.name.endswith("-cache") for p in files),
                       "bytes": sum(p.stat().st_size for p in files)}
            warm = [one(cache) for _ in range(WARM_PROCESSES)]
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        if not all(w["compilation"]["cache_hits"] for w in warm):
            raise RuntimeError(f"a process on the warm folder read nothing: {[w['compilation'] for w in warm]}")
        hinted = [(line["extra"].get("probe") or {}).get("hint", False) for line in [off, cold, *warm]]
        return {"off": off, "cold": cold, "warm": warm, "probe": probe, "hinted": hinted, **written}

    def oracle(out):
        reference = out["off"]["check"]
        gap = max(abs(w["check"] - reference) / abs(reference) for w in out["warm"] + [out["cold"]])
        return {"name": "the processes with the cache against the one without (the same programs)",
                "value": out["warm"][0]["check"], "reference": reference, "gap": gap,
                "tol": 0.0 if device == "cpu" else 1e-6}

    def best_warm(out):
        return min(out["warm"], key=lambda w: w["first_s"])

    return Measured(run=run, free_dofs=beam_free_dofs(n),
                    check=lambda out: float(out["warm"][0]["check"]), oracle=oracle, compiles=False,
                    check_rtol=1e-6, timed=lambda out: (out["off"]["first_s"], [w["first_s"] for w in out["warm"]]),
                    extra={"of": variant["of"], "entries": lambda out: out["entries"],
                           "bytes": lambda out: out["bytes"], "cold_first_s": lambda out: out["cold"]["first_s"],
                           "speedup": lambda out: out["off"]["first_s"] / best_warm(out)["first_s"],
                           "compilation": lambda out: {"off": out["off"]["compilation"],
                                                       "cold": out["cold"]["compilation"],
                                                       "warm": best_warm(out)["compilation"]},
                           "min_compile_s": float(CACHE_MIN_COMPILE_S), "warm_processes": WARM_PROCESSES,
                           "shared_probe": lambda out: out["probe"] and {"tau": out["probe"]["tau"],
                                                                         "k": out["probe"]["k"]},
                           "hinted": lambda out: out["hinted"]})


# ------------------------------------------------------------------------------------------------- the scaling cases
#: The calls of each phase after its first one (the median and the range of the page Performance): at least so many,
#: and more, up to the second number, while they took less than ``SCALING_S`` seconds together.
SCALING_REPEATS, SCALING_MOST, SCALING_S = 3, 15, 2.0
#: The sizes of the beam (1 200 to 3.2 million free dofs) and of the block (972 to 3.2 million): a campaign goes up to
#: the first one that fails or runs over the budget (``stops``).
SCALING_SIZES = [4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64]


def _peaks(device) -> dict:
    """The memory peaks since the start of the process: its resident memory, and what JAX held on the GPU."""
    import resource
    stats = device.memory_stats() or {}
    return {"host_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "device_peak_bytes": stats.get("peak_bytes_in_use")}


def _timed(compilation, call, seconds=None, before=None):
    """``call()`` once, then again (`SCALING_REPEATS`): ``(last result, {"first_s", "warm_s", "compile_s"})``, the
    compilation (tracing, lowering, XLA) that of the first call. ``seconds(result)`` gives the time of a call that
    times itself. A result is dropped before the next call, and ``before()`` called, untimed."""
    compilation.reset()
    times = []
    while len(times) <= SCALING_REPEATS or (len(times) <= SCALING_MOST and sum(times[1:]) < SCALING_S):
        out = None
        if before is not None:
            before()
        start = time.perf_counter()
        out = jax.block_until_ready(call())
        spent = time.perf_counter() - start
        times.append(spent if seconds is None else seconds(out))
        if len(times) == 1:
            compile_s = compilation.union([span for spans in compilation.spans.values() for span in spans])
    return out, {"first_s": times[0], "warm_s": times[1:], "compile_s": round(compile_s, 4)}


def _scaling(build, objective, modulus: float, device: str, *, homogeneous=None) -> Measured:
    """A case ``scaling_*``: the phases of ``objective(structure, E) -> (value, counts)`` and of its gradient in E, the
    modulus of every cell (``modulus`` everywhere).

    * ``setup``: ``build() -> Model``, from the mesh to a `Structure` (the mesh is made before);
    * ``forward``: the compiled objective;
    * ``recorded``: the same call by ``jax.vjp``, which keeps what the backward pass reads (`jax.value_and_grad` runs
      this one, then the backward pass): close to ``forward``, kept to show it;
    * ``backward``: the function that ``jax.vjp`` returns, compiled, called alone; where that call loses the
      factorizations of the recorded call (the store full: the transient by cuDSS), the phase ``gradient``
      (`jax.value_and_grad`) is measured instead and ``backward`` is its calls minus the median of ``forward``
      (``"by_difference"``).

    The factorizations that the library keeps (`linalg.STORE`) are dropped before each call of the forward and the
    recorded phases: a call holds those of its own analysis only, as a user's, and the backward pass finds those of
    the call it follows (else the factorizations of the earlier calls fill the budget of the store: on the GPU by
    cuDSS its 4 GiB, and the backward pass loses its own). The INFO of dyna_jax is off while the phases run, as it
    is for a user: their steps would else be reported by host callbacks. The path taken is read after, on a trace.
    The peaks of memory are read after each phase, before the oracle: ``homogeneous`` is the degree p of the value
    in E (the sum of E dvalue/dE over the cells is then p times the value, Euler's theorem); None takes central
    finite differences along E."""
    import suite
    from dyna_jax.linalg.factor_cache import STORE
    compilation = suite.Compilation()
    place = on(device)
    phases, peaks = {}, {"start": _peaks(place)}
    logger = logging.getLogger("dyna_jax")
    model, phases["setup"] = _timed(compilation, build, seconds=lambda model: model.build_s)
    peaks["setup"] = _peaks(place)
    structure = model.structure
    E = jnp.full(structure.n_cells, modulus)
    forward = jax.jit(objective)
    record = jax.jit(lambda s, E: jax.vjp(lambda E: objective(s, E), E, has_aux=True))
    backward = jax.jit(lambda pull: pull(jnp.ones(()))[0])
    both = jax.jit(jax.value_and_grad(objective, argnums=1, has_aux=True))

    def run():
        level = logger.level
        logger.setLevel(logging.WARNING)
        phase = "forward"
        try:
            (value, counts), phases["forward"] = _timed(compilation, lambda: forward(structure, E), before=STORE.clear)
            peaks["forward"] = _peaks(place)
            phase = "recorded forward"
            (_, pull, _), phases["recorded"] = _timed(compilation, lambda: record(structure, E),
                                                   before=STORE.clear)
            phase = "backward"
            try:
                gradient, phases["backward"] = _timed(compilation, lambda: backward(pull))
            except Exception as err:
                if "FactorizationEvictedError" not in str(err):
                    raise
                pull = None                             # the backward pass alone lost its factors: by difference
                phase = "gradient"
                (_, gradient), phases["gradient"] = _timed(compilation, lambda: both(structure, E),
                                                           before=STORE.clear)
                alone = statistics.median(phases["forward"]["warm_s"])
                phases["backward"] = {"first_s": None, "warm_s": [t - alone for t in phases["gradient"]["warm_s"]],
                                      "compile_s": 0.0, "by_difference": "jax.value_and_grad minus the forward phase"}
            peaks["backward"] = _peaks(place)
        except Exception as err:
            lines = [line.strip() for line in str(err).splitlines() if line.strip()] or [type(err).__name__]
            cause = lines[0] if len(lines) == 1 else f"{lines[0]} ... {lines[-1]}"      # a callback: its cause last
            raise RuntimeError(f"in the {phase} phase: {cause}") from err
        finally:
            logger.setLevel(level)
        jax.eval_shape(lambda s, E: objective(s, E), structure, E)    # a new function, traced again: its INFO
        return {"value": value, "counts": counts, "gradient": gradient}

    def oracle(out):
        value, slope = float(out["value"]), float(out["gradient"] @ E)
        if homogeneous is not None:
            name, reference = f"the sum of E dvalue/dE is {homogeneous:g} times the value", homogeneous * value
        else:
            h = 1e-5
            name = f"central finite differences along E (relative step {h:g})"
            reference = float(forward(structure, (1 + h) * E)[0] - forward(structure, (1 - h) * E)[0]) / (2 * h)
        return {"name": name, "value": slope, "reference": reference, "gap": abs(slope - reference) / abs(reference),
                "tol": 1e-5}

    return Measured(run=run, free_dofs=model.free_dofs, nnz=model.nnz, check=lambda out: float(out["value"]),
                    check_rtol=1e-6, oracle=oracle,
                    iterations=lambda out: int(out["counts"]["newton"]) if "newton" in out["counts"] else None,
                    timed=lambda out: (phases["forward"]["first_s"], phases["forward"]["warm_s"]),
                    extra={"build_s": model.build_s, "cells": structure.n_cells, "phases": lambda out: phases,
                           "peaks": lambda out: peaks,
                           "counts": lambda out: {k: np.asarray(v).tolist() for k, v in out["counts"].items()}})


@case("scaling_static", what="static_analysis of the beam, its tip deflection; setup, forward and backward apart",
      variants=({"preconditioner": "auto"}, {"preconditioner": "factorization"}), sizes=SCALING_SIZES, quick={},
      stops=True, when=lambda n, variant, device: _same_as_auto(variant, device))
def _scaling_static(n, variant, device):
    def deflection(structure, E, tip=beam_tip(box(4 * n, n, n, 4.0, 1.0, 1.0))):
        result = dj.analysis.static_analysis(structure, {"steel.E": E}, **variant)
        return result.displacement[tip, 2], {"newton": jnp.sum(result.iterations)}

    return _scaling(lambda: beam(n), deflection, STEEL["E"], device, homogeneous=-1)


@case("scaling_modal", what="modal_analysis of the beam, the sum of its 10 first frequencies; the phases apart",
      sizes=SCALING_SIZES, quick={}, stops=True)
def _scaling_modal(n, variant, device):
    def frequencies(structure, E):
        K, M = structure.stiffness({"steel.E": E}), structure.mass()
        return dj.analysis.modal_analysis(K, M, 10).frequencies.sum(), {}

    return _scaling(lambda: beam(n), frequencies, STEEL["E"], device, homogeneous=0.5)


@case("scaling_transient",
      what="transient_analysis of the beam, generalized-alpha, 50 steps, its last tip deflection; the phases apart",
      variants=({"preconditioner": "auto"}, {"preconditioner": "factorization"}), sizes=SCALING_SIZES, quick={},
      stops=True, when=lambda n, variant, device: _same_as_auto(variant, device))
def _scaling_transient(n, variant, device):
    settings = dj.analysis.transient_settings(**variant)
    observe = observe_tip(beam_tip(box(4 * n, n, n, 4.0, 1.0, 1.0)))
    path = {"time": jnp.linspace(0.0, 0.02, 51)}

    def deflection(structure, E):
        result = dj.analysis.transient_analysis(structure, {"steel.E": E}, path, settings=settings, observe=observe)
        return result.observed["tip"][-1], {"steps": jnp.sum(result.steps)}

    return _scaling(lambda: beam(n), deflection, STEEL["E"], device)


@case("scaling_contact",
      what="static_analysis of the pressed block, friction 0.3, the force of the press; the phases apart",
      variants=({"preconditioner": "auto"}, {"preconditioner": "factorization"}), sizes=SCALING_SIZES, quick={},
      stops=True, when=lambda n, variant, device: _same_as_auto(variant, device))
def _scaling_contact(n, variant, device):
    top = np.asarray(box(2 * n, 2 * n, n, 1.0, 1.0, 0.5).node_sets["z1"])

    def press(structure, E):
        result = dj.analysis.static_analysis(structure, {"polymer.E": E}, **variant)
        return result.reactions[top, 2].sum(), {"newton": jnp.sum(result.iterations),
                                                "open_stuck_sliding": jnp.bincount(result.contact.status, length=3)}

    return _scaling(lambda: block(n, friction=0.3), press, POLYMER["E"], device, homogeneous=1)


def _same_as_auto(variant, device):
    if device == "cpu" and variant["preconditioner"] == "factorization":
        return "on the CPU 'auto' is the factorization: measured by the variant {'preconditioner': 'auto'}"
    return None


# ------------------------------------------------------------------------------------------------- the readers
def extra_of(measured: Measured, out) -> dict:
    """The extra numbers of a measure, the callables read on the result."""
    return {key: (value(out) if callable(value) else value) for key, value in measured.extra.items()}
