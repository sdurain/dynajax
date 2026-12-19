"""TensorMesh's inverse benchmark with dyna_jax: the compliance of a 2D cantilever minimized by SIMP (task P8, decision
``docs/decisions/2026-11-30-topology-benchmark.md``). The sensitivity is ``jax.grad`` through
`dyna_jax.analysis.static_analysis` (its implicit adjoint), no adjoint written by hand; the closed form of the
compliance's adjoint checks it (``--sensitivities adjoint``). A benchmark, not a function of the library: the model,
the filter and the optimizer live here.

    python bench/bench_topology.py                              # CPU, 60 x 30, MMA, 51 iterations, 3 campaigns
    python bench/bench_topology.py --device gpu                 # the GPU ("auto": Jacobi), never preallocated
    python bench/bench_topology.py --device gpu --preconditioner factorization       # the host's SuperLU
    python bench/bench_topology.py --sensitivities adjoint      # the closed form (NumPy) instead of jax.grad
    python bench/bench_topology.py --optimizer oc --nx 120 --ny 60 --campaigns 1 --out /tmp/x.json

**The problem** (TensorMesh 0.2.1, ``docs/source/performance/benchmarks.rst``, "Inverse problem"): the rectangle
[0, 60] x [0, 30] in nx x ny quad4 (`meshes/box.py`'s ``rectangle``: 60 x 30 is 1 891 nodes, 1 800 cells, h = 1),
plane stress, thickness 1, nu = 0.3; SIMP, E(rho) = E_min + rho^3 (E_max - E_min), E_max = 70 000, E_min = 70, rho per
cell in [1e-3, 1] (E a field of the material ``"simp"``: one compilation for every design); the edge x = 0 clamped;
the traction (0, -100) on x = 60, 0 <= y <= 3 as consistent nodal forces (-50, -100, -100, -50 at 60 x 30, total
-300); the compliance C = f . u; the volume mean(rho) / 0.5 - 1 <= 0; 51 iterations from rho = 0.5, a move limit of
0.1, TensorMesh's sensitivity filter of radius 1.5 h. The compliance of iteration k is that of the design before its
k-th update (as TensorMesh records it); the final design is the one after the last update.

**The filter** (TensorMesh's): dc_f = H dc / (H 1), H_ij = max(0, r_min - |c_i - c_j|) over the cell centers c. Theirs
multiplies by rho and divides by max(rho, 1e-3), which cancel since rho >= 1e-3: a weighted mean of the sensitivities,
not Sigmund's filter of 2001 (whose rho_e and max(gamma, rho_e) do not cancel).

**The optimizer**: the method of moving asymptotes for one constraint (`MMA`), written from K. Svanberg, "The method
of moving asymptotes - a new method for structural optimization", IJNME 24 (1987) 359-373, and his notes "MMA and
GCMMA - two methods for nonlinear optimization" (KTH, 2007), with the usual values of those notes (asymptotes x +- 0.5
(x_max - x_min), then the factors 1.2 and 0.7; albefa 0.1; raa0 1e-5; a0 = 1, a = 0, c = 1e4, d = 0): the convex
separable subproblem solved through its dual, a function of one multiplier found by bisection. Or the optimality
criteria (`oc_step`, ``--optimizer oc``; O. Sigmund, "A 99 line topology optimization code written in Matlab", SMO 21
(2001) 120-127; E. Andreassen et al., "Efficient topology optimization in MATLAB using 88 lines of code", SMO 43 (2011)
1-16). Nothing of GCMMA-MMA-Python nor of JAX-FEM (GPL-3.0) is in this file.

**The times** (the skill of performance, section 7: the same perimeter as theirs): the setup (the mesh, ``build``, the
filter), the first iteration (its compilation included), then per iteration the gradient (the analysis and its
adjoint, until the sensitivities are on the host) and the update (the filter and the step of the optimizer, NumPy on
the host); ``--campaigns`` runs the 51 iterations that many times in the process (the first compiles), and the best
mean of the iterations 2 to 51 is kept. "Optimization" as they count it is the 51 iterations of the first campaign.

**The machine** (`bench/suite.py`): the bench lock (``~/.cache/dyna_jax/perf.lock``; ``--no-lock`` under a ``flock``
of the caller, or in the tests), ``--cores`` CPUs of one socket (``--socket auto``: the least busy) as ``taskset -c``
would, ``OPENBLAS_NUM_THREADS=1``, JAX's persistent compilation cache off (the first iteration is cold), the GPU never
preallocated; the load of the socket and of the GPU noted. The JSON goes to
``bench/results/topology/<date>_<commit>_<device>[_<options>].json``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT / "meshes"), str(ROOT), str(HERE)):        # rectangle, this checkout's dyna_jax, suite
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _environment(argv) -> None:
    """Run as a script: the device and the threads set before numpy and jax are imported (OpenBLAS and XLA read them
    when they start). The CPUs are chosen by `main` once the bench lock is held (`place`), before jax starts its
    backend (its first ``jax.devices``)."""
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", default="cpu")
    known, _ = parser.parse_known_args(argv)
    os.environ["JAX_PLATFORMS"] = "cpu" if known.device == "cpu" else "cuda,cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"


def place(socket: str, cores: int) -> dict:
    """The CPUs of the process (as ``taskset -c``): ``cores`` CPUs of the socket ``socket`` (``"auto"``: the least busy
    now, `bench/suite.py`'s reading; ``"none"``: the affinity as it is). Call it with the lock held, before jax starts
    its backend."""
    import suite
    found = suite.sockets()
    if socket == "none" or not found:
        return {"socket": None, "cpus": sorted(os.sched_getaffinity(0))}
    if socket == "auto":
        busy = suite.busy_cpus(1.0)
        socket = min(found, key=lambda s: sum(busy.get(c, 0.0) for c in found[s]))
    elif socket not in {str(s) for s in found}:
        raise SystemExit(f"--socket {socket}: auto, none or one of the sockets this process may run on {sorted(found)}")
    cpus = found[int(socket)][:cores]                              # fewer when the socket has fewer: named as such
    os.sched_setaffinity(0, cpus)
    return {"socket": int(socket), "cpus": cpus}


#: Run as a script (``python bench/bench_topology.py``): only then does `main` place the process on a socket.
SCRIPT = __name__ == "__main__"
if SCRIPT:
    _environment(sys.argv[1:])

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from functools import cached_property  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import dyna_jax as dj  # noqa: E402
from box import rectangle  # noqa: E402

LX, LY = 60.0, 30.0
E_MAX, E_MIN, NU, PENAL = 70e3, 70.0, 0.3, 3.0
#: The volume fraction (the start and the bound), the bounds of rho, the move limit, the filter radius in cells.
VOLUME, RHO_MIN, RHO_MAX, MOVE, R_MIN = 0.5, 1e-3, 1.0, 0.1, 1.5
#: The traction along y on x = LX, 0 <= y <= LOADED * LY.
TRACTION, LOADED = -100.0, 0.1
#: The tolerance of static_analysis (its default).
TOL = 1e-10
#: TensorMesh's published numbers (``final_comparison.png``) and JAX-FEM's that they show: setup, 51 iterations,
#: compliances. The device of their inverse benchmark is not written; their script solves on the host (SciPy).
PUBLISHED = {"tensormesh": {"setup_s": 0.58, "optimization_s": 7.77, "per_iteration_s": 7.77 / 51,
                            "full_compliance": 53.71, "final_compliance": 83.75},
             "jax_fem": {"setup_s": 2.62, "optimization_s": 28.51, "per_iteration_s": 28.51 / 51,
                         "full_compliance": 53.71, "final_compliance": 84.03}}
RESULTS = HERE / "results" / "topology"


# ------------------------------------------------------------------------------------------------- the model
def traction_forces(mesh, length: float, traction: float) -> np.ndarray:
    """The consistent nodal forces [n_nodes] along y of a uniform ``traction`` on the edge x = LX between y = 0 and
    y = ``length``: the integral of the traction against the linear shape function of each node of the edge (-50,
    -100, -100, -50 for -100 on 0 <= y <= 3 with h = 1, TensorMesh's lengths of influence; on a mesh whose nodes do
    not fall at y = ``length``, the segment across it gives each of its ends its share of the loaded part: -210 and
    -90 on the nodes y = 0 and 5 of 12 x 6 cells)."""
    nodes = np.asarray(mesh.nodes)
    edge = mesh.nodes_where(lambda x, y, z: np.isclose(x, LX))
    edge = edge[np.argsort(nodes[edge, 1])]
    y = nodes[edge, 1]
    forces = np.zeros(mesh.n_nodes)
    for a, b, ya, yb in zip(edge[:-1], edge[1:], y[:-1], y[1:]):
        s, e = max(ya, 0.0), min(yb, length)
        if e <= s:
            continue
        # int_s^e (yb - t) / (yb - ya) dt and int_s^e (t - ya) / (yb - ya) dt
        forces[a] += traction * ((yb - s) ** 2 - (yb - e) ** 2) / (2.0 * (yb - ya))
        forces[b] += traction * ((e - ya) ** 2 - (s - ya) ** 2) / (2.0 * (yb - ya))
    return forces


def sensitivity_filter(centers: np.ndarray, r_min: float) -> tuple[sp.csr_matrix, np.ndarray]:
    """TensorMesh's filter (module docstring): H [n, n], H_ij = max(0, r_min - |c_i - c_j|) for the centers ``centers``
    [n, d] within r_min of each other, and its row sums H 1 [n]."""
    tree = cKDTree(centers)
    neighbours = tree.query_ball_point(centers, r_min)
    rows = np.repeat(np.arange(len(centers)), [len(j) for j in neighbours])
    cols = np.concatenate([np.asarray(j, dtype=np.int64) for j in neighbours])
    weights = r_min - np.linalg.norm(centers[rows] - centers[cols], axis=1)
    keep = weights > 0.0
    H = sp.csr_matrix((weights[keep], (rows[keep], cols[keep])), shape=(len(centers),) * 2)
    return H, np.asarray(H.sum(axis=1)).ravel()


def element_stiffness(xy: np.ndarray, nu: float = NU) -> np.ndarray:
    """K0_e [n, 8, 8] of quad4 cells at E = 1 in plane stress, thickness 1, by the 2 x 2 Gauss rule, written by hand
    (the closed form's: independent of dyna_jax); ``xy`` [n, 4, 2] the corners counter-clockwise, the dofs (x0, y0,
    x1, y1, ...)."""
    D = np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]]) / (1.0 - nu ** 2)
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    K = np.zeros((len(xy), 8, 8))
    point = 1.0 / np.sqrt(3.0)
    for xi in (-point, point):
        for eta in (-point, point):
            dN = 0.25 * np.stack([corners[:, 0] * (1.0 + corners[:, 1] * eta),
                                  corners[:, 1] * (1.0 + corners[:, 0] * xi)], axis=1)       # [4, 2] d/d(xi, eta)
            J = np.einsum("ak,cai->cki", dN, xy)                                              # [n, 2, 2]
            dNdx = np.einsum("ak,cik->cai", dN, np.linalg.inv(J))                             # [n, 4, 2]
            B = np.zeros((len(xy), 3, 8))
            B[:, 0, 0::2] = dNdx[:, :, 0]
            B[:, 1, 1::2] = dNdx[:, :, 1]
            B[:, 2, 0::2] = dNdx[:, :, 1]
            B[:, 2, 1::2] = dNdx[:, :, 0]
            K += np.einsum("cki,kl,clj->cij", B, D, B) * np.linalg.det(J)[:, None, None]
    return K


@dataclass
class Problem:
    """The cantilever of nx x ny cells (module docstring): ``structure`` built once (E the field ``"simp.E"``), the
    nodal forces along y, the filter, and the times of the setup."""

    nx: int
    ny: int
    mesh: object
    structure: object
    forces: np.ndarray
    H: sp.csr_matrix
    Hs: np.ndarray
    setup_s: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return int(self.structure.n_cells)

    @cached_property
    def cells(self) -> np.ndarray:
        return np.asarray(self.mesh.cells["quad4"])

    @cached_property
    def k0(self) -> np.ndarray:
        """K0_e of every cell (`element_stiffness`), for the closed form."""
        return element_stiffness(np.asarray(self.mesh.nodes)[self.cells][:, :, :2])

    def filtered(self, dc: np.ndarray) -> np.ndarray:
        return (self.H @ dc) / self.Hs


def problem(nx: int = 60, ny: int = 30) -> Problem:
    """The cantilever of nx x ny quad4 (module docstring); ``setup_s`` the mesh and the build, the filter, their sum
    (TensorMesh's "Setup": the mesh, the assembler, the load, the filter of its optimizer)."""
    began = time.perf_counter()
    mesh = rectangle(nx, ny, LX, LY)
    forces = traction_forces(mesh, LOADED * LY, TRACTION)
    setup = dj.model.Setup(mesh)
    setup.material("simp", E=np.full(mesh.n_cells, E_MAX), nu=NU)          # a field: one compilation for all rho
    setup.elements("plate", formulation="plane_stress", thickness=1.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.force("tip", nodes=np.flatnonzero(forces), y=forces)
    structure = setup.build()
    built = time.perf_counter()
    H, Hs = sensitivity_filter(mesh.cell_centers()[:, :2], R_MIN * min(LX / nx, LY / ny))
    done = time.perf_counter()
    return Problem(nx, ny, mesh, structure, forces, H, Hs,
                   {"mesh_and_build": built - began, "filter": done - built, "total": done - began})


# ------------------------------------------------------------------------------------------------- the compliance
def moduli(rho):
    """SIMP: E(rho) = E_min + rho^p (E_max - E_min)."""
    return E_MIN + rho ** PENAL * (E_MAX - E_MIN)


def compliance(structure, rho, preconditioner: str = "auto", tol: float = TOL, backend: str | None = None):
    """C(rho) = f . u, K(E(rho)) u = f by `static_analysis` (``backend``: its sparse solver, None its default); aux:
    the displacements [n_nodes, 2] and its Newton steps (``StaticResult.iterations``: the iterations of its conjugate
    gradient are not public). The structure is an argument (never a constant of the compiled program)."""
    result = dj.analysis.static_analysis(structure, {"simp.E": moduli(rho)}, preconditioner=preconditioner, tol=tol,
                                         backend=backend)
    C = jnp.vdot(structure.load(), structure.dofmap.restrict(result.displacement))
    return C, (result.displacement, result.iterations)


#: ``GRADIENT(structure, rho, preconditioner=..., tol=..., backend=...) -> ((C, (u, steps)), dC/drho)``: one function
#: for every iteration (a new one would compile again), the sensitivity by jax.grad through the static analysis.
GRADIENT = jax.jit(jax.value_and_grad(compliance, argnums=1, has_aux=True),
                   static_argnames=("preconditioner", "tol", "backend"))
#: ``EQUILIBRIUM(structure, rho, ...) -> (C, (u, steps))``: the analysis alone, for the closed form.
EQUILIBRIUM = jax.jit(compliance, static_argnames=("preconditioner", "tol", "backend"))


def closed_form(problem: Problem, rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    """dC/drho_e = -p rho_e^(p-1) (E_max - E_min) u_e^T K0_e u_e (the adjoint of the compliance is -u), in NumPy, u
    [n_nodes, 2] the displacements of dyna_jax."""
    ue = np.asarray(u)[problem.cells].reshape(len(problem.cells), 8)
    return -PENAL * rho ** (PENAL - 1.0) * (E_MAX - E_MIN) * np.einsum("ci,cij,cj->c", ue, problem.k0, ue)


def sensitivities(problem: Problem, rho: np.ndarray, how: str = "autodiff", preconditioner: str = "auto",
                  tol: float = TOL) -> tuple[float, np.ndarray, int]:
    """(C, dC/drho [n_cells], Newton steps) on the host, by jax.grad (``"autodiff"``) or the closed form
    (``"adjoint"``)."""
    if how == "autodiff":
        (C, (_, iterations)), dC = GRADIENT(problem.structure, jnp.asarray(rho), preconditioner=preconditioner,
                                            tol=tol)
        return float(C), np.asarray(dC), int(np.sum(iterations))
    if how == "adjoint":
        C, (u, iterations) = EQUILIBRIUM(problem.structure, jnp.asarray(rho), preconditioner=preconditioner, tol=tol)
        return float(C), closed_form(problem, rho, np.asarray(u)), int(np.sum(iterations))
    raise ValueError(f"sensitivities: 'autodiff' or 'adjoint', got {how!r}")


# ------------------------------------------------------------------------------------------------- the optimizers
@dataclass
class MMA:
    """The method of moving asymptotes for min f0(x) under one constraint f1(x) <= 0, x in [x_min, x_max] (Svanberg
    1987 and 2007; module docstring). `step` takes the values and the gradients at the current x and returns the next
    x. The subproblem, with the artificial variable y of the constraint (a = 0, c, d = 0: z stays 0),

        min  sum_j (p0_j / (U_j - x_j) + q0_j / (x_j - L_j)) + c y
        s.t. sum_j (p1_j / (U_j - x_j) + q1_j / (x_j - L_j)) + r1 - y <= 0,  y >= 0,  alpha <= x <= beta,

    is convex and separable: its dual is a concave function of one multiplier lam in [0, c] (beyond c, y would make it
    unbounded), x_j(lam) the minimum of (p0_j + lam p1_j) / (U_j - x) + (q0_j + lam q1_j) / (x - L_j) in closed form
    clipped to [alpha_j, beta_j], and its derivative the approximated constraint at x(lam), decreasing: lam = 0 when it
    holds at x(0), c when it is violated at x(c) (then y > 0), else its root by bisection to ``lam_rtol``."""

    n: int
    x_min: float = RHO_MIN
    x_max: float = RHO_MAX
    move: float = MOVE
    asyinit: float = 0.5
    asyincr: float = 1.2
    asydecr: float = 0.7
    albefa: float = 0.1
    raa0: float = 1e-5
    c: float = 1e4
    lam_rtol: float = 1e-12
    k: int = 0
    history: list = field(default_factory=list)           # x of the two previous iterations
    low: np.ndarray | None = None
    upp: np.ndarray | None = None
    lam: float = 0.0
    y: float = 0.0
    last: dict = field(default_factory=dict)               # the subproblem of the last step (for the tests)

    def asymptotes(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        span = self.x_max - self.x_min
        if self.k < 2:
            low, upp = x - self.asyinit * span, x + self.asyinit * span
        else:
            x1, x2 = self.history[-1], self.history[-2]
            sign = (x - x1) * (x1 - x2)
            gamma = np.where(sign > 0.0, self.asyincr, np.where(sign < 0.0, self.asydecr, 1.0))
            low, upp = x - gamma * (x1 - self.low), x + gamma * (self.upp - x1)
            low = np.clip(low, x - 10.0 * span, x - 0.01 * span)
            upp = np.clip(upp, x + 0.01 * span, x + 10.0 * span)
        return low, upp

    def approximation(self, x, low, upp, df) -> tuple[np.ndarray, np.ndarray]:
        """p and q of a function of gradient ``df`` at x (Svanberg 2007, with raa0)."""
        extra = self.raa0 / (self.x_max - self.x_min)
        plus, minus = np.maximum(df, 0.0), np.maximum(-df, 0.0)
        return (upp - x) ** 2 * (1.001 * plus + 0.001 * minus + extra), (x - low) ** 2 * (0.001 * plus + 1.001 * minus
                                                                                         + extra)

    def step(self, x: np.ndarray, f0: float, df0: np.ndarray, f1: float, df1: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        low, upp = self.asymptotes(x)
        span = self.x_max - self.x_min
        alpha = np.maximum.reduce([np.full_like(x, self.x_min), low + self.albefa * (x - low), x - self.move * span])
        beta = np.minimum.reduce([np.full_like(x, self.x_max), upp - self.albefa * (upp - x), x + self.move * span])
        p0, q0 = self.approximation(x, low, upp, df0)
        p1, q1 = self.approximation(x, low, upp, df1)
        r1 = f1 - np.sum(p1 / (upp - x) + q1 / (x - low))

        def x_of(lam):
            sp_, sq = np.sqrt(p0 + lam * p1), np.sqrt(q0 + lam * q1)
            return np.clip((sp_ * low + sq * upp) / (sp_ + sq), alpha, beta)

        def constraint(lam):                               # the dual's derivative: the approximated f1 at x(lam)
            xl = x_of(lam)
            return np.sum(p1 / (upp - xl) + q1 / (xl - low)) + r1

        if constraint(0.0) <= 0.0:
            lam = 0.0
        elif constraint(self.c) >= 0.0:
            lam = self.c
        else:
            lo, hi = 0.0, self.c
            for _ in range(400):
                mid = 0.5 * (lo + hi)
                if constraint(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo <= self.lam_rtol * hi:
                    break
            lam = 0.5 * (lo + hi)
        new = x_of(lam)
        self.y = max(0.0, constraint(lam)) if lam >= self.c else 0.0
        self.lam = lam
        self.last = {"low": low, "upp": upp, "alpha": alpha, "beta": beta, "p0": p0, "q0": q0, "p1": p1, "q1": q1,
                     "r1": r1, "lam": lam, "x": new}
        self.history = (self.history + [x])[-2:]
        self.low, self.upp = low, upp
        self.k += 1
        return new


def oc_step(x: np.ndarray, dc: np.ndarray, dv: np.ndarray, volume: float = VOLUME, move: float = MOVE,
            x_min: float = RHO_MIN, x_max: float = RHO_MAX, rtol: float = 1e-9) -> np.ndarray:
    """The optimality criteria (Sigmund 2001, Andreassen et al. 2011): x <- clip(x sqrt(-dc / (lam dv)), x +- move,
    [x_min, x_max]), lam by bisection so that mean(x) = volume, its upper bound raised until the volume holds (when
    the lower move limits allow it: otherwise the smallest volume within them); when even the largest volume within
    the limits is below it, that largest design (the cells of zero sensitivity at their lower limit)."""
    lower, upper = np.maximum(x_min, x - move), np.minimum(x_max, x + move)
    ratio = np.sqrt(np.maximum(-dc, 0.0) / dv)
    if not np.isfinite(ratio).all():
        raise ValueError(f"oc_step: sensitivities or volume gradients not finite ({int((~np.isfinite(ratio)).sum())} "
                         "cells)")
    largest = np.where(ratio > 0.0, upper, lower)                  # lam -> 0: the largest volume within the limits
    if largest.mean() <= volume:
        return largest
    lo, hi = 0.0, 1e9
    while np.clip(x * ratio / np.sqrt(hi), lower, upper).mean() > volume and hi < 1e300:   # bracket the multiplier
        lo, hi = hi, hi * 1e3
    while (hi - lo) > rtol * (hi + lo):
        mid = 0.5 * (lo + hi)
        new = np.clip(x * ratio / np.sqrt(mid), lower, upper)
        lo, hi = (mid, hi) if new.mean() > volume else (lo, mid)
    return np.clip(x * ratio / np.sqrt(0.5 * (lo + hi)), lower, upper)


# ------------------------------------------------------------------------------------------------- the loop
def optimize(problem: Problem, iterations: int = 51, optimizer: str = "mma", how: str = "autodiff",
             preconditioner: str = "auto", tol: float = TOL) -> dict:
    """``iterations`` updates from rho = VOLUME: per iteration the compliance of the design before its update, its
    volume, the Newton steps of the analysis, the times of the gradient and of the update; the final design (after
    the last update)."""
    if optimizer not in ("mma", "oc"):
        raise ValueError(f"optimizer: 'mma' or 'oc', got {optimizer!r}")
    n = problem.n_cells
    rho = np.full(n, VOLUME)
    mma = MMA(n)
    dv = np.full(n, 1.0 / (n * VOLUME))                     # the gradient of mean(rho) / VOLUME - 1
    out = {"compliance": [], "volume": [], "newton_steps": [], "multiplier": [], "gradient_s": [], "update_s": []}
    for _ in range(iterations):
        began = time.perf_counter()
        C, dc, steps = sensitivities(problem, rho, how, preconditioner, tol)
        middle = time.perf_counter()
        dc = problem.filtered(dc)
        volume = float(rho.mean())
        if optimizer == "mma":
            new = mma.step(rho, C, dc, volume / VOLUME - 1.0, dv)
            multiplier = mma.lam
        else:
            new = oc_step(rho, dc, dv)
            multiplier = None
        ended = time.perf_counter()
        out["compliance"].append(C)
        out["volume"].append(volume)
        out["newton_steps"].append(steps)
        out["multiplier"].append(multiplier)
        out["gradient_s"].append(middle - began)
        out["update_s"].append(ended - middle)
        rho = new
    out["rho"] = rho
    return out


# ------------------------------------------------------------------------------------------------- the script
def _git(*args) -> str:
    import subprocess
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def dirty() -> bool:
    """The rule of `bench/suite.py`: a tracked file changed, or anything in dyna_jax/, bench/ (its results aside) or
    meshes/ (the grid)."""
    return bool(_git("status", "--porcelain", "--untracked-files=no")
                or _git("status", "--porcelain", "--", "dyna_jax", "bench", "meshes", ":!bench/results"))


def default_out(args, commit: str, changed: bool, cores: int | None = 8) -> Path:
    """``<date>_<commit>[-dirty]_<device>[_<the options not at their default>].json`` in `RESULTS` (``cores`` the CPUs
    placed on a socket, None when not placed: named when not 8), a time suffix when the file exists (as
    `bench/suite.py`'s campaigns): a run never replaces another."""
    parts = [datetime.date.today().isoformat(), commit + ("-dirty" if changed else ""), args.device]
    if (args.nx, args.ny) != (60, 30):
        parts.append(f"{args.nx}x{args.ny}")
    parts += [v for v, default in ((args.optimizer, "mma"), (args.sensitivities, "autodiff"),
                                   (args.preconditioner, "auto")) if v != default]
    parts += [f"{name}{value:g}" for name, value, default in (("it", args.iterations, 51), ("tol", args.tol, TOL),
                                                               ("cores", cores or 8, 8)) if value != default]
    path = RESULTS / ("_".join(parts) + ".json")
    if path.exists():
        path = path.with_name(f"{path.stem}-{datetime.datetime.now().strftime('%H%M%S')}.json")
    return path


def summary(run: dict, skip_first: bool = True) -> dict:
    first = 1 if skip_first else 0
    gradient, update = np.asarray(run["gradient_s"]), np.asarray(run["update_s"])
    return {"first_iteration_s": float(gradient[0] + update[0]),
            "optimization_s": float(gradient.sum() + update.sum()),
            "mean_iteration_s": float((gradient[first:] + update[first:]).mean()),
            "mean_gradient_s": float(gradient[first:].mean()), "mean_update_s": float(update[first:].mean())}


def main(argv=None) -> int:
    import suite
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--iterations", type=int, default=51, help="at least 2 (the first compiles)")
    parser.add_argument("--nx", type=int, default=60)
    parser.add_argument("--ny", type=int, default=30)
    parser.add_argument("--optimizer", choices=("mma", "oc"), default="mma")
    parser.add_argument("--sensitivities", choices=("autodiff", "adjoint"), default="autodiff")
    parser.add_argument("--preconditioner", default="auto", help="of static_analysis (auto: factorization on the CPU, "
                                                                 "jacobi on the GPU)")
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--campaigns", type=int, default=3, help="the iterations run so many times (the first "
                                                                 "compiles); the best mean is kept")
    parser.add_argument("--socket", default="auto", help="auto (the least busy), 0, 1 or none")
    parser.add_argument("--cores", type=int, default=8, help="the CPUs of the socket taken (as taskset -c)")
    parser.add_argument("--no-lock", action="store_true", help="no bench lock (under the caller's flock, or tests)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.iterations < 2 or args.campaigns < 1 or args.cores < 1:
        parser.error(f"--iterations is at least 2 (the mean leaves the first out), --campaigns and --cores at least 1; "
                     f"got {args.iterations}, {args.campaigns}, {args.cores}")
    found = suite.sockets()
    if args.socket not in ("auto", "none") and args.socket not in {str(s) for s in found}:
        parser.error(f"--socket {args.socket}: auto, none or one of the sockets this process may run on "
                     f"{sorted(found)}")
    lock = None if args.no_lock else suite.hold_lock(None)
    try:
        # the CPUs chosen with the lock held; only when run as a script (an import leaves its caller's affinity)
        placed = place(args.socket if SCRIPT else "none", args.cores)
        device = jax.devices(args.device)[0]
        commit, changed = _git("rev-parse", "--short", "HEAD"), dirty()
        out = args.out or default_out(args, commit, changed, len(placed["cpus"]) if placed["socket"] is not None
                                      else None)
        record = {"schema": "dyna_jax-topology/1", "date": datetime.datetime.now().astimezone().isoformat(
                      timespec="seconds"), "commit": commit, "dirty": changed,
                  "library": _git("rev-parse", "HEAD:dyna_jax"), "device": args.device, "device_name": str(device),
                  "machine": suite.machine(), "socket": placed["socket"], "cpus": placed["cpus"],
                  "environment": {k: os.environ.get(k) for k in ("JAX_PLATFORMS", "OPENBLAS_NUM_THREADS",
                                                                  "XLA_PYTHON_CLIENT_PREALLOCATE",
                                                                  "JAX_ENABLE_COMPILATION_CACHE")},
                  "load_before": suite.socket_load(placed["cpus"], 1.0) if placed["socket"] is not None else None,
                  "gpu_load_before": suite.gpu_query(),
                  "settings": {"iterations": args.iterations, "optimizer": args.optimizer,
                               "sensitivities": args.sensitivities, "preconditioner": args.preconditioner,
                               "tol": args.tol, "campaigns": args.campaigns},
                  "published": PUBLISHED}
        print(f"topology benchmark: {args.nx} x {args.ny}, {args.device} ({device}), CPUs {placed['cpus']}, "
              f"{args.optimizer}, {args.sensitivities}, preconditioner {args.preconditioner}", flush=True)
        with jax.default_device(device):
            model = problem(args.nx, args.ny)
            record["problem"] = {"nx": args.nx, "ny": args.ny, "nodes": int(model.mesh.n_nodes),
                                 "cells": model.n_cells, "free_dofs": int(model.structure.dofmap.n_free),
                                 "E_max": E_MAX, "E_min": E_MIN, "nu": NU, "penal": PENAL, "volume": VOLUME,
                                 "rho_min": RHO_MIN, "move": MOVE, "r_min_cells": R_MIN, "traction": TRACTION,
                                 "force_total": float(model.forces.sum())}
            record["setup_s"] = model.setup_s
            runs = []
            for campaign in range(args.campaigns):
                run = optimize(model, args.iterations, args.optimizer, args.sensitivities, args.preconditioner,
                               args.tol)
                runs.append(run)
                s = summary(run)
                print(f"campaign {campaign + 1}: first iteration {s['first_iteration_s']:.3f} s, then "
                      f"{s['mean_iteration_s'] * 1e3:.1f} ms per iteration (gradient {s['mean_gradient_s'] * 1e3:.1f}"
                      f", update {s['mean_update_s'] * 1e3:.1f}), final compliance {run['compliance'][-1]:.6g}",
                      flush=True)
            # by the function of the loop, not a second program: on main 5de845e the multigrid's index arrays,
            # cached on the structure by the first jitted program, leak its tracers into a second one
            full = sensitivities(model, np.ones(model.n_cells), args.sensitivities, args.preconditioner, args.tol)[0]
            last = sensitivities(model, runs[0]["rho"], args.sensitivities, args.preconditioner, args.tol)[0]
        first = runs[0]
        summaries = [summary(run) for run in runs]
        best = min(summaries, key=lambda s: s["mean_iteration_s"])
        gaps = [max(abs(a - b) / abs(b) for a, b in zip(run["compliance"], first["compliance"])) for run in runs[1:]]
        record.update({
            "campaigns": [{**s, "gradient_s": run["gradient_s"], "update_s": run["update_s"]}
                          for s, run in zip(summaries, runs)],
            "best": best,
            "like_them": {"setup_s": model.setup_s["total"], "optimization_s": summaries[0]["optimization_s"],
                          "total_s": model.setup_s["total"] + summaries[0]["optimization_s"],
                          "per_iteration_s": summaries[0]["optimization_s"] / args.iterations},
            "compliance": first["compliance"], "volume": first["volume"], "newton_steps": first["newton_steps"],
            "multiplier": first["multiplier"], "campaign_gaps": gaps,
            "final": {"compliance_last_iteration": first["compliance"][-1], "compliance_final_design": float(last),
                      "volume_final_design": float(first["rho"].mean()), "full_compliance": float(full),
                      "rho": first["rho"].tolist()},
            "gpu_load_after": suite.gpu_query()})
        stats = device.memory_stats() if hasattr(device, "memory_stats") else None
        record["device_peak_bytes"] = (stats or {}).get("peak_bytes_in_use")
    finally:
        if lock is not None:
            lock.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=float) + "\n")
    print(f"setup {model.setup_s['total']:.3f} s; best {best['mean_iteration_s'] * 1e3:.1f} ms per iteration; "
          f"full compliance {float(full):.8g}, final {first['compliance'][-1]:.6g} (design after the last update "
          f"{float(last):.6g}, volume {first['rho'].mean():.6f}); written {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
