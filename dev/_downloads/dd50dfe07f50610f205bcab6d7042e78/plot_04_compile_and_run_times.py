"""
Compile and run times
=====================

.. example-meta::
   :level: beginner
   :domain: Performance, Linear elasticity, Modal analysis
   :runtime: about 40 s

The time of the first call of an analysis (tracing and compilation by XLA included) and of the next calls (the
compiled program alone), for the assembly of the stiffness, a static analysis and a modal analysis of a steel
beam of four sizes. The numbers are those of the CPU that ran this script when the site was built: they are
printed with its model, its load and the date, and change with the machine.
"""

# %%
# The machine
# -----------
# JAX compiles each program for the shapes of its arrays: a new mesh size is a new program, compiled at its
# first call; the next calls with the same shapes reuse it. Nothing below is cached on disk unless
# ``JAX_COMPILATION_CACHE_DIR`` is set in the environment (DynaJAX does not set it; see
# :doc:`/verification/performance`).
import datetime
import os
import platform
import time

import jax
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

start_time = time.perf_counter()


def cpu_model():
    """The model name of the first CPU in /proc/cpuinfo, or what platform says."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


load = os.getloadavg() if hasattr(os, "getloadavg") else (float("nan"),) * 3
print(f"date: {datetime.datetime.now().isoformat(timespec='minutes')}")
print(f"platform: {platform.platform()}; Python {platform.python_version()}")
print(f"CPU: {cpu_model()}, {os.cpu_count()} logical CPUs; load average {load[0]:.1f}")
print(f"JAX {jax.__version__}, devices {jax.devices()}; DynaJAX {dj.__version__}")
cache = os.environ.get("JAX_COMPILATION_CACHE_DIR", "off")
print(f"persistent compilation cache: {cache}")

# %%
# The model and the timer
# -----------------------
# The beam of hex8 cells :math:`4n \times n \times n`, clamped at one end, loaded at the other. Each function
# takes the structure as an argument and is compiled by ``jax.jit``; the timer waits for the result
# (``jax.block_until_ready``: JAX dispatches asynchronously). "first" is one call on a new size, "next" the best
# of three calls after it.


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells, node (i, j, k) numbered i + (nx+1) (j + (ny+1) k)."""
    x, y, z = (np.linspace(0.0, s, n + 1) for s, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nodes = nodes.transpose(2, 1, 0, 3).reshape(-1, 3)
    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    corners = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
               n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1),
               n(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


def beam(n):
    mesh = box_mesh(4 * n, n, n, 1.0, 0.25, 0.25)
    mesh = mesh.with_sets(node_sets={
        "root": mesh.nodes_where(lambda x, y, z: x == 0.0),
        "tip": mesh.nodes_where(lambda x, y, z: np.isclose(x, 1.0))})
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    setup.force("load", nodes="tip", z=-1e3, total=True)
    return setup.build()


@jax.jit
def assemble(structure):
    return structure.stiffness().values


@jax.jit
def static(structure):
    return dj.analysis.static_analysis(structure).displacement


@jax.jit
def modes(structure):
    K, M = structure.stiffness(), structure.mass()
    return dj.analysis.modal_analysis(K, M, 10).frequencies


def timed(function, structure):
    """(first call, best of the next three) in seconds."""
    t0 = time.perf_counter()
    jax.block_until_ready(function(structure))
    first = time.perf_counter() - t0
    later = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(function(structure))
        later.append(time.perf_counter() - t0)
    return first, min(later)


# %%
# The measures
# ------------
sizes, table = [2, 4, 6, 8], []
print(f"{'n':>2s} {'free dofs':>9s} {'build':>7s} | {'assembly K':>17s} | "
      f"{'static':>17s} | {'modal, 10 modes':>17s}")
pair = f"{'first':>8s} {'next':>8s}"
print(f"{'':>2s} {'':>9s} {'(s)':>7s} | {pair} | {pair} | {pair}")
for n in sizes:
    t0 = time.perf_counter()
    structure = beam(n)
    build = time.perf_counter() - t0
    row = [structure.dofmap.n_free, build]
    for function in (assemble, static, modes):
        row += timed(function, structure)
    table.append(row)
    print(f"{n:2d} {row[0]:9d} {build:7.2f} | " + " | ".join(
        f"{row[k]:8.3f} {row[k + 1]:8.4f}" for k in (2, 4, 6)))
table = np.array(table)
assert (table[:, 1:] > 0).all()              # times only: no claim on their values

# %%
# On this machine the first call is dominated by the compilation, which depends little on the size; the next
# calls grow with the number of unknowns (the factorization of K for the static analysis, a shift-invert Lanczos
# for the modes, both on the host). The compiled programs are kept in memory for the rest of the process: a
# notebook pays the compilation once per size.
fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
for k, (label, color) in enumerate((("assembly of K", "#2a9d8f"),
                                    ("static analysis", "#0d5c7a"),
                                    ("modal analysis, 10 modes", "#c44e52"))):
    ax.loglog(table[:, 0], table[:, 2 + 2 * k], "o--", color=color,
              label=f"{label}, first call")
    ax.loglog(table[:, 0], table[:, 3 + 2 * k], "s-", color=color,
              label=f"{label}, next calls")
ax.set_xlabel("free degrees of freedom")
ax.set_ylabel("wall time (s)")
ax.set_title(f"First and next calls on {cpu_model()[:40]}", fontsize=10)
ax.legend(fontsize=7)
plt.show()
print(f"run time of this script: {time.perf_counter() - start_time:.0f} s")

# %%
# These figures are not benchmarks: one run, on a machine that may be shared, with whatever else it was running.
# The measured campaigns of the repository (``bench/``, ``tools/perf.sh``), with their machine, load, device and
# date, are in :doc:`/verification/performance`.
