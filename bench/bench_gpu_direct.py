"""The direct solver of the GPU (cuDSS, task T01.2) against Jacobi and the multigrid (T01.3) on the GPU, and SuperLU
on the CPU: the three paths of the GPU on the same models (the task merged second of T01.2 and T01.3 measures them).

    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench/bench_gpu_direct.py consoles gpu
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 taskset -c 1,3,...,39 python bench/bench_gpu_direct.py consoles cpu
    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench/bench_gpu_direct.py hollow gpu [h ...]
    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench/bench_gpu_direct.py transient gpu

Run it under the lock of the harness (``flock ~/.cache/dyna_jax/perf.lock python ...``): one bench at a time on the
machine. Every time is the first call (its compilation included) and the best of 3 calls after it, each until
``jax.block_until_ready``; ``nvidia-smi`` is read before the GPU measures and the load of the machine noted.

* ``consoles``: the hex8 cantilevers of the decision of 26/11 (``docs/decisions/2026-11-26-time-integration.md``):
  1000 x 200 x 200 mm of steel (E = 210e3 MPa, nu = 0.3, rho = 7.85e-9 t/mm^3) clamped at x = 0, under gravity
  (9810 mm/s^2 along -z), 40 x 8 x 8 cells (9720 free dofs) and 80 x 16 x 16 (69 360). ``static_analysis`` end to end
  (assembly, factorization or Jacobi, the Newton-CG), by ``preconditioner="factorization"`` (cuDSS on the GPU,
  SuperLU on the CPU), ``"jacobi"`` and ``"multigrid"``; on the GPU the factorization of K alone and one solve on it
  too.
* ``hollow``: TensorMesh's hollow cube (tet4, their elasticity benchmark, every node of the walls clamped:
  ``bench/data/hollow_cube/README.md``; the meshes beyond h = 0.04 in ``$DYNA_JAX_TM_MESHES``): the factorization of
  K by cuDSS (the first of the pattern, then with its ordering kept), one solve (their timed call below 200,000 free
  dofs is a cuDSS solve with the factors made before), and ``static_analysis`` end to end by cuDSS, by Jacobi and by
  the multigrid.
* ``transient``: 50 steps of generalized-alpha of each console under gravity from rest (the step matrix factorized
  once by cuDSS, or the CG at each step preconditioned by Jacobi or by the multigrid, its values once per step
  size), at 1, 10 and 1000 times the critical step of central differences.

The results are merged into ``bench/results/gpu_direct_solver.json`` (one record per part, model, device, solver).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # never take 75 % of the shared GPU
ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT / "meshes"), str(ROOT), str(ROOT / "bench")):
    sys.path.insert(0, path)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import dyna_jax as dj  # noqa: E402
from box import box  # noqa: E402
from dyna_jax.linalg import STORE  # noqa: E402
from dyna_jax.linalg.factorization import Factorization  # noqa: E402

OUT = ROOT / "bench" / "results" / "gpu_direct_solver.json"
STEEL = {"E": 210e3, "nu": 0.3, "rho": 7.85e-9}                        # MPa, t/mm^3
CONSOLES = {9720: (40, 8, 8), 69360: (80, 16, 16)}
#: TensorMesh on this V100S (prototypes/warp_audit/tensormesh/results_tensormesh_gpu.json, the full clamping, solver
#: mode "bench": cuDSS LU below 200,000 free dofs): their factorization (t_solver_setup), their solve alone (t_solve,
#: min of 3) and their timed call (time_bench, min of 3: F = M @ 1, the solve, the residual), seconds.
TENSORMESH = {0.1: (0.0169, 0.000251, 0.00100), 0.08: (0.0284, 0.000580, 0.00140), 0.06: (0.0642, 0.000692, 0.00182),
              0.05: (0.0774, 0.000938, 0.00177), 0.04: (0.173, 0.00162, 0.00237), 0.03: (0.544, 0.00344, 0.00433),
              0.025: (0.869, 0.00533, 0.00632)}


def gpu_load() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def timed(fn, repeat: int = 3) -> tuple:
    """``(first_s, best_s, result)``: the first call, then the best of ``repeat``."""
    began = time.perf_counter()
    out = jax.block_until_ready(fn())
    first = time.perf_counter() - began
    best = np.inf
    for _ in range(repeat):
        began = time.perf_counter()
        out = jax.block_until_ready(fn())
        best = min(best, time.perf_counter() - began)
    return first, best, out


def console(free: int):
    nx, ny, nz = CONSOLES[free]
    setup = dj.model.Setup(box(nx, ny, nz, 1000.0, 200.0, 200.0))
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.gravity("weight", z=-9810.0)
    structure = setup.build()
    assert structure.dofmap.n_free == free
    return structure


def hollow(h: float):
    name = f"hollow_cube_{h:g}.npz"
    path = ROOT / "bench" / "data" / "hollow_cube" / name
    if not path.exists():
        path = Path(os.environ.get("DYNA_JAX_TM_MESHES", "~/prototypes/warp_audit/tensormesh/"
                                   "meshes")).expanduser() / name
    data = np.load(path)
    mesh = dj.model.Mesh(data["points"], {"tet4": data["tets"].astype(np.int64)},
                         node_sets={"wall": np.flatnonzero(data["boundary_mask_full"])})
    setup = dj.model.Setup(mesh)
    setup.material("solid", E=1.0, nu=0.3, rho=1.0)
    setup.gravity("body", x=1.0, y=1.0, z=1.0)
    setup.displacement("wall", nodes="wall", x=0.0, y=0.0, z=0.0)
    return setup.build(), 3 * len(data["points"])


def record(rows: list, **row) -> None:
    row = {"date": time.strftime("%Y-%m-%dT%H:%M"), "load": os.getloadavg()[0], **row}
    if row.get("device") == "gpu":
        row["gpu_load"] = gpu_load()
    print(json.dumps(row), flush=True)
    rows.append(row)


def merge(rows: list) -> None:
    old = json.loads(OUT.read_text()) if OUT.exists() else []
    keys = {(r["part"], r["model"], r["device"], r["solver"]) for r in rows}
    OUT.write_text(json.dumps([r for r in old if (r["part"], r["model"], r["device"], r["solver"]) not in keys] + rows,
                              indent=1))


def static_runs(rows, part, model, structure, device, solvers, reference=None):
    """``static_analysis`` end to end by each solver; the deviation of the displacement from ``reference``."""
    out = {}
    for solver, settings in solvers.items():
        STORE.clear()
        try:
            first, best, result = timed(lambda: dj.analysis.static_analysis(structure, **settings))
        except Exception as error:                     # Jacobi's CG can fail (its iteration limit): say so
            message = next((line for line in str(error).splitlines() if "static_analysis:" in line), str(error))
            record(rows, part=part, model=model, device=device, solver=f"static_analysis {solver}",
                   free_dofs=int(structure.dofmap.n_free), status="failed", error=message.strip()[:300])
            continue
        u = np.asarray(result.displacement)
        out[solver] = u
        gap = None if reference is None else float(np.abs(u - reference).max() / np.abs(reference).max())
        record(rows, part=part, model=model, device=device, solver=f"static_analysis {solver}",
               free_dofs=int(structure.dofmap.n_free), first_s=first, best_s=best,
               iterations=int(np.asarray(result.iterations)), gap=gap)
    return out


def factor_and_solve(rows, part, model, K, b, device, extra=None):
    """On the GPU: the factorization of K by cuDSS (the first of its pattern, then its ordering kept) and one solve."""
    factor = jax.jit(lambda K: dj.linalg.factorize(K, "cudss").handle)
    solve = jax.jit(lambda K, handle, b: Factorization(K, handle, "cudss").solve(b))
    STORE.clear()
    first, best, handle = timed(lambda: factor(K))
    solve_first, solve_best, x = timed(lambda: solve(K, handle, b))
    Ks = K.to_scipy()
    residual = float(np.linalg.norm(Ks @ np.asarray(x) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))
    fac = STORE.get(int(handle))
    record(rows, part=part, model=model, device=device, solver="cudss factorize + solve", free_dofs=int(K.n),
           nnz=int(K.nnz), factorize_first_s=first, factorize_best_s=best, solve_first_s=solve_first,
           solve_best_s=solve_best, residual=residual, factor_nnz=int(fac.factor_nnz),
           device_MB=fac.device_nbytes / 1e6, type=("spd", "symmetric", "general")[[3, 1, 0].index(fac.mtype)],
           **(extra or {}))
    STORE.clear()


def consoles(device: str, rows: list) -> None:
    for free in CONSOLES:
        structure = console(free)
        model = f"console {free}"
        if device == "cpu":
            static_runs(rows, "consoles", model, structure, device, {"factorization (superlu)": {
                "preconditioner": "factorization"}})
            continue
        reference = None
        with jax.default_device(jax.devices("cpu")[0]):          # the reference: SuperLU on the CPU, untimed
            reference = np.asarray(dj.analysis.static_analysis(structure, preconditioner="factorization").displacement)
        static_runs(rows, "consoles", model, structure, device,
                    {"factorization (cudss)": {"preconditioner": "factorization"},
                     "jacobi": {"preconditioner": "jacobi"}, "multigrid": {"preconditioner": "multigrid"}}, reference)
        K, b = structure.stiffness(), structure.load()
        factor_and_solve(rows, "consoles", model, K, b, device)
        jax.clear_caches()


def hollows(device: str, rows: list, hs) -> None:
    for h in hs:
        structure, dofs = hollow(h)
        model = f"hollow cube h = {h:g}"
        tm = TENSORMESH.get(h)
        extra = {"dofs_all": dofs} if tm is None else {"dofs_all": dofs, "tensormesh_factorize_s": tm[0],
                                                        "tensormesh_solve_s": tm[1], "tensormesh_timed_call_s": tm[2]}
        factor_and_solve(rows, "hollow", model, structure.stiffness(), structure.load(), device, extra)
        static_runs(rows, "hollow", model, structure, device,
                    {"factorization (cudss)": {"preconditioner": "factorization"},
                     "jacobi": {"preconditioner": "jacobi"}, "multigrid": {"preconditioner": "multigrid"}})
        jax.clear_caches()


def transient(device: str, rows: list) -> None:
    import scipy.sparse.linalg as spla

    for free in CONSOLES:
        structure = console(free)
        K, M = structure.stiffness().to_scipy(), structure.mass().to_scipy()
        # the critical step of central differences, 2 / omega_max (consistent mass, by ARPACK)
        critical = 2.0 / float(np.sqrt(spla.eigsh(K, k=1, M=M, which="LM", return_eigenvectors=False, tol=1e-3)[0]))
        for factor in (1, 10, 1000):
            dt = factor * critical
            path = {"time": jnp.linspace(0.0, 50 * dt, 51)}
            for solver, settings in (("factorization (cudss)", {"preconditioner": "factorization"}),
                                     ("jacobi", {"preconditioner": "jacobi"}),
                                     ("multigrid", {"preconditioner": "multigrid"})):
                STORE.clear()
                s = dj.analysis.transient_settings(**settings)
                first, best, result = timed(lambda: dj.analysis.transient_analysis(structure, None, path, settings=s))
                record(rows, part="transient", model=f"console {free}, 50 steps of {factor} critical steps",
                       device=device, solver=solver, free_dofs=free, dt=dt, first_s=first, best_s=best,
                       per_step_ms=1e3 * best / 50, iterations=int(np.asarray(result.iterations).sum()),
                       tip=float(np.asarray(result.displacement)[-1, :, 2].min()))
            jax.clear_caches()


def main():
    part, device = sys.argv[1], sys.argv[2]
    rows: list = []
    target = jax.devices(device)[0]
    with jax.default_device(target):
        if part == "consoles":
            consoles(device, rows)
        elif part == "hollow":
            hollows(device, rows, [float(a) for a in sys.argv[3:]] or [0.1, 0.06, 0.04, 0.03, 0.025])
        elif part == "transient":
            transient(device, rows)
        else:
            raise SystemExit(f"unknown part {part!r}: consoles, hollow or transient")
    merge(rows)


if __name__ == "__main__":
    main()
