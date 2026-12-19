"""Sparse direct solvers on stiffness matrices: factorization time, solve time, accuracy, memory.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c <one socket> python bench/bench_sparse_solvers.py [model ...]
        [--only name,name]

A model is ``<n>`` (the hex8 block of 4n x n x n cells clamped at x = 0, steel) or ``hollow<h>`` (the tet4 hollow cube
of TensorMesh's elasticity benchmark, gmsh size h, every boundary node clamped, E = 1, nu = 0.3: its meshes
``hollow_cube_<h>.npz`` are read from ``$DYNA_JAX_TM_MESHES``, else ``bench/data/hollow_cube``; a model whose mesh is
not found is skipped). Default: 10 15 20 hollow0.05 hollow0.04.

Candidates, each run only if installed:
  superlu-mmd    SciPy SuperLU, MMD_AT_PLUS_A, partial pivoting (dyna_jax's SuperLU)   BSD-3
  superlu-colamd SciPy SuperLU, COLAMD ordering (SciPy's default)                     BSD-3
  superlu-spd    SciPy SuperLU, MMD_AT_PLUS_A, SymmetricMode, diagonal pivots          BSD-3
                 (the options for a symmetric positive definite matrix: task P2)
  pardiso-1      dyna_jax.linalg.Pardiso(threads=1): MKL PARDISO, mtype chosen by the  Intel Simplified Software
  pardiso-8      backend (-2 for these symmetric matrices), its singularity check      License (proprietary)
  cholmod        CHOLMOD through scikit-sparse                                         GPL modules: reference only
  cudss-spd      NVIDIA cuDSS on the GPU, Cholesky (dyna_jax's backend "cudss")        NVIDIA cuDSS licence
  cudss-symmetric  the same, the symmetric indefinite factorization (LDL^T)            (optional)
  cudss-general  the same, LU (the type of an unsymmetric matrix)

The cuDSS candidates run on the GPU through dyna_jax's private binding (`dyna_jax.linalg._cudss`, the values copied
to the card first, untimed): their "factor" is the first factorization of the pattern (its reordering included),
"refactor_s" a factorization of the same pattern after it (for SPD the ordering kept, as the backend does), "solve" the
second solve (b from the host and x back, as the solves of the host), the card synchronized; "device_MB" the memory
of the factors on the card (cuDSS's estimate of its permanent memory, plus the values). Skipped without cuDSS or
without a GPU.

Each factorization is timed after a warm-up of the candidate on the smallest model (MKL is loaded and its threads
started there), the best of 3 when one takes less than 10 s, else once (``repeats`` in the results). Results go to
bench/results/sparse_solvers.json, with the CPUs the process may use and the load of the machine; with ``--only``,
only the candidates named run, and their records (same model, size and solver) replace the old ones in the JSON, the
others kept.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")                    # a CPU benchmark: the GPU is installed too
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # never take 75 % of the shared GPU

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

import dyna_jax as dj

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "meshes"))   # box: test mesher, outside the library
from box import box  # noqa: E402

OUT = Path(__file__).parent / "results" / "sparse_solvers.json"
MESHES = Path(os.environ.get("DYNA_JAX_TM_MESHES", Path(__file__).parent / "data" / "hollow_cube"))


def block(n: int):
    setup = dj.model.Setup(box(4 * n, n, n, 4.0, 1.0, 1.0))
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    return setup.build().stiffness().to_scipy()


def hollow_cube(h: float):
    """The stiffness of TensorMesh's tet4 hollow cube (the Setup of the audit's bench_tm_case.py), or None."""
    path = MESHES / f"hollow_cube_{h:g}.npz"
    if not path.exists():
        return None
    data = np.load(path)
    mesh = dj.model.Mesh(data["points"], {"tet4": data["tets"].astype(np.int64)},
                         node_sets={"wall": np.flatnonzero(data["boundary_mask_full"])})
    setup = dj.model.Setup(mesh)
    setup.material("solid", E=1.0, nu=0.3, rho=1.0)
    setup.displacement("wall", nodes="wall", x=0.0, y=0.0, z=0.0)
    return setup.build().stiffness().to_scipy()


def superlu(**options):
    def run(A):
        lu = spla.splu(A, **options)
        return lu.solve, {"factor_nnz": int(lu.L.nnz + lu.U.nnz)}
    return run


def pardiso(threads):
    def run(A):
        factorization = dj.linalg.Pardiso(threads=threads).factorize(A)
        return factorization.solve, {"mtype": factorization.mtype, "factor_nnz": factorization._factor_nnz,
                                     "perturbed": factorization.perturbed, "nbytes": factorization.nbytes,
                                     "threads": threads}
    if "pardiso" not in dj.linalg.backend_names():
        def missing(A):
            raise ImportError("Intel MKL not found")
        return missing
    return run


def cholmod(A):
    from sksparse.cholmod import cholesky
    factor = cholesky(A)
    return factor, {}


def cudss(kind):
    def run(A):
        import ctypes

        from dyna_jax.linalg import _cudss
        if _cudss.find_library() is None:
            raise ImportError("cuDSS")
        try:
            lib = _cudss._library()
        except _cudss.CuDSSError as error:
            raise ImportError(str(error)) from None
        mtype = {"spd": _cudss.CUDSS_MTYPE_SPD, "symmetric": _cudss.CUDSS_MTYPE_SYMMETRIC,
                 "general": _cudss.CUDSS_MTYPE_GENERAL}[kind]
        stream = ctypes.c_void_p(0)
        A = A.tocsc()
        A.sort_indices()
        pattern = _cudss._DevicePattern(dj.linalg.sparse._CSCStructure(A.shape[0], A.indptr, A.indices))
        values = lib.malloc(8 * A.nnz)
        lib.copy(values, A.data.ctypes.data, 8 * A.nnz, _cudss._H2D)

        def factorize():
            f = _cudss.CuDSSFactorization(pattern, mtype, stream)
            estimates = f.factor(values.value, stream)
            f.device_nbytes = int(estimates[0]) + 8 * A.nnz      # as the backend: its permanent memory, the values
            if f.numeric(stream) != 0:
                raise RuntimeError(f"cuDSS {kind}: the factorization failed")
            lib.synchronize(stream)
            return f

        began = time.perf_counter()
        factors = factorize()
        factor_s = time.perf_counter() - began
        began = time.perf_counter()
        factorize().release()
        # factor_s replaces the time of the call (the copy of the values to the card left out); cleanup frees the card
        return factors.solve, {"factor_s": factor_s, "refactor_s": time.perf_counter() - began,
                               "factor_nnz": factors.factor_nnz, "device_MB": factors.device_nbytes / 1e6,
                               "cleanup": lambda: (factors.release(), lib.free(values))}
    return run


CANDIDATES = {"superlu-mmd": superlu(permc_spec="MMD_AT_PLUS_A"), "superlu-colamd": superlu(permc_spec="COLAMD"),
              "superlu-spd": superlu(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                     options=dict(SymmetricMode=True)),
              "pardiso-1": pardiso(1), "pardiso-8": pardiso(8), "cholmod": cholmod,
              "cudss-spd": cudss("spd"), "cudss-symmetric": cudss("symmetric"), "cudss-general": cudss("general")}


def _released(info: dict) -> dict:
    """``info`` without its ``cleanup`` (cuDSS: the factors and values on the card), called."""
    info.pop("cleanup", lambda: None)()
    return info


def model(arg: str):
    if arg.startswith("hollow"):
        return arg, float(arg[len("hollow"):]), hollow_cube(float(arg[len("hollow"):]))
    return "block", int(arg), block(int(arg))


def main():
    args = sys.argv[1:]
    only = None
    if "--only" in args:
        i = args.index("--only")
        only, args = set(args[i + 1].split(",")), args[:i] + args[i + 2:]
    args = args or ["10", "15", "20", "hollow0.05", "hollow0.04"]
    OUT.parent.mkdir(exist_ok=True)
    machine = {"cpus": sorted(os.sched_getaffinity(0)), "load": os.getloadavg()[0]}
    warm = block(3)
    available = {}
    for name, factory in CANDIDATES.items():
        if only is not None and name not in only:
            continue
        try:
            _released(factory(warm)[1])
            available[name] = factory
        except ImportError:
            print(f"  {name:>15}: not installed")
    results = json.loads(OUT.read_text()) if only is not None and OUT.exists() else []
    for arg in args:
        kind, size, A = model(arg)
        if A is None:
            print(f"\n{arg}: mesh not found in {MESHES}")
            continue
        b = np.random.default_rng(0).standard_normal(A.shape[0])
        print(f"\n{arg}: {A.shape[0]} dofs, nnz {A.nnz}", flush=True)
        for name, factory in available.items():
            times, info = [], {}
            while len(times) < (3 if not times or times[0] < 10.0 else 1):
                if times:
                    _released(info)
                start = time.perf_counter()
                solve, info = factory(A)
                times.append(info.pop("factor_s", None) or time.perf_counter() - start)
            if name.startswith("cudss"):
                solve(b)                                            # the first solve: its kernels loaded
            start = time.perf_counter()
            x = solve(b)
            t_solve = time.perf_counter() - start
            info = _released(info)
            residual = float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))
            results = [r for r in results if (r.get("model"), r["n"], r["solver"]) != (kind, size, name)]
            results.append({"model": kind, "n": size, "dofs": A.shape[0], "nnz": int(A.nnz), "solver": name,
                            "factor_s": min(times), "repeats": len(times), "solve_s": t_solve,
                            "residual": residual, **info, **machine})
            print(f"  {name:>15}: factor {min(times):8.2f} s ({len(times)}x)  solve {t_solve:7.3f} s  "
                  f"residual {residual:.1e}  {info}", flush=True)
            OUT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
