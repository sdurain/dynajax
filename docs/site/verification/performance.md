# Performance: measured computing times

Every figure on this page was measured, and each table says when, how and with what. None is an estimate. The
figures come from the performance harness of the repository (`bench/suite.py`, its campaigns in
`bench/results/suite/`), from the scripts of `bench/`, and from measurements made during development, quoted with
their date. One script of this site measures again at each build, on the machine that builds it.

## Machine and conditions

Unless a table says otherwise, the figures were measured on one workstation: two Intel Xeon Gold 5215 at 2.50 GHz
(2 sockets of 10 cores, 2 threads per core), 1 TB of memory, one NVIDIA Tesla V100S-PCIE-32GB; JAX and jaxlib 0.11.2,
float64 everywhere. The workstation was **shared** with other jobs: the harness notes the load of each measure
(between 17 and 70 in these campaigns), measures the CPU on one socket of 10 cores (the less busy one) and, unless
stated, with one OpenBLAS thread. **Warm** is a call after the compilation (the median or the best of the repeats);
**first** is the first call of a process, which traces and compiles its programs.

## Measured at each build

{doc}`/verification/checks/plot_04_compile_and_run_times` times the assembly, a static analysis and a modal
analysis of a hex8 beam at four sizes, first call and best warm call, and prints the date, the CPU, the load of the
machine, the version of JAX and the devices with its table. Its figures are those of the machine that built this
site, on its CPU, at the time of the build: they vary from one build to the next with that machine and its load,
and they are not comparable with the tables below.

## Assembly, solve and analyses against the size

The harness on the hex8 beam `box(4n, n, n)` of the benchmarks, median of the warm calls. CPU: campaign
`2026-12-02_b6935ba` (2026-12-02, socket 1, PARDISO the default direct solver of the CPU); GPU: campaign
`2026-12-01_5199c90` (2026-12-01, the V100S). `static` is a static analysis with its gradient; `modal` 10 modes;
`transient_implicit` 50 steps of generalized-alpha; `transient_explicit` the central differences of the case.

| Case | 1 200 dofs | 7 776 | 24 336 | 55 488 | 105 840 |
|---|---|---|---|---|---|
| `assembly` K and M, CPU | 2.9 ms | 12.6 ms | 46 ms | 106 ms | 243 ms |
| `assembly` K and M, GPU | 0.35 ms | 0.82 ms | 1.5 ms | 3.1 ms | 5.4 ms |
| `static`, CPU (`"auto"`: PARDISO) | 33 ms | 166 ms | 458 ms | 1.20 s | |
| `static`, CPU, Jacobi / multigrid | 71 / 92 ms | 0.81 / 0.69 s | 3.5 / 2.1 s | 9.3 / 4.3 s | |
| `static`, GPU (`"auto"`: Jacobi) | 13 ms | 33 ms | 63 ms | 117 ms | 225 ms |
| `modal`, CPU (ARPACK and PARDISO) | 74 ms | 0.53 s | 1.65 s | 4.37 s | |
| `modal`, GPU (Lanczos through the host) | 62 ms | 0.76 s | 6.4 s | 32.6 s | |
| `transient_implicit`, CPU (`"auto"`) | 0.17 s | 1.04 s | 2.79 s | | |
| `transient_implicit`, GPU, `"auto"` / `"factorization"` | 0.20 / 0.042 s | 0.49 / 0.10 s | 1.01 / 0.19 s | | |
| `transient_explicit`, CPU / GPU | 79 / 72 ms | 0.52 s / 106 ms | 1.35 s / 139 ms | — / 222 ms | |

The first calls of the same campaigns (tracing and compilation included): `static` 1.6 to 3.3 s on the CPU, 2.1 to
2.8 s on the GPU; `transient_implicit` 2.6 to 5.6 s on the CPU, 5.4 to 6.1 s on the GPU. The peaks of host memory of
these processes: 0.7 to 3.6 GB.

Over these sizes the assembly is 8 to 45 times faster on the GPU than on one CPU socket, and the static analysis by
Jacobi on the GPU 2.5 to 10 times faster than by PARDISO on the CPU. The modal analysis is not faster on the GPU: ARPACK
and the factorization of the shifted matrix run on the host. Since 2026-12-11, `method="lobpcg"` runs it on the card
(below).

## Sparse factorization

The factorization of K alone (`bench/bench_sparse_solvers.py`, 2026-11-28, one socket of 10 cores under a load of 17
to 28):

| Model (free dofs) | SuperLU | SuperLU, symmetric mode | PARDISO, 1 thread | PARDISO, 8 threads |
|---|---|---|---|---|
| hex8 block n = 10 (14 520) | 1.78 s | 1.73 s | 0.54 s | 0.30 s |
| hex8 block n = 15 (46 080) | 22.6 s | 24.7 s | 3.37 s | 1.41 s |
| hex8 block n = 20 (105 840) | 169 s | 170 s | 13.9 s | 4.39 s |
| tet4 hollow cube h = 0.05 (10 350) | 7.50 s | 0.90 s | 0.33 s | 0.25 s |
| tet4 hollow cube h = 0.04 (23 058) | 64.4 s | 4.21 s | 0.78 s | 0.39 s |

On a calm machine SuperLU took 13.7 s and 95 s at 46 080 and 105 840 dofs. End to end, `static_analysis` of the
tet4 cube h = 0.04 took 58.4 s by SuperLU and 1.09 s by PARDISO, the same compliance to 4e-14. PARDISO is the
default of the CPU since 2026-12-02.

On the GPU, NVIDIA's cuDSS against TensorMesh's cuDSS on the same card, on TensorMesh's tet4 hollow cube (2026-11-28):

| dofs (free) | cuDSS: factorization / solve | TensorMesh: factorization / solve | `static_analysis`: cuDSS / Jacobi / multigrid |
|---|---|---|---|
| 14 373 (6 375) | 0.027 s / 0.7 ms | 0.064 s / 0.7 ms | 0.033 / 0.008 / 0.059 s |
| 40 017 (23 058) | 0.080 s / 1.8 ms | 0.17 s / 1.6 ms | 0.089 / 0.020 / 0.35 s |
| 91 050 (60 201) | 0.20 s / 3.3 ms | 0.54 s / 3.4 ms | 0.24 / 0.044 / 0.98 s |
| 141 660 (99 801) | 0.32 s / 4.1 ms | 0.87 s / 5.3 ms | 0.38 / 0.070 / 1.9 s |

On this compact, well-conditioned cube Jacobi is the fastest; on slender structures it stops at its iteration limit.
The algebraic multigrid (2026-11-28 and 29, the V100S free, one CPU socket under load) keeps 16 to 17 iterations of
conjugate gradient on hex8 cantilevers of 9 720 and 69 360 dofs where Jacobi needs 345 and 681; the warm static
analysis of the larger takes 1.58 s by the multigrid on the GPU, 4.13 s on the CPU, 77.5 s by SuperLU on the CPU, and
Jacobi fails at its iteration limit.

**Modes on the GPU by LOBPCG** (2026-12-11, the clamped beam, 10 modes, warm): 0.34, 1.49 and 9.4 s on the V100S at
2 160, 14 520 and 46 080 free dofs, against 1.22, 2.92 and 11.5 s for LOBPCG on the CPU and 0.14, 0.95 and 3.7 s for
ARPACK on the CPU; the gradient of the 10 modes at 46 080 dofs on the GPU 6.9 s by LOBPCG against 13.9 s by Lanczos
through the host.

## JIT compilation and the persistent cache

The first call of an analysis traces, lowers and compiles its programs, and every new process pays it again. JAX can
keep the compiled programs on disk; DynaJAX does not turn this on for you. Two variables, set before JAX is imported,
do:

```bash
export JAX_COMPILATION_CACHE_DIR=~/.cache/dyna_jax/jax-compilation-cache
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
```

The first call of a fresh process without the cache, then with a warm cache (2026-11-28, the beam `box(16, 4, 4)`,
1 200 free dofs, load 30, best of two processes):

| Analysis | CPU (one socket) | GPU (V100S) |
|---|---|---|
| `static_analysis`, value and gradient | 2.78 → 1.47 s | 3.21 → 1.84 s |
| `transient_analysis`, generalized-alpha, 50 steps | 3.61 → 2.31 s | 8.20 → 3.30 s |
| `transient_analysis`, central differences, 200 (CPU) or 1000 (GPU) steps | 3.12 → 1.91 s | 6.19 → 2.19 s |
| `modal_analysis`, 10 modes | 0.72 → 0.30 s | 0.86 → 0.29 s |
| `doe.run`, 64 points by batches of 16 | 5.02 → 3.76 s | 4.58 → 1.84 s |
| `jax.grad` through 1000 explicit steps | 12.3 → 9.5 s | 10.7 → 7.7 s |

Only XLA's compilation is cached, not the tracing in Python: 1.0 to 1.8 s of a warm first call of 1.5 to 3.3 s is
tracing. `jax.export`, which would keep the tracing too, refuses these programs (their host callbacks). The folder
grows with each new program (184 MB for the 21 277 programs of the quick test suite); delete it now and then.

## The explicit step

Central differences, ms per step of `transient_analysis` as a user calls it, against the same leapfrog written by
hand in JAX (harness case `explicit_hand`, 2026-11-29, CPU socket 0 and the V100S). "Before" and "now" are the library
before and after an optimization of the explicit step; the ratio is to the loop by hand:

| free dofs | GPU before → now | ratio to the hand loop | CPU before → now | ratio to the hand loop |
|---|---|---|---|---|
| 1 200 | 0.395 → 0.088 | 17.3 → 3.9 | 2.90 → 1.23 | 11.2 → 4.7 |
| 7 776 | 0.504 → 0.148 | 7.1 → 2.1 | 11.4 → 8.14 | 5.7 → 4.1 |
| 55 488 | 1.26 → 0.859 | 2.1 → 1.43 | 58.1 → 42.6 | 8.7 → 6.2 |
| 180 000 | 3.31 → 2.76 | 1.6 → 1.35 | 152 → 104 | 5.9 → 4.0 |
| 418 176 | 7.18 → 6.43 | 1.47 → 1.32 | — | — |

The cell matrices of the linear laws (2026-11-29, the next optimization) took the internal force of a step
of the beam of 55 488 dofs from 0.735 to 0.105 ms on the GPU and from 37.6 to 7.64 ms on the CPU, and its whole
explicit analysis from 7.99 to 2.32 s on the CPU (200 steps) and from 0.854 to 0.223 s on the GPU (1000 steps). A
batch of 1024 cases of 1 200 dofs on the GPU advances 1.87e5 case-steps per second, against 2.84e5 for the loop by
hand (first campaign of the harness, 2026-11-28).

## Larger computations

**Topology optimization against TensorMesh and JAX-FEM** (2026-11-30, `bench/bench_topology.py`; a 2D cantilever of
60 x 30 quad4, SIMP, 51 iterations of MMA, the sensitivity by `jax.grad` through `static_analysis`; CPU 8 cores of
one socket for both codes, the V100S, no other job running):

| 60 x 30 | DynaJAX CPU | DynaJAX GPU (factorization on the host) | DynaJAX GPU (Jacobi) | TensorMesh here, CPU / GPU | TensorMesh published | JAX-FEM published |
|---|---|---|---|---|---|---|
| final compliance | 83.807 | 83.807 | 83.807 | 83.755 / 83.755 | 83.75 | 84.03 |
| per iteration after the first | 69 ms | 30 ms | 80 ms | 81 / 79 ms | 152 ms | 559 ms |
| 51 iterations | 6.5 s | 5.9 s | 8.3 s | 4.9 / 5.1 s | 7.77 s | 28.51 s |

DynaJAX's 51 iterations count the compilation of the first (2.9 s on the CPU, 4.2 s on the GPU); the published
figures of the two other codes were measured on other machines and count other things (a VTK file written every 5
iterations for TensorMesh, the setup and compilation for JAX-FEM).

**The reduced pin-disc with frictional contact**, the friction bench of the author's PhD thesis (2026-11-30;
1 379 reduced dofs, 441 contact pairs, a step of 1 µs; the machine shared, load 25 to 55), ms per step:

| | growth, kept tangent | growth, exact Newton | nonlinear, kept tangent | nonlinear, exact Newton |
|---|---|---|---|---|
| CPU, one core | 31.3 | 539 | 49.0 | 677 |
| CPU, 40 threads | 11.5 | 86.8 | 14.7 | 237 |
| GPU V100S | 0.90 | 9.1 | 1.15 | 13.8 |

The thesis code of the same bench takes 82.6 ms per step on 4 threads.

## Memory

* A SuperLU factorization of 46 080 dofs takes 0.8 GB (2026-10-16); PARDISO's peak is 0.33 to 0.41 times SuperLU's
  (2026-11-29).
* `linalg.STORE` keeps at most 64 factorizations and 16 GiB of host memory: a harmonic analysis of 30 720 dofs reaches
  it after 20 frequencies (33.7 GB for the process, 2026-12-02).
* The cell matrices (2026-11-29) take 4.6 kB per hex8 cell, 28.8 kB per hex20 and 1.2 kB per tet4; under `jax.vmap` over
  a value that enters K each case has its own (16 cases of the beam of 55 488 dofs: 1.2 GB more on the GPU).
* The GPU memory stays in JAX's pool until the process ends (measured on 2026-12-03: 2 364 MiB still held after deleting
  an array of 2 GiB). On a shared card set `XLA_PYTHON_CLIENT_PREALLOCATE=false`; `XLA_PYTHON_CLIENT_ALLOCATOR=platform`
  gives each array back when it is deleted, each step slower (1.08 to 1.23 times measured).
* The verification suite run on 2026-12-15 peaked at about 20 GiB of resident memory (20 777 392 kB by GNU time), for
  its pin-disc case ({doc}`/verification/verification`).

## How to measure

From the root of a clone; on a shared machine, take the bench lock so that one bench runs at a time:

```bash
flock ~/.cache/dyna_jax/perf.lock tools/perf.sh --quick                # the main paths, compared with main
tools/perf.sh --full --devices cpu,gpu --cases static,modal --sizes 4,8
python bench/suite.py --list                                           # the cases, variants and sizes
python bench/suite.py --devices cpu --cases static,modal --sizes 4,8 --repeats 3
python bench/compare.py bench/results/suite/<before>.json bench/results/suite/<after>.json
```

`bench/suite.py` runs one subprocess per measure (case, variant, size, device), picks the less busy socket, notes the
load and `nvidia-smi`, and writes a campaign `bench/results/suite/<date>_<commit>[-quick].json` with the first call,
the warm calls, the iterations, the memory peaks and a control value. `bench/compare.py` calls a branch **slower**
when its best warm call exceeds 1.25 times that of main and by 0.05 s, after measuring it again once. The other
scripts of `bench/` (sparse solvers, cuDSS, contact solves, explicit ablations, batches, host callbacks, topology,
the pin-disc) each print their own table.

## Caveats

* **A shared machine.** The load of other jobs changes CPU times (SuperLU above: 22.6 s under load against
  13.7 s on a calm machine for the same factorization). Compare figures of the same campaign, or two campaigns by
  `bench/compare.py`, never two figures of different dates.
* **The first call compiles.** A static analysis of 1 200 dofs took 1.6 s at its first call and 33 ms warm (CPU,
  2026-12-02). Time the warm calls for the cost of a computation, the first call for the cost of a new process, and
  use the persistent cache in short scripts.
* **Threads.** Most CPU figures use one socket and often one BLAS thread; PARDISO, SciPy and XLA scale differently
  with threads. Each table says its setting.
* **Dated figures.** The library got faster during development (PARDISO the default on 2026-12-02, the cell matrices on
  2026-11-29, the host callbacks on 2026-11-30): a figure holds for its date and its commit.
