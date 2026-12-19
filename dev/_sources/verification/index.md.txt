# Verification, validation and benchmarks

How far can the results of DynaJAX be trusted, and how fast are they computed? This section answers with what has
been measured, where, when, and by which command, and says as plainly what has not been measured.

```{toctree}
:maxdepth: 1

verification
gradients
validation
performance
checks/index
```

## Three questions, kept apart

The vocabulary is that of the verification and validation literature {footcite}`roache1998,oberkampf2010,asme2006vv10`:

**Verification**: *does the code solve its equations right?* The answer compares DynaJAX with something known
exactly or independently: a closed form (Lamé, Hertz, Timoshenko, Euler-Bernoulli), a published numerical benchmark
(NAFEMS), another code fed the same model (ANSYS, SciPy, Abaqus, and hytwin_solver, the author's earlier PyTorch
finite-element solver), a property that
the discretization must have (a patch test, an order of convergence in space and in time), or, for the derivatives,
finite differences and exact identities. It says nothing about whether the equations describe the structure.
{doc}`verification` and {doc}`gradients`.

**Validation**: *do the equations represent the real structure?* The answer compares a model with measurements of a
physical test. **No such comparison exists in the repository today**: every comparison it holds is with another
computation, even when that computation is a reference model of a real bench. {doc}`validation` lists the
experimental datasets the slow tests can read and what has, and has not, been done with them.

**Performance**: *how long does it take, and how much memory?* Only measured figures, each with its date, its
machine, its device and its conditions. {doc}`performance`.

## What is verified, how, and where

| What | How | Where | Run by |
|---|---|---|---|
| Solid, planar and shell elements | NAFEMS LE1, LE2, LE3, LE5, LE6, LE10; FV12, FV13, FV15, FV16, FV32, FV41, FV52; a thick plate against its exact 3D frequencies | `verification/cases_nafems.py`, `verification/cases_shells.py` | `python -m verification`; `tools/check.sh` (fast levels), `--full` (slow levels) |
| Transient analysis | NAFEMS 21T, and the exact modal superposition of the same model | `verification/cases_nafems.py` | the same |
| Contact | NAFEMS R0094 benchmark 1 (Hertz, an elastic roller on an elastic block); Hertz, Cattaneo-Mindlin and Lamé in the tests | `verification/cases_nafems.py`, `tests/test_hertz.py`, `tests/test_contact_*.py` | the same; `tools/check.sh` |
| Matrices, loads and modes of real models | the same deck in ANSYS (pin-disc, 357 558 dofs) and in hytwin_solver (bracket, box, bolted specimen) | `verification/cases_cross_code.py`, `tests/test_oracle_hytwin.py` | `python -m verification --kind cross-code` (the pin-disc needs `HYTWIN_PINDISC`) |
| Elements, quadrature, laws, schemes | patch tests, rigid modes, exactness of the rules, closed forms (Lamé, Timoshenko, Euler-Bernoulli), Chung and Hulbert's recurrence | `tests/` (each docstring states its tolerance and its measured figure) | `tools/check.sh` |
| Orders of convergence | $h$-convergence of the planar cells; order 2 in time of both schemes; the spectral radius of generalized-alpha | {doc}`/verification/checks/plot_01_spatial_convergence`, {doc}`/verification/checks/plot_02_temporal_convergence` | each build of this site |
| Derivatives | central finite differences with their step, exact identities of homogeneous responses, forward against reverse mode | `tests/` (236 test functions call a derivative transformation, counted in December 2026); {doc}`/verification/checks/plot_03_gradient_checks` | `tools/check.sh`; each build of this site |
| Computing times | the performance harness and the benchmarks of `bench/` | `bench/results/`, {doc}`performance` | `tools/perf.sh`; {doc}`/verification/checks/plot_04_compile_and_run_times` at each build |

## Reproducing

From the root of a clone, with the environment of {doc}`/getting_started/installation`:

```bash
python -m verification                     # every case: verification/results/verification-cpu.md
python -m verification --tier fast         # the levels that tools/check.sh runs
python -m verification --kind cross-code   # the comparisons with ANSYS, Abaqus, hytwin_solver
JAX_PLATFORMS=cuda,cpu python -m verification   # the same on a GPU
tools/check.sh                             # the test suite, the fast levels included
tools/check.sh --full                      # + the slow tests and levels, and the real data
```

`python -m verification` exits with status 1 when a verified quantity misses its tolerance, and writes a Markdown
and a JSON report: the value, the reference and its source, the gap, the tolerance and the time of each quantity.
The cases on the pin-disc bench of the author's PhD thesis need its ANSYS deck and matrices (`HYTWIN_PINDISC`,
outside the repository) and are skipped with a warning without them. The four scripts of {doc}`/verification/checks/index`, from
{doc}`/verification/checks/plot_01_spatial_convergence` to
{doc}`/verification/checks/plot_04_compile_and_run_times`, run at each build of this site; download them at the
bottom of their pages.

```{footbibliography}
```
