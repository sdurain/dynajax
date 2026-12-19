# Testing

## The gate: `tools/check.sh`

Every change reaches `main` after `tools/check.sh` is green on its final tree. The check runs, on a snapshot of `HEAD`:
the imports, pyflakes, the audit of the public API (`tools/audit_api.py --strict`: one public entry per operation),
the import contracts of `.importlinter` (the layers of {doc}`architecture`), and the test suite with pytest-xdist
(8 processes by default), on the CPU (`JAX_PLATFORMS=cpu`). It leaves a receipt per tree in
`<git-common-dir>/dyna_jax-checks/`.

```bash
tools/check.sh              # the gate (minutes)
tools/check.sh --full       # + the slow tests on real data (paths in ~/.config/dyna_jax/env)
tools/check.sh --gpu --jobs 4   # the tests marked gpu, under the bench lock
tools/check.sh --changed    # only the tests that name what the branch changed: to iterate, never a gate
tools/check.sh --status --full  # exit 0 when HEAD's tree has a green receipt of --full
```

## Markers

* `slow`: real data or large files; run with `--slow` or `DYNA_JAX_SLOW=1` (`tools/check.sh --full`).
* `gpu`: compares the GPU with the CPU (`tests/devices.py`, `gpu_equals_cpu`); run by `tools/check.sh --gpu`.
* `render`: off-screen VTK rendering; skipped with its reason when a render probe in a subprocess fails
  (`tests/conftest.py`).

## The rule of the numerical tests

Every numerical test **states its tolerance and its measured figure in its docstring**: what is compared, against
what reference (a closed form, a benchmark, another code, finite differences), the tolerance and the value measured
when the test was written, with the date and the machine. A tolerance that a change has to widen is a finding, not a
fix. Examples: `tests/test_getting_started.py`, `tests/test_docs_site.py`.

A test of a derivative compares it with central finite differences at a step chosen by a step study (truncation
$O(h^2)$ against round-off $O(\epsilon/h)$, $\epsilon$ the accuracy of the solve), or better with an exact identity
(homogeneity: $\sum_c E_c\,\partial\delta/\partial E_c = -\delta$ for a deflection; $\partial f/\partial\rho =
-f/(2\rho)$ for a uniform density). A public result also passes `jax.jit`, `jax.vmap`, `jax.eval_shape` and `repr`.

## The documentation is tested

* `tests/test_getting_started.py` runs every Python block of `docs/getting-started.md` ({doc}`/getting_started/guide`)
  in order, with its `assert` lines.
* `tests/test_docs_site.py` runs every script of the galleries of this site (first steps, DynaJAX 101, examples) in a
  subprocess from an empty folder, and every ```` ```python ```` block of its Markdown pages; it checks their titles,
  their levels and the 88 columns of their code.
* `tests/test_reference_docs.py` keeps the rules of the docstrings: every public function, method and property
  documented, every parameter named, every public record field and constant described.
* `tools/docs.sh` builds the site with every warning an error: an unknown page, an undefined label or a failing
  example stops it.

## The verification suite

`python -m verification` runs the registry of benchmark cases (NAFEMS and closed forms, cross-code comparisons) and
writes its report ({doc}`/verification/verification`).
