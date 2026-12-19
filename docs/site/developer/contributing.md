# Contributing

Issues and pull requests are welcome. Every commit of a pull request is signed off (`git commit -s`, the
[Developer Certificate of Origin](https://developercertificate.org/)): see `CONTRIBUTING.md` at the root of the
repository. The rules below are those of every change; `tools/check.sh` and the review enforce them.

## A change, its branch and its gates

* One change per branch, rebased on `main` before its review; the commits say what changed, the choices made and why.
* `tools/check.sh` green on the final tree: pyflakes, the API audit, the import contracts (`.importlinter`)
  and the tests on the CPU (`--gpu` on the GPU; `--full` adds the slow tests on real data when
  they are available).

## What every change carries

* **Its reasons**, in the description of the pull request: the context, the choice made, what it changes, how it was
  validated and what is left for later.
* **One public entry per operation**: a variant is a keyword of the existing entry, never a parallel function or an
  alias. A change of the public API says so in the description.
* **Its tests** (with tolerances and measured figures) and its pages of this site (user guide, theory, an example
  when it is a new capability).
* **The saved formats** (the setup schema `dyna_jax-setup/N`, the scene schema, the folders of `doe.run`): there is
  no backward compatibility before the first release; a format that changes updates all its callers in the same
  change.

## Review list

Besides the bugs, a review checks: a public result passes `jax.jit`, `jax.vmap`, `jax.eval_shape` and `repr`; no
duplicated helper; every numerical test states its tolerance and measured figure; a public function has a short
numpydoc docstring and annotated arguments; no `print` in `dyna_jax/`, messages by `logging`; lines of 120 columns at
most.

## Licences

DynaJAX is under the Apache License 2.0. Dependencies are MIT, BSD or Apache; LGPL only as an option; never GPL. An
optional dependency is an extra of `pyproject.toml` (`readers`, `view`, `pardiso`, `docs`...), imported inside the
functions that use it: `import dyna_jax` loads none of them. `tools/licenses.py` reads the licences of the installed
distributions. Code of another project is never copied; a port says where it comes from and under which licence.

## How the author works

The author develops DynaJAX with the help of AI coding agents. Their changes follow the rules of this page and pass
the same gates as any other contribution.
