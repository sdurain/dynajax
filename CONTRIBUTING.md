# Contributing to DynaJAX

Thank you for your interest. Issues and pull requests are welcome.

## Developer Certificate of Origin

Every commit of a pull request is signed off (`git commit -s`), which certifies the
[Developer Certificate of Origin 1.1](https://developercertificate.org/): you wrote the change, or have the right to
submit it under the license of the project (Apache-2.0, see `LICENSE`). A pull request whose commits are not signed
off is not merged.

## Before a pull request

- `tools/check.sh` passes: pyflakes, the API audit, the import contracts (`.importlinter`) and the tests on the CPU.
- A numerical test states its tolerance and its measured figure in its docstring; a test of more than a few seconds
  is marked `@pytest.mark.slow`.
- A public function has a short numpydoc docstring and annotated arguments; one public entry per operation, a variant
  is a keyword of that entry (`docs/architecture.md`).
- Example notebooks (`examples/`) are saved without outputs, their code within 88 columns, and read their mesh from a
  gmsh file of `examples/geom_basic/` or `examples/geom_usecase/`.
