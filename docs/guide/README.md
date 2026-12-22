# The guide

One page per subject, for what the docstrings leave out.
A docstring is short and made for the cursor on an argument; its `Notes` section ends with one line that points here
when the full text is longer. The pages hold the text that the docstrings had, function by function: the details, the
reasons, the cases and the measures.

| Page | Functions |
|---|---|
| [setup.md](setup.md) | the methods of `Setup`: `material`, `assign`, `elements`, `displacement`, `force`, `pressure`, `spin`, `rigid`, `contact`, `initial_velocity`, `damping`, `constraint`, `connection`, `bond`, `frame`, `build`, `to_mapping`, `from_deck` |
| [static-analysis.md](static-analysis.md) | `static_analysis` |
| [transient-analysis.md](transient-analysis.md) | `transient_analysis`, `transient_settings` |
| [spectral-analyses.md](spectral-analyses.md) | `modal_analysis`, `modal_settings`, `harmonic_analysis`, `harmonic_settings`, `linearize` |
| [model.md](model.md) | `Structure` (`with_nodes`, `stiffness`, `mass`, `load`, `strain_energy`, `contact_state`, `stress_state`, `gyroscopic`), `Mesh` (`from_deck`, `boundary`, `with_degree`) |
| [viewer.md](viewer.md) | `view.scene`, `view.figure`, `view.shot`, `view.show`, `view.film` |
| [exchange.md](exchange.md) | `read_deck`, `write_deck`, `write_scene` |
| [doe.md](doe.md) | `doe.run`, `doe.lhs` |
| [reduction.md](reduction.md) | `reduce`, `static_basis`, `concatenate_basis`, `ReducedModel.rows` |
| [elements.md](elements.md) | the functions of one cell, in the modules of `elements`: `solid`, `shell`, `beam`, `discrete`, `materials`, `contact`, `surface` |
| [numerics.md](numerics.md) | `linalg.factorize`, `Pardiso`, `SuperLU`, `reference_element`, the schemes and the solver protocol of `integrators`, `log` |
| [short-docstrings.md](short-docstrings.md) | the former text of 15 short docstrings that lost a detail: `Mesh.with_sets`, `ProductTree` (`from_deck`, `without`, `cells`), `linalg` (`get_backend`, `register_backend`, `SparsePattern.from_coordinates`), `DofMap` (`build`, `dimension`), `Assembler.build`, `integrators` (`init`, `prepare`), `read_scene`, `Structure.contact_pairs` |

A page title `## name` gives the anchor that the docstrings link: `docs/guide/setup.md#setupcontact`.
