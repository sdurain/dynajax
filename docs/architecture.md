# Architecture of dyna_jax

The one map of the library: what each package does, what it may import, and where its rules live.
The README keeps the user's view (install, examples, validation). In the development repository only: the history of
the public API (`docs/api-audit/`), the reasons of each choice (`docs/decisions/`) and the map of the agents
(`.claude/skills/dyna-jax-development/carte.md`: for each package, its central files, its public entries and its
tests), which this file does not repeat. The dependency rules below are enforced by `.importlinter` (run by
`tools/check.sh`): change the two together.

## Packages and layers

```
dyna_jax.doe            design of experiments: laws, Latin hypercube, run (jit(vmap); in time a    ┐ one layer,
                        model of transient_analysis with observe, the statuses of Diffrax kept),   │ independent
                        Select (on the regions of model._regions, solid and planar; a reduced      │
                        model's fields at the rows of its kept nodes), export/load                 │
dyna_jax.view           the viewer (pyvista, in the notebooks): scene, the scene of a model or     │
   │                    of its results (_scene.py); show, shot (PNG; PDF, SVG, EPS, PGF), film     │
   │                    (GIF), figure (_render.py); Style and the options (_look.py);              │
   │                    the staging, independent of the engine (_staging.py); the automatic        │
   │                    layout (_layout.py); the actors of pyvista (_pyvista.py); the vector       │
   │                    figure of matplotlib (_matplotlib.py)                                      ┘
   │  compose the layers below; nothing imports doe or view
   ▼
dyna_jax.analysis       modal_analysis(K, M, n, C=None, settings=modal_settings(...)) on sparse or dense (reduced)
   │                    matrices (eigenpairs, frequencies, spectrum_scale; with C or symmetric=False the complex
   │                    modes and the left ones); static_analysis(structure, values,
   │                    path), which composes the model (Structure: energies, loads, imposed displacements,
   │                    contact and its hook) with optimistix and lineax, in one increment or along a load path
   │                    (a lax.scan, K and its factorization outside it); Lagrange multipliers by a semi-smooth
   │                    Newton on a bordered system of fixed pattern (factorize, jax.lax.custom_root);
   │                    transient_analysis(structure, values, path, start), generalized-alpha of the
   │                    integrators on the second-order system of a Structure (_transient_system:
   │                    _StructureSystem, the energy balance of the steps _Balanced) through diffeqsolve;
   │                    central differences and the solvers of Diffrax on its first-order form (_explicit:
   │                    the stable step by Irons' bound and Weyl's term of the contact springs, _FirstOrder,
   │                    _Counted, the refusals of the scheme, the WARNING of a contact without damping);
   │                    with contact each implicit step the equilibrium of the statics (static._balanced,
   │                    its affine term, the hook of the contact), Woodbury on the contact dofs; each
   │                    explicit step the forces of the hook, the margin search of large sliding;
   │                    harmonic_analysis(structure, values, path) (harmonic.py): Z(w) = K - w^2 M + i w C
   │                    at each frequency, its complex factorization (linalg) or dense LU, a jax.lax.map
   │                    of the frequencies under jax.checkpoint, the phases of the loads (_phased), the
   │                    dynamic lifting of the imposed displacements by the products without a matrix;
   │                    the analyses of a reduction.ReducedModel, dense in JAX (_reduced.py: the law of the
   │                    pairs at G B q, Woodbury on the rows of the pairs, the equation shifted where K_r is not
   │                    I, the implicit derivative; _ReducedSystem of the protocol, the tangent kept from a step
   │                    to the next); modal_analysis(..., cache=) keeps its modes in a file; the one time
   │                    command is transient_analysis (TR1): a load of its path a function of time
   │                    (_transient_system._Path, hoisted by _hoisted), the functions of observe= read the
   │                    result of the instant (a TransientResult of one instant; a HarmonicResult of one
   │                    frequency in harmonic_analysis), as they read a static result
   ▼
dyna_jax.reduction      static_basis(structure, what, cache=) -> StaticBasis (K^-1 G^T of the
   │                    contacts named, K^-1 F of the loads, the constraint modes of a support
   │                    driven by a force: one factorization of K on the host); concatenate_basis
   │                    (blocks, orthonormal=K | M | None), the Gram matrix by blocks of columns,
   │                    eigh, the dependent directions dropped; reduce(basis, K or f) the
   │                    projections, reduce(basis, structure, keep=) -> ReducedModel (reduced.py:
   │                    K_r, M_r, C_r, G B, B^T F, the couplings of the liftings, the rows of B at
   │                    the kept nodes); _cache.py: the files of cache= (the key of the bytes of
   │                    the inputs and of the code, an npz written by renaming)
   ▼
dyna_jax.integrators    the protocol of second-order systems (_system: SecondOrderSystem,         ┐ one layer,
                        SecondOrderState, StepSolution, TERM; _MatrixSystem private) and the       │
                        structural schemes as Diffrax solvers (_schemes: GeneralizedAlpha,         │
                        CentralDifference, PathSteps), public since T09.4 for a system of the      │
                        user; a structure is seen only through the protocol (no import of model)   │
dyna_jax.model          Mesh (host container: node, element and facet sets; with_degree), the      │
   │                    ProductTree (assembly ▸ parts, part_index), Setup (the declarations of a   │
   │                    model, one call per line, on the regions of _regions.py: one rule for the  │
   │                    library; elements says what cells compute, solids by default in 3D,        │
   │                    assign gives a material where the tree does not), Structure                │
   │                    (setup.build(): blocks by elements declaration, law and cell type, the     │
   │                    named values "<declaration>.<keyword>" as leaves, _values.py) -> K, M,     │
   │                    load (forces, pressures, gravities), strain energy as functions of the     │
   │                    values; contacts (declared by Setup.rigid and Setup.contact: pairing on    │
   │                    the host, energy or forces, Coulomb's friction and its slips, large        │
   │                    sliding and its search on the host, the multipliers of the augmented       │
   │                    Lagrangian and of Lagrange, ContactState, the hooks of the analysis);      │
   │                    the stresses at the points and the nodes (stress_state ->                  │
   │                    StressState)                                                               ┘
   ▼
dyna_jax.assembly       dof numbering, Dirichlet elimination and linear constraints                ┐ one layer,
                        (u = T q + u_0: Setup.constraint, Setup.bond), pattern, scatter (by T)     │
dyna_jax.elements       reference_element(cell_type, order=None), the one entry (hex8, tet4,       │ independent
                        hex20, tet10; planar quad4, quad8, tri3, tri6; segments line2, line3),     │
                        laws as energy densities, hypotheses, the penalty law of contact and       │
                        Coulomb's friction (coulomb), the projection of a point on a facet (in     │
                        JAX, as the shape functions), the stress of a cell (strain_and_stress),    │
                        extrapolation to the nodes, von Mises and principal values; the facets of  │
                        the solid cells (surface) and the integrals of the distributed loads       │
                        (surface.area_vectors, solid.nodal_volumes)                                │
dyna_jax.exchange       mesh readers: read_deck(path) -> DeckData (Nastran, Abaqus, Ansys, UNV,    ┘
   │                    meshio: private readers; EXTENSIONS; the formulation of the hexahedra of
   │                    each code, _formulations); write_deck(deck, path, nodes=, values=):
   │                    a deck patched, Abaqus and Ansys; the scene of the viewer (Scene: plain
   │                    arrays) and its VTKHDF file
   │                    (write_scene, read_scene); imports no other package of dyna_jax
   ▼
dyna_jax.linalg         SparseMatrix, factorize (backends of the host, PARDISO or SuperLU, by JAX callbacks; or of the
                        device, cuDSS on the GPU through ctypes in jax.experimental.buffer_callback: _cudss, the
                        factors kept on the card), eigenvalues; custom JVP rules; the device of a computation and
                        where each choice runs (_devices: the rule of CPU or GPU); the multigrid by smoothed
                        aggregation (_multigrid: its patterns and values on the host, its V-cycle in JAX), the
                        preconditioner "multigrid" of the analyses
```

| Contract (`.importlinter`) | Rule |
|---|---|
| layers | a package imports only packages of lower layers; packages of one layer (joined by `\|`) never import one another |
| readers | `exchange` does not import `linalg` either: a reader knows no solver |

`analysis` sits on its own layer, above `reduction` and `model`:
an analysis may take a `Structure` and use its energies, its dof numbering
and its contact pairs; the model, the integrators and the reduction never import an analysis. `reduction` sits between
them: its basis and its reduced model read a `Structure` (its matrices, its
loads, the rows of its pairs), and the analyses take its `ReducedModel`.

`model` keeps the geometry apart from what is computed on it: the
`Mesh` holds the nodes, the cells and their degree (`Mesh.with_degree`); the `Setup` says what the cells compute
(`elements(name, cells, formulation=)`, the solid cells solids by default) and with which material (that of the part
in the tree, with `assign(material, cells)` winning over it; a model of one material and no `assign` gives it
to every cell). Every cell of the mesh
enters the model, so `Setup(mesh)` checks the mesh (an element for every cell type, no linear cell beside a quadratic
one). The setup also gives the model its dimension: planar cells alone in z = 0 are a planar model, until
`formulation="shell"` makes it 3D; the planar cells of a 3D mesh are shells. A
mesh read from a file keeps, in a private field, the formulation
that the file gives its hexahedra (`Mesh.from_deck` asks the table `exchange._formulations`); `Setup.build` says at
INFO level the cells whose `integration=` is not that one, and nothing of a computation reads it.

`view` sits at the top, beside `doe`: it reads meshes, structures and
results of every layer below and turns them into an `exchange.Scene` (plain arrays, so that `exchange` keeps
no dependency on `model`), which it draws. The libraries of the viewer and of the scene files (pyvista, vtk,
h5py, matplotlib, trame, ipywidgets) are optional (extras `view` and `notebooks`) and are imported inside the
functions that use them: `import dyna_jax` loads none of them (`tests/test_view.py` checks it in a subprocess;
`_render.py` imports `_matplotlib.py`, which imports matplotlib, inside `figure` and `shot`). Inside `view`, the files
are split by role: the options and `Style` (`_look.py`), the staging that
every engine draws (`_staging.py`), the layout that every engine applies (`_layout.py`, numpy only: the side of the
colour bar, the corner of the legend, the zoom, in one pass without a render),
the engines (`_pyvista.py`; `_matplotlib.py`, the vector figure, which takes the
image of pyvista for a 3D scene), the public functions
(`_render.py`); an engine reads the staging and the layout, never the reverse. The schema of
the scene is `dyna_jax-scene/2`: its `meta`, its field names, its file.

Outside the package: `tests/` (pytest, oracles in `tests/data/`; the tests marked `render` run after a
render probe in a subprocess, `tests/conftest.py`), `examples/` (the notebooks of `basic_examples/` and
`usecase/`, each reading a gmsh mesh of `geom_basic/` or `geom_usecase/`; their files in `<folder>/results/`, ignored
by git; their lines of code in 88 characters, `tests/test_examples.py`),
`bench/`, `tools/api_reference.py` (the reference of the public API, generated from the docstrings into
`docs/reference/`, ignored by git; no dependency), `docs/getting-started.md` (its code run by
`tests/test_getting_started.py`), `docs/site/` (the documentation site in Sphinx: its pages, its example scripts
`sources/`, its extension `_ext/dyna_jax_docs.py` that writes the API pages with `tools/api_reference.py`; built by
`tools/docs.sh`, its scripts and blocks run by `tests/test_docs_site.py`), `meshes/` (test meshers `box`, `rectangle`, made quadratic by `Mesh.with_degree`; `disc`, `block`, `combine` for
contact; `bracket`, an Abaqus deck of hex20 for the oracle; `brake`, the brake of Sadet et al., T02.11), `oracle/` (exports of hytwin_solver references, run in the PyTorch environment; `transient_contact_2d.py`, the
schemes of a transient with frictional contact in 2D written by hand, the reference of the transient analyses;
`hex8_numpy.py`, the hex8 stiffness written by hand in NumPy, in full integration and with the mean dilatation;
on the path of the tests), `tools/` (the gates `check.sh`, the API audit `audit_api.py`, the code graph, the licences of
installed distributions, the rules of the notebooks `notebook_rules.py`, the export of the public repository
`release/`). In the development repository only: `.claude/skills/` (the skills of the agents: the task, the rules of the
library and its map, the performance, the traps) and their tools in `tools/` (the hooks of Claude Code `hooks.py`, the
session state, the precheck, the orchestration of the tasks `tasks.py`, `tasks/`, `integrate.sh`). `verification/` (the
verification suite: a registry of cases on published or exact benchmarks, `cases_<subject>.py` per task, and the report
`python -m verification`; `meshes/benchmarks.py` and `oracle/lamb_plate.py` serve it).

## Rules that hold everywhere

- **One public entry per operation**: variants are parameters of the existing entry, never a parallel function or an
  alias; checked by `tools/audit_api.py --strict`, `tests/test_public_names.py` (every public name of a package is in
  its `__all__` or is one of its modules) and the review of every change.
- **Host and JAX:** sparse patterns and numbering are prepared on the host; values stay differentiable
  JAX leaves; solves differentiate the linear equation (`custom_linear_solve`), never the backend.
- **One derivative rule per mathematical object** (eigenpairs: `linalg/eigen.py`; those of the quadratic problem, the
  complex modes: `linalg/eigen_complex.py`).
- **CPU or GPU**: the device of a computation is JAX's, never a keyword;
  `linalg/_devices.py` (imports `jax` alone: every layer may read it) holds the platform of the inputs, the table of
  where each choice of each operation runs (device or host) and what `"auto"` takes on each platform; an entry that
  takes a path of the host on the GPU by default writes one WARNING on its own logger, and its INFO message ends with
  the device. A new computation adds its line to the table. Every host callback goes through `_devices.callback`,
  which raises a clear error at the trace when JAX has no CPU platform.
- **Backends of the device**: a sparse direct solver declares where it
  runs (`where = "host"` or `"device"`, `linalg/backends.py`); one of the device (cuDSS) gives JAX functions that call
  its library from `jax.experimental.buffer_callback` on the arrays of the GPU, keeps its factors there (in
  `linalg.STORE`, within `max_device_bytes`) and refuses another platform. No library of the device is loaded at
  import: its file is looked for, the library loaded at its first factorization.
- **float64** everywhere (set when the package is imported).
- **Readers** read the mesh and the named groups; with `read_deck(..., setup=True)` they also read the model
  setup into plain data, `DeckData.setup` (the kinds and keywords of `Setup`, never a card name; the provenance of each
  value; no unit converted; what is not taken stays in `unsupported`), which `Setup.from_deck` declares on the side of
  `model`: `exchange` imports nothing of `model`. Without `setup=True`, the mesh
  only, as before.
- **Messages** go to standard `logging`, one logger per module (`_log = logging.getLogger(__name__)`): INFO
  for the steps, DEBUG for the detail; never `print`, never a handler other than the `NullHandler` of
  `dyna_jax`.

## Who uses the library

An application imports the public API only (`dj.<package>.<name>`, names without a leading underscore). A name it needs
becomes public here first.

## Knowledge graph

`tools/graph.sh` writes `docs/graph/GRAPH_REPORT.md` (hubs and communities of the code, by graphify
without any LLM) and `docs/graph/graph.html` (the clickable map) from the current commit, in a few
seconds. Both are generated on demand and ignored by git: the graph is always that of the code you have.
