# DynaJAX

Differentiable finite element structural dynamics in [JAX](https://github.com/jax-ml/jax), in float64, on the CPU
and the GPU. Every result is a function of the model's named values (moduli, densities, frictions, loads, geometry),
so `jax.grad`, `jax.jvp` and `jax.vmap` go through statics, modes, complex eigenvalues and transients alike.

- **Elements**: solids (hex8, hex20, tet4, tet10; B-bar), 2D solids (quad4, quad8, tri3, tri6), shells, beams,
  trusses, springs and point masses; isotropic and orthotropic materials with local frames.
- **Analyses**: static (Newton), modal, harmonic, transient (implicit and explicit schemes as
  [Diffrax](https://github.com/patrick-kidger/diffrax) solvers), complex eigenvalue analysis (CEA) about a sliding
  equilibrium, and its continuation in friction by homotopy.
- **Contact**: node-to-surface in 2D and 3D, penalty, augmented Lagrangian or Lagrange multipliers, Coulomb
  friction, large sliding and rotating bodies.
- **Reduction**: modal and static bases, reduced models for statics, CEA and transients.
- **Exchange**: meshes and models read from Abaqus, ANSYS, Nastran, UNV and gmsh files (and what meshio reads);
  results written for ParaView; a pyvista viewer and vector figures for papers.
- **Linear algebra**: sparse direct solvers (SuperLU, MKL PARDISO, cuDSS on the GPU), Lanczos and LOBPCG
  eigensolvers, all with exact derivatives (implicit differentiation, factors reused).

**Documentation and examples: [sdurain.github.io/dynajax](https://sdurain.github.io/dynajax/)**

## Install

```bash
git clone https://github.com/sdurain/dynajax.git && cd dynajax
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[readers,view,notebooks]"   # add ,pardiso for MKL PARDISO (x86-64), ,dev for the tests
# GPU: the CUDA plugin of the installed jax
python -m pip install "jax[cuda12]==$(python -c 'import jax; print(jax.__version__)')"
```

Python 3.11 or later. The extras: `readers` (meshio, pyNastran, ansys-mapdl-reader), `view` (pyvista, matplotlib),
`notebooks` (ipykernel, trame-pyvista, ipywidgets), `pardiso` (Intel MKL, under Intel's own license, optional),
`dev` (pytest, pytest-xdist).

## A first model

A beam read from a gmsh mesh, its statics, its modes, the derivative of its deflection with respect to Young's
modulus and a batch of three moduli in one compilation:

```python
import jax
import jax.numpy as jnp
import dyna_jax as dj

deck = dj.exchange.read_deck("examples/geom_basic/beam_3d.msh", units="m")
mesh = dj.model.Mesh.from_deck(deck)          # its physical groups become sets
tip = mesh.node_sets["tip"]

setup = dj.model.Setup(mesh)                  # the model, one declaration per line
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="clamp", x=0.0, y=0.0, z=0.0)
setup.force("load", nodes="tip", z=-1e3, total=True)
structure = setup.build()

modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 4)
print(modes.frequencies)                      # 84.9, 84.9, 509.8, 509.8 Hz


def deflection(E):                            # every number is a named value
    result = dj.analysis.static_analysis(structure, {"steel.E": E})
    return -result.displacement[tip, 2].mean()


w = deflection(210e9)                         # 1.84e-4 m
dw = jax.grad(deflection)(210e9)              # -8.75e-16 m/Pa, that is -w / E
batch = jax.vmap(deflection)(jnp.array([150e9, 210e9, 300e9]))
print(batch)                                  # 2.57e-4, 1.84e-4, 1.29e-4 m
assert abs(dw * 210e9 / -w - 1) < 1e-6
```

Then [Getting Started](https://sdurain.github.io/dynajax/dev/getting_started.html): statics,
modes, derivatives, transients, a model read from a file, contact and the choice of the device.

## Examples

The notebooks of [`examples/`](examples/) each read their mesh from a gmsh file:

| Folder | Notebooks |
|---|---|
| `basic_examples/` | the modes of a plate, the statics of a 3D beam against Timoshenko, the harmonic response of a 1D beam, Hertz's contact |
| `usecase/` | brake squeal: the CEA of a disc brake (Sadet et al., MSSP 2021) by the full model, a reduced model and homotopy; the CEA of a pin-on-disc against its reduced transient |

Their meshes are in `examples/geom_basic/` (with their `.geo`) and `examples/geom_usecase/`.

## Documentation

- [The site](https://sdurain.github.io/dynajax/): a page per subject, examples, theory, verification, API
  reference. Its sources are in `docs/site/`, built by `tools/docs.sh` and published from `main` by `.github/workflows/docs.yml`.
- [`docs/guide/`](docs/guide/): one guide per family of analyses; [`docs/architecture.md`](docs/architecture.md): the
  packages and their layers, checked by `.importlinter`.
- The comments of the code name files of `docs/decisions/` and `docs/plans/`: the notes of its development, which are
  not published.

## Tests

```bash
python -m pip install -e ".[dev,readers,view]"
PYTHON=$(which python) tools/check.sh          # pyflakes, the API audit, the import contracts, the tests on the CPU
PYTHON=$(which python) tools/check.sh --gpu    # the same tests on the GPU
```

`.github/workflows/tests.yml` runs the first on every push and pull request.

Every numerical test states its tolerance and its measured figure. The references are analytical solutions,
NumPy/SciPy computations by hand, independent codes and the matrices of a commercial code.

## License

Apache License 2.0: see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md).
