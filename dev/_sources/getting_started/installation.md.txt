# Installation

DynaJAX is a Python package, `dyna_jax`, distributed as source: it is installed from a clone of its repository.
It needs Python 3.11 or later and runs on Linux (the platform it is developed and tested on).

## CPU

```bash
git clone https://github.com/sdurain/dynajax.git && cd dynajax
python -m venv ~/venv-dyna-jax && source ~/venv-dyna-jax/bin/activate
python -m pip install -e .                 # the library: jax, diffrax, equinox, optimistix, lineax, numpy, scipy
```

The import is always:

```python
import dyna_jax as dj
```

Importing the package switches JAX to 64-bit floats (`jax_enable_x64`): structural matrices are badly scaled (a
stiffness around $10^{11}$ beside a mass around $10^{3}$ in SI units) and single precision is not accurate enough for
them.

## Optional parts

The library itself depends on JAX and its ecosystem only; the rest is optional, by *extras*:

```{list-table}
:header-rows: 1
:widths: 18 42 40

* - Extra
  - What it brings
  - What it enables
* - `view`
  - pyvista, h5py, matplotlib
  - the viewer `dj.view` (3D scenes, images, films, vector figures) and the scene files for ParaView
* - `notebooks`
  - ipykernel, trame-pyvista, ipywidgets
  - the interactive viewer in Jupyter (sliders, an HTML scene in the cell)
* - `readers`
  - meshio, h5py, pyNastran, ansys-mapdl-reader
  - reading Nastran and Ansys decks, and through meshio gmsh (`.msh`), MED, VTK and XDMF files (Abaqus and UNV
    decks need nothing); pyNastran is installed from a git commit, so git and network access are needed
* - `pardiso`
  - Intel MKL (x86-64 only, about 0.7 GB)
  - the PARDISO sparse direct solver, then the CPU default above 1000 rows (SuperLU otherwise)
* - `ml`
  - optax
  - the optimizers of the identification examples (DynaJAX never imports it)
* - `dev`
  - pytest, pytest-xdist, pyflakes, import-linter
  - the test suite and its gates (`tools/check.sh`)
* - `docs`
  - Sphinx and its extensions, with `view` and `ml`
  - building this site (`tools/docs.sh`)
```

A complete installation, as used to develop the library:

```bash
python -m pip install -e ".[dev,notebooks,readers,view,pardiso]"
```

## GPU

DynaJAX runs on the device that JAX chooses. For an NVIDIA GPU, install the CUDA plugin of the JAX that is already
installed, never another version:

```bash
pip install "jax[cuda12]==$(python -c 'import jax; print(jax.__version__)')"
```

The sparse direct solver of the GPU is NVIDIA's cuDSS, optional, installed without its dependencies so that JAX's CUDA
wheels stay as they are:

```bash
pip install --no-deps 'nvidia-cudss-cu12==1.0.0.35'
```

Without it, the analyses still run on the GPU, by iterative solvers (a Jacobi-preconditioned conjugate gradient,
LOBPCG for the modes), or by the solvers of the host where the GPU has no path of its own (they log a
`WARNING`). The device of each part of each analysis is listed in {doc}`/user_guide/gpu`.

On a shared card, keep JAX from taking all its memory, and name the platforms:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu              # the GPU, then the CPU (the host solvers need the CPU)
```

## Check the installation

```python
import jax
import numpy as np

import dyna_jax as dj

print(dj.__version__, jax.__version__, jax.devices())
nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
mesh = dj.model.Mesh(nodes, {"tet4": np.array([[0, 1, 2, 3]])})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
K = setup.build().stiffness()
assert K.shape == (12, 12)                 # 4 nodes, 3 displacements each, nothing held
```

## Messages

The library writes nothing unless asked: each module logs its steps to the standard `logging` logger of its name, under
`dyna_jax`. One call shows them as short blocks:

```python
dj.log()                                   # the steps; "detailed" adds the details
dj.log("off")                              # silence again
```
