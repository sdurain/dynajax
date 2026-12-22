# Installation

DynaJAX is the Python package `dyna_jax`. It needs Python 3.11 or later and is developed and tested on Linux.

```bash
git clone https://github.com/sdurain/dynajax.git
cd dynajax
python -m venv .venv && source .venv/bin/activate
pip install -e ".[readers,view]"
```

This installs JAX, the solvers written on it (Diffrax, Lineax, Optimistix, Equinox), NumPy and SciPy. The extras, in
brackets, are optional:

| Extra | What it installs | What it is for |
|---|---|---|
| `readers` | meshio, h5py, pyNastran, ansys-mapdl-reader | reading gmsh, MED, Nastran and Ansys files; Abaqus and UNV need none |
| `view` | pyvista, matplotlib, h5py | the viewer `dj.view`, the files for ParaView |
| `notebooks` | ipykernel, trame-pyvista, ipywidgets | the interactive viewer in Jupyter |
| `pardiso` | Intel MKL (x86-64, about 0.7 GB) | a faster direct solver, see below |
| `ml` | optax | the optimizers of some examples |

`readers` takes pyNastran from its git repository: the installation needs the network.

To check the installation:

```python
import jax

import dyna_jax as dj

print(dj.__version__, jax.devices())
assert jax.numpy.ones(1).dtype == "float64"
```

Importing `dyna_jax` sets JAX to 64-bit numbers, because the entries of a stiffness matrix and of a mass matrix differ
by many orders of magnitude.

## GPU

DynaJAX runs on the device that JAX uses. For an NVIDIA card, add the CUDA plugin of the JAX already installed, of the
same version:

```bash
pip install "jax[cuda12]==$(python -c 'import jax; print(jax.__version__)')"
```

On a shared card, keep JAX from reserving most of the memory, and name the CPU too, which some solvers need:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu
```

What runs on each device: {doc}`/solvers/devices`.

## Optional solvers

The sparse direct solver is SciPy's SuperLU, always there. Two others are used when they are installed:

```bash
pip install -e ".[pardiso]"                               # Intel MKL PARDISO, on the CPU
pip install --no-deps "nvidia-cudss-cu12==1.0.0.35"       # NVIDIA cuDSS, on the GPU
```

`--no-deps` leaves the CUDA libraries of JAX as they are. On a GPU the default is
iterative; cuDSS serves `preconditioner="factorization"`.
The choice of a solver: {doc}`/solvers/index`.

## Development

```bash
pip install -e ".[dev,docs,notebooks,readers,view,pardiso]"
tools/check.sh                # the tests and the other checks
tools/docs.sh                 # this site
```

How the code is organised and tested: {doc}`/developer/index`.
