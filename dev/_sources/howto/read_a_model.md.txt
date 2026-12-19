# How to read a model from a file

DynaJAX reads meshes from gmsh, Abaqus, ANSYS, Nastran and UNV files, and from every format meshio reads (MED, VTK,
XDMF, Exodus), with the extra `readers` (`pip install -e ".[readers]"`).

**1. Read the file** with {py:func}`dj.exchange.read_deck <dyna_jax.exchange.read_deck>`; `units=` says what its
lengths are.

```python
from pathlib import Path

import numpy as np

import dyna_jax as dj

REPOSITORY = Path(dj.__file__).resolve().parents[1]          # a clone of DynaJAX
path = REPOSITORY / "examples" / "geom_basic" / "beam_3d.msh"
deck = dj.exchange.read_deck(path, units="m")
```

**2. Make the mesh.** `Mesh.from_deck` keeps the named groups of the file: the physical groups of gmsh, the sets of
Abaqus and ANSYS, the property and set cards of Nastran.

```python
mesh = dj.model.Mesh.from_deck(deck)
print(mesh.n_nodes, "nodes,", mesh.n_cells, "cells")
print("node sets:", sorted(mesh.node_sets))
print("element sets:", sorted(mesh.element_sets))
```

**3. Declare the model on the groups** by their names:

```python
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="clamp", x=0.0, y=0.0, z=0.0)
setup.force("load", nodes="tip", z=-1e3, total=True)
structure = setup.build()
result = dj.analysis.static_analysis(structure)
print(f"tip deflection {-result.displacement[mesh.node_sets['tip'], 2].mean():.3e} m")
```

**A group the file does not have** is added from the coordinates:

```python
x = mesh.nodes[:, 0]
middle = np.flatnonzero(np.isclose(x, 0.5))
mesh = mesh.with_sets(node_sets={"middle": middle})
```

**The model of an Abaqus or ANSYS deck** (its materials, supports, loads and contacts, not only its mesh):
`dj.exchange.read_deck(path, setup=True)` reads them too, and `dj.model.Setup.from_deck(deck)` declares them.

See also: {doc}`/user_guide/files` (every format, what is read and what is refused), {doc}`/user_guide/mesh` (sets
and regions).
