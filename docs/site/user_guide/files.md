# Model files and saved setups

{py:func}`~dyna_jax.exchange.read_deck` reads the mesh of a finite element model file,
its named groups and, for Abaqus, its model setup. A setup is saved and read back as
plain data (JSON or YAML) by `to_mapping` and `from_mapping`.

## Reading a file

```text
read_deck(path, *, format=None, units=None, element_map=None, skip_elements=None,
          encoding=None, setup=False) -> DeckData
```

| Extension | `format` |
|---|---|
| `.bdf`, `.dat`, `.nas`, `.fem` | `"nastran"` |
| `.inp` | `"abaqus"` |
| `.cdb` | `"ansys"` |
| `.unv` | `"unv"` |
| `.msh`, `.med`, `.vtk`, `.vtu`, `.xdmf`, `.xmf`, `.e`, `.exo`, `.ex2` | `"meshio"` |

| Argument | Meaning |
|---|---|
| `format` | the reader, by default from the extension (`dj.exchange.EXTENSIONS`) |
| `units` | the units of the file when it does not state them: a length unit (`"mm"`) or a dict with keys among `length`, `mass`, `time`, `force`, `temperature`. Values are **never converted**; a unit that contradicts the file raises |
| `element_map` | `{type of the file: neutral type}` for a type the reader does not know (`dj.exchange.ELEMENT_TYPES`) |
| `skip_elements` | types of the file to drop (reported in `unsupported`) |
| `encoding` | text encoding of Nastran, Abaqus and Ansys files (`"latin-1"` by default) |
| `setup` | `True`: also the model setup (materials, sections, supports, loads, contacts, relations, steps), **Abaqus only**; another format raises |

`DeckData` holds the file ids (`node_ids`), the coordinates, the element blocks (in the
VTK node order), the node and element sets, the surfaces, the instances, the frames, the
assemblies, the materials, the units, the setup, and `unsupported`: every keyword (card) read but
not taken, with its location and the reason (`UnsupportedCard`). Nothing is dropped
silently.

## From a file to a model

| Function | What it gives |
|---|---|
| `dj.model.Mesh.from_deck(deck)` | the mesh, its sets keeping the names of the file, and the file ids |
| `dj.model.ProductTree.from_deck(deck, by="auto", root=None)` | the product tree: Abaqus assembly and instances, HyperMesh components, Ansys groups, else one part per property group or element set |
| `dj.model.Setup.from_deck(deck, mesh=None, tree=None, *, step=None)` | the setup of a deck read with `setup=True`: its model data, then the supports and loads of step `step` |

`step=None` takes the step of a file that has one and is refused for a file of several
steps. The path of the step stays in `deck.setup["steps"][k]["path"]`, for its analysis.
An error of a declaration is raised again prefixed by the place of its card
(`model.inp:17643: ...`). The formulation that a file gives its cells is compared with
the declared one at the build: an Abaqus C3D8 or an Ansys SOLID185 hex8 is in mean
dilatation (`integration="bbar"`), said at INFO level. The orientations and sections of
beams and the frames of bushes are not read: declare them in code ({doc}`elements`).

```python
import json

import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

deck_text = """*Heading
 a cube of one element, N and mm
*Node
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
*Element, type=C3D8, elset=CUBE
1, 1, 2, 3, 4, 5, 6, 7, 8
*Nset, nset=BOTTOM
1, 2, 3, 4
*Nset, nset=TOP
5, 6, 7, 8
*Solid Section, elset=CUBE, material=STEEL
*Material, name=STEEL
*Elastic
210000., 0.3
*Density
7.85e-9
*Boundary
BOTTOM, 1, 3, 0.
*Step, name=Pull
*Static
*Cload
TOP, 3, 250.
*End Step
"""
with open("cube.inp", "w") as file:
    file.write(deck_text)

deck = dj.exchange.read_deck("cube.inp", units="mm", setup=True)
print(deck.units, [card.card for card in deck.unsupported])
setup = dj.model.Setup.from_deck(deck, step=0)
structure = setup.build()
print(structure, sorted(structure.values))

path = deck.setup["steps"][0]["path"]
result = dj.analysis.static_analysis(structure, None, path)
reaction = float(result.reactions[-1, :, 2].sum())
assert abs(reaction + 4 * 250.0) < 1e-9 * 1000.0      # equilibrium; measured 0
```

## Saving a setup

`setup.to_mapping()` writes the declarations as plain data (strings, numbers, lists,
dicts) for JSON or YAML: `{"schema": "dyna_jax-setup/10", "declarations": [...]}`, in
their order, each with its kind, name, descriptors and values. A region is written as it
was given (a name, an explicit form, a list, or numbers of this mesh).
`dj.model.Setup.from_mapping(mapping, mesh, tree=None)` declares them again on a mesh,
with all their checks, the regions found by name.

```python
text = json.dumps(setup.to_mapping(), indent=1)
print(json.loads(text)["schema"])
again = dj.model.Setup.from_mapping(json.loads(text), dj.model.Mesh.from_deck(deck))
same = dj.analysis.static_analysis(again.build(), None, path)
assert float(jnp.abs(same.displacement - result.displacement).max()) == 0.0
```

`from_mapping` also reads the older schemas `dyna_jax-setup/2` to `/9` (a material that
holds its `cells` is read as the assignment `"<name>@old"`); a mapping of
`dyna_jax-setup/1` is refused. The product tree has its own `to_mapping` and
`from_mapping`.

:::{admonition} Differentiability
:class: dj-differentiable

Reading a file, building a mesh and a setup are host steps, never traced. The named
values of a setup read from a file are those of its cards (`"STEEL.E"`, `"force_1.z"`):
once built, the structure is differentiable in them like any other
({doc}`differentiation`).
:::

## Limits

- The model setup is read from Abaqus files only; Nastran, Ansys, UNV and meshio files
  give the mesh and its groups, and the setup is declared in code.
- Units are never converted: give a consistent system.
- Element types without an element in DynaJAX (wedges, pyramids, `beam3`, dampers, gaps)
  are read but refused by `Setup(mesh)`; drop them with `skip_elements`.
- Formulations without an equivalent (Abaqus C3D8R with hourglass control, C3D8I,
  hybrid u-P elements, SOLID185 enhanced strain) are not reproduced.
