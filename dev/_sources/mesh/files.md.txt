# Files

{py:func}`~dyna_jax.exchange.read_deck` reads the mesh of a finite element model and its named groups. From Abaqus, it
also reads the materials, the supports, the loads and the contacts.

| Format | Extensions | Mesh, groups | Model |
|---|---|---|---|
| `"abaqus"` | `.inp` | yes | with `setup=True` |
| `"nastran"` | `.bdf`, `.dat`, `.nas`, `.fem` | yes | no |
| `"ansys"` | `.cdb` | yes | no |
| `"unv"` | `.unv` | yes | no |
| `"meshio"` | `.msh` of gmsh, `.med`, `.vtk`, `.vtu`, `.xdmf`, `.xmf`, `.e`, `.exo`, `.ex2` | yes | no |

| Function | What it gives |
|---|---|
| `read_deck(path, units="mm")` | a `DeckData`: the content of the file, with its own numbers |
| `Mesh.from_deck(deck)` | the mesh, with the names of the sets of the file |
| `ProductTree.from_deck(deck)` | the parts: assemblies and instances of Abaqus, components of HyperMesh, groups, or properties |
| `Setup.from_deck(deck, step=0)` | the declarations of an Abaqus file, with the supports and the loads of one step |
| `write_deck(deck, path, nodes=..., values=...)` | the file again, with other coordinates (Abaqus, Ansys) or other values (Abaqus) |

What is read but not taken is in `deck.unsupported`, with its line and the reason. The units are never converted.

```python
import json

import numpy as np

import dyna_jax as dj

text = """*Heading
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
*Boundary
BOTTOM, 1, 3, 0.
*Step, name=Pull
*Static
*Cload
TOP, 3, 250.
*End Step
"""
with open("cube.inp", "w") as file:
    file.write(text)

deck = dj.exchange.read_deck("cube.inp", units="mm", setup=True)
print([card.card for card in deck.unsupported])            # what is not taken
setup = dj.model.Setup.from_deck(deck, step=0)
structure = setup.build()
print(sorted(structure.values))                            # 'STEEL.E', ...

path = deck.setup["steps"][0]["path"]                      # the loads of the step
result = dj.analysis.static_analysis(structure, None, path)
assert np.isclose(result.reactions[-1, :, 2].sum(), -4 * 250.0, rtol=1e-9)
```

For the other formats, read the mesh and declare the model in code:
`mesh = dj.model.Mesh.from_deck(dj.exchange.read_deck("part.msh", units="m"))`.

## Saving a model

`to_mapping` writes the declarations as plain data, and `from_mapping` declares them again, on this mesh or on another
one that has the same names:

```python
saved = json.dumps(setup.to_mapping())
again = dj.model.Setup.from_mapping(json.loads(saved), dj.model.Mesh.from_deck(deck))
same = dj.analysis.static_analysis(again.build(), None, path)
assert np.array_equal(same.displacement, result.displacement)
```

## Limits

- The sections and the axes of the beams and the frames of the bushes are not read.
- A type of element without equivalent here is read, then refused by `Setup`: drop it with `skip_elements=`, or give its
  equivalent by `element_map=`.
- The default integration of a hex8 is the full one. A C3D8 of Abaqus or a SOLID185 of Ansys is in mean dilatation:
  declare `integration="bbar"` to get the same matrix. The hourglass control, the incompatible modes and the hybrid
  elements do not exist here.
- A file of several steps needs `step=`. The mapping of another version of the library is refused.

## Signature

:::{dropdown} `read_deck`
```{eval-rst}
.. autofunction:: dyna_jax.exchange.read_deck
   :no-index:
```
:::

:::{dropdown} `write_deck`
```{eval-rst}
.. autofunction:: dyna_jax.exchange.write_deck
   :no-index:
```
:::

:::{dropdown} `DeckData`
```{eval-rst}
.. autoclass:: dyna_jax.exchange.DeckData
   :no-index:
   :no-members:
```
:::

:::{dropdown} `ElementBlock`
```{eval-rst}
.. autoclass:: dyna_jax.exchange.ElementBlock
   :no-index:
   :no-members:
```
:::

:::{dropdown} `UnsupportedCard`
```{eval-rst}
.. autoclass:: dyna_jax.exchange.UnsupportedCard
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Setup.from_deck`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.from_deck
   :no-index:
```
:::

:::{dropdown} `Setup.to_mapping`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.to_mapping
   :no-index:
```
:::

:::{dropdown} `Setup.from_mapping`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.from_mapping
   :no-index:
```
:::
