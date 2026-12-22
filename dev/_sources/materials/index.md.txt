# Materials

A material is a law, its parameters, a density and a damping. The laws are linear and elastic, in small strains: the
stress derives from an energy that is quadratic in the strain,

$$ \sigma = \frac{\partial W}{\partial \varepsilon}, \qquad W = \tfrac12\, \varepsilon : \mathbb C : \varepsilon . $$

The theory: [the energies](#th-cl-energies), [the axes of an orthotropic material](#th-cl-orthotropic).

| `law` | Parameters | Page |
|---|---|---|
| `"isotropic_elastic"` (default) | `E`, `nu` | {doc}`isotropic` |
| `"orthotropic_elastic"` | `Ex`, `Ey`, `Ez`, `nu_xy`, `nu_yz`, `nu_xz`, `G_xy`, `G_yz`, `G_xz` | {doc}`orthotropic` |

| Formulation ({doc}`/elements/index`) | Isotropic | Orthotropic |
|---|---|---|
| solid, plane strain, plane stress | yes | yes |
| axisymmetric | yes | with a frame for the axes of the material |
| shell, beam, truss | yes | no |
| spring, point mass | no material | no material |

Each parameter is a number or one value per cell `[n_cells]`, and a [named value](#named-values),
`"<material>.<parameter>"`. The units are yours, if they are consistent: Pa, kg/m³ and m, or MPa, t/mm³ and mm.

| Other keyword | Needed by |
|---|---|
| `rho`, the density | the modes, the harmonic and transient analyses, `gravity`, `spin` |
| `damping_mass`, `damping_stiffness` | nothing: they damp the cells of the material ({doc}`damping`) |

The laws are functions of {py:mod}`dyna_jax.elements.materials`, of one strain and its parameters.

## Which cells

{py:meth}`~dyna_jax.model.Setup.material` defines the material, {py:meth}`~dyna_jax.model.Setup.assign` gives it to the
cells. A model of one material needs no `assign`: every cell takes it.

```python
import numpy as np

import dyna_jax as dj

section = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * 0.1
nodes = [[x, y, z] for x in (0.0, 0.1, 0.2) for y, z in section]
cells = np.array([np.arange(8), np.arange(4, 12)])
mesh = dj.model.Mesh(np.array(nodes), {"hex8": cells},
                     node_sets={"root": np.arange(4)},
                     element_sets={"FOOT": [0], "HEAD": [1]})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.material("aluminium", E=70e9, nu=0.33, rho=2700.0)
setup.assign("steel", cells="FOOT")
setup.assign("aluminium", cells="HEAD")                    # or a list of regions
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
structure = setup.build()
assert "aluminium.E" in structure.values
```

- Two assignments that overlap are refused, and so are cells left without a material; the message names them.
- A second `assign` of the same material replaces the first, unless it has another `name=`.
- An `assign` of the code comes before a material read from a file ({doc}`/mesh/files`).

## Limits

- Linear elasticity in small strains: no plasticity, no hyperelasticity.

## Signature

:::{dropdown} `Setup.material`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.material
   :no-index:
```
:::

:::{dropdown} `Setup.assign`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.assign
   :no-index:
```
:::

```{toctree}
:hidden:
:maxdepth: 1

isotropic
orthotropic
damping
```
