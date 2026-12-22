# Supports and loads

A support prescribes displacements, $u_p = \bar u(t)$, and leaves the other degrees of freedom to the equilibrium
$K u = f$. The loads make $f$; the relations tie degrees of freedom to each other. The theory:
[prescribed displacements](#th-fe-dirichlet), [loads](#th-fe-loads), [relations](#th-fe-relations),
[connections, bonds and frames](#th-fe-connections).

Each declaration takes a region of the mesh ({doc}`/mesh/index`), and its numbers are [named values](#named-values).

| `Setup.` | What it does | Values | Unit in SI |
|---|---|---|---|
| `displacement` | a support (0) or an imposed motion, by component | `x y z`, `rx ry rz` | m, rad |
| | [a support pushed by a force](#th-fe-driven), its nodes moving together | `x_force y_force z_force` | N |
| `force` | forces and moments on nodes | `x y z`, `rx ry rz` | N, N m |
| `pressure` | a pressure on facets, positive towards the matter | `p` | Pa |
| `gravity` | an acceleration of the cells, the load $\rho g$ | `x y z` | m/s² |
| `spin` | a steady rotation, the model in [its rotating frame](#th-fe-spin) | `speed`, `axis`, `point` | rad/s, -, m |
| `initial_velocity` | the velocity at [the start](#th-ti-start) of a transient analysis | `x y z`, `rx ry rz` | m/s, rad/s |
| `constraint` | a linear relation $\sum_i c_i u_i = v$ | `value` | that of the dof |
| `connection` | nodes tied to one reference node, rigidly or by their mean | none | |
| `bond` | two surfaces tied, whose meshes do not match | none | |
| `frame` | local axes for the components of the others | none | |

Components given on a `displacement` are held; the others stay free. The rotations exist on the nodes of shells and
beams and on the reference node of a rigid connection. Loads and motions take a `phase`, read by the harmonic analysis
alone ({doc}`/analyses/harmonic`).

## Supports and imposed displacements

The bar below serves the whole page: 1 m long, of section 0.1 m x 0.1 m. Stretched by $\delta$ = 0.1 mm, it pulls on
its support with the force $E A \delta / L$:

```python
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

section = np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]])
nodes = [[x, y, z] for x in np.linspace(0, 1, 5) for y, z in section]
cells = [np.arange(4 * i, 4 * i + 8) for i in range(4)]
mesh = dj.model.Mesh(np.array(nodes), {"hex8": np.array(cells)}, node_sets={
    "root": np.arange(4), "tip": np.arange(16, 20)})
tip = mesh.node_sets["tip"]


def bar(mesh=mesh):
    """A setup of the bar, clamped at its root."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.0, rho=7850.0)
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    return setup


setup = bar()
setup.displacement("stretch", nodes="tip", x=1e-4)
result = dj.analysis.static_analysis(setup.build())
pull = float(result.reactions[tip, 0].sum())
assert abs(pull / (210e9 * 0.01 * 1e-4) - 1) < 1e-9
```

`result.reactions` holds the forces of the supports. Two declarations may prescribe the same degree of freedom if they
agree: it stays with the first one.

`z_force=` replaces `z=` when a force is known and not a displacement, as under a press: the nodes of the region move
together along z, pushed by this total force.

```python
setup = bar()
setup.displacement("press", nodes="tip", z_force=-1e3)
descent = dj.analysis.static_analysis(setup.build()).displacement[tip, 2]
assert float(jnp.ptp(descent)) < 1e-15                    # one motion for the region
```

In a transient analysis, a motion may follow a function of time ({doc}`/analyses/transient`).

## Forces, pressures and gravity

A `force` is applied to each node of its region; `total=True` shares it between them. A `pressure` acts on the facets
of a surface: those of a facet set, those of the skin whose nodes are all in a node set, or the skin of a part. In a
planar model it is multiplied by the thickness, and in axisymmetry taken over the whole revolution. `gravity` needs
the density of the materials; in axisymmetry it acts along y only.

```python
setup = bar()
setup.force("pull", nodes="tip", x=100.0, total=True)
setup.pressure("push", facets="tip", p=1e4)               # 1e4 Pa x 0.01 m2 = 100 N
setup.gravity("weight", z=-9.81)
reactions = dj.analysis.static_analysis(setup.build()).reactions
assert np.allclose(reactions.sum(0), [0, 0, 0.01 * 7850 * 9.81], atol=1e-6)
```

## A part that turns

`spin` computes the model in the frame that turns with the cells: a centrifugal load, a stiffness lowered by it, and
Coriolis forces in the transient analyses. The loads on these cells turn with them. The frequencies against the speed
are the complex modes with the matrix `structure.gyroscopic()`:

```python
setup = bar()
setup.spin("rotor", speed=50.0, axis="z")                 # rad/s, about z through 0
rotor = setup.build()
stretch = dj.analysis.static_analysis(rotor).displacement[tip, 0].mean()
assert abs(stretch / (7850 * 50.0**2 / (3 * 210e9)) - 1) < 0.02    # rho w2 L3 / 3E

fast = {"rotor.speed": 300.0}
modes = dj.analysis.modal_analysis(
    rotor.stiffness(fast), rotor.mass(), 2, C=rotor.gyroscopic(fast),
    settings=dj.analysis.modal_settings(symmetric=False, method="dense"))
print(modes.frequencies)                                  # Hz
```

## Relations

`constraint` writes one equation, or one per node when its regions have several. The first term is the degree of freedom
that the equation determines. Here, the nodes of the end stay level:

```python
setup = bar()
setup.constraint("flat", [(tip[1:], "z", 1.0), (tip[:1], "z", -1.0)])
setup.force("push", nodes=tip[:1], z=-1e3)
descent = dj.analysis.static_analysis(setup.build()).displacement[tip, 2]
assert float(jnp.ptp(descent)) < 1e-15
```

A `connection` ties a region to one reference node, often a point added by `Mesh.with_points`, where a force, a moment
or a displacement is then applied:

| `kind` | Relation | Use |
|---|---|---|
| `"rigid"` (default) | the nodes follow the rigid motion of the reference node | a rigid grip, a rigid body |
| `"mean"` | the reference node follows the mean motion of the nodes | a load spread without stiffening |

```python
grip = mesh.with_points("RP", [[1.05, 0.05, 0.05]])
setup = bar(grip)
setup.connection("grip", nodes="tip", reference="RP")
setup.force("torque", nodes="RP", rx=50.0)                # a moment, N m
turned = dj.analysis.static_analysis(setup.build()).displacement
print(turned.shape, turned[grip.node_sets["RP"][0], 3])   # 6 components per node
```

A `bond` ties two surfaces: each node of the slave follows the point of the master where it projects. Take the finer
mesh as the slave. Here, two bars of 4 and 3 cells, one on the other:

```python
long = [[x, y, z] for x in np.linspace(0, 1, 4) for y, z in section + [0, 0.1]]
upper = [20 + np.arange(4 * i, 4 * i + 8) for i in range(3)]
pair = dj.model.Mesh(np.array(nodes + long), {"hex8": np.array(cells + upper)})
height, upper_body = pair.nodes[:, 2], np.arange(36) >= 20
pair = pair.with_sets(node_sets={
    "root": np.flatnonzero(pair.nodes[:, 0] == 0),
    "top": np.flatnonzero(~upper_body & np.isclose(height, 0.1)),
    "bottom": np.flatnonzero(upper_body & np.isclose(height, 0.1)), "end": [32, 33]})

setup = bar(pair)
setup.bond("glue", slave="top", master="bottom")
setup.force("load", nodes="end", z=-1e3, total=True)
bonded = dj.analysis.static_analysis(setup.build())
assert abs(float(bonded.reactions[:, 2].sum()) / 1e3 - 1) < 1e-9
```

## Local frames

`frame` gives axes by name: a rectangular frame by its axes, or a cylindrical one by its axis (radial, tangential and
axial directions at each node). A declaration that names it has its components along these axes: a support normal to a
slope, a torque made of tangential forces.

```python
c, s = np.cos(0.3), np.sin(0.3)
setup = bar()
setup.frame("slope", axes=[[c, 0, -s], [0, 1, 0], [s, 0, c]])
setup.displacement("roller", nodes="tip", z=0.0, frame="slope")
setup.gravity("weight", z=-9.81)
u = dj.analysis.static_analysis(setup.build()).displacement[tip]
assert float(jnp.abs(u @ np.array([s, 0, c])).max()) < 1e-15        # no normal motion
```

The reactions stay in global components. The axes are static, not named values.

## Limits

- Relations and rotations are linear: small rotations.
- The build refuses a force whose degrees of freedom are all prescribed, a degree of freedom determined by two
  relations or by a relation and a support, and one that no cell reaches.
- A rigid connection is refused in a planar model (take `"mean"`), and in axisymmetry, except along y. A mean connection
  whose reference node is prescribed ties all its nodes together: a dense block of the stiffness, heavy on a large face.
- Across a bond, a uniform stress is not exact when the meshes differ. A slave finer than its master locks thin shells:
  between two shells, take the coarser one as the slave. The rotations of a beam or of a spring are not tied.
- `spin` takes solid and planar cells, a whole body at a time. It has no stiffening by the centrifugal stress, no
  varying speed, and is refused with central differences, contact in time, harmonic analyses and reduced models.
- The moved nodes of `Structure.with_nodes` must leave the nodes of a bond or a connection where they are relative to
  each other.

## Signature

The integrals over the facets are functions of {py:mod}`dyna_jax.elements.surface` (the faces of solids) and
{py:mod}`dyna_jax.elements.segment` (the edges of planar cells).

:::{dropdown} `Setup.displacement`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.displacement
   :no-index:
```
:::

:::{dropdown} `Setup.force`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.force
   :no-index:
```
:::

:::{dropdown} `Setup.pressure`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.pressure
   :no-index:
```
:::

:::{dropdown} `Setup.gravity`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.gravity
   :no-index:
```
:::

:::{dropdown} `Setup.spin`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.spin
   :no-index:
```
:::

:::{dropdown} `Setup.initial_velocity`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.initial_velocity
   :no-index:
```
:::

:::{dropdown} `Setup.constraint`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.constraint
   :no-index:
```
:::

:::{dropdown} `Setup.connection`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.connection
   :no-index:
```
:::

:::{dropdown} `Setup.bond`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.bond
   :no-index:
```
:::

:::{dropdown} `Setup.frame`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.frame
   :no-index:
```
:::
