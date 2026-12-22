# Contact

Two surfaces may touch and not cross. Each node of the **slave** surface is paired with the closest point of the
**master**, at a gap $g$, and its normal force $N$ obeys

$$ g \ge 0, \qquad N \ge 0, \qquad N g = 0, $$

with Coulomb's law $|\mathbf t| \le \mu N$ for the tangential force when the contact has friction. The theory:
[the problem](#th-ct-problem), [the penalty](#th-ct-penalty), [the friction](#th-ct-friction),
[the algorithms](#th-ct-solvers).

## The master

| Master | Declared by | Values `"<name>...."` |
|---|---|---|
| a plane (a line in a planar model) | `rigid(name, point=, normal=)`, the normal towards the slave | `point`, `normal` |
| a sphere (a circle) | `rigid(name, shape="sphere", point=, radius=)` | `point`, `radius` |
| a cylinder, in space | `rigid(name, shape="cylinder", point=, axis=, radius=)` | `point`, `axis`, `radius` |
| a rigid body that turns | `angle=` and, in space, `rotation_axis=` | `angle` (rad), `rotation_axis` |
| a meshed surface | a region of facets that shares no node with the slave | |

A rigid body moves by its values: along a load path, or with the time.

## The method

| `method` | Penetration left | When |
|---|---|---|
| [`"penalty"`](#th-ct-penalty) (default) | $N / k$, $k$ the stiffness of the pair | the fastest; every analysis |
| [`"augmented"`](#th-ct-augmented) | below `contact_tol` times the size of a facet (1e-4) | accurate forces, friction |
| [`"lagrange"`](#th-ct-lagrange) | none, to round-off | small sliding; small or medium contact surfaces |

The stiffness of a pair is, per unit area, `penalty` x E / h: E is the modulus of the master (of the slave on a
rigid body) and h the size of the slave facets. `penalty` has thus no unit; it is 10 by default, 1 with
`"lagrange"`.

| Other keywords | Default | Choice |
|---|---|---|
| [`friction`](#th-ct-friction) | none | the coefficient $\mu$, one number or one per node |
| [`sliding`](#th-ct-large) | `"small"` | `"large"` searches the pairs again at each increment, between two meshed surfaces |
| [`gap`](#th-ct-gap) | that of the geometry | a number (negative: an interference), one per node, or a function of the coordinates |
| [`drive`](#th-ct-steady), `omega`, `axis`, `centre` | none | the surface of the master moves though its mesh does not: a belt, a turning disc |

A cube pressed on a floor, by each method. The normal forces balance the reaction of the press:

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

a = 0.1
corners = a * np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
mesh = dj.model.Mesh(corners, {"hex8": np.arange(8)[None]},
                     node_sets={"bottom": np.arange(4), "top": np.arange(4, 8)})


def cube(**contact):
    """The cube pressed by 0.1 mm on a rigid floor."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("seat", slave="bottom", master="floor", **contact)
    setup.displacement("press", nodes="top", x=0.0, y=0.0, z=-1e-4)
    return setup.build()


for method in ("penalty", "augmented", "lagrange"):
    result = dj.analysis.static_analysis(cube(method=method))
    seat = result.contact["seat"]
    reaction = -float(result.reactions[4:, 2].sum())
    print(method, reaction, float(seat.gap.min()))
    assert abs(float(seat.normal.sum()) / reaction - 1) < 1e-10
    assert seat.gap.min() > {"penalty": -1e-5, "augmented": -1e-4 * a,
                             "lagrange": -1e-15}[method]
```

With the default penalty the cube enters the floor by 10 µm, a tenth of the imposed motion: raise `penalty`, or take
another method.

## The results

`result.contact` is a {py:class}`~dyna_jax.model.ContactState`, and `result.contact["seat"]` the part of one contact
([their definitions](#th-ct-outputs)):

| Field | Shape | Meaning |
|---|---|---|
| `gap`, `pressure` | `[n_pairs]` | the gap (negative: penetration) and the pressure |
| `normal`, `tangential` | `[n_pairs]`, `[n_pairs, d]` | the forces of each pair |
| `traction`, `slip` | `[n_pairs, d]` | the tangential force per area, and the slip on the master |
| `status` | `[n_pairs]` | 0 open (`dj.model.OPEN`), 1 stuck (`STUCK`), 2 sliding (`SLIDING`) |
| `force`, `energy` | `[n_nodes, d]`, `[]` | the forces on the nodes, the elastic energy of the pairs |

`structure.contact_nodes[structure.contact_pairs("seat")]` gives the slave node of each pair.

## Friction

The slip of each pair is carried from an increment of a load path to the next: give the loads in the order in which
they are applied. Where pairs slide, the tangential force is $\mu N$:

```python
rough = dj.analysis.static_analysis(cube(method="augmented", friction=0.2))
seat = rough.contact["seat"]
ratio = jnp.linalg.norm(seat.tangential, axis=-1) / seat.normal
print(seat.status, ratio)
assert float(ratio.max()) < 0.2 * (1 + 1e-8)
```

With `drive=`, the matter of the master moves under the slave at this velocity: the closed pairs slide steadily, with
the force $\mu N$ along it. This is the sliding state that a brake squeal study linearizes
({doc}`/analyses/complex_modes`).

## The derivatives

Every value of the tables above is a named value ({doc}`index`): the penalty, the friction, the gap, the drive, the
place and the shape of a rigid body. Here, the force of the press against the height of the floor:

```python
structure = cube(method="augmented")


def force(height):
    point = jnp.array([0.0, 0.0, 1.0]) * height
    pressed = dj.analysis.static_analysis(structure, {"floor.point": point},
                                          contact_tol=1e-10)
    return pressed.contact["seat"].normal.sum()


slope = jax.grad(force)(0.0)
assert abs(slope / (force(0.0) / 1e-4) - 1) < 1e-6        # linear while it is closed
```

Take `contact_tol=1e-10` for a derivative of the augmented method: at the default tolerance its error is about 3e-5.
Where a pair opens, closes or starts to slide, the derivative is that of one side. More: {doc}`/differentiability`.

## Limits

- Small strains, and no contact on the nodes of shells and beams.
- Node to facet, in one pass: take the finer surface as the slave. No contact of a surface with itself.
- Each body must be held by its supports, not by the contact alone.
- On a sphere or a cylinder the gap is linearized about the initial position: an error of $|u_t|^2 / 2R$.
- Large sliding: in one increment, a node slides by less than a facet of the master.
- The implicit transient takes the three methods, central differences the penalty alone, and reduced models keep their
  contacts ({doc}`reduced_models`).
- `"lagrange"` factorizes on the host, also when the rest runs on a GPU; in a time step, keep its penalty below 1e4.
- Along a path with friction, take second derivatives by `jax.jacfwd(jax.grad(f))`.

## Signature

:::{dropdown} `Setup.contact`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.contact
   :no-index:
```
:::

:::{dropdown} `Setup.rigid`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.rigid
   :no-index:
```
:::

:::{dropdown} `ContactState`
```{eval-rst}
.. autoclass:: dyna_jax.model.ContactState
   :no-index:
   :no-members:
```
:::
