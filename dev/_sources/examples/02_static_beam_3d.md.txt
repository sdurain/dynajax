<!-- Written by tools/site/examples.py from examples/basic_examples/02_static_beam_3d.ipynb (run d466b1e5e693d373): edit the notebook. -->
# Statics of a beam in 3D elements

{repo}`Notebook on GitHub <examples/basic_examples/02_static_beam_3d.ipynb>` · {download}`Download it <../../../examples/basic_examples/02_static_beam_3d.ipynb>` · {repo}`beam_3d.msh <examples/geom_basic/beam_3d.msh>` · {repo}`beam_3d.geo <examples/geom_basic/beam_3d.geo>`

A 1 m steel beam with a 0.1 m × 0.1 m square cross-section, meshed with hex8 hexahedra
(`../geom_basic/beam_3d.geo`, 40 × 4 × 4 elements). It is clamped at x = 0 and carries a
1 kN load along −z, spread over its face x = L. We compare with Timoshenko beam theory:

* the deflection $w(x) = \dfrac{F x^2 (3L - x)}{6EI} + \dfrac{F x}{\kappa G A}$, with
  $I = bh^3/12$, $A = bh$, $G = E / 2(1+\nu)$ and $\kappa = 5/6$;
* the bending stress on the top fiber $\sigma_{xx}(x) = \dfrac{F (L - x)}{I}
  \dfrac{h}{2}$ (tension).

```{code-block} python

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # shared GPU
import logging
import jax
import numpy as np
import matplotlib.pyplot as plt
import dyna_jax as dj
logging.basicConfig(level=logging.INFO)
CPU = jax.devices("cpu")[0]
jax.config.update("jax_default_device", CPU)      # small model: everything on the CPU

MESH = "../geom_basic/beam_3d.msh"              # meshed from beam_3d.geo (gmsh)
L, B, H = 1.0, 0.1, 0.1                         # length, width (y), height (z) (m)
E, NU, RHO = 210e9, 0.3, 7850.0                 # steel (Pa, -, kg/m3)
F = 1e3                                         # tip load, along -z (N)
```

## Model setup

Components of the gmsh file: `beam` (the hex8), the faces `clamp`, `tip`, `top`, `bottom`
and the node `sensor`. The faces are read as sets of nodes and of facets. `total=True` spreads
1 kN over the nodes of the face: without it, each node would carry the given value.

```{code-block} python

deck = dj.exchange.read_deck(MESH, units="m")
mesh = dj.model.Mesh.from_deck(deck)
model = dj.model.Setup(mesh)
model.material("steel", E=E, nu=NU, rho=RHO)
model.displacement("clamp", nodes="clamp", x=0.0, y=0.0, z=0.0)
model.force("load", nodes="tip", z=-F, total=True)   # 1 kN on the face
structure = model.build()
print(f"{mesh.n_nodes} nodes, {mesh.n_cells} hex8, "
      f"{structure.dofmap.n_free} free dofs")
```

```{code-block} text
:class: dj-output

1025 nodes, 640 hex8, 3000 free dofs
```

```{code-block} python

scene = dj.view.scene(structure)            # the model alone
dj.view.show(scene)
```

```{image} images/02_static_beam_3d_01.png
:alt: Statics of a beam in 3D elements, figure 1
```

## The static analysis

`static_analysis` gives the displacements of all nodes (`displacement`, [n_nodes, 3]) and the
support reactions (`reactions`). The sum of the reactions at the clamp balances the applied
load.

```{code-block} python

res = dj.analysis.static_analysis(structure)
u = np.asarray(res.displacement)
reaction = np.asarray(res.reactions)[mesh.node_sets["clamp"]].sum(axis=0)
print("reaction at the clamp (N):", np.round(reaction, 6))
```

```{code-block} text
:class: dj-output

reaction at the clamp (N): [  -0.    0. 1000.]
```

```{code-block} python

scene = dj.view.scene(structure, res)
dj.view.show(scene, field="displacement")       # magnitude, amplified deformed shape
dj.view.show(scene, field="von_mises")          # von Mises stress
```

::::{div} dj-figures
```{image} images/02_static_beam_3d_02.png
:alt: Statics of a beam in 3D elements, figure 2
```
```{image} images/02_static_beam_3d_03.png
:alt: Statics of a beam in 3D elements, figure 3
```
::::

## Comparison with Timoshenko

The deflection is read on the neutral axis (y = b/2, z = h/2), the stress σxx on the center
line of the top face (y = b/2, z = h).

```{code-block} python

I, A = B * H**3 / 12, B * H
G = E / (2 * (1 + NU))


def deflection(x):
    return F * x**2 * (3 * L - x) / (6 * E * I) + F * x / (5 / 6 * G * A)


x, y, z = mesh.nodes.T
axis = np.flatnonzero(np.isclose(y, B / 2) & np.isclose(z, H / 2))
axis = axis[np.argsort(x[axis])]
w_tip = -u[mesh.node_sets["tip"], 2].mean()
print(f"tip deflection: FE {w_tip * 1e3:.4f} mm, "
      f"Timoshenko {deflection(L) * 1e3:.4f} mm, "
      f"error {100 * (w_tip / deflection(L) - 1):+.2f} %")

sigma = np.asarray(structure.stress_state(res.displacement).stress)   # [n_nodes, 3, 3]
top = np.flatnonzero(np.isclose(y, B / 2) & np.isclose(z, H))
top = top[np.argsort(x[top])]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4))
xs = np.linspace(0, L, 200)
ax.plot(xs, deflection(xs) * 1e3, "k-", label="Timoshenko")
ax.plot(x[axis], -u[axis, 2] * 1e3, "o", ms=4, label="dyna_jax, hex8")
ax.set(xlabel="x (m)", ylabel="deflection (mm)", title="Deflection of the neutral axis")
bx.plot(xs, F * (L - xs) / I * H / 2 / 1e6, "k-", label="beam: M h / 2I")
bx.plot(x[top], sigma[top, 0, 0] / 1e6, "o", ms=4, label="dyna_jax, hex8")
bx.set(xlabel="x (m)", ylabel="σxx (MPa)", title="Stress on the top fiber")
for a in (ax, bx):
    a.grid(alpha=0.3)
    a.legend()
fig.tight_layout()
plt.show()
```

```{code-block} text
:class: dj-output

tip deflection: FE 0.1838 mm, Timoshenko 0.1920 mm, error -4.26 %
```

```{image} images/02_static_beam_3d_04.png
:alt: Statics of a beam in 3D elements, figure 4
```

The FE deflection is a little too small: the linear hexahedron with full integration is too
stiff in bending (shear locking). Near the clamp, the stress departs from the beam: the clamp
also blocks the lateral contraction (Poisson effect) that beam theory leaves free.

## Another integration rule

`elements(..., integration="bbar")` (hex8 only) softens the volumetric part of the element.
We rebuild the model with this option and compare the tip deflection.

```{code-block} python

model.elements("beam", cells="beam", integration="bbar")
res_bbar = dj.analysis.static_analysis(model.build())
w_bbar = -np.asarray(res_bbar.displacement)[mesh.node_sets["tip"], 2].mean()
for name, w in (("full integration", w_tip), ("bbar", w_bbar)):
    print(f"{name:22s} {w * 1e3:.4f} mm, error {100 * (w / deflection(L) - 1):+.2f} %")
```

```{code-block} text
:class: dj-output

full integration       0.1838 mm, error -4.26 %
bbar                   0.1892 mm, error -1.44 %
```

## See also

* {doc}`/analyses/static`
* {doc}`/mesh/files`
* {doc}`/elements/solids`
* {doc}`/theory/finite_elements`
