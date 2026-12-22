<!-- Written by tools/site/examples.py from examples/basic_examples/01_modal_plate.ipynb (run dd5a8d2dceefc69d): edit the notebook. -->
# Modal analysis of a plate

{repo}`Notebook on GitHub <examples/basic_examples/01_modal_plate.ipynb>` · {download}`Download it <../../../examples/basic_examples/01_modal_plate.ipynb>` · {repo}`plate_2d.msh <examples/geom_basic/plate_2d.msh>` · {repo}`plate_2d.geo <examples/geom_basic/plate_2d.geo>`

A steel plate of 1 m × 0.5 m × 5 mm, meshed with quad4 shells (`../geom_basic/plate_2d.geo`,
20 × 10 elements), simply supported on its four edges. We compute its first natural modes
and compare the frequencies with Kirchhoff's solution for a simply supported thin plate:

$$f_{mn} = \frac{\pi}{2}\left(\frac{m^2}{a^2} + \frac{n^2}{b^2}\right)\sqrt{\frac{D}{\rho h}},
\qquad D = \frac{E h^3}{12(1-\nu^2)}$$

where $m$ and $n$ are the numbers of half-waves along $x$ and $y$.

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

MESH = "../geom_basic/plate_2d.msh"            # meshed from plate_2d.geo (gmsh)
LX, LY, T = 1.0, 0.5, 0.005                     # plate sides and thickness (m)
E, NU, RHO = 210e9, 0.3, 7850.0                 # steel (Pa, -, kg/m3)
N_MODES = 8                                     # number of computed modes
```

## Model setup

The gmsh file holds the components (physical groups) `plate`, `left_edge`, `right_edge`,
`bottom_edge`, `top_edge` and `corner`. `skip_elements={"line"}` keeps the edges as node sets
without turning them into elements. The quad4 lying in z = 0 become shells through
`formulation="shell"`; the simple support blocks the translations of the edges and leaves the
rotations free.

```{code-block} python

deck = dj.exchange.read_deck(MESH, units="m", skip_elements={"line"})
mesh = dj.model.Mesh.from_deck(deck)
model = dj.model.Setup(mesh)
model.material("steel", E=E, nu=NU, rho=RHO)
model.elements("plate", cells="plate", formulation="shell", thickness=T)   # shells
EDGES = ["left_edge", "right_edge", "bottom_edge", "top_edge"]
model.displacement("support", nodes=EDGES, x=0.0, y=0.0, z=0.0)   # simple support
structure = model.build()
print(f"{mesh.n_nodes} nodes, {mesh.n_cells} shells, "
      f"{structure.dofmap.n_free} free dofs")
```

```{code-block} text
:class: dj-output

231 nodes, 200 shells, 1206 free dofs
```

```{code-block} python

scene = dj.view.scene(structure)            # the model alone, no result
dj.view.show(scene)
```

```{image} images/01_modal_plate_01.png
:alt: Modal analysis of a plate, figure 1
```

## The natural modes

`modal_analysis(K, M, n)` gives the `n` lowest frequencies (`frequencies`, in Hz) and their
mode shapes (`modes`).

```{code-block} python

modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), N_MODES)
f_fe = np.asarray(modes.frequencies)
print("frequencies (Hz):", np.round(f_fe, 2))
```

```{code-block} text
:class: dj-output

frequencies (Hz): [ 62.05  99.36 163.1  218.78 255.71 255.71 318.81 380.83]
```

## Comparison with Kirchhoff

The analytical frequencies are sorted in increasing order. Modes (2, 2) and (4, 1) have the
same frequency for a = 2b: the pair is double, and its two modes come in any order.

```{code-block} python

D = E * T**3 / (12 * (1 - NU**2))                     # bending stiffness (N m)


def kirchhoff(m, n):
    return np.pi / 2 * ((m / LX)**2 + (n / LY)**2) * np.sqrt(D / (RHO * T))


pairs = sorted(((m, n) for m in range(1, 9) for n in range(1, 5)),
               key=lambda mn: kirchhoff(*mn))[:N_MODES]
f_ana = np.array([kirchhoff(m, n) for m, n in pairs])
error = 100 * (f_fe / f_ana - 1)
print(" (m, n)   Kirchhoff (Hz)   FE (Hz)   error")
for (m, n), fa, fe, e in zip(pairs, f_ana, f_fe, error):
    print(f" ({m}, {n})   {fa:12.2f}   {fe:9.2f}   {e:+.2f} %")
```

```{code-block} text
:class: dj-output

 (m, n)   Kirchhoff (Hz)   FE (Hz)   error
 (1, 1)          61.46       62.05   +0.96 %
 (2, 1)          98.34       99.36   +1.04 %
 (3, 1)         159.81      163.10   +2.06 %
 (1, 2)         208.98      218.78   +4.69 %
 (2, 2)         245.86      255.71   +4.01 %
 (4, 1)         245.86      255.71   +4.01 %
 (3, 2)         307.32      318.81   +3.74 %
 (5, 1)         356.49      380.83   +6.83 %
```

```{code-block} python

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4))
k = np.arange(1, N_MODES + 1)
ax.plot(k, f_ana, "o-", label="Kirchhoff")
ax.plot(k, f_fe, "x", ms=9, label="dyna_jax, quad4 shells")
ax.set(xlabel="mode", ylabel="frequency (Hz)", title="Natural frequencies")
ax.legend()
bx.bar(k, error)
bx.set(xlabel="mode", ylabel="error (%)", title="FE / Kirchhoff error")
for a in (ax, bx):
    a.grid(alpha=0.3)
fig.tight_layout()
plt.show()
```

```{image} images/01_modal_plate_02.png
:alt: Modal analysis of a plate, figure 2
```

The error grows with the mode rank: the 20 × 10 mesh puts fewer and fewer elements per
half-wave (only 4 for mode (5, 1)). To reduce it, refine `Nx` and `Ny` in `plate_2d.geo`
and mesh again.

## The mode shapes

One picture per mode, colored by the displacement (`step=` picks the mode, counted from 0).

```{code-block} python

scene = dj.view.scene(structure, modes)     # one step per mode
for k in range(4):
    dj.view.show(scene, step=k, size=(800, 450))
```

::::{div} dj-figures
```{image} images/01_modal_plate_03.png
:alt: Modal analysis of a plate, figure 3
```
```{image} images/01_modal_plate_04.png
:alt: Modal analysis of a plate, figure 4
```
```{image} images/01_modal_plate_05.png
:alt: Modal analysis of a plate, figure 5
```
```{image} images/01_modal_plate_06.png
:alt: Modal analysis of a plate, figure 6
```
::::

## See also

* {doc}`/analyses/modal`
* {doc}`/elements/shells`
* {doc}`/theory/structural_elements`
* {doc}`/theory/eigenproblems`
