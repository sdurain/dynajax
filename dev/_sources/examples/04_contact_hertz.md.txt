<!-- Written by tools/site/examples.py from examples/basic_examples/04_contact_hertz.ipynb (run 7fda8a4298f16ebc): edit the notebook. -->
# Contact: penalty, Lagrange and augmented Lagrangian against Hertz

{repo}`Notebook on GitHub <examples/basic_examples/04_contact_hertz.ipynb>` · {download}`Download it <../../../examples/basic_examples/04_contact_hertz.ipynb>` · {repo}`hertz_2d.msh <examples/geom_basic/hertz_2d.msh>` · {repo}`hertz_2d.geo <examples/geom_basic/hertz_2d.geo>`

A polymer cylinder of radius R = 10 mm, pressed on a rigid plane, in plane strain. By
symmetry we mesh a quarter disc (`../geom_basic/hertz_2d.geo`), refined near the contact
point. The cut y = 0 moves down by δ = 0.05 mm; the rigid plane is y = −R.

**Hertz** (K. L. Johnson, *Contact Mechanics*, 1985, chapter 4): a cylinder under a load $P$
per unit length, on a rigid plane, touches over a half-width $b$ with an elliptical pressure:

$$b = \sqrt{\frac{4 P R}{\pi E^*}}, \qquad p_0 = \frac{2P}{\pi b}, \qquad
p(x) = p_0\sqrt{1 - x^2/b^2}, \qquad E^* = \frac{E}{1-\nu^2}$$

**The three contact methods** of `Setup.contact(..., method=)`:

* `"penalty"`: a spring of stiffness κ = c E / h per closed pair (c the `penalty` factor,
  h the facet size); the contact penetrates a little, less as c grows;
* `"lagrange"`: one multiplier per pair, the pressure; no penetration (up to round-off), at
  the cost of a bordered system;
* `"augmented"`: the penalty, plus multipliers updated until the penetration falls below
  `contact_tol` (relative to the facet size).

Hertz assumes b ≪ R (here b/R ≈ 0.05): the comparison holds to within a percent.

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

import time
MESH = "../geom_basic/hertz_2d.msh"             # meshed from hertz_2d.geo (gmsh)
R = 0.01                                        # cylinder radius (m)
E, NU, RHO = 3e9, 0.3, 1200.0                   # polymer (Pa, -, kg/m3)
DELTA = 5e-5                                    # imposed indentation of y = 0 (m)
METHODS = ("penalty", "lagrange", "augmented")
E_STAR = E / (1 - NU**2)                        # contact modulus, rigid plane
```

## Model setup

Components of the gmsh file: `disc` (the quad4), the edges `arc` (slave surface of the
contact), `axis` (x = 0, symmetry), `top` (y = 0, imposed indentation) and the node
`contact`. A node set gives the contact the edge facets whose nodes all belong to it. `rigid`
declares the plane, master of the contact; we build one model per method.

```{code-block} python

deck = dj.exchange.read_deck(MESH, units="m", skip_elements={"line"})
mesh = dj.model.Mesh.from_deck(deck)


def build_model(method):
    model = dj.model.Setup(mesh)
    model.material("polymer", E=E, nu=NU, rho=RHO)
    model.elements("disc", cells="disc", formulation="plane_strain")
    model.displacement("symmetry", nodes="axis", x=0.0)
    model.displacement("indentation", nodes="top", y=-DELTA)
    model.rigid("plane", point=(0.0, -R), normal=(0.0, 1.0))   # y = -R, toward the disc
    model.contact("support", slave="arc", master="plane", method=method)
    return model.build()


structures = {m: build_model(m) for m in METHODS}
s = structures["penalty"]
print(f"{mesh.n_nodes} nodes, {mesh.n_cells} quad4, {s.dofmap.n_free} free dofs, "
      f"{s.contact_nodes.size} contact pairs")
```

```{code-block} text
:class: dj-output

449 nodes, 404 quad4, 852 free dofs, 45 contact pairs
```

```{code-block} python

scene = dj.view.scene(s)                    # the model alone
dj.view.show(scene)
```

```{image} images/04_contact_hertz_01.png
:alt: Contact: penalty, Lagrange and augmented Lagrangian against Hertz, figure 1
```

## The analysis, method by method

`res.contact` gives, per pair (slave nodes `structure.contact_nodes`), the gap `gap`
(negative: penetration) and the pressure `pressure`, and per node the contact force `force`.
The quarter disc carries half the load of the cylinder: P = 2 Σ F. The half-width is read from
the second moment of the nodal forces, b² = 4 Σ F x² / Σ F (exact for the ellipse).

```{code-block} python

results = {}
print(f"{'method':10s} {'Newton':>6s} {'time':>7s} {'P (N/m)':>10s} "
      f"{'b / Hertz':>10s} {'p0 / Hertz':>10s} {'penetration':>12s}")
for method, structure in structures.items():
    start = time.perf_counter()
    res = jax.block_until_ready(dj.analysis.static_analysis(structure))
    duration = time.perf_counter() - start
    F = np.asarray(res.contact.force[:, 1])
    x = mesh.nodes[:, 0]
    P = 2 * F.sum()
    b = np.sqrt(4 * np.sum(F * x**2) / F.sum())
    b_h = np.sqrt(4 * P * R / (np.pi * E_STAR))
    p0_h = 2 * P / (np.pi * b_h)
    p_max = float(np.max(res.contact.pressure))
    penetration = max(-float(np.min(res.contact.gap)), 0.0)
    results[method] = res
    print(f"{method:10s} {int(res.iterations):6d} {duration:6.1f}s {P:10.4e} "
          f"{b / b_h:10.4f} {p_max / p0_h:10.4f} {penetration:10.2e} m")
```

```{code-block} text
:class: dj-output

method     Newton    time    P (N/m)  b / Hertz p0 / Hertz  penetration
penalty         7    2.4s 6.7242e+04     1.0047     0.9975   1.28e-07 m
lagrange        6    1.3s 6.7366e+04     1.0004     1.0007   1.37e-22 m
augmented      19    3.5s 6.7366e+04     1.0004     1.0007   3.30e-11 m
```

The time includes the compilation of the first call. The penalty (c = 10 by default) leaves
a penetration of about 0.1 µm; Lagrange leaves none, the augmented Lagrangian less than
`contact_tol`. All three give Hertz's half-width and maximum pressure.

## The contact pressure

```{code-block} python

fig, ax = plt.subplots(figsize=(9, 4.5))
xs = np.linspace(0.0, 1.0, 300)
reference = results["lagrange"]
P = 2 * float(np.sum(reference.contact.force[:, 1]))
b_h = np.sqrt(4 * P * R / (np.pi * E_STAR))
p0_h = 2 * P / (np.pi * b_h)
ax.plot(xs * b_h * 1e3, p0_h * np.sqrt(1 - xs**2) / 1e6, "k-", lw=2, label="Hertz")
styles = {"penalty": "o", "lagrange": "x", "augmented": "+"}
for method, res in results.items():
    x = mesh.nodes[np.asarray(structures[method].contact_nodes), 0]
    p = np.asarray(res.contact.pressure)
    order = np.argsort(x)
    ax.plot(x[order] * 1e3, p[order] / 1e6, styles[method], ms=8, label=method)
ax.set(xlim=(0, 1.6 * b_h * 1e3), xlabel="x (mm)", ylabel="pressure (MPa)",
       title="Contact pressure along the plane")
ax.grid(alpha=0.3)
ax.legend()
plt.show()
```

```{image} images/04_contact_hertz_02.png
:alt: Contact: penalty, Lagrange and augmented Lagrangian against Hertz, figure 2
```

## The penalty factor

The penalty stiffness is the named value `"support.penalty"`: it can be changed at solve time,
without rebuilding the model. The larger c, the smaller the penetration and the closer the
solution gets to Lagrange's.

```{code-block} python

FACTORS = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]
lagrange = results["lagrange"]
F_lag = np.asarray(lagrange.contact.force[:, 1]).sum()
penetrations, errors = [], []
for c in FACTORS:
    res = dj.analysis.static_analysis(structures["penalty"], {"support.penalty": c})
    penetrations.append(-float(np.min(res.contact.gap)))
    errors.append(abs(float(np.sum(res.contact.force[:, 1])) / F_lag - 1))
    print(f"c = {c:7.1f}: penetration {penetrations[-1]:.2e} m, "
          f"load P within {100 * errors[-1]:.3f} % of Lagrange")

fig, ax = plt.subplots(figsize=(8, 4))
ax.loglog(FACTORS, np.array(penetrations) / DELTA, "o-", label="penetration / δ")
ax.loglog(FACTORS, errors, "s-", label="|P / P_Lagrange − 1|")
ax.set(xlabel="penalty factor c", title="Convergence of the penalty toward Lagrange")
ax.grid(alpha=0.3, which="both")
ax.legend()
plt.show()
```

```{code-block} text
:class: dj-output

c =     0.3: penetration 3.78e-06 m, load P within 5.804 % of Lagrange
c =     1.0: penetration 1.23e-06 m, load P within 1.879 % of Lagrange
c =     3.0: penetration 4.21e-07 m, load P within 0.621 % of Lagrange
c =    10.0: penetration 1.28e-07 m, load P within 0.185 % of Lagrange
c =    30.0: penetration 4.26e-08 m, load P within 0.062 % of Lagrange
c =   100.0: penetration 1.28e-08 m, load P within 0.018 % of Lagrange
c =  1000.0: penetration 1.28e-09 m, load P within 0.002 % of Lagrange
```

```{image} images/04_contact_hertz_03.png
:alt: Contact: penalty, Lagrange and augmented Lagrangian against Hertz, figure 3
```

## The displacement field

```{code-block} python

scene = dj.view.scene(structures["lagrange"], results["lagrange"])
dj.view.show(scene, field="displacement", warp=None)
```

```{image} images/04_contact_hertz_04.png
:alt: Contact: penalty, Lagrange and augmented Lagrangian against Hertz, figure 4
```

## See also

* {doc}`/models/contact`
* {doc}`/theory/contact`
