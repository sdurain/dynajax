# Getting Started

Two small problems on one cantilever: first its deflection, its modes and their derivatives, then its
modulus recovered from a measured deflection. The blocks run one after the other; the `assert` lines check the
figures given in the text. DynaJAX is installed as {doc}`installation` says. Units are yours to choose, as long as
they are consistent; this page uses SI.

## A minimal cantilever

### The mesh

A steel bar 1 m long, of section 0.1 m x 0.05 m. A mesh is an array of nodes and, per cell type, an array of node
numbers. The bar has twenty cells along its length and one across:

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

L, B, H, n = 1.0, 0.1, 0.05, 20                  # length, width, height, cells
section = np.array([[0, 0], [B, 0], [B, H], [0, H]])
nodes = np.array([[x, y, z] for x in np.linspace(0, L, n + 1) for y, z in section])
cells = np.array([np.arange(4 * i, 4 * i + 8) for i in range(n)])

mesh = dj.model.Mesh(nodes, {"hex8": cells}).with_degree(2)
mesh = mesh.with_sets(node_sets={
    "root": mesh.nodes_where(lambda x, y, z: np.isclose(x, 0)),
    "tip": mesh.nodes_where(lambda x, y, z: np.isclose(x, L))})
print(mesh.n_nodes, "nodes")                     # 248 nodes
```

`with_degree(2)` adds the middle nodes: a bar in bending needs quadratic cells, the linear ones are too stiff.
`with_sets` names the nodes that the supports and the loads use. Larger meshes come from a file ({doc}`/mesh/files`).

```{image} _static/reference/getting_started_mesh.png
:alt: The mesh of the cantilever, clamped at its left end and loaded at its right end
:width: 620px
```

### The model

The material, the support and the load are declared on the mesh, one call per line. `build` checks the model and
returns the structure that the analyses take:

```python
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("load", nodes="tip", z=-1e3, total=True)     # 1 kN in all
structure = setup.build()
```

Each number has a name, the one of its declaration and of its keyword: `"steel.E"`, `"load.z"`. The analyses take
other values by these names ({doc}`/models/index`).

### The deflection

```python
static = dj.analysis.static_analysis(structure)
tip = mesh.node_sets["tip"]
deflection = -static.displacement[tip, 2].mean()

E, G, A, inertia = 210e9, 210e9 / 2.6, B * H, B * H**3 / 12
theory = 1e3 * L**3 / (3 * E * inertia) + 1e3 * L / (5 / 6 * G * A)
print(f"{deflection * 1e3:.3f} mm, beam theory {theory * 1e3:.3f} mm")
assert abs(deflection / theory - 1) < 0.02
```

The theory is that of a beam with shear (Timoshenko). The model gives 1.506 mm and the theory 1.527 mm.

```{image} _static/reference/getting_started_deflection.png
:alt: The deflection along the cantilever, the nodes of the model on the curve of the beam theory
:width: 620px
```

### The modes

```python
modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 3)
print(modes.frequencies)                                  # Hz
beam = 1.8751**2 / (2 * np.pi) * np.sqrt(E * inertia / (7850.0 * A * L**4))
assert abs(modes.frequencies[0] / beam - 1) < 0.02
```

The first mode bends the bar in its thin direction, at 42.1 Hz (41.8 Hz for the beam without shear). The second bends
it in its wide direction, at 83.5 Hz, and the third, below, in the thin one again, at 261 Hz.

```{image} _static/reference/getting_started_mode.png
:alt: The third mode shape of the cantilever, a second bending mode
:width: 620px
```

### The gradient

A function that runs an analysis is differentiated by `jax.grad`. The deflection is proportional to $1/E$, so its
derivative is $-w/E$:

```python
def tip_deflection(E):
    result = dj.analysis.static_analysis(structure, {"steel.E": E})
    return -result.displacement[tip, 2].mean()


slope = jax.grad(tip_deflection)(210e9)
assert abs(slope / (-deflection / 210e9) - 1) < 1e-8
```

What can be differentiated, and how: {doc}`differentiability`.

### A batch of moduli

`jax.vmap` runs the same function on several values at once. Here, steel, titanium and aluminium:

```python
moduli = jnp.array([210e9, 114e9, 70e9])
deflections = jax.vmap(tip_deflection)(moduli)
assert jnp.allclose(deflections * moduli, deflection * 210e9, rtol=1e-8)
```

## A minimal identification

The bar is now of an unknown metal. Its tip deflection is measured: which modulus gives it? The measurement is made
here with the model itself, for 70 GPa, so that the answer is known.

The unknown is $\theta = \ln(E / E_0)$, with $E_0$ a first guess: it has no unit and $E$ stays positive. The misfit is
the square of the relative difference between the computed and the measured deflection, and a few steps of
Newton's method on this difference, each one a division by its slope, bring it to zero:

```python
measured = tip_deflection(70e9)                           # the "experiment"
E0 = 210e9                                                # the first guess


def residual(theta):
    return tip_deflection(E0 * jnp.exp(theta)) / measured - 1


value_and_slope = jax.jit(jax.value_and_grad(residual))
theta, history = 0.0, []
for step in range(8):
    r, slope = value_and_slope(theta)
    history.append(float(E0 * jnp.exp(theta)))
    theta = theta - r / slope                             # Newton's step

identified = float(E0 * jnp.exp(theta))
print(f"E = {identified / 1e9:.4f} GPa")                   # 70.0000 GPa
assert abs(identified / 70e9 - 1) < 1e-6
```

```{image} _static/reference/getting_started_identification.png
:alt: The modulus at each step, from the first guess of 210 GPa to 70 GPa
:width: 620px
```

The first step goes too far, to 28 GPa; the next ones reach 70 GPa to seven digits. With several unknowns and several
measurements, the residual is a vector and `jax.jacfwd` or `jax.jacrev` gives its Jacobian: the optimizer stays yours,
or SciPy's. The theory is in {doc}`/theory/inverse_problems`, and a field of 450 moduli is identified in
{doc}`/differentiability`.

## Where next

- {doc}`/models/index`: how a model is declared, and the values that an analysis can change.
- {doc}`/analyses/index`: the static, modal, harmonic and transient analyses.
- {doc}`/models/contact`: contact and friction.
- {doc}`/mesh/files`: a mesh from gmsh, Abaqus, Nastran or Ansys.
