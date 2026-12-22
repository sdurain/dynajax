# Shells

A thin body, meshed by its middle surface. The normals stay straight and may tilt (Reissner and Mindlin): the strain at
the height $\zeta$ is that of the membrane and of the bending,

$$ \varepsilon = \varepsilon^m + \zeta\, \kappa, \qquad -t/2 \le \zeta \le t/2, $$

with a constant shear through the thickness $t$. Each node has three displacements and three rotations. The theory:
[the shells](#th-se-shells).

::::{div} dj-figures

:::{figure} /_static/reference/shell_quad4.svg
:alt: quad4: 4 nodes
:class: dark-light

quad4: 4 nodes
:::

:::{figure} /_static/reference/shell_quad8.svg
:alt: quad8: 8 nodes
:class: dark-light

quad8: 8 nodes
:::

:::{figure} /_static/reference/shell_tri3.svg
:alt: tri3: 3 nodes
:class: dark-light

tri3: 3 nodes
:::

:::{figure} /_static/reference/shell_tri6.svg
:alt: tri6: 6 nodes
:class: dark-light

tri6: 6 nodes
:::

::::

The blue numbers are the order of the nodes in the connectivity, the orange points are the integration points.

| Cell | Surface | Take it for |
|---|---|---|
| quad8 | follows a curved surface, if its middle nodes lie on it | the first choice, above all on curved shells |
| quad4 | flat | plates and large models |
| tri6 | as quad8 | shapes that quadrilaterals do not mesh |
| tri3 | flat | the same, with more cells |

| Parameter | Default | Meaning |
|---|---|---|
| `thickness` | none, required | $t$, a number or one value per cell |
| `drilling` | 0.01 | the stiffness of the rotation about the normal, over that of the transverse shear |

A strip clamped at one end, under a force at the other:

```python
import numpy as np

import dyna_jax as dj

x, y = np.meshgrid(np.linspace(0, 1, 9), [0.0, 0.1])
i = np.arange(8)
mesh = dj.model.Mesh(np.c_[x.ravel(), y.ravel()],
                     {"quad4": np.c_[i, i + 1, i + 10, i + 9]},
                     node_sets={"left": [0, 9], "right": [8, 17]})
setup = dj.model.Setup(mesh)
setup.elements("strip", formulation="shell", thickness=0.01)
setup.material("steel", E=210e9, nu=0.0)
setup.displacement("clamp", nodes="left", x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
setup.force("tip", nodes="right", z=-1.0, total=True)
shell = setup.build()

u = dj.analysis.static_analysis(shell).displacement        # [n_nodes, 6]
theory = -1.0 / (3 * 210e9 * 0.1 * 0.01**3 / 12)           # F L^3 / 3 E I
assert abs(u[8, 2] / theory - 1) < 1e-2                    # measured 4e-3

state = shell.stress_state(u)
print(state.resultants[0].shape)                           # [cells, points, 8]
```

`stress_state` gives the stresses on the lower face, at the middle and on the upper face (`point_stress`), and the
forces and moments per unit length (`resultants`).

## Limits

- Isotropic material, constant thickness in a cell, the nodes on the middle surface.
- No contact, no central differences.
- A shell and a solid that share nodes make a hinge: the solid does not hold the rotations. Use a `connection` or a
  `bond` ({doc}`/models/supports_and_loads`).
- A mesh in $z = 0$ is planar until its first shell: declare the shells before the supports and the loads.
- A strip of quad8 or tri6 that twists, or whose section is curved, needs three cells across its width; the build gives
  a warning.
- A thick flat facet that twists strongly needs `drilling=0.1`.

The keywords are those of `Setup.elements`, in {doc}`index`. The matrices of one cell are functions of
{py:mod}`dyna_jax.elements.shell`.
