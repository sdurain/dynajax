# Boundary conditions, loads and relations

Supports, imposed motions, loads and kinematic relations are declarations of the
{py:class}`~dyna_jax.model.Setup`, each on a region ({doc}`mesh`). Their numbers are
named values; their regions and components are static. The theory of the supports and
of the elimination of relations is in {doc}`/theory/finite_elements`.

## Declarations

| Declaration | What it does | Named values |
|---|---|---|
| `displacement(name, nodes, *, x, y, z, rx, ry, rz, x_force, y_force, z_force, phase, frame)` | prescribes the components given: 0 is a support, another value an imposed displacement | `"<name>.x"`, ..., `"<name>.z_force"`, `"<name>.phase"` |
| `force(name, nodes, *, x, y, z, rx, ry, rz, total=False, phase, frame)` | nodal forces and moments; `total=True` splits one number equally over the nodes | `"<name>.x"`, ... |
| `pressure(name, facets, *, p, phase=None)` | a pressure normal to facets, positive into the material | `"<name>.p"` |
| `gravity(name, cells=None, *, x, y, z, phase)` | an acceleration of the cells, the load rho g | `"<name>.x"`, ... |
| `constraint(name, terms, *, value=0.0)` | a linear relation sum c_i u_i = v between dofs | `"<name>.value"` |
| `connection(name, nodes, reference, *, kind="rigid", components=None, weights=None)` | ties nodes to one reference node, rigidly or by their mean motion | none |
| `bond(name, slave, master, *, components=None)` | ties two surfaces whose meshes do not match | none |
| `frame(name, *, axes=None, origin=None, axis=None, shape="rectangular")` | a local frame for the components of displacements, forces and initial velocities | none (static) |
| `initial_velocity(name, nodes, *, x, y, z, rx, ry, rz, frame)` | the velocity at the start of a transient analysis ({doc}`dynamics`) | `"<name>.x"`, ... |

Each value is a number or a field: one per node `[n_nodes]` for displacements, forces
and velocities, one per cell `[n_cells]` for pressures and gravities.

- `phase` (radians) is the phase of a load or an imposed motion in a harmonic analysis
  ({doc}`dynamics`); static and transient analyses ignore it. Without it the load is in
  phase and has no named value.
- A dof that an earlier `displacement` prescribes stays with it (said at INFO level). A
  force whose dofs are all prescribed is refused.
- The components on prescribed dofs are reactions: `result.reactions`.

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj


def box_mesh(nx, ny, nz, lx, ly, lz, origin=(0.0, 0.0, 0.0)):
    """A box of hex8 cells, node (i, j, k) numbered i + (nx+1) (j + (ny+1) k)."""
    x, y, z = (np.linspace(0.0, s, n + 1) for s, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nodes = nodes.transpose(2, 1, 0, 3).reshape(-1, 3) + np.asarray(origin)
    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    corners = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
               n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1),
               n(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


mesh = box_mesh(4, 1, 1, 1.0, 0.1, 0.1)
x = mesh.nodes[:, 0]
root, tip = np.flatnonzero(np.isclose(x, 0.0)), np.flatnonzero(np.isclose(x, 1.0))
mesh = mesh.with_sets(node_sets={"root": root, "tip": tip})


def bar(nu=0.0):
    """A setup of the bar, clamped at its root."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=nu, rho=7850.0)
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    return setup
```

An imposed displacement and its reaction: a bar of section A = 0.01 stretched by
1e-4 over its length L = 1 carries E A delta / L.

```python
setup = bar()
setup.displacement("stretch", nodes="tip", x=1e-4)
result = dj.analysis.static_analysis(setup.build())
reaction = float(result.reactions[tip, 0].sum())
print(f"reaction {reaction:.6f} N, E A delta / L {210e9 * 0.01 * 1e-4:.6f} N")
assert abs(reaction / (210e9 * 0.01 * 1e-4) - 1) < 1e-9   # uniform: measured 4e-16
```

## Pressures and gravity

A pressure loads facets: a part or an element set gives the facets of its skin, a node
set the skin facets whose nodes all belong to it, a facet set its facets ({doc}`mesh`).
Its load is -p t int N_a n dS on node a, n outward; on shells the facets are the cells
themselves; in a plane model t is the thickness, in axisymmetry the load is that of the
whole revolution. The facets are those of the initial geometry. Gravity is rho g on the
cells, whose materials need `rho`; in axisymmetry only along the axis y.

## Supports driven by a force

`x_force`, `y_force`, `z_force` in place of `x`, `y`, `z`: the nodes of the region move
together along that component, one unknown for all of them, pushed by that total force.
It is a bench that presses a part by a force. The build writes it as linear relations,
each node equal to the first node of the region.

```python
setup = bar()
setup.displacement("press", nodes="tip", z_force=-1e3)
result = dj.analysis.static_analysis(setup.build())
descent = result.displacement[tip, 2]
print(descent)
assert float(jnp.ptp(descent)) < 1e-15            # one unknown for the region
```

## Linear relations

`constraint(name, terms, value=0.0)` writes sum_i c_i u_i = v, exactly, by master-slave
elimination, in every analysis. `terms` is a list of at least two `(nodes, component,
coefficient)`; **the first term is the slave**, the others its masters. A region of
several nodes writes the equation at each of them. The coefficients are static; `value`
is the named value `"<name>.value"`. The same relation as the support above, in three
lines:

```python
setup = bar()
reference, others = tip[:1], tip[1:]
setup.constraint("flat", [(others, "z", 1.0), (reference, "z", -1.0)])
setup.force("push", nodes=reference, z=-1e3)
tied = setup.build()
descent = dj.analysis.static_analysis(tied).displacement[tip, 2]
assert float(jnp.ptp(descent)) < 1e-15
print(sorted(tied.values))
```

Refused by the build: a slave prescribed by a displacement, a dof slave of two
equations, dependent equations, a free dof that no cell reaches.

## Connections

`connection(name, nodes, reference)` ties a region to **one** reference node, often a
point in no cell added by `Mesh.with_points`. A force, a moment or a displacement is
then applied at the reference node.

| `kind` | Relation | Use |
|---|---|---|
| `"rigid"` (default) | the nodes follow the rigid motion of the reference node, u_i = u_r + theta_r x (x_i - x_r); the reference node gets three rotations | a rigid grip, a rigid body |
| `"mean"` | the reference node follows the weighted mean motion of the nodes; its force spreads over them without stiffening them | a load spread on a face, a mean motion |

`components` restricts the tied components (a string of `"xyz"` and `"rx"`, `"ry"`,
`"rz"`); `weights` (mean only) is `None` (equal), `"area"` or one value per node. A mean
connection whose reference node is prescribed ties all the nodes together: a dense
block of (3 n)^2 nonzeros in K (a WARNING above 5 million).

```python
grip = mesh.with_points("RP", [[1.05, 0.05, 0.05]])
setup = dj.model.Setup(grip)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.connection("grip", nodes="tip", reference="RP")
setup.force("torque", nodes="RP", rx=50.0)                # a moment, N m
twisted = dj.analysis.static_analysis(setup.build())
print(twisted.displacement.shape)                         # rotations: 6 components
print(f"twist {float(twisted.displacement[grip.node_sets['RP'][0], 3]):.3e} rad")
```

## Bonds

`bond(name, slave, master)` ties two surfaces whose meshes do not match: each slave node
follows the point of the master facets that it projects on, u_s = sum_a N_a(xi_s) u_a,
exactly. **Take the finer mesh as the slave.** A slave node apart from the master keeps
its offset and turns with the surfaces. `components="z"` ties only z and lets the
surfaces slide along the others.

```python
lower = box_mesh(2, 1, 1, 0.4, 0.1, 0.1)
upper = box_mesh(3, 1, 1, 0.4, 0.1, 0.1, origin=(0.0, 0.0, 0.1))
nodes = np.r_[lower.nodes, upper.nodes]
n_lower = len(lower.nodes)
cells = np.r_[lower.cells["hex8"], upper.cells["hex8"] + n_lower]
ids, (xs, ys, zs) = np.arange(len(nodes)), nodes.T
stack = dj.model.Mesh(nodes, {"hex8": cells}, node_sets={
    "lower_top": ids[(ids < n_lower) & np.isclose(zs, 0.1)],
    "upper_bottom": ids[(ids >= n_lower) & np.isclose(zs, 0.1)],
    "root": ids[np.isclose(xs, 0.0)],
    "end": ids[(ids >= n_lower) & np.isclose(xs, 0.4)]})

setup = dj.model.Setup(stack)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.bond("glue", slave="upper_bottom", master="lower_top")   # 4 cells on 3
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("load", nodes="end", z=-1e3, total=True)
u = np.asarray(dj.analysis.static_analysis(setup.build()).displacement)

gap = 0.0                       # slave against the master interpolated on its edges
for y in (0.0, 0.1):
    top, bottom = stack.node_sets["lower_top"], stack.node_sets["upper_bottom"]
    master, slave = top[np.isclose(ys[top], y)], bottom[np.isclose(ys[bottom], y)]
    master = master[np.argsort(xs[master])]
    for c in range(3):
        follow = np.interp(xs[slave], xs[master], u[master, c])
        gap = max(gap, float(np.abs(u[slave, c] - follow).max()))
print(f"largest gap {gap:.1e} m for a displacement of {np.abs(u).max():.1e} m")
assert gap < 1e-15                                         # measured 1e-22
```

The transfer of forces is node to surface: across meshes that do not match, a uniform
stress is not exact at the interface. A slave finer than its master locks thin shells
held at both ends, silently (the docstring of `Setup.bond` gives the figures and the
remedy).

## Local frames

`frame(name, axes=...)` (rectangular: the axes as rows, `[d, d]` or one set per node) or
`frame(name, shape="cylindrical", origin=, axis=)` (radial, tangential, axial) gives
the components of the declarations that name it with `frame=name`: a support normal to
an inclined face, a radial interference, a torque by tangential forces. Each component
given is the relation e . u = v, exact in every analysis. The reactions stay in global
components. The axes are numbers of the build, not named values.

```python
c, s = np.cos(0.3), np.sin(0.3)
setup = bar(nu=0.3)
setup.frame("skew", axes=[[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
setup.displacement("roller", nodes="tip", z=0.0, frame="skew")   # slides on a ramp
setup.gravity("weight", z=-9.81)
u = dj.analysis.static_analysis(setup.build()).displacement[tip]
normal = u @ np.array([s, 0.0, c])                                # along z'
print(f"normal motion {float(jnp.abs(normal).max()):.1e} m")
assert float(jnp.abs(normal).max()) < 1e-15                       # measured 5e-24
```

## Imposed motion as a function of time

In a transient analysis the path may give an imposed displacement (or the value of a
relation) as a function of time, `{"time": t, "clamp.z": lambda t: ...}`: its velocity
and acceleration are those of the function (`jax.jvp`), exact at every step. Loads may be
functions of time too. Values of a contact, a material or a damping may not. See
{doc}`dynamics`.

:::{admonition} Differentiability
:class: dj-differentiable

The values of supports, imposed motions, forces, pressures, gravities, relations and
initial velocities are named values: `jax.grad`, `jax.jvp` and `jax.vmap` take them,
numbers or fields. The regions, the prescribed components, `total=`, the coefficients
of a relation, the kind and weights of a connection, the pairing of a bond and the axes
of a frame are static. Supports declared twice must agree in value; traced values under
`jax.jit` or `jax.vmap` are not compared.
:::

## Limits

- Connections and relations are linear: small rotations.
- A rigid connection is refused in a planar model (take `"mean"`) and in axisymmetry
  except along y.
- A bond's weights and offsets are those of the build: `Structure.with_nodes` refuses
  coordinates that move a slave node off its point. The rotations of a beam or a spring
  at a bonded node are not tied (a hinge, WARNING).
- In modal analyses, K and M keep the prescribed dofs at zero; the transient lifts
  imposed motions at each instant ({doc}`dynamics`).
