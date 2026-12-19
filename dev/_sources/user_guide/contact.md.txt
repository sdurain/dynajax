# Contact and friction

A contact pairs the nodes of a **slave** surface with a **master**: a rigid body or a
meshed surface. The pairs are found once at the build (node to facet, one pass); the
contact law is then a differentiable function of the displacements and of the named
values. The theory is in {doc}`/theory/contact`.

```text
Setup.rigid(name, *, point, normal=None, radius=None, axis=None, shape="plane",
            angle=None, rotation_axis=None)
Setup.contact(name, slave, master, *, penalty=None, method="penalty", friction=None,
              sliding="small", gap=None, drive=None, omega=None, axis=None,
              centre=None)
```

## Masters

| Master | Declared by | Named values | Notes |
|---|---|---|---|
| rigid plane | `rigid(name, point=, normal=)` (`shape="plane"`, default) | `"<name>.point"`, `"<name>.normal"` | the normal points out of the rigid body, towards the slave; a line in 2D |
| rigid sphere | `rigid(name, shape="sphere", point=, radius=)` | `"<name>.point"`, `"<name>.radius"` | a circle (rigid cylinder) in 2D |
| rigid cylinder | `rigid(name, shape="cylinder", point=, axis=, radius=)` | `"<name>.point"`, `"<name>.axis"`, `"<name>.radius"` | 3D only: a bolt, a shaft, a roller |
| turning rigid | `angle=` (radians) and `rotation_axis=` (3D) | `"<name>.angle"`, `"<name>.rotation_axis"` | turned about its point; a path makes it turn |
| deformable surface | a region of facets, sharing no node with the slave | | the facets of solids (tri3, quad4, tri6, quad8) or the edges of planar cells |

A rigid body moves exactly by its values (a path, `jax.vmap`, `jax.grad`), and its friction
drags the slave by its rigid motion. Against a sphere or a cylinder the slave is in small
sliding, its gap linearized at its initial position.

## Keywords of a contact

| Keyword | Default | Meaning |
|---|---|---|
| `penalty` | `None`: 10 for `"penalty"` and `"augmented"`, 1 for `"lagrange"` | dimensionless: the stiffness of a pair is penalty E / h (E of the master, h the size of the slave facets); a number or one value per node |
| `method` | `"penalty"` | `"penalty"`: the law of the pairs; `"augmented"`: augmented Lagrangian, a multiplier per pair updated until the penetration is below `contact_tol` h; `"lagrange"`: Lagrange multipliers, exact to round-off, small sliding only |
| `friction` | `None` | Coulomb's coefficient mu, a number or one per node, the value `"<name>.friction"` |
| `sliding` | `"small"` | `"small"`: pairs and closest points fixed at the build; `"large"`: searched again at each increment between two meshed surfaces |
| `gap` | `None` | the initial gap of each slave node (negative: an interference), a number, a field, one value per slave node, or a function of their coordinates |
| `drive` | `None` | the material velocity of the master surface, which moves while its mesh does not (a belt, a disc): a vector, a field, or `"rotation"` |
| `omega`, `axis`, `centre` | `None` | with `drive="rotation"`: the angular velocity (rad/s, right-hand rule about `axis`) and a point of the axis |

`contact_tol` (`static_analysis`, `transient_settings`, 1e-4 by default) is the
tolerance of the augmented Lagrangian. The build says at INFO level what each contact
took: the pairs, the largest distance to a closest point, the gap of the geometry and
the stiffness of a pair; `print(structure)` shows it.

## A block on a rigid floor

The block is pressed by an imposed displacement of its top face. The contact forces
balance the reaction of the top face, for each method; the penalty lets the block
penetrate by its pressure over penalty E / h, the augmented Lagrangian to `contact_tol`
h, the multipliers not at all.

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells, node (i, j, k) numbered i + (nx+1) (j + (ny+1) k)."""
    x, y, z = (np.linspace(0.0, s, n + 1) for s, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nodes = nodes.transpose(2, 1, 0, 3).reshape(-1, 3)
    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    corners = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
               n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1),
               n(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


mesh = box_mesh(2, 2, 2, 0.1, 0.1, 0.1)
z = mesh.nodes[:, 2]
top = np.flatnonzero(np.isclose(z, 0.1))
mesh = mesh.with_sets(node_sets={"top": top,
                                 "bottom": np.flatnonzero(np.isclose(z, 0.0))})


def block(**contact):
    """The block pressed by 0.1 mm onto a rigid floor."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("seat", slave="bottom", master="floor", **contact)
    setup.displacement("press", nodes="top", x=0.0, y=0.0, z=-1e-4)
    return setup.build()


h = 0.05                                               # size of the slave facets
for method in ("penalty", "augmented", "lagrange"):
    result = dj.analysis.static_analysis(block(method=method))
    seat = result.contact["seat"]
    reaction = -float(result.reactions[top, 2].sum())
    balance = abs(float(seat.normal.sum()) / reaction - 1)
    penetration = -float(seat.gap.min())
    print(f"{method:9s} force {reaction:.6e} N, penetration {penetration:.1e} m")
    assert balance < 1e-10                             # equilibrium; measured 5e-16
    if method == "augmented":
        assert penetration < 1e-4 * h                  # contact_tol h; measured 1.3e-8
```

The penalty block penetrates by 5.1e-6 m, 5 % of the imposed motion, and is 5 % softer
than the exact contact: raise `penalty`, or take `"augmented"` (1 to 3 updates of the
multipliers with the default penalty) or `"lagrange"`.

## Outputs

`result.contact` is a `ContactState`; `result.contact[name]` is the state of the pairs
of one contact.

| Field | Shape | Meaning |
|---|---|---|
| `gap` | `[n_pairs]` | normal gap, negative when penetrating |
| `pressure` | `[n_pairs]` | contact pressure |
| `normal`, `tangential` | `[n_pairs]`, `[n_pairs, d]` | normal force and tangential force of each pair |
| `traction` | `[n_pairs, d]` | the force per area |
| `slip` | `[n_pairs, d]` | the plastic slip of the friction |
| `status` | `[n_pairs]` | `dj.model.OPEN` (0), `STUCK` (1), `SLIDING` (2); frictionless closed pairs are sliding |
| `force`, `energy` | | the nodal contact forces and the energy of the contact |

`structure.contact_nodes[structure.contact_pairs(name)]` gives the slave node of each
pair, and `structure.contact_state(u, values)` evaluates the state at any displacement.

## Friction

With `friction=mu`, the tangential stiffness of a pair is its normal one and its
tangential force is bounded by mu times the normal force (Coulomb). The friction is
history: along a load path the slip of each pair goes from an increment to the next.
The equilibrium is then solved by a damped Newton with BiCGStab (the tangent is not
symmetric where pairs slide).

```python
rough = dj.analysis.static_analysis(block(method="augmented", friction=0.3))
seat = rough.contact["seat"]
print(seat.status)                          # 1: stuck, 2: sliding
ratio = jnp.linalg.norm(seat.tangential, axis=-1) / seat.normal
assert float(ratio.max()) <= 0.3 * (1 + 1e-8)   # inside the cone; measured at mu
```

`drive=` gives the material velocity of the master surface (a belt, or a disc turning
without its mesh turning, `drive="rotation"` with `omega=`): a closed pair then slides
steadily with the force mu N along the drive. It needs `friction=` and small sliding. The
complex eigenvalue analysis of a brake linearizes such a sliding equilibrium:

```text
pressed = dj.analysis.static_analysis(structure)          # a disc driven by omega
lin = dj.analysis.linearize(structure, pressed, slip_damping=True)
modes = dj.analysis.modal_analysis(
    lin.stiffness, lin.mass, 20, C=lin.damping,
    settings=dj.analysis.modal_settings(symmetric=False))
unstable = modes.eigenvalues.real > 0                     # squeal
```

## Contact in time and in reduced models

The implicit transient takes every method (the augmented one to `contact_tol` of the
largest force at every step); central differences take the penalty only, with the
lumped mass. A reduced model keeps the contact dofs ({doc}`reduction`), and a static or
transient analysis of it takes its contacts.

:::{admonition} Differentiability
:class: dj-differentiable

The penalty, the friction coefficient, the gap, the drive, and the position, normal,
radius and angle of a rigid body are named values: `jax.grad`, `jax.jvp` and `jax.vmap` take
them. The pairing, the method, the sliding mode and the presence of friction are static.
The contact law is non-smooth where a pair opens, closes, or passes from stuck to
sliding: a derivative there is one-sided. With `method="augmented"` the derivatives are
those of the converged multipliers: at the default `contact_tol=1e-4` they are accurate
to about 3e-5 only; give `contact_tol=1e-10` for derivatives (4e-12). Second derivatives
in reverse-over-reverse fail along a path with friction: use `jax.jacfwd(jax.grad(f))`.
:::

## Limits

- Small strains only. Contact is refused with rotational dofs (shells, beams).
- Node to facet, one pass: the patch test fails on non-matching meshes, so take the
  finer surface as the slave. No mortar, no two-pass, no self-contact.
- Sphere and cylinder masters: linearized gap, an error of |u_t|^2 / (2 R), R the radius.
- Each body must be held by its supports, not by the contact alone (K invertible).
- `"lagrange"`: small sliding only, its bordered system factorized on the host (on the
  GPU with a WARNING); keep its penalty at most about 1e4 in a time step.
- Large sliding: an increment may slide a slave by less than a facet of its master; the
  search runs on the host.
- With friction a hard increment may need more than 50 Newton steps.
