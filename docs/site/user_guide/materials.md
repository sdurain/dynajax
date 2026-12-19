# Materials and damping

A material is defined once by `Setup.material` (its law, its parameters, its density and
its damping) and given to cells by `Setup.assign`; `Setup.damping` damps the whole
structure. The laws are written as energies, their stresses and tangents obtained by
automatic differentiation ({doc}`/theory/constitutive_laws`).

```text
Setup.material(name, *, law=None, rho=None, damping_mass=None, damping_stiffness=None,
               **parameters)
Setup.assign(material, cells, *, name=None, frame=None)
Setup.damping(*, mass=0.0, stiffness=0.0, ratio=0.0)
```

## Laws

| `law` | Parameters | Notes |
|---|---|---|
| `None`, `"isotropic_elastic"` | `E`, `nu` | |
| `"orthotropic_elastic"` | `Ex`, `Ey`, `Ez`, `nu_xy`, `nu_yz`, `nu_xz`, `G_xy`, `G_yz`, `G_xz` | in the axes of its material (global, or a frame); refused on shells, and in axisymmetry without a frame |

Both laws are linear and elastic, in small strains. `rho` is optional: the mass and the
gravity need it. Each parameter is a number or one value per cell `[n_cells]`, and each
is a named value `"<material>.<parameter>"`.

- **Orthotropic**: `nu_ij = -eps_j / eps_i` under a stress along i alone (i, the first
  letter, is the loaded axis); a table that gives the other ratio converts by
  `nu_ij = p_ij E_i / E_j`. `G_ij` are the moduli of the engineering shear strains. A
  material whose stiffness is not positive definite is refused. The axes of the
  material are **the global axes x, y, z**, unless its assignment names a frame:
  `Setup.frame(name, axes=...)` (rectangular, the same axes everywhere or one set per node)
  or `shape="cylindrical"` (x_m radial, y_m hoop, z_m the axis, evaluated at each point of
  the rule), then `Setup.assign(material, cells, frame=name)`. The stresses in those axes:
  `structure.stress_state(u, frame="material")`.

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


mesh = box_mesh(2, 2, 2, 0.2, 0.1, 0.1)
faces = {f"{a}0": np.flatnonzero(np.isclose(mesh.nodes[:, i], 0.0))
         for i, a in enumerate("xyz")}
faces["x1"] = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.2))
left = mesh.cells_where(lambda x, y, z: x < 0.1)
right = np.setdiff1d(np.arange(8), left)
mesh = mesh.with_sets(node_sets=faces, element_sets={"LEFT": left, "RIGHT": right})
```

An orthotropic block pulled along x, held on three symmetry planes: the strain is
sigma / Ex along x and -nu_xy sigma / Ex along y.

```python
setup = dj.model.Setup(mesh)
setup.material("ply", law="orthotropic_elastic", Ex=140e9, Ey=10e9, Ez=10e9,
               nu_xy=0.3, nu_yz=0.4, nu_xz=0.3, G_xy=5e9, G_yz=3.6e9, G_xz=5e9,
               rho=1600.0)
setup.displacement("sx", nodes="x0", x=0.0)
setup.displacement("sy", nodes="y0", y=0.0)
setup.displacement("sz", nodes="z0", z=0.0)
setup.pressure("pull", facets="x1", p=-1e8)            # a traction of 100 MPa
ply = setup.build()

u = dj.analysis.static_analysis(ply).displacement
eps_x = float(u[faces["x1"], 0].mean()) / 0.2
eps_y = float(u[:, 1].min()) / 0.1
print(eps_x, 1e8 / 140e9, eps_y, -0.3 * 1e8 / 140e9)
assert abs(eps_x / (1e8 / 140e9) - 1) < 1e-9       # uniform stress: exact (1e-15)
assert abs(eps_y / (-0.3e8 / 140e9) - 1) < 1e-9    # measured 2e-15
```

The same ply with its fibres along y: a frame of the material whose axes, as rows in
global components, are x_m = y, y_m = -x, z_m = z. Pulled along x, the ply is now loaded
across its fibres and stretches by sigma / E_y; its contraction along the fibres is the
same as before (the reciprocity nu_yx / E_y = nu_xy / E_x).

```python
setup = dj.model.Setup(mesh)
setup.material("ply", law="orthotropic_elastic", Ex=140e9, Ey=10e9, Ez=10e9,
               nu_xy=0.3, nu_yz=0.4, nu_xz=0.3, G_xy=5e9, G_yz=3.6e9, G_xz=5e9)
setup.frame("fibres_along_y", axes=[[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
setup.assign("ply", cells=["LEFT", "RIGHT"], frame="fibres_along_y")
setup.displacement("sx", nodes="x0", x=0.0)
setup.displacement("sy", nodes="y0", y=0.0)
setup.displacement("sz", nodes="z0", z=0.0)
setup.pressure("pull", facets="x1", p=-1e8)
turned = setup.build()

u = dj.analysis.static_analysis(turned).displacement
eps_x = float(u[faces["x1"], 0].mean()) / 0.2
eps_y = float(u[:, 1].min()) / 0.1
print(eps_x, 1e8 / 10e9, eps_y, -0.3 * 1e8 / 140e9)
assert abs(eps_x / (1e8 / 10e9) - 1) < 1e-9        # sigma / E_y: measured 6e-16
assert abs(eps_y / (-0.3e8 / 140e9) - 1) < 1e-9    # -nu_xy sigma / E_x: 3e-15
```

## Assigning materials

`assign` gives a material to a region of cells or a list of them: one material on thirty
components is defined once and assigned in one line. The default name of an assignment
is `"<material>@cells"`; a second `assign` of the same material without `name=`
replaces the first.

| Rule | |
|---|---|
| One material, no `assign` | the material takes every cell |
| Precedence | an explicit `assign`, then the material of a part of the product tree, then the assignment of a model file (`"<material>@deck"`) |
| Overlap | two assignments never overlap (an error names both) |
| Cells left | once a model has an `assign`, cells without a material are refused, listed by part |
| Unused material | said at WARNING level |


## Damping

The damping matrix is Rayleigh's, cell by cell:

$$
\C = \alpha_g \M + \beta_g \K + \sum_c \left(\alpha_c \M_c + \beta_c \K_c\right)
$$ (eq-ug-rayleigh)

with the global coefficients of `Setup.damping(mass=alpha_g, stiffness=beta_g)` on every
cell, and those of each material, `damping_mass=alpha_c` and `damping_stiffness=beta_c`
of `Setup.material`, on the cells it is assigned to. Two components of one steel damped
otherwise are two materials. M and K are those of the analysis (consistent
or lumped mass). The damping ratio of a mode of circular frequency omega is
alpha / (2 omega) + beta omega / 2.

| Keyword | Named value | Unit | Meaning |
|---|---|---|---|
| `Setup.damping(mass=)` | `"damping.mass"` | 1/s | alpha on every cell |
| `Setup.damping(stiffness=)` | `"damping.stiffness"` | s | beta on every cell |
| `Setup.damping(ratio=)` | `"damping.ratio"` | none | modal damping ratio of every mode |
| `material(..., damping_mass=)` | `"<material>.damping_mass"` | 1/s | alpha of this material, added |
| `material(..., damping_stiffness=)` | `"<material>.damping_stiffness"` | s | beta of this material, added |

A second `Setup.damping` call replaces the first. The modal ratio is no matrix: only
the transient on the modes (`transient_settings(modes=n)`, {doc}`dynamics`) takes it,
as C_r = Phi^T C Phi + diag(2 zeta omega_j). The analyses on every dof (the transient
without `modes`, the harmonic analysis, `linearize`, `reduction.reduce`) refuse a ratio
that is not zero. A static analysis takes no damping.

```python
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0, damping_stiffness=2e-6)
setup.assign("steel", cells=["LEFT", "RIGHT"])
setup.damping(mass=1.5)
setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
damped = setup.build()
print(sorted(v for v in damped.values if "damping" in v))

K = damped.stiffness().todense()
M = damped.mass().todense()
C = damped.damping().todense()
error = float(jnp.abs(C - (1.5 * M + 2e-6 * K)).max() / jnp.abs(C).max())
print(f"C = 1.5 M + 2e-6 K to {error:.1e}")
assert error < 1e-12                                   # measured at round-off
```

`Structure.damping(values, lumped=False)` returns `None` for a model without damping.
The damping of a material on trusses, beams or shells is refused when the other cells of
the model are damped otherwise: they take one damping, on every cell or none.

:::{admonition} Differentiability
:class: dj-differentiable

Every parameter of a law, the density and every damping coefficient is a named value:
`jax.grad`, `jax.jvp` and `jax.vmap` take them, as numbers or fields per cell. The law
itself, the assignment
of the cells and the presence of a damping are static.
:::

## Limits

- Two laws, both linear and elastic in small strains: isotropic and orthotropic.
- The orthotropic law is refused on shells, and in axisymmetry without a frame of the
  material.
- Beams take an isotropic material only; shells too.
