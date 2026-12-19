# Elements

`Setup.elements` says what a group of cells computes: its formulation (solid, planar,
shell, beam, spring...), its integration rule and the values of its section. The material of the cells is declared apart ({doc}`materials`). The theory is in
{doc}`/theory/finite_elements` and {doc}`/theory/structural_elements`.

```text
Setup.elements(name, cells=None, *, formulation=None, integration=None,
               **parameters)
```

`cells` is a region ({doc}`mesh`), `None` for every cell. Declarations may not overlap.
A solid cell that no declaration covers is a solid; every planar cell and every
discrete cell (spring, mass) needs a declaration.

## Formulations

| `formulation` | Cells | Parameters (named values `"<name>.<keyword>"`) | dofs per node |
|---|---|---|---|
| `"solid"` (default of solid cells) | hex8, hex20, tet4, tet10 | none | 3 |
| `"plane_strain"` | quad4, quad8, tri3, tri6 in z = 0 | `thickness` (default 1.0) | 2 |
| `"plane_stress"` | same | `thickness` (default 1.0) | 2 |
| `"axisymmetric"` | same; x is the radius (x >= 0), y the axis | none (loads of the whole revolution) | 2 |
| `"shell"` | quad4, tri3 (flat facets), quad8, tri6 (curved) in a 3D model | `thickness` (required), `drilling` (default 1e-2) | 6 |
| `"truss"` | bar2, beam2 | `area` | 3 |
| `"beam"` | bar2, beam2 | `area`, `inertia_y`, `inertia_z`, `torsion`, `orientation` (required), `shear_y`, `shear_z` (optional) | 6 |
| `"spring"` | spring, bush (two nodes), spring1, bush1 (one node, grounded) | `axial`, `x`, `y`, `z` (at least one); rotational `rx`, `ry`, `rz` | 3, or 6 with rotations |
| `"point_mass"` | mass | `mass`; inertias `inertia_x`, `inertia_y`, `inertia_z` | 3, or 6 with inertias |

A model is planar when its cells are planar cells alone in z = 0 and no declaration
makes them shells; any other mesh is 3D. The formulation decides what a cell computes,
not its type: a `bar2` of a file may carry a bending section and be a beam.

## Integration

| `integration` | Rule of the stiffness | Cells |
|---|---|---|
| `"full"` (`None`, default) | Gauss 2x2x2 (hex8), 3x3x3 (hex20), 2x2 (quad4), 3x3 (quad8), 4 points (tet4), 14 (tet10), 3 (tri3), 7 (tri6) | all |
| `"reduced"` | Gauss 2x2x2 (hex20), 2x2 (quad8) | hex20, quad8; refused on hex8 and quad4; the simplices keep their one rule |
| `"bbar"` | 2x2x2 with the dilatation averaged over the cell (mean dilatation) | hex8 only |

The integration rule serves the stiffness, the strain energy, the internal forces and
the stresses at the points. The mass, the gravity and `cell_volume` keep the full rule.
The B-bar hex8 passes the patch test and lifts volumetric locking as nu tends to 0.5,
with no spurious mode; it stays as stiff as the full rule in bending (shear locking).
Every formulation is in small strains, eps = sym(grad u).

## A planar model

The example below is a plane-stress strip pulled by a uniform traction. The first block
also defines a NumPy helper for a rectangle of quad4 cells, used again further down.

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj


def plate_mesh(nx, ny, lx, ly):
    """A rectangle of quad4 cells in z = 0, node (i, j) numbered i + (nx+1) j."""
    x, y = np.meshgrid(np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1))
    nodes = np.c_[x.ravel(), y.ravel()]
    i, j = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny)))

    def n(i, j):
        return i + (nx + 1) * j

    quads = np.c_[n(i, j), n(i + 1, j), n(i + 1, j + 1), n(i, j + 1)]
    mesh = dj.model.Mesh(nodes, {"quad4": quads})
    return mesh.with_sets(node_sets={
        "left": mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0)),
        "right": mesh.nodes_where(lambda x, y, z: np.isclose(x, lx))})


mesh = plate_mesh(4, 2, 1.0, 0.2)
setup = dj.model.Setup(mesh)
setup.elements("plate", formulation="plane_stress", thickness=0.01)
setup.material("aluminium", E=70e9, nu=0.33)
setup.displacement("symmetry", nodes="left", x=0.0)
setup.displacement("pin", nodes=[0], y=0.0)
setup.pressure("pull", facets="right", p=-1e6)        # a traction of 1 MPa
strip = setup.build()

u = dj.analysis.static_analysis(strip).displacement
stretch = u[mesh.node_sets["right"], 0]
print(stretch, 1e6 / 70e9)
assert np.allclose(stretch, 1e6 / 70e9, rtol=1e-9)   # uniform stress: exact (1e-15)
```

A planar result has two components per node (x, y; r and z in axisymmetry).

## Shells

The planar cells of a 3D model are shells: Reissner-Mindlin, membrane and bending, six
dofs per node, small displacements, the nodes on the middle surface. quad4 and tri3 are
flat facets (MITC4, and DSG3 for the tri3); quad8 and tri6 follow the curvature of the
surface when their middle nodes lie on it. `thickness` has no default. `drilling` is
the penalty of the rotation about the normal, a fraction of the transverse shear
stiffness: 1e-2 by default; the docstring of `Setup.elements` recommends 0.1 for a thick
surface that twists strongly. A mesh in z = 0 becomes 3D at the first shell
declaration: declare the shells before the supports and the loads.

```python
mesh = plate_mesh(8, 1, 1.0, 0.1)
setup = dj.model.Setup(mesh)
setup.elements("strip", formulation="shell", thickness=0.01)
setup.material("steel", E=210e9, nu=0.0, rho=7850.0)
setup.displacement("clamp", nodes="left", x=0.0, y=0.0, z=0.0,
                   rx=0.0, ry=0.0, rz=0.0)
setup.force("tip", nodes="right", z=-1.0, total=True)
shell = setup.build()

u = dj.analysis.static_analysis(shell).displacement            # [n_nodes, 6]
w = float(u[mesh.node_sets["right"], 2].mean())
bending = -1.0 / (3 * 210e9 * 0.1 * 0.01**3 / 12)              # P L^3 / (3 E I)
print(f"tip {w:.6e}, beam theory {bending:.6e}, error {w / bending - 1:.2%}")
assert abs(w / bending - 1) < 1e-2                             # measured -0.38 %
```

Which cell to take: on a flat plate none of the four locks as it thins. Take quad8 where
the mesher can, above all on curved shells; a strip of quad8 or tri6 that twists, or
whose section is curved, needs at least three cells across its width (the build warns).
A solid and a shell that share nodes transmit translations only: the line of shared
nodes is a hinge (use a `connection` or a `bond`, {doc}`boundary_conditions`).

## Beams and trusses

In a 3D model, `bar2` and `beam2` cells of an isotropic material. `"truss"` is a bar in
tension and compression with three dofs per node. `"beam"` is a 3D Timoshenko beam with
six dofs per node: `inertia_y` is the integral of z^2 over the section (bending in the
local plane (x, z)), `inertia_z` that of y^2, `torsion` the Saint-Venant constant,
`shear_y` and `shear_z` the shear factors k (without them, Euler-Bernoulli: rigid in
shear). `orientation`, a vector `[3]`, sets the local axis y: e1 goes from the first node
to the second, e2 is the part of the orientation orthogonal to e1. Different
orientations need several declarations.

```python
n = 9
nodes = np.c_[np.linspace(0.0, 2.0, n), np.zeros(n), np.zeros(n)]
mesh = dj.model.Mesh(nodes, {"beam2": np.c_[np.arange(n - 1), np.arange(1, n)]},
                     node_sets={"root": [0], "tip": [n - 1]})
b, h = 0.05, 0.1
setup = dj.model.Setup(mesh)
setup.elements("frame", formulation="beam", area=b * h, inertia_y=b * h**3 / 12,
               inertia_z=h * b**3 / 12, torsion=1e-6, orientation=(0.0, 1.0, 0.0))
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0,
                   rx=0.0, ry=0.0, rz=0.0)
setup.force("load", nodes="tip", z=-1e3)
beam = setup.build()

result = dj.analysis.static_analysis(beam)
w = float(result.displacement[n - 1, 2])
exact = -1e3 * 2.0**3 / (3 * 210e9 * b * h**3 / 12)
print(f"tip {w:.10e}, Euler-Bernoulli {exact:.10e}")
assert abs(w / exact - 1) < 1e-9                       # exact at the nodes (1e-15)
forces = beam.stress_state(result.displacement).resultants[0]
print(forces.shape)    # [cells, 2 ends, (N, V2, V3, T, M2, M3)]
```

## Springs and point masses

`spring`, `bush` (two nodes) and `spring1`, `bush1` (one node, tied to the ground) take
`formulation="spring"`: `axial` along the line of their two nodes, `x`, `y`, `z` along
the global axes, each a number or one value per cell (>= 0). `mass` cells take
`formulation="point_mass"` with `mass`, the same on every translation. They have no
material and no `integration=`. Their values are those of the model computed: no
thickness in a plane model, the whole revolution in axisymmetry. `Mesh.with_cells` adds
them to a mesh made in code ({doc}`mesh`).

```python
mesh = dj.model.Mesh(np.zeros((1, 3)),
                     {"spring1": np.array([[0]]), "mass": np.array([[0]])},
                     element_sets={"SPRING": [0], "MASS": [1]})
setup = dj.model.Setup(mesh)
setup.elements("mount", cells="SPRING", formulation="spring",
               x=4e4, y=9e4, z=1.6e5)
setup.elements("block", cells="MASS", formulation="point_mass", mass=2.5)
oscillator = setup.build()

settings = dj.analysis.modal_settings(method="dense")
modes = dj.analysis.modal_analysis(oscillator.stiffness(), oscillator.mass(), 2,
                                   settings=settings)
exact = np.sqrt(np.array([4e4, 9e4]) / 2.5) / (2 * np.pi)       # sqrt(k / m) / 2 pi
print(modes.frequencies, exact)
assert np.allclose(modes.frequencies, exact, rtol=1e-10)        # measured 1e-15
```

## Rotational dofs

Shells and beams give their nodes three rotations. Springs with `rx`, `ry`, `rz`
(rotational stiffnesses about the global axes, uncoupled from the translations) and
point masses with `inertia_x`, `inertia_y`, `inertia_z` give them too, and a rigid
`connection` gives them to its reference node. The rotations `rx`, `ry`, `rz` (small,
radians, about the global axes or the axes of a `frame`) are then components of
`displacement`, `force` (moments) and `initial_velocity`, and the results have six
components per node. A rotation given to a node that none turns is refused by the build.
Local frames for supports and loads are on {doc}`boundary_conditions`.

## Element catalogue

| Cell | Nodes | Stiffness rule (full) | Other rules | Formulations |
|---|---|---|---|---|
| hex8 | 8 | Gauss 2x2x2 | `"bbar"`; `"reduced"` refused | solid; small or finite |
| hex20 | 20 | Gauss 3x3x3 | `"reduced"` 2x2x2 | solid; small or finite |
| tet4 | 4 | 4 points (degree 2) | none | solid |
| tet10 | 10 | 14 points (degree 5) | none | solid |
| quad4 | 4 | Gauss 2x2 | `"reduced"` refused | planar; shell (flat, MITC4) |
| quad8 | 8 | Gauss 3x3 | `"reduced"` 2x2 | planar; shell (curved) |
| tri3 | 3 | 3 points | none | planar; shell (flat, DSG3) |
| tri6 | 6 | Radon, 7 points | none | planar; shell (curved) |
| bar2, beam2 | 2 | closed form | none | truss, beam |
| spring, bush, spring1, bush1 | 2 or 1 | closed form | none | spring |
| mass | 1 | diagonal | none | point_mass |

:::{admonition} Differentiability
:class: dj-differentiable

The section values are named values: `"<name>.thickness"`, `"<name>.area"`,
`"<name>.inertia_y"`, `"<name>.orientation"`, `"<name>.x"` of a spring,
`"<name>.mass"` of a point mass. `jax.grad`, `jax.jvp` and `jax.vmap` take them, as
numbers or one value per cell. The formulation and the integration rule are static:
changing them means building again.
:::

## Limits

- Fully integrated hex8 locks in bending and tet4 is stiff: take hex20 or tet10
  (`Mesh.with_degree(2)`). B-bar cures volumetric locking only.
- Reduced integration has no hourglass stabilization. A hex20 alone, a column of hex20
  one cell across or a quad8 alone keeps spurious zero-energy modes (the build warns). A
  curved-edge hex20 under the reduced rule integrates the forces of a linear field only
  to the square of its curvature.
- Shells: small rotations, isotropic material only, no offset, no laminate. Refused with
  contact and central differences.
- Beams and trusses: 3D models only, isotropic material, small rotations; refused by
  central differences. The orientations and sections of model files are not
  read: declare them in code.
- Springs and masses: linear; a spring acts along the global axes or its own line (the
  frame of a bush of a file is not read), its rotations uncoupled from its translations.
- No wedges, pyramids or quadratic beams.
