# Getting started with dyna_jax

This guide goes from an installation to a first model, its statics, its modes, its derivatives, its transient
response, a model read from a file, a contact, and the choice of the device. Every Python block is run by
`tests/test_getting_started.py`, one after the other in one namespace: a block that stops working fails the test,
and the `assert` lines are the figures this guide claims. The user guide of the documentation site describes each
feature in detail, and its API reference lists every public name.

## Install

Clone the repository from GitHub, then, from its root:

```bash
python -m venv ~/venv-dyna-jax && source ~/venv-dyna-jax/bin/activate
python -m pip install -e .
```

The optional extras (mesh readers, viewer, notebooks, PARDISO, GPU) are listed on the Installation page of the
documentation site.

The import is `import dyna_jax as dj`. The library has no mesher: a mesh comes from a file (see "A model read from
a file") or from your own code, as the first model does. Units are yours to choose; this guide uses SI.

## A first model: a cantilever

A box of hex8 cells, numbered as the library numbers them (node `i + (nx + 1) * (j + (ny + 1) * k)`, the
bottom face of a cell counter-clockwise, then its top face):

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells."""
    axes = [np.linspace(0.0, length, n + 1)
            for length, n in ((lx, nx), (ly, ny), (lz, nz))]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    nodes = np.stack([X, Y, Z], axis=-1).transpose(2, 1, 0, 3)
    nodes = nodes.reshape(-1, 3)

    def node(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    grid = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz),
                       indexing="ij")
    i, j, k = (a.ravel() for a in grid)
    corners = [node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k),
               node(i, j + 1, k), node(i, j, k + 1), node(i + 1, j, k + 1),
               node(i + 1, j + 1, k + 1), node(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


L, H, B = 1.0, 0.1, 0.1
mesh = box_mesh(10, 2, 2, L, B, H).with_degree(2)   # quadratic hex20 cells
root = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
tip = np.flatnonzero(np.isclose(mesh.nodes[:, 0], L))
mesh = mesh.with_sets(node_sets={"root": root, "tip": tip})
```

Take quadratic cells for bending: hex8 and tet4 cells lock (they are far too stiff in a slender beam). The same
cantilever in hex8, 4 cells long and one across, gives 0.28 of the deflection of Timoshenko's beam; hex20 cells give
0.98 of it with 10 x 1 x 1 cells. `mesh.with_degree(2)` makes the cells quadratic.

The model is declared on the mesh, one call per line; `build()` checks it once and gives the structure that the
analyses take. Every number is a named value (`"steel.E"` here): the derivatives and the batches vary them.

```python
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)  # 1 kN, shared
setup.damping(mass=0.0)                       # zero for now
structure = setup.build()
K, M = structure.stiffness(), structure.mass()
```

A model of one material needs nothing more: it takes every cell. With several, `material` defines (one steel on
thirty components is written once) and `assign` gives it to cells, a region (a part, an
element set, numbers) or a list of regions:

```python
half = mesh.n_cells // 2                             # cells by number, or by name
model = dj.model.Setup(mesh)
model.material("steel", E=210e9, nu=0.3, rho=7850.0)
model.material("aluminium", E=77e9, nu=0.32, rho=2760.0)
model.assign("steel", cells=np.arange(half))         # a region, or a list of them
model.assign("aluminium", cells=np.arange(half, mesh.n_cells))
mixed = model.build()                                # the build checks every cell
```

## Statics

`static_analysis` gives the equilibrium with the declared values: the displacement of each node, the reactions on the
prescribed dofs, and the stresses that follow from the displacement:

```python
static = dj.analysis.static_analysis(structure)
u = static.displacement                              # [n_nodes, 3]
tip_deflection = -u[tip, 2].mean()                   # the tip moves down
G = 210e9 / (2 * 1.3)
timoshenko = (1e3 * L**3 / (3 * 210e9 * B * H**3 / 12)
              + 1e3 * L / (5 / 6 * G * B * H))
assert abs(tip_deflection / timoshenko - 1) < 0.03   # Timoshenko beam
assert abs(static.reactions[root, 2].sum() - 1e3) < 1e-3
stress = structure.stress_state(u)
von_mises = dj.elements.materials.von_mises(stress.stress)
bending = 1e3 * L * (H / 2) / (B * H**3 / 12)        # P L c / I
assert abs(float(von_mises.max()) / bending - 1) < 0.1
```

The deflection is that of a beam with shear, `P L^3 / (3 E I) + P L / (kappa G A)` with `kappa = 5/6` and
`G = E / (2 (1 + nu))`; the model gives it within 1.5 % (the test allows 3 %). The reactions sum to the load, and
the von Mises stress at the root is the bending stress `P L c / I` to within 10 %.

## Modes

```python
modal = dj.analysis.modal_analysis(K, M, 3)          # the three lowest
f1 = modal.frequencies[0]
beam = 1.875**2 / (2 * np.pi) * np.sqrt(
    210e9 * B * H**3 / 12 / (7850.0 * B * H * L**4))
assert abs(f1 / beam - 1) < 0.03                     # Euler-Bernoulli
```

`modal.modes` are the mode shapes, `modal.eigenvalues` the squares of the angular frequencies.

The section of this cantilever is square, so its bending modes come in pairs of equal frequency (modes 1 and 2 in the
two directions): the frequencies are right, and `modal_analysis` gives no warning. Only when you differentiate it warns
`repeated eigenvalues: their eigenvector derivatives are undefined`: the derivatives of the mode shapes of a pair do
not exist (a mode of a pair is any combination of the two). A rectangular section (`B != H`) has no such pair.

## Derivatives and batches

Named values are differentiable. The tip deflection is proportional to `1 / E`, so its derivative with respect to the
Young's modulus is `-deflection / E`:

```python
def tip_deflection_of(E):
    result = dj.analysis.static_analysis(structure, {"steel.E": E})
    return -result.displacement[tip, 2].mean()


E_nominal = 210e9
sensitivity = jax.grad(tip_deflection_of)(E_nominal)
assert abs(sensitivity / (-tip_deflection / E_nominal) - 1) < 1e-8
```

`jax.vmap` runs a batch of cases with one compilation; here the modulus takes three values:

```python
moduli = jnp.array([150e9, 210e9, 300e9])
deflections = jax.vmap(tip_deflection_of)(moduli)
assert jnp.allclose(deflections * moduli, deflections[1] * E_nominal,
                    rtol=1e-6)
```

## A transient response

A load applied at once, at `t = 0`, makes the tip swing past its static deflection. The damping is Rayleigh's mass
term `alpha M`: the line `setup.damping(mass=0.0)` of the first model declared the named value `"damping.mass"`,
so that its value can now be given through `values`; `alpha = 2 zeta omega_1` puts a
damping ratio of 2 % on the first mode. The load is a function of time, evaluated at each step:

```python
t = jnp.linspace(0.0, 0.05, 501)                     # five periods
alpha = 2 * 0.02 * 2 * jnp.pi * f1
load = {"time": t, "end.z": lambda s: -1e3 * jnp.ones_like(s)}
motion = dj.analysis.transient_analysis(
    structure, {"damping.mass": alpha}, load,
    observe={"tip": lambda r: -r.displacement[tip, 2].mean()})
peak = motion.observed["tip"].max() / tip_deflection
expected = 1 + np.exp(-0.02 * np.pi / np.sqrt(1 - 0.02**2))
assert abs(peak / expected - 1) < 0.03
```

For one mode of damping ratio `zeta`, the peak of a suddenly applied load is `1 + exp(-zeta pi / sqrt(1 - zeta^2))`
times the static deflection: 1.939 here. The transient of the cantilever, dominated by its first mode, gives that
figure within 3 %. `transient_settings` chooses the scheme (generalized-alpha by default) and its numerical damping.

## A model read from a file

`read_deck` reads the mesh and the named groups of a model file; the materials, the boundary conditions and the loads
are declared in dyna_jax, on those groups. This example writes a two-cell Abaqus deck in a temporary folder and reads
it back. DynaJAX has no unit system: `units="mm"` is recorded for a file that does not state its units, the values
are never converted, and they must be consistent (here mm, N and MPa):

```python
import tempfile
from pathlib import Path

DECK = """*Node
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
9, 2., 0., 0.
10, 2., 1., 0.
11, 2., 1., 1.
12, 2., 0., 1.
*Element, type=C3D8
1, 1, 2, 3, 4, 5, 6, 7, 8
2, 2, 9, 10, 3, 6, 12, 11, 7
*Nset, nset=ROOT
1, 4, 5, 8
*Elset, elset=BLOCK
1, 2
"""
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "two_cells.inp"
    path.write_text(DECK, encoding="ascii")
    deck = dj.exchange.read_deck(path, units="mm")
mesh_file = dj.model.Mesh.from_deck(deck)
assert mesh_file.n_nodes == 12 and mesh_file.n_cells == 2

block = dj.model.Setup(mesh_file)
block.material("steel", E=210e3, nu=0.3)             # MPa, with the mm
block.displacement("clamp", nodes="ROOT", x=0.0, y=0.0, z=0.0)
K_file = block.build().stiffness()
assert K_file.shape == (24, 24)                      # 36 dofs less 12
```

`deck.unsupported` lists every keyword (card) of the file that was read but not taken: nothing is dropped silently.

## Contact

A contact is declared between a set of nodes (the slave) and a rigid body (the master). A block of hex8 cells is pressed
1 mm onto a rigid plane at `z = 0`; the penalty method gives the contact forces, which balance the load:

```python
block = box_mesh(2, 2, 2, 1.0, 1.0, 1.0)
bottom = np.flatnonzero(np.isclose(block.nodes[:, 2], 0.0))
top = np.flatnonzero(np.isclose(block.nodes[:, 2], 1.0))
left = np.flatnonzero(np.isclose(block.nodes[:, 0], 0.0))
block = block.with_sets(
    node_sets={"bottom": bottom, "top": top, "left": left})
contact_setup = dj.model.Setup(block)
contact_setup.material("rubber", E=1e6, nu=0.3, rho=1100.0)
contact_setup.displacement("press", nodes="top", z=-1e-3)
contact_setup.displacement("side", nodes="left", x=0.0, y=0.0)
contact_setup.rigid("floor", point=(0.0, 0.0, 0.0),
                    normal=(0.0, 0.0, 1.0))
contact_setup.contact("touch", slave="bottom", master="floor",
                      penalty=1e6)             # dimensionless (see below)
pressed = dj.analysis.static_analysis(contact_setup.build())
forces = pressed.contact["touch"]
assert forces.status.shape[0] == bottom.size
assert float(jnp.min(forces.gap)) > -1e-8            # no sinking
balance = forces.normal.sum() + pressed.reactions[top, 2].sum()
assert abs(float(balance)) < 1e-6 * 1e3
```

`penalty` is dimensionless (the stiffness of a pair is `penalty * E / h`, `E` the modulus of the master, or that of
the slave against a rigid body, `h` the size of the slave facets; the default is 10): 1e6 is chosen here so that the
sinking is negligible, and a penalty far too stiff can make the Newton iteration of a harder case (a transient with
friction) fail to converge. `Setup.contact` says more.

The `left` face is held in `x` and `y`, so that the block cannot slide as a whole (a static analysis needs every body
held). `contact["touch"]` is the state of its pairs: their gaps, their normal forces (`normal`), their pressures and
their statuses (open, stuck or sliding). The friction and the method are declared with the same call (`friction=`,
`method=`).

## CPU or GPU

dyna_jax runs on the device JAX chooses: the CPU, or the GPU when JAX sees one. `preconditioner="auto"` (the default
of `static_analysis`) takes a factorization of the matrix on the CPU and a diagonal (Jacobi) preconditioner on the
GPU. On a shared card, keep JAX from taking all its memory and name the devices:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu                        # the GPU, then the CPU
```

The results agree on both devices within the tolerances of this guide: the test that runs it on the GPU checks the
same `assert` lines.

## Messages

One command shows them, as short blocks, and touches no other logger (not JAX's, not the root one):

```python
dj.log()          # the steps of each operation
```

`dj.log("detailed")` adds the details (factorizations, backward errors, the keywords of a file that are not read),
`dj.log("quiet")` keeps the warnings and the errors alone, `dj.log("detailed", file="run.log")` also writes the lines
to a file, `dj.log("off")` gives the library back its silence. Without a call, the library writes nothing: each
module writes its steps and details to the standard `logging` logger of its own name under `dyna_jax`, which an
application may also handle itself.

## Where next

The user guide of the documentation site has a page per subject (elements, contact, reduced models, design of
experiments, post-processing and the viewer), and its API reference lists every public name with its signature. The
notebooks in `examples/` run the same features on meshes read from gmsh files (`basic_examples/`, small models;
`usecase/`, the squeal of brakes).
