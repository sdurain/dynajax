# Differentiation

Every analysis of DynaJAX is a JAX function of the named values. `jax.grad`, `jax.jvp`,
`jax.jacfwd`, `jax.vmap` and `jax.jit` compose with it, and the derivatives are exact:
those of the discrete equations, by the implicit function theorem at each converged
solution, not a derivative of the iterations. This page gives the rules, what each
analysis supports, and how to check a gradient. The theory is in
{doc}`/theory/differentiation` and the motivation in
{doc}`/getting_started/why_differentiable`.

## The rules

1. **The structure is an argument, the values are the variable.** Write
   `f(structure, values)` and transform it in `values`:
   `jax.grad(lambda v: f(structure, v))`, `jax.vmap(f, in_axes=(None, 0))`,
   `jax.jit(f)(structure, values)`. A structure captured in a closure turns its arrays
   into constants of the compiled program (one compilation per structure).
2. **Values are leaves, topology is static.** Each number of a declaration is a named
   value; the regions, prescribed components, formulations, laws, contact pairs,
   `total=`, the shapes of values, the mesh, the cell and mode counts are static. A new
   value of the same shape compiles nothing again.
3. **`path` and `start` are positional**, so that `jax.vmap` can share or map them:
   `jax.vmap(static_analysis, in_axes=(None, 0, None))(structure, values, path)`.
4. **float64.** DynaJAX enables `jax_enable_x64` at import; the solvers take float64 or
   complex128 only.
5. **One derivative rule per mathematical object**: a solve differentiates its linear
   equation (one transposed solve with the same factors), an eigenpair its eigenvalue
   equation; the solver itself (ARPACK, PARDISO, Newton iterations) is never
   differentiated.
6. **Host callbacks** (SuperLU, PARDISO, ARPACK, the multigrid setup, the large-sliding
   search) work under `jax.jit` and `jax.vmap` (one host call for a batch), but are
   never differentiated themselves: their derivatives go through the equations they
   solve.

## What each analysis supports

| Operation | grad | jvp | vmap | Higher order | With respect to |
|---|---|---|---|---|---|
| `Structure.stiffness`, `mass`, `damping`, `load`, `strain_energy`, `stress_state` | yes | yes | yes | any | every value, `u`, coordinates |
| `linalg.factorize(A).solve(b)` | yes | yes | yes | any | values of A, b |
| `static_analysis`, linear or on a path | yes | yes | yes | any | every value, the path, coordinates, the state of a `start` |
| contact, penalty or Lagrange, frictionless | yes* | yes* | yes | any, within one active set | E, penalty, gap, rigid values, coordinates |
| contact, augmented | yes* | yes* | yes | rev-over-rev without friction | as above; tight `contact_tol` needed |
| contact with friction, drive, turning rigid | yes* | yes* | yes | `jacfwd(grad)`; rev-over-rev fails on a path (penalty, augmented) | mu, drive, rigid angle and speed |
| `modal_analysis`, eigenvalues | yes | yes | yes | second order | every value of K and M, coordinates |
| `modal_analysis`, modes | yes | yes | yes | second order | same; **simple eigenvalues only** |
| `modal_analysis`, complex modes | yes | yes | yes | `jacfwd(grad)` | K, C, M values, friction and drive through `linearize` |
| `harmonic_analysis` | yes | yes | yes | `jacfwd(grad)` | every value, the frequencies, coordinates |
| `transient_analysis`, implicit | `"reverse"` | `"forward"` | yes | `"both"` | values, path, start, coordinates, a `correction` |
| `transient_analysis`, central differences, Diffrax | `"reverse"` | `"forward"` | yes | no (`"both"` refused) | values, path, start |
| `transient_analysis` with contact | yes | yes | yes | `"both"` (implicit) | mu, penalty, E, drive, gravity |
| `linearize` | yes | yes | yes | | values, at the statuses of its start |
| analyses of a `ReducedModel`, of a `MatrixModel` | yes | yes | yes | second order | live values (loads, friction, gaps...), the matrices |
| `reduction.reduce(basis, K)` (a projection) | yes | yes | yes | any | the basis, the matrix values |
| `static_basis`, `concatenate_basis`, `reduce(basis, structure)`, `cache=` | no | no | no | | host steps: they raise under a trace |
| `doe.run(gradients=True)` | no | yes (`jax.jacfwd`) | batches | no | the parameters of the design |
| `Structure.with_nodes` (shape) | yes | yes | yes | any | node coordinates |
| `read_deck`, `Mesh`, `Setup.build`, `dj.view` | no | no | no | | host NumPy |

`yes*`: piecewise smooth; the derivative is that of the final set of closed pairs and
statuses ({doc}`contact`).

## A gradient and its check

The cantilever of rectangular section: its tip deflection w is proportional to 1/E, so
dw/dE = -w/E and d2w/dE2 = 2w/E^2, exactly.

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


mesh = box_mesh(4, 1, 1, 1.0, 0.1, 0.05).with_degree(2)
x = mesh.nodes[:, 0]
tip = np.flatnonzero(np.isclose(x, 1.0))
mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                 "tip": tip})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
structure = setup.build()


def deflection(structure, values):
    result = dj.analysis.static_analysis(structure, values)
    return result.displacement[tip, 2].mean()


E = 210e9
w = float(deflection(structure, {"steel.E": E}))
dw = jax.grad(lambda E: deflection(structure, {"steel.E": E}))(E)
d2w = jax.jacfwd(jax.grad(lambda E: deflection(structure, {"steel.E": E})))(E)
first, second = float(dw) / (-w / E) - 1, float(d2w) / (2 * w / E**2) - 1
print(f"dw/dE {float(dw):.6e} (error {first:.0e}), d2w/dE2 error {second:.0e}")
assert abs(first) < 1e-8                                # measured 6e-11 (Newton tol)
assert abs(second) < 1e-8                               # forward over reverse: 2e-10
```

A **field** has a gradient per cell, and `jax.jvp` gives a directional derivative in one
forward pass. Their agreement, and a central finite difference, check the gradient:

```python
field = {"steel.E": jnp.full(structure.n_cells, E)}
grad = jax.grad(lambda v: deflection(structure, v))(field)["steel.E"]
direction = jnp.linspace(0.5, 1.5, structure.n_cells) * E      # Pa per cell
_, forward = jax.jvp(lambda v: deflection(structure, v), (field,),
                     ({"steel.E": direction},))
step = 1e-3                                # relative to E: see the text below
ahead = deflection(structure, {"steel.E": field["steel.E"] + step * direction})
behind = deflection(structure, {"steel.E": field["steel.E"] - step * direction})
central = (ahead - behind) / (2 * step)
agree = float(grad @ direction) / float(forward) - 1
difference = float(central) / float(forward) - 1
print(f"grad against jvp {agree:.0e}, central difference against jvp {difference:.0e}")
assert abs(agree) < 1e-8                                   # measured 1e-10
assert abs(difference) < 1e-5                              # measured 6e-7
```

The finite difference is limited by the solver tolerance: with `tol=1e-10` its error
is about tol / step plus a truncation of order step squared: a relative step near 1e-3
and a tolerance of the check near 1e-5 suit it. A **shape** derivative goes through
`structure.with_nodes`:

```python
def tip_of(nodes):
    return deflection(structure.with_nodes(nodes), None)


shape = jax.grad(tip_of)(jnp.asarray(mesh.nodes))      # [n_nodes, 3]
print(shape.shape, float(jnp.abs(shape).max()))
```

## Batches of gradients

`jax.vmap` maps the values, the structure shared, and composes with `jax.grad`:

```python
moduli = jnp.array([190e9, 210e9, 230e9])
gradient = jax.grad(lambda E: deflection(structure, {"steel.E": E}))
batch = jax.vmap(lambda E: gradient(E))(moduli)
values = jax.vmap(deflection, in_axes=(None, 0))(structure, {"steel.E": moduli})
assert np.allclose(batch, -values / moduli, rtol=1e-8)          # measured 2e-10
```

## Eigenvalues

An eigenvalue derivative is d lambda = phi^T (dK - lambda dM) phi
{footcite}`fox1968,nelson1976`. Frequencies scale as sqrt(E / rho):

```python
def first_frequency(structure, values):
    K, M = structure.stiffness(values), structure.mass(values)
    return dj.analysis.modal_analysis(K, M, 2).frequencies[0]


f0 = float(first_frequency(structure, None))
df = jax.grad(lambda rho: first_frequency(structure, {"steel.rho": rho}))(7850.0)
assert abs(float(df) / (-f0 / (2 * 7850.0)) - 1) < 1e-8          # measured 9e-16
```

:::{warning}
**Repeated eigenvalues.** For a pair of equal eigenvalues (a square section, a symmetric
part), the eigenvector derivatives do not exist. Lanczos raises `SingularMatrixError` on
a mode derivative as soon as the pair is among the computed modes, even for another
mode; its message asks whether the structure is held, which is misleading here. Dense
and LOBPCG return finite but meaningless values, with the warning `repeated
eigenvalues: their eigenvector derivatives are undefined`. Frequency gradients of a pair
are right only along perturbations that keep the symmetry, and warn. Break the symmetry,
or differentiate a quantity that does not depend on the basis of the pair.
:::

## Transient derivatives

`transient_settings(derivatives=...)` chooses the adjoint: `"reverse"` (default) for
`jax.grad` with checkpointing (`checkpoints=` bounds its memory), `"forward"` for
`jax.jvp` and `jax.jacfwd` (`doe.run(gradients=True)` needs it), `"both"` for second
derivatives (implicit schemes only). `jax.jvp` or `jax.jacfwd` with the default
`"reverse"` raises JAX's error about a `custom_vjp`. A mass kicked at v0 moves as
v0 / omega sin(omega t), linear in v0:

```python
oscillator_mesh = dj.model.Mesh(
    np.zeros((1, 3)), {"spring1": np.array([[0]]), "mass": np.array([[0]])},
    element_sets={"SPRING": [0], "MASS": [1]}, node_sets={"block": [0]})
setup = dj.model.Setup(oscillator_mesh)
setup.elements("mount", cells="SPRING", formulation="spring", x=4e4, y=4e4, z=4e4)
setup.elements("block", cells="MASS", formulation="point_mass", mass=2.5)
setup.initial_velocity("kick", nodes="block", x=0.1)
oscillator = setup.build()

t = jnp.linspace(0.0, 0.05, 101)
forward = dj.analysis.transient_settings(derivatives="forward")


def last(v0):
    motion = dj.analysis.transient_analysis(oscillator, {"kick.x": v0}, {"time": t},
                                            settings=forward)
    return motion.displacement[-1, 0, 0]


value, slope = jax.jvp(last, (0.1,), (1.0,))
print(float(value), float(slope) * 0.1)
assert abs(float(slope) * 0.1 / float(value) - 1) < 1e-10     # linear; measured 4e-15
```

## Non-smooth and approximate cases

- **Contact** is piecewise smooth: a pair that opens, closes, sticks or slides changes the
  law. The derivative is that of the final active set; a pair exactly at zero gap counts
  as open. Keep the two ends of a finite difference in one active set.
- **Augmented Lagrangian**: the derivatives are those of the converged multipliers. At
  the default `contact_tol=1e-4` an identity such as E dP/dE = P holds to about 3e-5;
  at `contact_tol=1e-10`, to 4e-12. Tighten `contact_tol` for derivatives.
- **Second derivatives**: forward over reverse, `jax.jacfwd(jax.grad(f))`, works
  everywhere; `jax.grad(jax.grad(f))` fails along a load path with friction (penalty,
  augmented).
- **Without derivative by construction**: the factorizations (only their solves carry a
  derivative), the preconditioners, the stable step of central differences, the step
  sizes of adaptive solvers, the contact search of large sliding.
- **Reduced models** freeze the values of materials, elements and damping at the
  reduction; to differentiate in E, project differentiable matrices,
  `jax.jacfwd(lambda E: reduce(basis, structure.stiffness({"steel.E": E})))`
  ({doc}`reduction`).

## Performance

- A frequency gradient solves no system of the modes; a mode derivative costs one
  bordered factorization per mode.
- The reverse mode of a static analysis costs one transposed solve with the stored
  factors; `jax.vmap` batches them in one host call. Keep `batch size x factorizations
  per case` below `dj.linalg.STORE` (64 by default) or raise it with `STORE.configure`.
- Compile once: pass the structure as an argument and reuse the same functions of time
  in a transient path; a new lambda compiles again.
- For many outputs and few parameters take `jax.jacfwd`; for one output and many
  parameters (fields), `jax.grad`.

```{footbibliography}
```
