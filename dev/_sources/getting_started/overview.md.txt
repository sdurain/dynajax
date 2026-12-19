# What DynaJAX is

DynaJAX (the Python package `dyna_jax`) is a finite element library for structural mechanics and structural dynamics,
written in [JAX](https://docs.jax.dev/). A model is declared once, on a mesh; each analysis is then a function of the
*named values* of the model, its moduli, densities, thicknesses, loads, penalties, imposed displacements, so that
`jax.grad` differentiates it, `jax.vmap` evaluates it on a batch of designs in one compiled program, and `jax.jit`
compiles it once for every value.

## The four objects of a computation

```{list-table}
:header-rows: 1
:widths: 20 35 45

* - Object
  - Made by
  - What it holds
* - {py:class}`~dyna_jax.model.Mesh`
  - your arrays, or {py:func}`dj.exchange.read_deck <dyna_jax.exchange.read_deck>` and `Mesh.from_deck`
  - the nodes, the cells by type, the named node, element and facet sets
* - {py:class}`~dyna_jax.model.Setup`
  - `dj.model.Setup(mesh)`, then one call per line
  - the declarations: materials and their assignment, elements and formulations, supports, imposed displacements,
    forces, pressures, gravity, contacts, constraints, damping
* - {py:class}`~dyna_jax.model.Structure`
  - `setup.build()`, which checks the whole model once
  - the stiffness, the mass, the loads and the energies as functions of the named values (`structure.values`)
* - a result
  - an analysis: `static_analysis`, `transient_analysis`, `harmonic_analysis` of `(structure, values, ...)`;
    `modal_analysis` of the matrices `structure.stiffness(values)`, `structure.mass(values)`
  - JAX arrays (displacements, reactions, stresses, contact forces, frequencies and modes, time histories), each a
    differentiable function of the values
```

```text
mesh ──► Setup (declarations) ──► build() ──► Structure ──► analysis of the values ──► result
                                                  ▲                     │
                                                  └──── jax.grad / jax.vmap / jax.jit over the values ◄──┘
```

## What it computes

* **Statics**: linear elasticity, isotropic and orthotropic; contact with a rigid body or between bodies (penalty,
  augmented Lagrangian, Lagrange multipliers; Coulomb friction; small and large sliding); load paths, and an
  equilibrium started from a previous state.
* **Modes**: real modes of sparse or dense matrices (Lanczos, LOBPCG, dense), complex modes of damped or
  non-symmetric systems, the modes about a contact equilibrium and the complex eigenvalues of a sliding contact
  (brake squeal).
* **Dynamics**: transient responses by generalized-$\alpha$, central differences or the solvers of Diffrax, with
  contact and friction; harmonic responses, on the full model or on its modes.
* **Reduction**: projection on modes and static modes, reduced models with contact.
* **Elements**: solids (hex8, hex20, tet4, tet10), planar and axisymmetric cells (quad4, quad8, tri3, tri6), shells,
  trusses and beams, springs and point masses, rigid and mean connections, bonded surfaces whose meshes do not match.
* **Around the analyses**: readers of Nastran, Abaqus, Ansys, UNV and meshio files, designs of experiments in batches,
  a viewer built on PyVista and Matplotlib, CPU or GPU.

The {doc}`/user_guide/index` describes each of them, with its keywords and its limits.

## Its principles

* **Laws are energies.** A constitutive law is a strain energy density $\psi(\boldsymbol\varepsilon)$; its stress and
  its tangent are its derivatives, computed by JAX at the material point. Adding a law is writing a function.
* **The host prepares, JAX computes.** Sparse patterns, numberings and contact searches are prepared once on the host
  (the Python and NumPy code that runs outside the compiled JAX program); the values stay JAX arrays,
  differentiable to any order.
* **Solves are differentiated as equations, never through the solver.** A sparse direct solve is a
  `jax.lax.custom_linear_solve`: its derivative is a second solve with the same factors. An equilibrium, an eigenpair,
  a time step are differentiated through the equation they satisfy (the implicit function theorem).
* **float64 everywhere**, set when the package is imported.
* **One public entry per operation**: variants are keywords of the entry, never parallel functions.

## What it is not

* **Not a mesher.** A mesh comes from a file or from your arrays; the tutorials of this site build theirs with NumPy,
  the notebooks of the repository read gmsh files.
* **Not a graphical pre-processor.** A model is Python code (or a deck read by `read_deck(..., setup=True)`).
* **Not every model is smooth.** Contact changes of status, the stick-slip of friction and repeated eigenvalues make
  some derivatives one-sided or undefined: {doc}`/user_guide/differentiation` says where, and what the library does.

## Where next

* {doc}`installation`, then {doc}`first_steps/index`: three short scripts, the quickstart first.
* {doc}`why_differentiable`: what the gradients are for, and what they cost.
* {doc}`/learn/index`: the learning path, from the finite element method to a first inverse problem.
