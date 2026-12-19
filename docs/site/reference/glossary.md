# Glossary

The terms the pages of this site use, in the sense DynaJAX gives them.

```{glossary}
:sorted:

named value
  A number of a model that an analysis takes as data: every number given to a declaration of the
  {py:class}`~dyna_jax.model.Setup`, named `"<declaration>.<keyword>"` (the modulus `E` of the material `steel` is
  `"steel.E"`). The structure keeps them in `structure.values`; an analysis takes `values=`, a partial dictionary of
  them. `jax.grad`, `jax.jvp` and `jax.vmap` act on named values. See {doc}`/user_guide/index`.

field
  A named value given as one number per cell (moduli, densities, thicknesses) or per node (forces, imposed
  displacements, contact gaps) instead of one number.

static
  What is fixed when the model is built: the regions of a declaration, the components it prescribes, the formulation,
  the law, the contact pairs, the shapes of the values. Changing it means declaring and building again; no derivative
  is taken with respect to it. The word also has its JAX meaning: an argument that `jax.jit` compiles for.

setup
  The declarations of a model, one call per line, on a mesh: {py:class}`~dyna_jax.model.Setup`.

structure
  The model built from a setup by `setup.build()`, once: its numbering, its sparse patterns and its matrices and loads
  as functions of the named values ({py:class}`~dyna_jax.model.Structure`). Every analysis takes one.

free dof, held dof
  A degree of freedom is held when a support or an imposed displacement prescribes it, free otherwise. The systems
  solved are those of the free dofs; `structure.dofmap` gives the numbering.

host, device
  In JAX's words: the host is the CPU that runs Python; the device is where the arrays live and the compiled programs
  run, the CPU or a GPU. DynaJAX takes the device of JAX, never a keyword. See {doc}`/user_guide/gpu`.

host callback
  A step of a compiled program that runs on the host, outside XLA: the sparse direct solvers (SuperLU, PARDISO), the
  sparse eigensolver ARPACK, the search of the contact pairs in large sliding. Its derivative is given by DynaJAX's
  own rule, never by differentiating the host code.

slave, master
  The two sides of a contact pair: the nodes of the slave surface are kept out of the master surface. See
  {doc}`/user_guide/contact`.

penalty, augmented Lagrangian, Lagrange multipliers
  The three ways DynaJAX enforces a contact: a stiffness on the penetration (penalty), the same with multipliers
  updated until the penetration vanishes (augmented Lagrangian), or the multipliers as unknowns of the system
  (Lagrange).

CEA
  Complex eigenvalue analysis: the eigenvalues of a structure linearized about a sliding equilibrium with friction. An
  eigenvalue of positive real part is an unstable mode, the usual predictor of brake squeal. See
  {doc}`/theory/eigenproblems`.

homotopy
  The continuation of the eigenvalues of the CEA in the friction coefficient, from 0 to its value, so that each mode is
  followed and named along the way.

FOM, ROM
  Full-order model (every dof of the mesh) and reduced-order model (the projection on a basis of modes and static
  shapes). See {doc}`/user_guide/reduction`.

MAC
  Modal assurance criterion: the normalized correlation of two mode shapes, 1 for two shapes that are the same up to a
  factor, 0 for orthogonal ones.

ODS
  Operating deflection shape: the shape of the motion of a transient at one of its frequencies, its complex amplitude
  at a peak of its spectrum.

Rayleigh damping
  A damping matrix `alpha M + beta K`, set by `setup.damping(mass=alpha, stiffness=beta)`.

B-bar
  A formulation of the solid elements that integrates the volumetric strain on fewer points, against the locking of
  nearly incompressible materials: `setup.elements(..., integration="bbar")`.
```
