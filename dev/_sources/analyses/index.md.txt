# Analyses

An analysis is a function of a structure and of its [named values](#named-values). It starts from the discrete
equation of motion

$$ M \ddot u + C \dot u + K u + f_c(u, \dot u) = f(t), $$

with $f_c$ the contact forces, and keeps the terms that it needs.

| Analysis | What it finds | Entry | Result |
|---|---|---|---|
| {doc}`Static <static>` | the equilibrium under constant loads | {py:func}`~dyna_jax.analysis.static_analysis` | `StaticResult` |
| {doc}`Modal <modal>` | the free vibrations, without damping | {py:func}`~dyna_jax.analysis.modal_analysis` | `ModalResult` |
| {doc}`Complex modes <complex_modes>` | the free motions with damping or friction, stable or not | the same, with `C=` or `symmetric=False` | `ModalResult` |
| {doc}`Harmonic <harmonic>` | the steady motion under loads of one frequency | {py:func}`~dyna_jax.analysis.harmonic_analysis` | `HarmonicResult` |
| {doc}`Transient <transient>` | the motion in time under any load | {py:func}`~dyna_jax.analysis.transient_analysis` | `TransientResult` |
| {doc}`Design of experiments <design_of_experiments>` | any of them, at many points | {py:func}`~dyna_jax.doe.run` | `Results` |

## What each one takes

| Analysis | Contact | Reduced model, matrix model | `jax.grad` | `jax.jvp`, `jax.jacfwd` |
|---|---|---|---|---|
| Static | yes | yes | yes | yes |
| Modal | about an equilibrium, by `linearize` | their matrices | yes, distinct eigenvalues | yes, distinct eigenvalues |
| Harmonic | no | no | yes, of a real output | yes |
| Transient | yes | yes | yes, the default | `derivatives="forward"` |
| Design of experiments | as its analysis | as its analysis | no | `gradients=True` |

Every entry also composes with `jax.jit` and `jax.vmap`. {doc}`/differentiability` gives the derivatives one by one.

## What they share

- **Named values**: the argument `values` is optional and partial. The values left out are those of the declarations.
- **A path**: a dictionary of the values that change along the analysis, with a leading axis. Its axis is the load
  increments of a static analysis, `"frequency"` for a harmonic one, `"time"` for a transient one.
- **Results**: they are tuples of JAX arrays, numbered by the nodes of the mesh, `[..., n_nodes, d]`. The modes are on
  the free degrees of freedom; `structure.dofmap.expand(modes.modes.T)` puts them at the nodes.
- **Settings**: `modal_settings`, `harmonic_settings` and `transient_settings` check a choice of settings before any
  calculation. The defaults suit most models.
- **Failure**: an analysis that does not converge raises an error; it does not return a wrong result.

```{toctree}
:hidden:
:maxdepth: 1

static
modal
complex_modes
harmonic
transient
design_of_experiments
```
