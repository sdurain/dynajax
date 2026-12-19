# Dynamics: modes, transient and harmonic analyses

Three analyses cover structural dynamics. {py:func}`~dyna_jax.analysis.modal_analysis`
computes eigenmodes, real or complex. {py:func}`~dyna_jax.analysis.transient_analysis`
integrates the motion in time. {py:func}`~dyna_jax.analysis.harmonic_analysis` gives the
steady response to harmonic loads. The theory is in {doc}`/theory/eigenproblems`,
{doc}`/theory/time_integration` and {doc}`/theory/frequency_response`.

The examples use two models: a mass on a spring, whose answers are exact, and a
cantilever of rectangular section (distinct frequencies).

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

mesh = dj.model.Mesh(np.zeros((1, 3)),
                     {"spring1": np.array([[0]]), "mass": np.array([[0]])},
                     element_sets={"SPRING": [0], "MASS": [1]},
                     node_sets={"block": [0]})
setup = dj.model.Setup(mesh)
setup.elements("mount", cells="SPRING", formulation="spring",
               x=4e4, y=9e4, z=1.6e5)
setup.elements("block", cells="MASS", formulation="point_mass", mass=2.5)
setup.initial_velocity("kick", nodes="block", x=0.1)
setup.force("shake", nodes="block", z=1.0)
setup.damping(stiffness=1e-4)
oscillator = setup.build()
omega = np.sqrt(4e4 / 2.5)                     # rad/s, along x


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


beam_mesh = box_mesh(8, 1, 1, 1.0, 0.1, 0.05).with_degree(2)
x = beam_mesh.nodes[:, 0]
tip = np.flatnonzero(np.isclose(x, 1.0))
beam_mesh = beam_mesh.with_sets(node_sets={
    "root": np.flatnonzero(np.isclose(x, 0.0)), "tip": tip})
setup = dj.model.Setup(beam_mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
setup.damping(stiffness=1e-5)
beam = setup.build()
```

## Modal analysis

```text
modal_analysis(K, M, n_modes, *, C=None, settings=None, cache=None,
               nominal=None) -> ModalResult
modal_settings(*, method=None, sigma=None, normalization="mass", tol=None,
               max_iterations=None, lanczos_vectors=None, backend=None,
               symmetric=True, homotopy_order=None, real_modes=None)
```

It takes matrices: `structure.stiffness(values)`, `structure.mass(values)`, those of a
`linearize` ({doc}`static`) or of a reduced model. `n_modes` must be below the number of
free dofs.

| `method` | Algorithm | Where |
|---|---|---|
| `None` | Lanczos on the CPU, LOBPCG on the GPU | |
| `"lanczos"` | shift-invert Lanczos (ARPACK {footcite}`lehoucq1998`) about `sigma` | host |
| `"lobpcg"` | LOBPCG {footcite}`knyazev2001` with a Jacobi preconditioner, written in JAX | device |
| `"dense"` | LAPACK on dense matrices, up to `DENSE_LIMIT` = 6000 free dofs | device |

`normalization="mass"` (default) scales the modes to phi^T M phi = 1, `"max"` to a
largest component of 1. `ModalResult` holds `eigenvalues` (omega^2), `modes`
`[n_free, n_modes]`, `frequencies` (Hz), `spectrum_scale` and `left_modes` (complex
non-symmetric problems). `cache=` keeps the modes in a file keyed by the matrices
({doc}`reduction`).

```python
K, M = beam.stiffness(), beam.mass()
modes = dj.analysis.modal_analysis(K, M, 4)
EI, rho_A = 210e9 * 0.1 * 0.05**3 / 12, 7850.0 * 0.1 * 0.05
euler = 1.8751**2 / (2 * np.pi) * np.sqrt(EI / rho_A)          # first bending, Hz
print(modes.frequencies, euler)
assert abs(float(modes.frequencies[0]) / euler - 1) < 3e-2     # 3D, shear: 1.7 %

lobpcg = dj.analysis.modal_analysis(
    K, M, 4, settings=dj.analysis.modal_settings(method="lobpcg"))
error = float(jnp.abs(lobpcg.frequencies / modes.frequencies - 1).max())
assert error < 1e-8                                            # measured 1e-10
```

### Complex modes

With `C=` (a damping matrix) or `symmetric=False` (a nonsymmetric K, as the friction of
a sliding contact gives), the analysis solves the quadratic eigenproblem
(lambda^2 M + lambda C + K) phi = 0 on its state form, by Arnoldi (`"arnoldi"`, host)
or dense (`"dense"`), or projects it by the homotopy perturbation (`"homotopy"`, below).
Its eigenvalues are complex, lambda = -zeta omega + i omega_d; a positive real part is an
unstable mode (flutter, brake squeal). For Rayleigh damping beta K the damping ratio of
a mode is beta omega / 2:

```python
complex_modes = dj.analysis.modal_analysis(K, M, 2, C=beam.damping())
ratio = -complex_modes.eigenvalues.real / jnp.abs(complex_modes.eigenvalues)
expected = 1e-5 * 2 * np.pi * modes.frequencies[:2] / 2
print(complex_modes.eigenvalues, ratio, expected)
assert np.allclose(ratio, expected, rtol=1e-6)                 # measured 3e-10
```

The complex eigenvalue analysis of a brake (CEA) is `linearize` of a sliding static
equilibrium, then `modal_analysis(lin.stiffness, lin.mass, n, C=lin.damping,
settings=modal_settings(symmetric=False))`: see {doc}`contact`.

For a large model, `method="homotopy"` projects the problem on the real modes of a
symmetric nominal problem and on their perturbed modes (Sadet et al. 2021,
{doc}`/theory/eigenproblems`): `homotopy_order` (default 3) and `real_modes` (default
twice the modes asked) set its accuracy, which its INFO lines report:

```text
bonded = dj.analysis.linearize(structure, pressed, friction=False)    # the nominal
modes = dj.analysis.modal_analysis(
    lin.stiffness, lin.mass, 20, C=lin.damping,
    nominal=(bonded.stiffness, bonded.mass),
    settings=dj.analysis.modal_settings(method="homotopy", symmetric=False))
```

## Transient analysis

```text
transient_analysis(structure, values, path, start=None, *, settings=None,
                   correction=None, observe=None) -> TransientResult
```

`path` holds `"time"`, the instants `[n_t]`, and any named value given per instant, or
as a **function of time** for loads and imposed displacements ({doc}`boundary_conditions`).
`start` is a `StaticResult`, a `TransientState` (`result.state`, to continue a previous
window) or `{"displacement", "velocity"}`; by default the structure starts at rest with
its declared initial velocities. `observe` is a dict of functions of the result of one
instant: only their values are kept, `result.observed[name]` `[n_t]`, so the memory
does not grow with the model. `correction(t, u, v)` adds a force (a learned force of a
hybrid model), held through each step.

| `transient_settings` keyword | Default | Meaning |
|---|---|---|
| `scheme` | `"generalized-alpha"` | `"generalized-alpha"` (implicit), `"central-difference"` (explicit), or a Diffrax solver name (`"Tsit5"`, `"Dopri8"`, `"Kvaerno5"`, `"Euler"`...) or instance |
| `rho_inf` | `0.5` | spectral radius at infinity of generalized-alpha {footcite}`chung1993`: 1 is energy conserving, below damps the high frequencies |
| `substeps` | `1` | steps per interval of the path |
| `mass` | `None` | `"consistent"` or `"lumped"`; `None`: consistent for implicit, lumped for central differences |
| `derivatives` | `"reverse"` | `"reverse"` (`jax.grad`), `"forward"` (`jax.jvp`, `jax.jacfwd`), `"both"` (second derivatives, slower) |
| `checkpoints` | `None` | checkpoints of the reverse mode: memory against time |
| `tol`, `max_steps` | `1e-10`, `50` | Newton of an implicit step with contact |
| `rtol`, `atol` | `None` | tolerances of an adaptive Diffrax solver |
| `preconditioner`, `backend` | `"auto"`, `None` | linear solves of an implicit step ({doc}`assembly_and_solvers`) |
| `contact_tol` | `1e-4` | augmented Lagrangian tolerance ({doc}`contact`) |
| `throw` | `True` | raise on a failed step; `False` keeps NaN and a status per case |
| `modes` | `None` | integrate on the n lowest modes, the modal damping ratio included ({doc}`materials`) |
| `residual` | `None` | with `modes`: the static correction of the modes left out (mode acceleration), on by default |
| `modal` | `None` | with `modes`: the `modal_settings` of their computation |

`TransientResult` holds `time`, `displacement`, `velocity`, `acceleration` and
`reactions` `[n_t, n_nodes, d]`, `contact`, `energy` (a dict: `kinetic`, `strain`,
`external`, `damping`, `numerical`), `observed`, `iterations`, `steps`, `status`,
`state` (the end state, to restart), `ok` and `message`.

A kicked oscillator, undamped (`rho_inf=1`), against u = v0 / omega sin(omega t):

```python
t = jnp.linspace(0.0, 0.1, 401)                            # omega h = 0.032
undamped = {"damping.stiffness": 0.0, "shake.z": 0.0}
exact = 0.1 / omega * jnp.sin(omega * t)
for scheme, extra in (("generalized-alpha", {"rho_inf": 1.0}),
                      ("central-difference", {}),
                      ("Tsit5", {"rtol": 1e-10, "atol": 1e-12})):
    settings = dj.analysis.transient_settings(scheme=scheme, **extra)
    motion = dj.analysis.transient_analysis(oscillator, undamped, {"time": t},
                                            settings=settings)
    error = float(jnp.abs(motion.displacement[:, 0, 0] - exact).max() * omega / 0.1)
    print(f"{scheme}: {error:.1e} of the amplitude")
    assert error < 2e-3        # second order (1e-3, 5e-4), adaptive Tsit5 2e-11
```

The cantilever under a load applied suddenly, observed at its tip, on every dof and on
six modes with the static correction:

```python
t = jnp.linspace(0.0, 0.05, 201)
observe = {"tip": lambda r: r.displacement[tip, 2].mean()}
full = dj.analysis.transient_analysis(beam, None, {"time": t}, observe=observe)
on_modes = dj.analysis.transient_analysis(
    beam, None, {"time": t}, observe=observe,
    settings=dj.analysis.transient_settings(modes=6))
static = float(dj.analysis.static_analysis(beam).displacement[tip, 2].mean())
peak = float(full.observed["tip"].min())
gap = float(jnp.abs(on_modes.observed["tip"] - full.observed["tip"]).max() / -peak)
print(f"peak {peak / static:.3f} times the static deflection; modes {gap:.1e}")
assert 1.8 < peak / static < 2.0       # a sudden load, lightly damped: 1.95
assert gap < 1e-2                      # 6 modes and the correction: measured 7e-4
```

Central differences are explicit: no solve per step, a stable step bounded by the
highest frequency of the lumped mass (`substeps` is then a floor). They take the linear
cells only (hex8, tet4, quad4, tri3), no beams and no shells. The Diffrax solvers
integrate the first-order form; on a full model they are limited by the stability of
the highest mode, and they take no contact history.

## Harmonic analysis

```text
harmonic_analysis(structure, values, path, *, inputs=None, settings=None,
                  observe=None) -> HarmonicResult
harmonic_settings(*, method="direct", solver="auto", backend=None, mass=None,
                  chunk=None, modes=None, residual=None, modal=None)
```

`path` holds `"frequency"` (Hz) `[n_f]`. Loads and imposed displacements carry their
`phase` ({doc}`boundary_conditions`). The direct method solves
(K - omega^2 M + i omega C) u = f at each frequency, by a complex sparse factorization
(`solver="factorization"`) or dense (`"dense"`); `chunk` bounds the frequencies solved
at once. `method="modal"` projects on `modes` modes with the static correction
(`residual`). `HarmonicResult` holds `frequency`, complex `displacement`, `velocity`,
`acceleration` and `reactions` `[n_f, n_nodes, d]`, `observed`, `inputs`.

```python
frequency = jnp.array([10.0, 30.0, 50.0])
response = dj.analysis.harmonic_analysis(oscillator, None, {"frequency": frequency})
w = 2 * np.pi * frequency
exact = 1.0 / (1.6e5 - w**2 * 2.5 + 1j * w * 1e-4 * 1.6e5)     # along z
error = float(jnp.abs(response.displacement[:, 0, 2] / exact - 1).max())
assert error < 1e-12                                           # measured 2e-16

frequency = jnp.linspace(5.0, 30.0, 6)
direct = dj.analysis.harmonic_analysis(beam, None, {"frequency": frequency})
modal = dj.analysis.harmonic_analysis(
    beam, None, {"frequency": frequency},
    settings=dj.analysis.harmonic_settings(method="modal", modes=6))
a, b = (r.displacement[:, tip, 2].mean(-1) for r in (direct, modal))
error = float(jnp.abs(b / a - 1).max())
print(f"modal against direct below the first mode: {error:.1e}")
assert error < 1e-4                                            # measured 2e-6
```

## Damping in dynamics

Rayleigh damping per component and for the whole structure, and the modal damping ratio
of the transient on modes, are declared on {doc}`materials`. With a strong stiffness
term beta K there is a cluster of real eigenvalues near -1/beta; a complex shift
`sigma=` moves Arnoldi away from it.

:::{admonition} Differentiability
:class: dj-differentiable

- **Modes**: eigenvalues and modes are differentiable (`jax.grad`, `jax.jvp`) while the
  eigenvalues are simple. For a **repeated eigenvalue** (a square section, a symmetric
  part), the mode derivatives do not exist: Lanczos raises `SingularMatrixError` (its
  message blames the supports, which is misleading), dense and LOBPCG return meaningless
  values with a warning, and frequency gradients warn. Break the symmetry, or derive a
  quantity that does not depend on the basis of the pair.
- **Transient**: `jax.grad` by default (`derivatives="reverse"`); `jax.jvp` and
  `jax.jacfwd` need `derivatives="forward"` (`jax.jacfwd` with the default raises), and
  second derivatives `derivatives="both"`. `jax.vmap` maps the values, the path and the
  start. Functions of time compile once; amplitudes they close over are differentiated.
- **Harmonic**: complex outputs; take `jnp.abs` or real parts for `jax.grad`, or
  `jax.jacfwd`.
:::

## Limits

- Eigenvector derivatives need simple eigenvalues; ARPACK may miss copies of exactly
  repeated ones.
- LOBPCG iterations grow as about 1/h with the Jacobi preconditioner; on thin shells on
  the GPU it is slow.
- At `rho_inf=1` with a support moving on samples, an oscillation of period 2h stays in
  the accelerations and the reactions: give the motion as a function of time.
- Explicit: linear cells only, first-order reactions on a moving support, penalty
  contact only, stiffness damping recommended.
- K, M and the modes keep the prescribed dofs at zero; the transient lifts imposed
  motions at each instant.

```{footbibliography}
```
