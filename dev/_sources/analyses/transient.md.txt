# Transient analysis

The motion of a structure under loads that change with time:

$$ M \ddot u + C \dot u + K u + f_c(u, \dot u) = f(t), \qquad u(0) = u_0, \quad \dot u(0) = v_0 . $$

{py:func}`~dyna_jax.analysis.transient_analysis` integrates it over the instants of `path["time"]`. The theory:
[the equation](#th-ti-semidiscrete), [the implicit scheme](#th-ti-galpha), [the explicit one](#th-ti-central),
[the energies](#th-ti-energy).

| `scheme` | Kind | Step | When |
|---|---|---|---|
| [`"generalized-alpha"`](#th-ti-galpha) (default) {footcite}`chung1993` | implicit, second order | that of the path, or smaller with `substeps=` | structures, contact |
| [`"central-difference"`](#th-ti-central) | explicit, second order | at least that of the path, refined below [the stable step](#th-ti-stable-step) | short waves, impacts |
| `"Tsit5"`, `"Dopri8"`, `"Kvaerno5"`... | [the solvers of Diffrax](#th-ti-diffrax) | chosen from `rtol` and `atol` | small models, a reference solution |

| Key of `path` | Value |
|---|---|
| `"time"` | the instants `[n_t]`, increasing; the results are given there |
| a force, a pressure, an imposed displacement | its value at each instant `[n_t, ...]`, linear in between, or a function `lambda t: ...` |

| [`start`](#th-ti-start) | The motion starts from |
|---|---|
| `None` (default) | rest, with the initial velocities of the declarations |
| a `StaticResult` | a preloaded equilibrium |
| an instant of the `state` of a previous result | this instant, exactly |
| `{"displacement": u, "velocity": v}` | given fields `[n_nodes, d]` |

A load applied suddenly to a cantilever makes it oscillate up to twice the static deflection:

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

section = np.array([[0, 0], [0.1, 0], [0.1, 0.05], [0, 0.05]])
nodes = [[x, y, z] for x in np.linspace(0, 1, 9) for y, z in section]
cells = [np.arange(4 * i, 4 * i + 8) for i in range(8)]
mesh = dj.model.Mesh(np.array(nodes), {"hex8": np.array(cells)}).with_degree(2)
mesh = mesh.with_sets(node_sets={
    "root": mesh.nodes_where(lambda x, y, z: np.isclose(x, 0)),
    "tip": mesh.nodes_where(lambda x, y, z: np.isclose(x, 1))})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
setup.damping(stiffness=1e-5)
beam = setup.build()
tip = mesh.node_sets["tip"]

time = jnp.linspace(0.0, 0.05, 201)                        # steps of 0.25 ms
motion = dj.analysis.transient_analysis(beam, None, {"time": time})
w = motion.displacement[:, tip, 2].mean(1)
static = dj.analysis.static_analysis(beam).displacement[tip, 2].mean()
print(w.min() / static)                                    # 1.95
assert 1.8 < w.min() / static < 2.0
```

To go on after the last instant, take the last state:

```python
last = jax.tree.map(lambda a: a[-1], motion.state)
later = dj.analysis.transient_analysis(beam, None, {"time": 0.05 + time}, last)
assert jnp.allclose(later.displacement[0], motion.displacement[-1], atol=1e-12)
```

| `TransientResult` field | Content |
|---|---|
| `displacement`, `velocity`, `acceleration`, `reactions` | `[n_t, n_nodes, d]` |
| `contact` | the state of the contacts at each instant, or `None` |
| `energy` | `"kinetic"`, `"strain"`, `"external"`, `"damping"`, `"numerical"`, each `[n_t]` |
| `observed` | with `observe=`, the outputs kept in place of the fields |
| `state` | what a restart needs, at each instant; with `observe=`, at the last one |
| `status`, `steps`, `iterations` | the success, the number of steps, the Newton steps |

## Choosing the settings

- **Step**: the error on the period of a mode goes as the square of the step. With the default settings it is 1.2 % for
  20 steps per period, and 0.3 % for 40.
- **`rho_inf`**: 1 keeps the energy; a smaller value damps the frequencies that the step does not resolve. The default
  0.5 also keeps the contact forces smooth.
- **`observe`**: a dictionary of functions of one instant. Only their values are kept, and the memory no longer grows
  with the model.
- **`modes`**: integrates [the lowest modes](#th-ti-modes) in place of every unknown, with the static response of the
  others. It suits a linear model under slow loads, and it takes the damping by a ratio ({doc}`/materials/damping`).

```python
observe = {"tip": lambda r: r.displacement[tip, 2].mean()}
settings = dj.analysis.transient_settings(modes=6)
on_modes = dj.analysis.transient_analysis(beam, None, {"time": time}, observe=observe,
                                          settings=settings)
assert jnp.abs(on_modes.observed["tip"] - w).max() < 1e-2 * jnp.abs(w).max()
```

`derivatives=` chooses the derivative that the analysis can give:

| `derivatives` | What it allows |
|---|---|
| `"reverse"` (default) | `jax.grad`: a few outputs, many parameters |
| `"forward"` | `jax.jvp`, `jax.jacfwd`: a few parameters, many outputs |
| `"both"` | second derivatives, by `jax.jacfwd(jax.grad(f))` |

## Operating deflection shapes

{py:func}`~dyna_jax.analysis.operating_shapes` takes the spectrum of a motion and gives its shape at the largest peaks,
as complex modes: how the structure really moves at these frequencies ([the theory](#th-fr-ods)). The instants must be
evenly spaced, and the resolution is the inverse of the time analysed, here 20 Hz.

```python
shapes = dj.analysis.operating_shapes(beam, motion, count=1)
first = dj.analysis.modal_analysis(beam.stiffness(), beam.mass(), 1).frequencies[0]
assert abs(shapes.frequencies[0] - first) < 20.0
```

## The schemes in your own integration

Both schemes are solvers of Diffrax, in `dj.integrators`, for a system of second order that you write yourself:

| Object | What it is |
|---|---|
| `GeneralizedAlpha`, `CentralDifference` | the two schemes, the `solver=` of `diffrax.diffeqsolve` |
| `SecondOrderSystem` | the terms: the mass and the functions that solve a step or give an acceleration |
| `SecondOrderState` | the state: displacement, velocity, acceleration |
| `StepSolution` | what the function that solves a step returns |
| `PathSteps` | the step sizes that stop at the instants of a path, the `stepsize_controller=` |

## Limits

- The explicit scheme takes the linear cells (hex8, tet4, quad4, tri3) without beams nor shells, and contacts by
  penalty.
- The solvers of Diffrax keep no history of friction, and the explicit ones are limited by the highest frequency of the
  mesh.
- With `rho_inf=1`, a support that moves on given instants leaves an oscillation in the accelerations and in the
  reactions. Give its motion as a function of time.
- A value that enters the stiffness, the mass or the damping is refused in the path: give it in `values`.

## Signature

:::{dropdown} `transient_analysis`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.transient_analysis
   :no-index:
```
:::

:::{dropdown} `transient_settings`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.transient_settings
   :no-index:
```
:::

:::{dropdown} `TransientSettings`
```{eval-rst}
.. autoclass:: dyna_jax.analysis.TransientSettings
   :no-index:
   :no-members:
```
:::

:::{dropdown} `TransientResult`
```{eval-rst}
.. autoclass:: dyna_jax.analysis.TransientResult
   :no-index:
   :no-members:
```
:::

:::{dropdown} `TransientState`
```{eval-rst}
.. autoclass:: dyna_jax.analysis.TransientState
   :no-index:
   :no-members:
```
:::

:::{dropdown} `operating_shapes`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.operating_shapes
   :no-index:
```
:::

:::{dropdown} `GeneralizedAlpha`
```{eval-rst}
.. autoclass:: dyna_jax.integrators.GeneralizedAlpha
   :no-index:
   :no-members:
```
:::

:::{dropdown} `CentralDifference`
```{eval-rst}
.. autoclass:: dyna_jax.integrators.CentralDifference
   :no-index:
   :no-members:
```
:::

:::{dropdown} `SecondOrderSystem`
```{eval-rst}
.. autoclass:: dyna_jax.integrators.SecondOrderSystem
   :no-index:
   :no-members:
```
:::

:::{dropdown} `SecondOrderState`
```{eval-rst}
.. autoclass:: dyna_jax.integrators.SecondOrderState
   :no-index:
   :no-members:
```
:::

:::{dropdown} `StepSolution`
```{eval-rst}
.. autoclass:: dyna_jax.integrators.StepSolution
   :no-index:
   :no-members:
```
:::

:::{dropdown} `PathSteps`
```{eval-rst}
.. autoclass:: dyna_jax.integrators.PathSteps
   :no-index:
   :no-members:
```
:::

```{footbibliography}
```
