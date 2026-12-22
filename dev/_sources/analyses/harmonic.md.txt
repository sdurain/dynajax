# Harmonic analysis

Under loads that all vibrate at one frequency, $f(t) = \mathrm{Re}(\hat f e^{i\omega t})$, the steady motion of a linear
structure has the same frequency. Its complex amplitude solves

$$ (K + i \omega C - \omega^2 M)\, \hat u = \hat f(\omega) . $$

{py:func}`~dyna_jax.analysis.harmonic_analysis` solves it for each frequency of `path["frequency"]` (Hz). The theory:
[the problem](#th-fr-problem), [the direct method](#th-fr-direct), [the modal one](#th-fr-modal).

| `method` | What it does | When |
|---|---|---|
| `"direct"` (default) | one complex solve per frequency | few frequencies, any damping |
| `"modal"` | superposes `modes=` modes and the static response of the others | many frequencies |

| `HarmonicResult` field | Content |
|---|---|
| `frequency` | the frequencies `[n_f]` (Hz) |
| `displacement`, `velocity`, `acceleration` | complex amplitudes `[n_f, n_nodes, d]` |
| `reactions` | complex amplitudes of the support forces `[n_f, n_nodes, d]` |
| `observed` | with `observe=`, the outputs kept in place of the fields |

The modulus of an amplitude is the largest value over a period, its argument the phase. A load or an imposed
displacement is in phase with the others, unless it is declared with `phase=` ({doc}`/models/supports_and_loads`).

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

frequency = jnp.linspace(5.0, 30.0, 6)                     # below the first mode, 42 Hz
direct = dj.analysis.harmonic_analysis(beam, None, {"frequency": frequency})
modal = dj.analysis.harmonic_analysis(
    beam, None, {"frequency": frequency},
    settings=dj.analysis.harmonic_settings(method="modal", modes=6))
amplitude = jnp.abs(direct.displacement[:, tip, 2].mean(1))
print(amplitude)                                           # it grows towards the mode
on_modes = jnp.abs(modal.displacement[:, tip, 2].mean(1))
assert jnp.allclose(on_modes, amplitude, rtol=1e-4)


def largest(E):
    path = {"frequency": jnp.array([30.0])}
    response = dj.analysis.harmonic_analysis(beam, {"steel.E": E}, path)
    return jnp.abs(response.displacement[0, tip, 2].mean())


print(jax.grad(largest)(210e9))                            # m/Pa, negative
```

`inputs=("name",)` gives the response to each named load alone, on an axis after the frequencies: the transfer
functions.

## Limits

- No contact. The frequency is zero or more, and a structure without supports is singular at 0 Hz.
- `jax.grad` takes a real output: the modulus, the real part or the imaginary part of an amplitude.
- The modes of the modal method should reach 1.5 to 2 times the highest frequency.

## Signature

:::{dropdown} `harmonic_analysis`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.harmonic_analysis
   :no-index:
```
:::

:::{dropdown} `harmonic_settings`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.harmonic_settings
   :no-index:
```
:::

:::{dropdown} `HarmonicSettings`
```{eval-rst}
.. autoclass:: dyna_jax.analysis.HarmonicSettings
   :no-index:
   :no-members:
```
:::

:::{dropdown} `HarmonicResult`
```{eval-rst}
.. autoclass:: dyna_jax.analysis.HarmonicResult
   :no-index:
   :no-members:
```
:::
