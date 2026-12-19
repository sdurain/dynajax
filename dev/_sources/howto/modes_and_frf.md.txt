# How to compute modes and a frequency response

**1. The model**, with its damping (Rayleigh, `alpha M + beta K`):

```python
from pathlib import Path

import jax.numpy as jnp

import dyna_jax as dj

REPOSITORY = Path(dj.__file__).resolve().parents[1]
deck = dj.exchange.read_deck(
    REPOSITORY / "examples" / "geom_basic" / "beam_3d.msh", units="m")
mesh = dj.model.Mesh.from_deck(deck)
tip = mesh.node_sets["tip"]
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="clamp", x=0.0, y=0.0, z=0.0)
setup.force("load", nodes="tip", z=-1e3, total=True)
setup.damping(stiffness=1e-5)
structure = setup.build()
```

**2. The modes**: {py:func}`~dyna_jax.analysis.modal_analysis` takes the stiffness, the mass and the number of
modes, the lowest first.

```python
K, M = structure.stiffness(), structure.mass()
modal = dj.analysis.modal_analysis(K, M, 6)
print("frequencies (Hz):", jnp.round(modal.frequencies, 2))
print("mode shapes:", modal.modes.shape)                    # [n_free, 6]
```

The square section gives pairs of equal frequencies (bending in y and in z): their mode shapes are any basis of
the pair.

**3. The frequency response**: {py:func}`~dyna_jax.analysis.harmonic_analysis` solves the harmonic problem at each
frequency of `path["frequency"]` (Hz), the loads of the setup as amplitudes.

```python
frequency = jnp.linspace(10.0, 200.0, 40)
response = dj.analysis.harmonic_analysis(structure, None, {"frequency": frequency})
amplitude = jnp.abs(response.displacement[:, tip, 2].mean(axis=-1))
peak = frequency[jnp.argmax(amplitude)]
print(f"largest response at {peak:.1f} Hz")
```

**By modal superposition** (faster for many frequencies), on `modes=` modes with the static correction:

```python
settings = dj.analysis.harmonic_settings(method="modal", modes=6)
modal_response = dj.analysis.harmonic_analysis(
    structure, None, {"frequency": frequency[:4]}, settings=settings)
direct = response.displacement[:4, tip, 2].mean(axis=-1)
by_modes = modal_response.displacement[:, tip, 2].mean(axis=-1)
assert float(jnp.abs(by_modes / direct - 1).max()) < 1e-3
```

See also: {doc}`/user_guide/dynamics` (the options, the transient analysis, the damping),
{doc}`/theory/eigenproblems`.
