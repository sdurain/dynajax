# Complex modes

With damping, or with a stiffness that is not symmetric as under a sliding contact, the free motions
$u = \phi\, e^{\lambda t}$ are the solutions of the quadratic eigenvalue problem

$$ (\lambda^2 M + \lambda C + K)\, \phi = 0, \qquad \lambda = \sigma + i\omega . $$

The frequency is $\omega / 2\pi$ and the damping ratio $-\sigma / |\lambda|$. A positive $\sigma$ is an unstable mode,
whose vibration grows: the flutter of a structure, the squeal of a brake. The theory:
[the quadratic problem](#th-ep-complex), [the linearization](#th-ep-linearize).

{py:func}`~dyna_jax.analysis.modal_analysis` solves it when it is given `C=`, or the setting `symmetric=False`:

| `method` | What it does | When |
|---|---|---|
| [`"arnoldi"`](#th-ep-arnoldi) (default, on the CPU) | the modes nearest the shift, to round-off | every size whose factorization fits in memory |
| [`"homotopy"`](#th-ep-homotopy) | projects the problem on a few real modes and their corrections | large models; several frictions |
| [`"dense"`](#th-ep-complex-dense) | every mode | small or reduced models; the GPU |

| `ModalResult` field | Content |
|---|---|
| `eigenvalues` | $\lambda$ (1/s), one of each conjugate pair |
| `frequencies` | $\omega / 2\pi$ (Hz) |
| `modes`, `left_modes` | $\phi$ and $\psi$, with $\psi^T (2\lambda M + C)\phi = 1$ |

## A damped structure

A mass on a spring and a damper, $m = 1$ kg, $k = 10^4$ N/m, $c = 4$ N s/m, has $\sigma = -c / 2m$:

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

k, c, m = (jnp.array([[value]]) for value in (1e4, 4.0, 1.0))
damped = dj.analysis.modal_analysis(k, m, 1, C=c)
assert np.isclose(damped.eigenvalues[0], -2 + 1j * np.sqrt(1e4 - 4), rtol=1e-10)
```

(cea)=
## A sliding contact

A complex eigenvalue analysis finds the friction at which a steady sliding becomes unstable, in four steps:

1. the contact is declared with `friction=` and `drive=`, the velocity of the master;
2. `static_analysis` gives the sliding equilibrium;
3. {py:func}`~dyna_jax.analysis.linearize` gives the matrices of the small motions about it;
4. `modal_analysis` gives their complex modes.

Here, a block that leans on a belt: its modes are stable for $\mu$ = 0.2, and one is unstable for $\mu$ = 0.5.

```python
a, lean = 0.05, 0.02                                       # m
base = np.array([[0, 0, 0], [a, 0, 0], [a, a, 0], [0, a, 0]])
block = dj.model.Mesh(np.r_[base, base + [lean, 0, a]],
                      {"hex8": np.arange(8)[None]},
                      node_sets={"bottom": np.arange(4), "top": np.arange(4, 8)})
setup = dj.model.Setup(block)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("hold", nodes="top", x=0.0, y=0.0, z=-1e-5)
setup.rigid("belt", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
setup.contact("rub", slave="bottom", master="belt", friction=0.2,
              drive=(1.0, 0.0, 0.0))
structure = setup.build()
settings = dj.analysis.modal_settings(symmetric=False, method="dense")


def growth(mu):
    """The largest growth rate of the modes (1/s)."""
    sliding = dj.analysis.static_analysis(structure, {"rub.friction": mu})
    system = dj.analysis.linearize(structure, sliding)
    modes = dj.analysis.modal_analysis(system.stiffness, system.mass, 8,
                                       settings=settings)
    return modes.eigenvalues.real.max()


print(growth(0.2), growth(0.5))
assert growth(0.2) < 1e-3 < 1e3 < growth(0.5)
```

`linearize` has two more options: `slip_damping=True` adds the damping that the friction gives across the sliding, and
`friction=False` leaves the friction out, for the nominal problem below.

## Many frictions on a large model

The [homotopy method](#th-ep-homotopy) starts from the real modes of a nominal symmetric problem, the same contact
without friction, and adds the terms of a series of order `homotopy_order` (3 by default), computed on `real_modes`
modes. {py:func}`~dyna_jax.reduction.homotopy_basis` builds this basis once, and `linearize(..., basis=)` then gives
small dense matrices for each friction:

```python
sliding = dj.analysis.static_analysis(structure, {"rub.friction": 0.5})
system = dj.analysis.linearize(structure, sliding)
nominal = dj.analysis.linearize(structure, sliding, friction=False)
basis = dj.reduction.homotopy_basis(system.stiffness, system.mass, 3,
                                    nominal=(nominal.stiffness, nominal.mass))
small = dj.analysis.linearize(structure, sliding, basis=system.free_dofs(basis))
modes = dj.analysis.modal_analysis(small.stiffness, small.mass, 3,
                                   settings=settings)
assert abs(modes.eigenvalues.real.max() / growth(0.5) - 1) < 1e-2
```

The basis holds for the statuses of contact where it was built: build another one when pairs open or close. Without a
basis of your own, `modal_settings(method="homotopy", symmetric=False)` with `nominal=` does it in one call. A whole
study is in {doc}`/examples/CEA_homotopique`.

## Limits

- `linearize` takes contacts in small sliding on linear facets, and one equilibrium per call: use `jax.vmap` for
  several.
- The derivatives of a mode need simple eigenvalues; at the onset of an instability two eigenvalues meet, and their
  derivatives are infinite.
- A strong damping of stiffness gathers real eigenvalues near $-1/\beta$: a complex shift `sigma=` keeps Arnoldi away
  from them.
- `homotopy_basis` runs on the host, without derivative.

## Signature

The arguments of `modal_analysis` and of its settings are on {doc}`modal`.

:::{dropdown} `linearize`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.linearize
   :no-index:
```
:::

:::{dropdown} `LinearizedSystem`
```{eval-rst}
.. autoclass:: dyna_jax.analysis.LinearizedSystem
   :no-index:
   :no-members:
```
:::

:::{dropdown} `homotopy_basis`
```{eval-rst}
.. autofunction:: dyna_jax.reduction.homotopy_basis
   :no-index:
```
:::
