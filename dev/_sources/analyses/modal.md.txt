# Modal analysis

The free vibrations of an undamped structure, $u = \phi \cos \omega t$, are the solutions of the eigenvalue problem

$$ K \phi = \omega^2 M \phi . $$

{py:func}`~dyna_jax.analysis.modal_analysis` computes the modes of lowest frequency, or those nearest a given one. The
theory: [the modes](#th-ep-real), [the methods](#th-ep-methods).

| `method` | Algorithm | Runs on | When |
|---|---|---|---|
| [`"lanczos"`](#th-ep-lanczos) | shift-invert Lanczos, of ARPACK {footcite}`lehoucq1998` | the CPU | the default on the CPU |
| [`"lobpcg"`](#th-ep-lobpcg) | LOBPCG {footcite}`knyazev2001`, Jacobi preconditioner | the device | the default on the GPU |
| [`"dense"`](#th-ep-dense) | every mode, by LAPACK | the device | matrices of a reduced model; at most 6000 sparse unknowns |

| `ModalResult` field | Content |
|---|---|
| `frequencies` | $\omega / 2\pi$ (Hz), in ascending order `[n_modes]` |
| `eigenvalues` | $\omega^2$ `[n_modes]` |
| `modes` | $\phi$ `[n_free, n_modes]`, with $\phi^T M \phi = 1$, or a largest component of 1 (`normalization="max"`) |

It takes the matrices of the structure. Here, a cantilever of steel against the theory of beams:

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

K, M = beam.stiffness(), beam.mass()
modes = dj.analysis.modal_analysis(K, M, 4)
EI, rho_A = 210e9 * 0.1 * 0.05**3 / 12, 7850.0 * 0.1 * 0.05
theory = 1.8751**2 / (2 * np.pi) * np.sqrt(EI / rho_A)
print(modes.frequencies, theory)                           # Hz
assert abs(modes.frequencies[0] / theory - 1) < 3e-2       # 1.7 %, the clamp in 3D

shapes = beam.dofmap.expand(modes.modes.T)                 # [4, n_nodes, 3]
```

`sigma=` moves the search: `modal_settings(sigma=(2 * np.pi * 3000.0)**2)` gives the modes nearest 3000 Hz. `cache=`
writes the modes in a file, read again by the next run on the same matrices.

## Comparing modes

The [modal assurance criterion](#th-ep-mac) is 1 for two modes of the same shape and 0 for orthogonal shapes:

$$ \mathrm{MAC}_{ij} = \frac{|\phi_i^H \psi_j|^2}{(\phi_i^H \phi_i)\,(\psi_j^H \psi_j)} . $$

{py:func}`~dyna_jax.analysis.mac` gives its matrix, and {py:func}`~dyna_jax.view.mac_figure` draws it.

```python
lobpcg = dj.analysis.modal_settings(method="lobpcg")
other = dj.analysis.modal_analysis(K, M, 4, settings=lobpcg)
same = dj.analysis.mac(modes.modes, other.modes)
assert jnp.allclose(jnp.diag(same), 1.0, atol=1e-8)
```

## Limits

- **Repeated frequencies**, as those of a square section, have no differentiable mode: any combination of their modes is
  a mode. The gradient of the frequency gives a warning; the gradient of the mode is refused by Lanczos, with a
  `SingularMatrixError`, and has no meaning with the other methods.
- LOBPCG needs more iterations on fine meshes, about as the inverse of the size of the cells, and it is slow on thin
  shells.
- `n_modes` is below the number of unknowns. A structure without supports is accepted: its rigid motions come first, at
  0 Hz.

## Signature

:::{dropdown} `modal_analysis`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.modal_analysis
   :no-index:
```
:::

:::{dropdown} `modal_settings`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.modal_settings
   :no-index:
```
:::

:::{dropdown} `ModalResult`
```{eval-rst}
.. autoclass:: dyna_jax.analysis.ModalResult
   :no-index:
   :no-members:
```
:::

:::{dropdown} `mac`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.mac
   :no-index:
```
:::

:::{dropdown} `mac_figure`
```{eval-rst}
.. autofunction:: dyna_jax.view.mac_figure
   :no-index:
```
:::

```{footbibliography}
```
