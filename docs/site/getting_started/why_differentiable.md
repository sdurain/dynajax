# Why a differentiable solver?

A finite element model maps parameters $\boldsymbol\theta$ (moduli, densities, thicknesses, loads, contact
stiffnesses, the shape itself) to a response $\mathbf{u}(\boldsymbol\theta)$, and the response to quantities of
interest $J(\mathbf{u}, \boldsymbol\theta)$: a deflection, a frequency, a peak acceleration, the misfit to a
measurement. Most questions an engineer asks of a model are questions about the derivative $\mathrm{d}J/\mathrm{d}
\boldsymbol\theta$:

* **Sensitivity**: which parameters matter, and where in the structure (a field of sensitivities per cell)?
* **Identification and model updating**: which parameters make the model reproduce a test? A gradient-based optimizer
  (Gauss-Newton, Levenberg-Marquardt, L-BFGS, Adam) needs $\mathrm{d}J/\mathrm{d}\boldsymbol\theta$ at each step.
* **Design optimization**: which thickness distribution minimizes the mass under a frequency constraint?
* **Uncertainty propagation**: the first-order moments of a response, and the Hessian-free samplers of Bayesian
  inference, use the gradient.
* **Coupling with machine learning**: a neural network that predicts a field of properties, trained through the
  simulation, needs the derivative of the simulation with respect to its output.

## Three ways to get a derivative

```{list-table}
:header-rows: 1
:widths: 22 39 39

* - Method
  - Cost for $p$ parameters, one output
  - Accuracy
* - Finite differences
  - $p$ (forward) or $2p$ (central) extra analyses
  - truncation and round-off errors; a step to tune per parameter; unusable for fields ($p$ = number of cells)
* - Hand-written adjoint
  - one extra linear solve, whatever $p$
  - exact, but derived and coded by hand for each analysis and each output; rarely available for contact or time
    integration
* - Automatic differentiation (DynaJAX)
  - forward mode: $p$ tangent solves; reverse mode: one adjoint solve per output, whatever $p$
  - exact to round-off, for any output written in JAX, composed through any chain of analyses
```

For a linear static problem $\mathbf{K}(\boldsymbol\theta)\,\mathbf{u} = \mathbf{f}(\boldsymbol\theta)$, the
derivative follows from the equation itself:

$$
\frac{\mathrm{d}\mathbf{u}}{\mathrm{d}\theta_i} = \mathbf{K}^{-1}\left(\frac{\partial\mathbf{f}}{\partial\theta_i}
- \frac{\partial\mathbf{K}}{\partial\theta_i}\,\mathbf{u}\right),
\qquad
\frac{\mathrm{d}J}{\mathrm{d}\theta_i} = \frac{\partial J}{\partial\theta_i}
+ \boldsymbol\lambda^{\mathsf T}\left(\frac{\partial\mathbf{f}}{\partial\theta_i}
- \frac{\partial\mathbf{K}}{\partial\theta_i}\,\mathbf{u}\right),
\quad \mathbf{K}^{\mathsf T}\boldsymbol\lambda = \frac{\partial J}{\partial\mathbf{u}}.
$$

The first form (forward mode, one solve per parameter) and the second (reverse mode, one adjoint solve for all
parameters) are what JAX computes when it differentiates through DynaJAX: the solve is declared as a linear equation
(`jax.lax.custom_linear_solve`), so its derivative reuses the factorization of $\mathbf{K}$. Nothing of this is written
by the user: the quantity of interest is any JAX function of the result.

## A gradient and its check

The tip deflection of a cantilever, differentiated with respect to the Young's modulus, the density (which does not
enter a static deflection under a point load) and the load, then checked by central finite differences:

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


mesh = box_mesh(8, 1, 1, 1.0, 0.1, 0.1).with_degree(2)
root = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
tip = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 1.0))
mesh = mesh.with_sets(node_sets={"root": root, "tip": tip})

setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
structure = setup.build()


def deflection(values):
    result = dj.analysis.static_analysis(structure, values)
    return -result.displacement[tip, 2].mean()


theta = {"steel.E": 210e9, "steel.rho": 7850.0, "end.z": -1e3}
gradient = jax.grad(deflection)(theta)            # one adjoint solve for the three
for key, value in theta.items():
    h = 1e-4 * abs(value)                      # relative step 1e-4
    up, down = dict(theta, **{key: value + h}), dict(theta, **{key: value - h})
    fd = (deflection(up) - deflection(down)) / (2 * h)
    print(f"{key:10s} AD {float(gradient[key]): .6e}   FD {float(fd): .6e}")
    assert jnp.allclose(gradient[key], fd, rtol=1e-6, atol=1e-30)    # 1e-6 relative
```

The derivative with respect to the density is zero (it enters only the mass and the gravity), the one with respect to
the load is $-\delta/P$, and the one with respect to the modulus is $-\delta/E$: the deflection is proportional to
$P/E$. Finite differences agree to their own accuracy, and that accuracy has to be tuned: with a relative step $h$ their
truncation error is of order $h^2$ and their round-off error of order $\epsilon/h$, $\epsilon$ the relative accuracy
of the solve. A step of $10^{-6}$ gives a relative error of $6\times10^{-6}$ here (round-off dominates); $10^{-4}$
gives better than $10^{-6}$. Automatic differentiation has no step: it is exact to round-off, and costs one adjoint
solve however many values are differentiated.

## What is differentiable, and what is not

Every analysis of DynaJAX is differentiable with respect to its named values, and the geometry through
`Structure.with_nodes`. The derivatives are exact where the response is smooth. They need care where it is not:

* **Contact**: the status of a pair (open, stuck, sliding) changes the equations; at a change the derivative is
  one-sided. Penalty and augmented Lagrangian regularize the response; the derivative is that of the current status.
* **Repeated eigenvalues**: the mode shapes of a pair of equal eigenvalues have no derivative (any combination of
  the two is a mode). DynaJAX writes a `WARNING` when it differentiates through such a pair; the eigenvalue derivatives
  are right only for perturbations that keep the symmetry, and a mode-shape derivative either fails (Lanczos raises a
  `SingularMatrixError`) or is meaningless (dense and LOBPCG methods). Differentiate the modes of models without
  repeated frequencies: a beam of rectangular section, not a square one.
* **What is not a value**: the mesh topology, the regions, the number of modes, the choice of a formulation are
  static: changing them builds the model again.

{doc}`/user_guide/differentiation` details each analysis, its mechanism and its tests, and
{doc}`/theory/differentiation` the mathematics.
