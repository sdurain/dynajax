# Differentiation

Every analysis of DynaJAX is a function of the named values of the model (moduli, densities, loads, penalties,
friction coefficients, fields per cell, node coordinates) that JAX can differentiate: `jax.grad`, `jax.jvp`,
`jax.jacfwd`, `jax.jacrev`, `jax.hessian`, under `jax.jit` and `jax.vmap`. This page states **what** is
differentiated (the discrete solution the solvers return), **how** (one rule per mathematical object, never the
iterations of a solver), **where the derivatives stop being defined** (contact statuses, repeated eigenvalues, step
counts) and how they are verified. The notation is that of {ref}`th-notation`: $\boldsymbol\theta$ the values,
$\dot{(\cdot)}$ a tangent (forward mode), $\bar{(\cdot)}$ a cotangent (reverse mode).

(th-ad-principles)=
## Principles

**Discretize, then differentiate.** The object differentiated is the solution of the discrete equations (the
finite-element system, the time-stepping scheme, the discrete eigenproblem), not the continuous problem. A derivative
is exact for that discrete solution up to the tolerances of the solvers (Newton, Krylov, Uzawa): it is the derivative
a finite difference converges to as its step shrinks, and the derivative an optimizer needs for the discrete
objective it minimizes {footcite}`griewank2008`.

1. **Values are leaves, topology is static.** Each number given to a declaration of
   {py:class}`~dyna_jax.model.Setup` becomes a value `"<declaration>.<keyword>"` of the structure, a JAX array (a
   scalar, or a field of one entry per cell or per node). The mesh, its regions, the prescribed components, the laws,
   the formulations, the contact pairs and the shapes of the values are fixed when the model is built: a change
   builds again; a new value of the same shape compiles nothing again.
2. **No solver is differentiated through its iterations.** A linear solve is differentiated from its linear equation,
   a nonlinear root by the implicit function theorem, an eigenpair by its own derivative rule, a time integration by
   the adjoints of Diffrax {footcite}`kidger2021`. The number of iterations, the preconditioner and the factorization
   carry no derivative.
3. **Host code is never differentiated.** SuperLU, PARDISO, ARPACK, the contact search and the messages run on the host
   through `jax.pure_callback` (or a buffer callback); their inputs pass through `jax.lax.stop_gradient`, and a rule
   written in JAX supplies the derivative. Callbacks accept `jax.jit` and `jax.vmap` (one host call per batch).
4. **One derivative rule per object** ({doc}`/developer/architecture`): the eigenpairs in
   `dyna_jax/linalg/eigen.py`, the complex modes in `dyna_jax/linalg/eigen_complex.py`, the linear solves in
   `dyna_jax/linalg/factorization.py`. Every analysis reaches them; none writes its own.
5. **float64.** `import dyna_jax` enables `jax_enable_x64` for the process (structural matrices span many orders of
   magnitude); the solves accept float64 and complex128 only, and every tolerance of the library assumes it.

(th-ad-modes)=
## Forward and reverse modes

For an output $\mathbf y = \mathbf F(\boldsymbol\theta)$ with Jacobian $\mathbf J = \partial\mathbf F/\partial
\boldsymbol\theta$, the forward mode propagates a tangent and the reverse mode a cotangent {footcite}`griewank2008`:

$$
\dot{\mathbf y} = \mathbf J\,\dot{\boldsymbol\theta}\quad(\texttt{jax.jvp}),\qquad
\bar{\boldsymbol\theta} = \mathbf J^{\mathsf T}\,\bar{\mathbf y}\quad(\texttt{jax.vjp},\ \texttt{jax.grad}) .
$$ (eq-ad-modes)

One forward pass gives one column of $\mathbf J$, one reverse pass one row: `jax.grad` of a scalar objective costs a
small multiple of the analysis whatever the number of values (a field of moduli per cell), `jax.jacfwd` is cheaper
when there are few values and many outputs. **Second derivatives** compose the two: the Hessian-vector product
$\mathbf H\mathbf v$ is a forward pass over the reverse pass (`jax.jvp` of `jax.grad`, which is what `jax.hessian`
does). Forward over reverse is the recipe that works for every analysis that has second derivatives
({ref}`th-ad-second`).

(th-ad-linear)=
## Linear solves

The solution of $\mathbf A\mathbf x = \mathbf b$, $\mathbf A$ sparse with fixed pattern and values $\mathbf a$,
differentiates as

$$
\dot{\mathbf x} = \mathbf A^{-1}\left(\dot{\mathbf b} - \dot{\mathbf A}\,\mathbf x\right),\qquad
\boldsymbol\lambda = \mathbf A^{-\mathsf T}\bar{\mathbf x},\quad \bar{\mathbf b} = \boldsymbol\lambda,\quad
\bar a_{(ij)} = -\lambda_i x_j ,
$$ (eq-ad-linear)

the last one on the stored entries $(ij)$ of the pattern only. {py:func}`~dyna_jax.linalg.factorize` factorizes
`stop_gradient` of the values once on the host (or in JAX for a dense matrix, or with cuDSS on the GPU) and returns
a {py:class}`~dyna_jax.linalg.Factorization` whose `solve` is

```text
jax.lax.custom_linear_solve(matvec = lambda x: A @ x,  b,  solve = factors.solve("N"),
                            transpose_solve = factors.solve("T"))
```

JAX derives {eq}`eq-ad-linear` from this linear equation: $\dot{\mathbf A}\mathbf x$ comes from differentiating the
product written in JAX, the reverse mode solves with $\mathbf A^{\mathsf T}$ on the **same factors**, and higher
orders differentiate the same rule again. Properties:

* **Complex systems** (the dynamic stiffness of {doc}`frequency_response`): JAX transposes linear maps without
  conjugating, so the reverse solve is with $\mathbf A^{\mathsf T}$, never $\mathbf A^{\mathsf H}$; the gradient of a
  real objective of complex responses then follows JAX's convention for complex numbers.
* **Cost.** A linear static equilibrium on the CPU makes one factorization and two host solves, its
  `jax.value_and_grad` one more solve: three (`tests/test_static_analysis.py::test_a_linear_equilibrium_makes_two_host_
  solves_and_its_gradient_three`, which counts the host calls).
* **Memory of the factors.** The factors live in a store ({py:data}`~dyna_jax.linalg.STORE`, 64 factorizations or
  16 GB by default); a batch or a reverse pass that needs more raises
  {py:class}`~dyna_jax.linalg.FactorizationEvictedError` ({doc}`linear_algebra`).

(th-ad-implicit)=
## Static equilibria: the implicit function theorem

A static equilibrium is the root of the residual $\mathbf R(\mathbf u, \boldsymbol\theta) = \mathbf 0$ on the free
dofs ({doc}`nonlinear_solvers`). If the tangent $\mathbf J = \partial\mathbf R/\partial\mathbf u$ is regular at the
root, the implicit function theorem gives

$$
\dot{\mathbf u} = -\mathbf J^{-1}\frac{\partial\mathbf R}{\partial\boldsymbol\theta}\dot{\boldsymbol\theta},\qquad
\mathbf J^{\mathsf T}\boldsymbol\lambda = \bar{\mathbf u},\quad \bar{\boldsymbol\theta} = -\left(\frac{\partial\mathbf
R}{\partial\boldsymbol\theta}\right)^{\mathsf T}\boldsymbol\lambda ,
$$ (eq-ad-ift)

one linear solve with the tangent (forward) or its transpose (reverse) per derivative, whatever the number of Newton
iterations {footcite}`blondel2022`. The products $\mathbf J\mathbf v$ and $\mathbf J^{\mathsf T}\mathbf w$ come from
`jax.linearize` and `jax.linear_transpose` of the residual; the tangent is never assembled for this purpose. The
mechanism depends on the solver:

```{list-table} The implicit derivatives of the static solvers
:header-rows: 1
:widths: 28 36 36

* - Solver
  - Mechanism
  - Linear solve of {eq}`eq-ad-ift`
* - Newton (without contact, penalty contact, friction)
  - `optx.root_find(optx.Newton)` with `optx.ImplicitAdjoint`
  - the same preconditioned solver as the Newton steps (exact factorization, conjugate gradient, BiCGStab, Woodbury)
* - Lagrange multipliers (semi-smooth Newton)
  - `jax.lax.custom_root`
  - the bordered matrix of $(\mathbf u, \mathbf w, \boldsymbol\lambda)$ factorized on the host, its transpose in reverse
* - augmented Lagrangian (Uzawa with Anderson mixing)
  - `optx.fixed_point` with `optx.ImplicitAdjoint`
  - the fixed point $\boldsymbol\lambda = \boldsymbol\Phi(\boldsymbol\lambda, \boldsymbol\theta)$, each product an
    inner implicit solve of the equilibrium
```

**The root is differentiated as converged.** {eq}`eq-ad-ift` holds at the exact root; at a root converged to a
tolerance $\varepsilon$ the derivative carries an error of the order of $\varepsilon$ relative to the derivative. This
matters most for the augmented Lagrangian, whose outer loop stops at `contact_tol` (default $10^{-4}$ relative to the
contact forces): in the documentation audit of 2026-12-15 (CPU, the pressed block of the contact tests), the identity
$E\,\partial P/\partial E = P$ held to $2.6\times10^{-5}$ at the default and to $3.9\times10^{-12}$ with
`contact_tol=1e-10`; the derivative in the penalty, zero for an exact contact, was $2.7\times10^{-4}$ and then
$3.9\times10^{-11}$. For derivative studies with `method="augmented"`, give a small `contact_tol` (the tests use
$10^{-9}$ to $10^{-10}$) or take `method="lagrange"`, which is exact.

(th-ad-paths)=
## Load paths and histories

A load path is a `jax.lax.scan` of increments, each the root of {eq}`eq-ad-ift`, and the state at the start of an
increment (the slips of friction, the contact points of large sliding, the multipliers) is passed **in
the arguments** of the root find, never only through its start value: the implicit adjoint then differentiates the
whole history, increment after increment, as a chain of implicit functions $\mathbf u_n = \mathbf u_n(\mathbf
u_{n-1}, \mathbf q_{n-1}, \boldsymbol\theta)$. Each increment is rematerialized by `jax.checkpoint`: the reverse
mode keeps the carry alone and solves the increment again. The stiffness, its absolute values and the preconditioner
are built once, outside the scan, under `stop_gradient`, so that neither the store nor the reverse memory grows with
the increments; the values of $\mathbf K$ (moduli, element values) are therefore refused on a path. Measured on 4192
free dofs (docstring of `_equilibrium` in `dyna_jax/analysis/static.py`): 37 bytes per increment and free dof instead of
470, and a gradient in 2.4 times the analysis instead of 1.55; without the checkpoint, JAX's reverse mode of the scan
lost the custom rule of the implicit root at second order.

(th-ad-eigen)=
## Eigenproblems

The derivative rules of {doc}`eigenproblems` are written once: for a simple real eigenpair,
$\mathrm d\lambda = \boldsymbol\varphi^{\mathsf T}(\mathrm d\mathbf K - \lambda\,\mathrm d\mathbf M)
\boldsymbol\varphi$ and the bordered system {eq}`eq-ep-bordered` for the mode {footcite}`nelson1976`; for a simple
complex eigenvalue, $\mathrm d\lambda = -\boldsymbol\psi^{\mathsf T}\mathrm d\mathbf T\,\boldsymbol\varphi$ and
{eq}`eq-ep-complex-derivative` {footcite}`andrew1993`. Their properties:

* the forward solvers (ARPACK, LAPACK, LOBPCG) are never differentiated; the rule is a `jax.custom_jvp` that JAX
  transposes for the reverse mode and differentiates again for second derivatives;
* the bordered factorizations sit inside the solve of a `custom_linear_solve`, so that a frequency gradient makes
  none (`tests/test_modal.py::test_frequency_gradient_uses_no_eigenvector_factorizations`); with Lanczos, the $k$
  bordered systems are solved together, so that reading one mode pays all $k$ factorizations;
* **repeated eigenvalues**: the eigenvector derivatives are undefined. A differentiated call warns when two computed
  eigenvalues are closer than $10^{-8}$ (relative). The audit of 2026-12-15 measured, on the square cantilever of the
  getting-started guide (a pair of bending modes): eigenvalue derivatives right (the derivative in the density to
  $10^{-16}$, a perturbation that keeps the symmetry), but `"lanczos"` raising `SingularMatrixError` for a mode
  derivative, also of the simple mode beside the pair (its message blames the boundary conditions, while the
  singular matrix is the bordered system), and `"dense"` and `"lobpcg"` returning finite numbers with no meaning.

(th-ad-transient)=
## Time integration

The transient analysis is a `diffrax.diffeqsolve` whose solver is the scheme of {doc}`time_integration`; Diffrax
owns the loop, the saves and the adjoints. `transient_settings(derivatives=...)`
({py:data}`~dyna_jax.analysis.DERIVATIVES`) chooses the adjoint:

```{list-table}
:header-rows: 1
:widths: 14 30 56

* - `derivatives`
  - Diffrax adjoint
  - Use and cost
* - `"reverse"` (default)
  - `RecursiveCheckpointAdjoint(checkpoints)`
  - `jax.grad`. Binomial checkpointing {footcite}`griewank2008`: $\lfloor\sqrt{2n}\rfloor$ checkpoints for $n$ steps
    known before the solve, 447 when unknown (central differences, adaptive solvers), capped so that they hold at most
    1 GiB (`CHECKPOINT_BYTES`); the memory is bounded and the steps are recomputed
* - `"forward"`
  - `ForwardMode`
  - `jax.jvp`, `jax.jacfwd`, {py:func}`~dyna_jax.doe.run` with `gradients=True`; a forward derivative of the reverse
    adjoint is refused by JAX (a `custom_vjp` under `jvp`)
* - `"both"`
  - `DirectAdjoint`
  - second derivatives (`jax.jacfwd(jax.grad(...))`); needs the number of steps before the solve: refused with central
    differences and adaptive solvers
```

`BacksolveAdjoint` (the continuous adjoint) is refused: the structural schemes have no adjoint equation of their own,
and the state holds the forces of the step. The derivative is that of the discrete trajectory, the "discretize, then
differentiate" adjoint {footcite}`giles2008`. Inside a step, the step matrix is factorized without gradient once per
step size and the step solves the matrix built again from the leaves, so that {eq}`eq-ad-linear` applies; with
contact, each implicit step is a static equilibrium differentiated by {eq}`eq-ad-ift` inside the checkpointed
adjoint. The step of central differences (Irons' bound) and the step sizes of adaptive solvers are under
`stop_gradient`: the **number of steps carries no derivative**.

The memory of the default checkpoints is bounded whatever the window: XLA's memory analysis gives 11.7 MiB of
temporaries for the gradient over $10^3$ and over $10^4$ explicit steps with 447 checkpoints, 1.3 MiB with 10, and
28.6 MiB over $10^4$ generalized-alpha steps with $\lfloor\sqrt{2\cdot10^4}\rfloor = 141$
(`tests/test_transient_batches.py::test_the_memory_of_the_gradient_is_bounded_by_the_checkpoints`). Through impacts
and friction, the gradient of a generalized-alpha window of 100 steps through the first impact of a thrown block
agrees with central differences of the analysis to $3.1\times10^{-6}$ (modulus), $5.8\times10^{-9}$ (friction
coefficient) and $2.3\times10^{-6}$ (weights of a neural network correcting the model), within tolerances
$10^{-5}$, $10^{-8}$, $5\times10^{-5}$
(`tests/test_transient_batches.py::test_the_gradients_through_impacts_and_friction_in_implicit`).

**The frequency response** ({doc}`frequency_response`) maps the frequencies by `jax.lax.map` with `jax.checkpoint`
around each one: the reverse mode factorizes each frequency again rather than keep every factorization (two
factorizations and two solves per frequency in reverse, one and two in forward).

(th-ad-nonsmooth)=
## Non-smooth points

The discrete solution is only piecewise smooth where the model switches: a contact pair opens or closes, a pair
sticks or slides. The derivative returned is the derivative of the **final active set**
(the statuses of the converged solution), a one-sided derivative at a switch:

$$
\frac{\partial\mathbf u}{\partial\boldsymbol\theta}\bigg|_{\mathcal A} = -\mathbf J_{\mathcal A}^{-1}
\frac{\partial\mathbf R_{\mathcal A}}{\partial\boldsymbol\theta},
$$ (eq-ad-active-set)

$\mathcal A$ the set of closed (stuck, sliding) pairs at the root. A pair exactly at $g = 0$
counts as open (zero force, zero stiffness); a pair exactly on Coulomb's disc counts as sliding; statuses are
integers without derivative. In the documentation audit of 2026-12-15 (pressed block, penalty), $\partial P/\partial
z$ was $-1.017\times10^6$ at an approach of $10^{-9}$ and $0$ at a separation of $10^{-9}$: the kink is seen from one
side at a time. Finite-difference checks therefore keep both ends of the difference in one active set. Other
non-smooth points: `principal` stresses are differentiable only where the three values are distinct; the von Mises
stress has a safe square root (a finite gradient everywhere, a kink at a hydrostatic stress); the eigenvector
derivatives at repeated eigenvalues
({ref}`th-ad-eigen`).

(th-ad-shape)=
## Shape derivatives

{py:meth}`~dyna_jax.model.Structure.with_nodes` returns the same structure on new node coordinates $\mathbf X$
(`[n_nodes, 3]`, or `[n_nodes, 2]` for planar models), recomputing in JAX the gradients of the shape functions and the
volume weights of every cell, the radii of axisymmetry, the contact geometry (gaps, normals, weights), the load
geometry (facet areas and normals, nodal volumes) and the lumped masses. Every analysis then differentiates in
$\mathbf X$, the discrete form of a shape derivative with the mesh moving with the boundary. What stays fixed: the
contact pairs and their parent coordinates, the arms and weights of connections, the weights and offsets of bonds, the
directions of cylindrical frames (moved nodes of these are refused when concrete, said at WARNING level when traced),
and a gap given explicitly (its shape derivative is zero).

(th-ad-static)=
## What is not differentiated

```{list-table}
:header-rows: 1
:widths: 34 66

* - Input or step
  - Why, and what to do instead
* - the mesh, the regions, `Setup.build`, `exchange.read_deck`, the viewer
  - host NumPy: topology is static; a change builds again
* - integers and choices: `n_modes`, `steps`, `substeps`, `checkpoints`, `max_steps`, `chunk`, methods, backends
  - static arguments; a traced value raises JAX's own error
* - factorizations, preconditioners, $|\mathbf K|$, the default modal shift, the stable step, adaptive step sizes,
    the candidate search of large sliding
  - under `stop_gradient` by construction: only the solves and the roots carry derivatives
* - {py:func}`~dyna_jax.reduction.static_basis`, {py:func}`~dyna_jax.reduction.concatenate_basis`,
    {py:func}`~dyna_jax.reduction.reduce` of a structure, `modal_analysis(cache=...)`
  - host steps (NumPy, SciPy): they **raise under a trace** (`jax.jit`, `jax.vmap`, `jax.grad`). The basis carries no
    derivative, and a reduced model freezes the values of its materials, elements and damping
    (`dyna_jax.reduction.reduced.FROZEN`). Its live values (loads, friction, gap, penalty, drive) stay
    differentiable; to differentiate in a modulus, project differentiable matrices,
    `jax.jacfwd(lambda E: reduce(basis, structure.stiffness({"steel.E": E})))` ({doc}`reduction`)
```

(th-ad-second)=
## Second derivatives

```{list-table}
:header-rows: 1
:widths: 40 30 30

* - Analysis
  - forward over reverse (`jax.hessian`)
  - reverse over reverse
* - linear static and load paths without history; Lagrange contact, even with friction along a path
  - yes
  - yes (tested)
* - a load path with friction (penalty or augmented)
  - yes
  - fails in JAX's partial evaluation of the scan
* - eigenvalues, modes (simple), complex modes, harmonic responses
  - yes (tested)
  - not tested
* - transient, generalized-alpha
  - with `derivatives="both"` only
  - not tested
* - transient, central differences or adaptive Diffrax solvers
  - no (`"both"` refused)
  - no
* - `doe.run(gradients=True)`
  - first order only (`jax.jacfwd`)
  - no
```

The safe recipe is `jax.jacfwd(jax.grad(f))`, with `derivatives="both"` for a transient.

:::{admonition} Differentiability
:class: dj-differentiable
The per-entry summary of `jax.jit`, `jax.vmap`, `jax.grad`, `jax.jvp` and second derivatives of every public function
is the table of {doc}`/api/transformations`. A failed transient case with `throw=False` gives NaN values and NaN
derivatives with its status; with the default `throw=True` it raises.
:::

(th-ad-verification)=
## How derivatives are verified

Three kinds of checks, each stating its tolerance and measured figure in its docstring:

1. **Closed-form identities**, exact for the discrete model: homogeneity $E\,\partial\mathbf u/\partial E = -\mathbf
   u$ of linear elasticity; $\partial\lambda/\partial\rho = -\lambda/\rho$; $E\,\partial P/\partial E = P$ for penalty
   contact (the penalty scales with $E$); $\sum_c E_c\,\partial w/\partial E_c = -w$ for a field of moduli; full
   sliding $\partial(Q/P)/\partial\mu = 1$. They hold to $10^{-11}$-$10^{-16}$.
2. **Forward against reverse** (`jax.jvp` against `jax.grad`, `jax.jacfwd` against `jax.jacrev`): the two
   transpositions of the same rule agree to round-off.
3. **Central finite differences** of the whole analysis, step $h$ relative. Their error is bounded by
   $$
   \left|\frac{F(\theta + h) - F(\theta - h)}{2h} - F'(\theta)\right| \lesssim \frac{h^2}{6}|F'''| +
   \frac{\varepsilon_{\text{solver}}\,|F|}{h},
   $$ (eq-ad-fd)
   the second term the tolerance of the solver over the step: at `tol=1e-10` and $h = 10^{-4}$ to $10^{-6}$ the
   agreement cannot pass $10^{-6}$ to $10^{-4}$ of the derivative, so the tests tighten `tol` to $10^{-12}$ or
   $10^{-13}$ and keep both ends in one active set.

The verification pages ({doc}`/verification/gradients`) collect these checks per analysis.

## Limits

* The derivatives are those of the discrete solution at the converged tolerance: a loose tolerance (Newton `tol`,
  `contact_tol`) is a loose derivative.
* Non-smooth points give the derivative of the final active set; there is no generalized (Clarke) derivative and no
  smoothing of the contact laws.
* Eigenvector derivatives need simple eigenvalues; mode derivatives with Lanczos raise when the computed set holds a
  repeated pair.
* No derivative crosses a reduction (the basis is a host step), the topology, an integer or a step count.
* Reverse over reverse along a path with friction (penalty, augmented) fails; second derivatives of a transient
  need `derivatives="both"`.

## Implementation and examples

* Files: `dyna_jax/linalg/factorization.py`, `dyna_jax/linalg/dense.py` (solves), `dyna_jax/analysis/static.py`
  (`_equilibrium`, `_balanced`, the path), `dyna_jax/linalg/eigen.py`,
  `dyna_jax/linalg/eigen_complex.py`, `dyna_jax/analysis/transient.py` (`_adjoint`),
  `dyna_jax/integrators/_system.py`, `dyna_jax/model/structure.py` (`with_nodes`), `dyna_jax/linalg/_devices.py`
  (host callbacks).
* Public entries: {py:func}`~dyna_jax.analysis.static_analysis`, {py:func}`~dyna_jax.analysis.transient_settings`
  ({py:data}`~dyna_jax.analysis.DERIVATIVES`), {py:func}`~dyna_jax.analysis.modal_analysis`,
  {py:func}`~dyna_jax.linalg.factorize`, {py:meth}`~dyna_jax.model.Structure.with_nodes`,
  {py:func}`~dyna_jax.doe.run`.
* Examples and guides: {doc}`/getting_started/why_differentiable`,
  {doc}`/getting_started/first_steps/plot_03_first_gradient`,
  {doc}`/learn/plot_10_automatic_differentiation`, {doc}`/learn/plot_11_sensitivity_analysis`,
  {doc}`/user_guide/differentiation`, {doc}`/developer/gradients`, {doc}`/verification/gradients`.

```{footbibliography}
```
