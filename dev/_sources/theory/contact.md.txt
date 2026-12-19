# Contact and friction

DynaJAX treats unilateral contact with Coulomb friction between a deformable body and a rigid obstacle (a plane, a
sphere, a cylinder) or between two meshed bodies, in statics, in implicit and explicit time integration, and in the
linearized system of {doc}`eigenproblems`. Three ways to enforce the contact condition are offered: a **penalty**,
an **augmented Lagrangian** and **Lagrange multipliers**, all sharing one pairing, one gap and one pair law. The
notation is that of {ref}`th-notation`; $g$ is the gap (positive open), $N$ the normal force of a pair (positive in
compression), $\boldsymbol t$ its tangential force.

(th-ct-problem)=
## Physical problem and hypotheses

Two bodies, a **slave** surface $\Gamma_s$ and a **master** surface $\Gamma_m$, must not interpenetrate. With
$\boldsymbol n$ the outward normal of the master and $p_N$ the contact pressure, the Signorini conditions and
Coulomb's law with coefficient $\mu$ read on $\Gamma_s$ {footcite}`wriggers2006,laursen2002,johnson1985`

$$
g \ge 0,\qquad p_N \ge 0,\qquad p_N\,g = 0;\qquad
|\boldsymbol t_T| \le \mu\,p_N,\qquad
|\boldsymbol t_T| < \mu p_N \Rightarrow \dot{\boldsymbol s} = \boldsymbol 0,\qquad
|\boldsymbol t_T| = \mu p_N \Rightarrow \dot{\boldsymbol s} = -\dot\gamma\,\frac{\boldsymbol t_T}{|\boldsymbol t_T|},
\ \dot\gamma\ge 0,
$$ (eq-ct-signorini)

$\boldsymbol s$ the slip. The weak form of equilibrium becomes a variational inequality; DynaJAX regularizes it
(penalty), or enforces it exactly by multipliers (augmented Lagrangian, Lagrange).

**Hypotheses as implemented.**

* Small strains and small rotations of the bodies; **small sliding** (default: the pairs and the contact points are
  fixed at the build) or **large sliding** (`sliding="large"`: the contact points follow the current configuration;
  between two meshed surfaces only).
* **Node-to-facet, one pass**: each slave node (each integration point on quadratic solid faces) is paired with a
  point of the master surface; no mortar, no two-pass symmetrization, no self-contact. A one-pass node-to-facet
  method does not pass the contact patch test on non-matching meshes: the slave surface should be the finer one.
* Facets: line2, line3 (planar), tri3, quad4, tri6, quad8 (faces of tet4, hex8, tet10, hex20); plane strain, plane
  stress, axisymmetry and 3D solids. Contact is refused in a model with rotational dofs (shells, beams).

{py:meth}`~dyna_jax.model.Setup.contact` (`name, slave, master, *, penalty=None, method="penalty", friction=None,
sliding="small", gap=None, drive=None, omega=None, axis=None, centre=None`) declares a contact,
{py:meth}`~dyna_jax.model.Setup.rigid` (`name, *, point, normal=None, radius=None, axis=None, shape="plane",
angle=None, rotation_axis=None`) a rigid master. Their numbers are named values (`"<contact>.penalty"`,
`".friction"`, `".gap"`, `".drive"`; `"<rigid>.point"`, `".normal"`, `".radius"`, `".angle"`...), differentiable and
mappable by `jax.vmap`.

(th-ct-pairing)=
## Pairing and projection

**Pairing** (on the host, once, on the initial coordinates): each slave node is paired with its **closest point** on
the master surface. The candidate facets are those whose bounding ball reaches within the distance of the nearest
master node (a k-d tree): a search without loss. A node that projects beyond a free edge of the master gets no pair;
at a convex corner it takes the facet it faces most. An initial penetration is refused unless `gap=` is given
(tolerance $10^{-9}$ times the mesh size). Every slave node is paired with a rigid master.

**Projection.** The closest point $\boldsymbol y(\boldsymbol\xi) = \sum_a N_a(\boldsymbol\xi)\boldsymbol y_a$ of a
facet to a point $\boldsymbol x$ minimizes $f(\boldsymbol\xi) = \tfrac12|\boldsymbol y(\boldsymbol\xi) - \boldsymbol
x|^2$ over the parent domain: a Newton iteration of fixed count (20) from the centre and from each vertex, with the
Hessian of $f$ or Gauss-Newton $\mathbf T^{\mathsf T}\mathbf T$ ($\mathbf T = \partial\boldsymbol y/\partial
\boldsymbol\xi$) where the Hessian is not positive, steps capped and backtracked, the domain constraints handled as an
active set. Its **derivative** never goes through these iterations: from the stationarity
$\mathbf P\boldsymbol r(\boldsymbol\xi, \boldsymbol y, \boldsymbol x) = \mathbf 0$, $\boldsymbol r = \mathbf
T^{\mathsf T}(\boldsymbol y(\boldsymbol\xi) - \boldsymbol x)$,

$$
\mathrm d\boldsymbol\xi = -\mathbf P\left(\mathbf P\mathbf H\mathbf P + \mathbf I - \mathbf P\right)^{-1}\mathbf P
\left(\frac{\partial\boldsymbol r}{\partial\boldsymbol y}\mathrm d\boldsymbol y + \frac{\partial\boldsymbol r}{\partial
\boldsymbol x}\mathrm d\boldsymbol x\right),
$$ (eq-ct-projection)

$\mathbf P$ the projector on the free directions (identity inside the facet, along an edge on an edge, zero at a
vertex) and $\mathbf H$ the Hessian of $f$: a `jax.custom_jvp` of any order (`elements.contact._stationary`).

(th-ct-gap)=
## The gap

**Deformable master, small sliding.** With $\boldsymbol\xi$ and the unit outward normal $\boldsymbol n$ of the master
fixed at the build,

$$
g = \left(\boldsymbol x_s + \mathbf u_s - \boldsymbol y(\boldsymbol\xi) - \mathbf u_m(\boldsymbol\xi)\right)\cdot
\boldsymbol n,\qquad \mathbf u_m(\boldsymbol\xi) = \sum_a N_a(\boldsymbol\xi)\,\mathbf u_a ,
$$ (eq-ct-gap)

affine in $\mathbf u$: $g = g_0 + \mathbf G_N\mathbf u$ with a constant row $\mathbf G_N$ per pair.

**Rigid master.** $g = g_r(\boldsymbol x_s) + \mathbf u_s\cdot\boldsymbol n_r(\boldsymbol x_s)$, at the initial slave
position with the current values of the rigid body:

```{list-table}
:header-rows: 1
:widths: 36 40 24

* - Shape
  - $g_r$
  - $\boldsymbol n_r$
* - `"plane"` (point $\boldsymbol p$, normal $\boldsymbol n$)
  - $(\boldsymbol x_s - \boldsymbol p)\cdot\boldsymbol n$ (exact)
  - $\boldsymbol n$
* - `"sphere"` (centre $\boldsymbol c$, radius $R$; a circle in plane)
  - $\lvert\boldsymbol x_s - \boldsymbol c\rvert - R$
  - $(\boldsymbol x_s - \boldsymbol c)/\lvert\boldsymbol x_s - \boldsymbol c\rvert$
* - `"cylinder"` (3D; axis $\boldsymbol a$ through $\boldsymbol p$)
  - $\lvert\boldsymbol d_\perp\rvert - R$, $\boldsymbol d_\perp = \boldsymbol d - (\boldsymbol d\cdot\boldsymbol
    a)\boldsymbol a$, $\boldsymbol d = \boldsymbol x_s - \boldsymbol p$
  - $\boldsymbol d_\perp/\lvert\boldsymbol d_\perp\rvert$
```

The gap of a curved rigid body is linearized: it lies below the exact one by about $|\mathbf u_t|^2/(2R)$ ($R$ the
radius of curvature, $\mathbf u_t$ the tangential motion), a second-order error. The exact form was rejected because
the admissible set outside a ball is not convex and its tangent term makes the conjugate gradient fail. A **given gap**
replaces the geometric one, $g = (g_{\text{geom}} - g_0) + \texttt{gap}$, so that its shape derivative is zero. A
rigid body that turns (`angle=`, `rotation_axis=`) rotates its normals and axes by Rodrigues' formula
$\mathbf R = \mathbf I + \sin\theta\,\mathbf A + 2\sin^2(\theta/2)\,\mathbf A^2$, $\mathbf A$ the cross-product matrix
of the axis.

(th-ct-penalty)=
## The penalty law

$$
N_i = k_i\langle -g_i\rangle,\qquad k_i = \kappa_i w_i,\qquad \kappa_i = \frac{c\,E_i}{h_i},\qquad
E_c = \sum_i \tfrac12 k_i\langle -g_i\rangle^2 ,
$$ (eq-ct-penalty)

$\langle x\rangle = \max(x, 0)$ (a pair exactly at $g = 0$ is open), and:

* $c$ the **dimensionless** penalty `"<contact>.penalty"` (default `PENALTY` = 10): the penalty is $c$ times the
  stiffness $E/h$ of the facet layer, so the penetration of the penalty alone is about $p\,h/(cE)$: the compression
  $p\,h/E$ of a layer of thickness $h$ under the contact pressure $p$, divided by $c$ (a tenth at the default);
* $E_i$ Young's modulus of the master cell of the pair (of a slave cell against a rigid body; the mean of $E_x, E_y,
  E_z$ for an orthotropic material);
* $w_i = \sum_{\text{slave facets}}\int N_i\,\mathrm dS$ the consistent nodal weight (thickness in plane, $2\pi r$ in
  axisymmetry): a uniform penetration gives the consistent loads of a uniform pressure;
* $h_i$ the harmonic mean, weighted by $\int N_i\,\mathrm ds$, of the sizes of the slave facets at the node (the
  length of a segment, the side of the square of a quad's area, $\sqrt{2A}$ for a triangle).

Frictionless small-sliding penalty is an **energy**: the forces are $-\nabla E_c$, the tangent
$\mathbf G_N^{\mathsf T}\operatorname{diag}(k_i[g_i<0])\mathbf G_N$ is symmetric positive semi-definite, and
$\mathbf K + $ contact is solved by the conjugate gradient. $E_c$ is convex and $C^1$; its second derivative jumps at
$g = 0$. The penalty is a regularization: its solution depends on $c$, and a stiff penalty ($c = 10^8$) cannot meet
the Newton tolerance $10^{-10}$.

**Quadratic facets** (tri6, quad8). $\int N_a\,\mathrm dS$ is zero (tri6) or negative (quad8, $-A/12$) at the corners,
so the pairs take a **positive basis**: $\hat N_i = N_i + \alpha(N_m + N_{m'})$ at a corner (its two neighbouring
mid-nodes $m$, $m'$), $(1 - 2\alpha)N_m$ at a mid-node, with $\alpha = 1/4$ for tri6 (the quadratic Bernstein basis)
and $3/8$ for quad8, so that $w_i = \int\hat N_i\,\mathrm dS > 0$; the gap of a pair is the **mean gap at points**,
$g_i = \sum_P \hat N_i(P)\,\mathrm dS_P\,g_P/w_i$, over 7 or 9 points against a rigid body and 28 or 36 against a
deformable master. A uniform pressure on a plane interface is then exact.

(th-ct-friction)=
## Coulomb friction: the return mapping

The tangential penalty equals the normal stiffness $k$. With $\boldsymbol r = \mathbf u_s - \mathbf u_m(\boldsymbol
\xi)$ the relative motion (or $\mathbf u_s$ minus the motion of the rigid body), $\boldsymbol s$ the plastic slip
(zero at rest) and $\mathbf P = \mathbf I - \boldsymbol n\boldsymbol n^{\mathsf T}$ (no tangent basis is needed):

$$
\boldsymbol e = \mathbf P(\boldsymbol r - \boldsymbol s),\qquad \boldsymbol t^* = -k\,\boldsymbol e,\qquad
\boldsymbol t =
\begin{cases}
\boldsymbol t^* & |\boldsymbol t^*| < \mu N\quad\text{(stuck)}\\
\mu N\,\boldsymbol t^*/|\boldsymbol t^*| & \text{otherwise (sliding)}
\end{cases},\qquad
\boldsymbol s \leftarrow \boldsymbol s + \boldsymbol e + \boldsymbol t/k ,
$$ (eq-ct-coulomb)

the elastic predictor and radial return of a rigid-plastic interface law {footcite}`wriggers2006,simo1998`, its update
one formula at the end of an increment (stuck: unchanged; sliding: moved along $\boldsymbol t^*$; open: moved to the
current position, so that a pair that closes again sticks where it lands). The pair forces are
$(\partial g/\partial\mathbf u)^{\mathsf T}N + (\partial\boldsymbol e/\partial\mathbf u)^{\mathsf T}\boldsymbol t$:
**no energy**, and a non-symmetric tangent where pairs slide. Statuses ({py:data}`~dyna_jax.model.STATUSES`): open
($g\ge 0$), stuck, sliding. Without a load path the friction sees one increment from rest.

**Rigid body that turns.** The material point of a rigid body at $\boldsymbol X$ moves by $\boldsymbol c + (\mathbf Q -
\mathbf I)(\boldsymbol X - \boldsymbol x_0)$, $\mathbf Q = \mathbf R\mathbf R_0^{\mathsf T}$; the anchor of a
stuck pair is kept on the material point (the slip is stored at the last anchoring orientation). On a curved rigid
body a stuck slave is carried by $R\sin a$ instead of $R a$: a WARNING beyond 0.245 rad (`CARRIED`), and 0.2 rad per
increment (`TURN`) bounds the error of the direction.

**Drive and steady sliding.** `drive=` gives the material velocity $\boldsymbol V$ of the master under the slave
(a belt, a turning disc: `drive="rotation"` with `omega`, `axis`, `centre`, $\boldsymbol V = \omega\,\boldsymbol a\times
(\boldsymbol x - \boldsymbol c)$). In a transient the anchor moves by $\Delta t(\boldsymbol V_n + \boldsymbol
V_{n+1})/2$ per step. In statics every closed pair with $|\mathbf P\boldsymbol V| > 10^{-9}|\boldsymbol V|$ (`STILL`)
carries the **steady sliding** force

$$
\boldsymbol t = \mu N\,\frac{\mathbf P\boldsymbol V}{|\mathbf P\boldsymbol V|},
$$ (eq-ct-steady)

the limit of the radial return as the drag grows; the slave is dragged along. This equilibrium is the start of the
complex eigenvalue analysis ({ref}`th-ep-linearize`).

(th-ct-large)=
## Large sliding

Small strains, contact kinematics on the current configuration $\boldsymbol x + \mathbf u$, two meshed surfaces:

1. **search** at the start of each increment, on the host and without gradient: the facets whose centre lies within
   the distance of the nearest master node plus twice the largest circumradius, cut to 8 segments or 16 faces;
2. **contact point** at each evaluation of the residual: the projection on every candidate without gradient, the
   nearest kept, then projected again with the derivative {eq}`eq-ct-projection`, so that $\mathrm d\boldsymbol\xi/
   \mathrm d\mathbf u$ enters the tangent and the adjoint; $g = (\boldsymbol x - \boldsymbol y(\boldsymbol\xi))\cdot
   \boldsymbol n$;
3. **force direction**: a smoothed nodal normal $\boldsymbol m$ (the facet normals averaged at the master nodes where
   they meet below 30 degrees), the virtual work $\boldsymbol m\cdot(\delta\mathbf u_s - \delta\mathbf u_m)$: not the
   gradient of an energy, so the tangent is non-symmetric even without friction;
4. a **check** at equilibrium: a pair on an edge shared with a facet that was not a candidate raises (less than one
   master facet of sliding per increment is required).

(th-ct-solvers)=
## Solution algorithms

### Penalty: Newton

Frictionless small-sliding penalty: the Newton of {doc}`nonlinear_solvers` with the conjugate gradient. With friction
or large sliding: a **damped Newton** (5 whole steps, then Armijo backtracking {footcite}`armijo1966` by halves with
slope 0.1 on $\tfrac12|\mathbf R|^2$), BiCGStab {footcite}`vandervorst1992` for the non-symmetric tangent, and a
predictor that is the root of the **stuck trial** (the closed or touching pairs taken stuck), not the tangent at rest.

### Augmented Lagrangian: Uzawa with Anderson mixing

Multipliers per pair, $L_N$ and, with friction, $\boldsymbol L_T$, **shift** the penalty law {footcite}`simo1992`:

$$
N = \langle L_N - k\,g\rangle,\qquad \boldsymbol t^* = \mathbf P\boldsymbol L_T - k\,\boldsymbol e,\qquad
(L_N, \boldsymbol L_T)\leftarrow(N, \boldsymbol t)\ \text{at the equilibrium of the current multipliers} .
$$ (eq-ct-augmented)

At the fixed point, $g = 0$ on the closed pairs and $\boldsymbol e = \mathbf 0$ on the stuck ones whatever $k$ (each
update divides the penetration by about $1 + c$). The outer loop is an `optx.fixed_point` on $\mathbf y = \mathbf
L/\sqrt k$, accelerated by **Anderson mixing** (type II, memory 5) {footcite}`anderson1965,walker2011`, restarted where
the change does not decrease, and stopped when $|g|/h \le$ `contact_tol` (and $|\boldsymbol e|/h$ on stuck pairs;
default $10^{-4}$, an argument of {py:func}`~dyna_jax.analysis.static_analysis`). It is differentiated by
`optx.ImplicitAdjoint` (the adjoint solve by CG without friction, BiCGStab with). In an implicit time step a gap error
is a force error of about $m\,g/(\beta\Delta t^2)$: the updates also stop on the forces, and the penalty is raised
inside the step (100 times, 0.3 with friction, a Gershgorin bound of the nodal resistance) and mapped back.

### Lagrange multipliers: semi-smooth Newton

The unknowns are the free dofs $\mathbf u_f$, the local kinematics $\mathbf w$ of the pairs (the gap and, with
friction, the elastic slip) and the multipliers $\boldsymbol\lambda$; with the complementarity functions of
min/max (projection) type {footcite}`alart1991`,

$$
C_N = \lambda_N - \langle\lambda_N - k\,g\rangle,\qquad
\boldsymbol C_T = \boldsymbol\lambda_T - \operatorname{proj}_{|\cdot|\le\mu\langle\lambda_N - kg\rangle}
\left(\mathbf P\boldsymbol\lambda_T - k\,\boldsymbol e\right),
$$ (eq-ct-complementarity)

the system $\mathbf F = (\mathbf K\mathbf u_f + \mathbf b - \mathbf G^{\mathsf T}\boldsymbol\lambda,\ s(\mathbf w -
\mathbf w_0 - \mathbf G\mathbf u_f),\ \mathbf C(\mathbf w, \boldsymbol\lambda)) = \mathbf 0$ is solved by a
**semi-smooth Newton** method {footcite}`qi1993,hintermuller2002`, each step a factorization on the host of the
bordered matrix

$$
\begin{bmatrix}\mathbf K & \mathbf 0 & -\mathbf G^{\mathsf T}s\\ -s\mathbf G & s\mathbf I & \mathbf 0\\
\mathbf 0 & \mathbf C_w & \mathbf C_\lambda\end{bmatrix}
$$ (eq-ct-bordered)

on a pattern fixed per structure ($\mathbf C_w$, $\mathbf C_\lambda$ read by probes of the linear map). Here $k$ only
scales $\mathbf C$: the solution does not depend on it (`LAGRANGE_PENALTY` = 1). The root is differentiated by
`jax.lax.custom_root` with the same matrix (its transpose in reverse), to any order. Small sliding only; refused
beside an augmented or large-sliding contact.

### Linear solves: Woodbury

The contact forces depend on the contact dofs $\mathbf E$ alone, so the tangent is $\mathbf J = \mathbf B + \mathbf
E\mathbf H\mathbf E^{\mathsf T}$, $\mathbf B = \mathbf K$ (or the step matrix): on the CPU the exact solve by the
Sherman-Morrison-Woodbury identity {footcite}`woodbury1950,hager1989` on one factorization of $\mathbf B$, up to 1024
contact dofs; on the GPU a block Jacobi preconditioner. The details are in {ref}`th-la-woodbury`.

(th-ct-time)=
## Contact in time

* **Implicit** (generalized-alpha): each step divided by its stiffness coefficient is the static equilibrium with an
  affine term, $\mathbf K\mathbf u + \mathbf A(\mathbf u - \hat{\mathbf u}) + \dots - \mathbf f_c(\mathbf u) = \mathbf
  0$, $\mathbf A = (c_a\mathbf M + c_v\mathbf C)/c_u$ ({doc}`time_integration`), solved by the algorithms above for
  every method, friction and large sliding; the contact forces are interpolated as the others,
  $(1 - \alpha_f)\mathbf F_{n+1} + \alpha_f\mathbf F_n$. Free bodies are allowed (the mass holds them).
* **Explicit** (central differences): penalty only, lumped mass, linear cells. The stable step accounts for the
  contact springs by Weyl's inequality and a Gershgorin bound, every pair closed and stuck:
  $$
  \omega_{\max}^2(\mathbf K + \mathbf K_c, \mathbf M) \le \omega_{\text{Irons}}^2 + \max_i\sum_j\left|\mathbf
  M^{-1/2}\mathbf K_s\mathbf M^{-1/2}\right|_{ij},\qquad \mathbf K_s = \sum_{\text{pairs}} k\,\mathbf B^{\mathsf T}
  \mathbf B ,
  $$ (eq-ct-stable)
  $\mathbf B = (\mathbf I, -N_a\mathbf I)$ the relative motion of a pair, at the largest penalty of the path
  ({ref}`th-ti-central`).

(th-ct-outputs)=
## Outputs

{py:class}`~dyna_jax.model.ContactState` holds per pair the gap, the pressure $N/w$, the traction $\boldsymbol t/w$,
the slip, the status, the normal force $N$ and the tangential force $\boldsymbol t$, and the nodal contact forces and
energy; `state[name]` slices one contact. With friction the reported energy is $\sum(N^2 + |\boldsymbol
t|^2)/(2k)$; with Lagrange multipliers the pressure is $\lambda_N/w$ and the energy zero.

```{list-table} Constants of the contact (in dyna_jax/model/contact.py and dyna_jax/analysis/static.py)
:header-rows: 1
:widths: 30 18 52

* - Name
  - Value
  - Role
* - `PENALTY`
  - 10
  - default dimensionless penalty $c$ of `"penalty"` and `"augmented"`
* - `LAGRANGE_PENALTY`
  - 1
  - scale of the complementarity functions of `"lagrange"`
* - `CONTACT_TOL`
  - $10^{-4}$
  - default `contact_tol`: $|g|/h$ of the augmented Lagrangian
* - `ANDERSON`
  - 5
  - memory of Anderson's mixing
* - `WHOLE_STEPS`, `SLOPE`
  - 5, 0.1
  - whole Newton steps before Armijo, slope of Armijo
* - `STEP_PENALTY`, `STEP_PENALTY_FRICTION`
  - 100, 0.3
  - penalty of an augmented step relative to the nodal resistance
* - `STEP_LAGRANGE`
  - 0.01
  - penalty of a Lagrange step relative to the nodal resistance
* - `GAP_TOLERANCE`
  - $10^{-9}$
  - initial penetration tolerated, relative to the mesh size
* - `STILL`
  - $10^{-9}$
  - $|\mathbf P\boldsymbol V|/|\boldsymbol V|$ below which a driven pair is not sliding
* - `TURN`, `CARRIED`
  - 0.2, 0.245 rad
  - rotation of a rigid body per increment; WARNING for a stuck slave carried on a curved rigid body
* - `WOODBURY_DOFS`
  - 1024
  - largest number of contact dofs of the Woodbury solve
```

:::{admonition} Differentiability
:class: dj-differentiable
The equilibrium with contact is differentiated by the implicit function theorem ({ref}`th-ad-implicit`): in the
moduli, the penalty, the friction coefficient, the gap, the drive, the values of the rigid body and the coordinates. The
derivative is that of the **final statuses** ({eq}`eq-ad-active-set`): one-sided where a pair opens, closes, sticks
or starts to slide. The penalty solution depends on $c$; the augmented (converged) and Lagrange solutions do not, so
their derivative in the penalty is zero; the augmented derivative is limited by `contact_tol` (give $10^{-9}$ to
$10^{-10}$ for derivative studies, or take `"lagrange"`). Second derivatives: forward over reverse always; reverse
over reverse fails along a load path with friction for the penalty and the augmented Lagrangian, and works with
Lagrange multipliers. The candidate search of large sliding carries no derivative; the contact point does
({eq}`eq-ct-projection`).
:::

## Limits

* Small strains only. No contact with rotational dofs.
* One-pass node-to-facet: no patch test on non-matching meshes (make the slave surface the finer one); no mortar
  method {footcite}`puso2004`.
* Statics: every body held by its prescribed dofs (contact alone does not hold a free body).
* Curved rigid bodies: linearized gap, stuck slaves carried along the tangent plane.
* Augmented Lagrangian on quadratic faces: `contact_tol=1e-8` is advised (its test is met before the forces
  converge).
* Lagrange multipliers: small sliding only, a host factorization; singular with dependent kinematics.
* Explicit: penalty only, lumped mass, linear cells; stiffness damping recommended.
* Hertz problems are the validation cases of the verification pages {footcite}`johnson1985,konter2006`.

## Implementation and examples

* Files: `dyna_jax/elements/contact.py` (`penalty`, `coulomb`, `projection`, `_stationary`),
  `dyna_jax/model/contact.py` (pairing, gaps, weights, hooks, `_uzawa`, `_closure`, `_springs_term`),
  `dyna_jax/analysis/static.py` (`_ContactSolve`, `_Uzawa`, `_WholeThenArmijo`, `_semismooth`),
  `dyna_jax/analysis/_transient_system.py`, `dyna_jax/analysis/_explicit.py`.
* Public entries: {py:meth}`~dyna_jax.model.Setup.contact`, {py:meth}`~dyna_jax.model.Setup.rigid`,
  {py:class}`~dyna_jax.model.ContactState`, {py:meth}`~dyna_jax.model.Structure.contact_state`,
  {py:func}`~dyna_jax.analysis.static_analysis` (`contact_tol`), {py:func}`~dyna_jax.analysis.linearize`.
* Examples: {doc}`/user_guide/contact`, {doc}`/examples/04_contact_hertz`, {doc}`/verification/validation`.

```{footbibliography}
```
