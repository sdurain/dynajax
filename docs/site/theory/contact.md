# Contact and friction

DynaJAX computes the unilateral contact, with or without Coulomb's friction, between two meshed bodies, or between a
body and a rigid plane, sphere or cylinder. This page gives the conditions, the gap, the three methods that enforce it,
friction, large sliding, and the steady sliding. The Newton iterations are in {doc}`nonlinear_solvers`, the symbols in
{ref}`th-notation`.

(th-ct-problem)=
## The conditions

**Formulation.** One surface is the *slave*, the other the *master*, of outward normal $\boldsymbol n$. At a point of
the slave, $g$ is the gap, $p_N$ the pressure, $\boldsymbol t_T$ the tangential traction and $\boldsymbol s$ the slip
{footcite}`wriggers2006,laursen2002`:

$$
g \ge 0,\qquad p_N \ge 0,\qquad p_N\,g = 0,
$$ (eq-ct-signorini)

$$
|\boldsymbol t_T| \le \mu\,p_N,\qquad
\dot{\boldsymbol s} = \boldsymbol 0\ \text{ if }\ |\boldsymbol t_T| < \mu\,p_N,\qquad
\dot{\boldsymbol s} = -\dot\gamma\,\frac{\boldsymbol t_T}{|\boldsymbol t_T|},\ \dot\gamma\ge0,\
\text{ if }\ |\boldsymbol t_T| = \mu\,p_N .
$$ (eq-ct-coulomb-law)

The bodies do not enter each other, they only push, and the force is zero when they are apart. Below Coulomb's limit the
point sticks; at the limit it slides, and the friction opposes the sliding.

```{image} /_static/theory/contact-light.png
:class: only-light
:alt: The normal force against the gap and the tangential force against the slip, exact law and penalty.
```

```{image} /_static/theory/contact-dark.png
:class: only-dark
:alt: The normal force against the gap and the tangential force against the slip, exact law and penalty.
```

**Hypotheses.** Small strains and small rotations of the bodies. The contact is checked at the slave nodes, against the
master facets (node to facet), or at points of the slave facets when they are quadratic ({ref}`th-ct-quadratic`).

**Limits.**

* Take the surface with the finer mesh as the slave. When the meshes do not match, a uniform pressure is not
  transmitted exactly, as it would be with a mortar method {footcite}`puso2004`.
* No self-contact, and no contact on a model with rotations (shells, beams).
* In statics, the supports must hold each body: the contact alone does not.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.contact` declares a contact, {py:meth}`~dyna_jax.model.Setup.rigid` a rigid body.
Guide: {doc}`/models/contact`.
:::

(th-ct-pairing)=
## Pairs

**Algorithm.** When the model is built, each slave node is paired with the closest point of the master surface. This
point minimizes the distance over the facet:

$$
\min_{\boldsymbol\xi}\ \tfrac12\left|\boldsymbol y(\boldsymbol\xi) - \boldsymbol x_s\right|^2,\qquad
\boldsymbol y(\boldsymbol\xi) = \sum_a N_a(\boldsymbol\xi)\,\boldsymbol y_a .
$$ (eq-ct-closest-point)

In small sliding, a slave node beyond the edge of a meshed master has no pair. An initial penetration is refused,
unless `gap=` gives the gap: an interference fit is a negative gap.

(th-ct-gap)=
## The gap

**Meshed master, small sliding.** The point $\boldsymbol\xi$ and the normal are fixed at the build. The gap is linear in
the displacement:

$$
g = \left(\boldsymbol x_s + \mathbf u_s - \boldsymbol y(\boldsymbol\xi) - \mathbf u_m(\boldsymbol\xi)\right)\cdot
\boldsymbol n,\qquad \mathbf u_m(\boldsymbol\xi) = \sum_a N_a(\boldsymbol\xi)\,\mathbf u_a .
$$ (eq-ct-gap)

**Rigid master.** The gap $g_r$ and the normal $\boldsymbol n_r$ are those of the shape at the initial position of the
node, and $g = g_r(\boldsymbol x_s) + \mathbf u_s\cdot\boldsymbol n_r(\boldsymbol x_s)$:

```{list-table}
:header-rows: 1
:widths: 40 36 24

* - `shape=`
  - $g_r$
  - $\boldsymbol n_r$
* - `"plane"`, point $\boldsymbol p$, normal $\boldsymbol n$
  - $(\boldsymbol x_s - \boldsymbol p)\cdot\boldsymbol n$
  - $\boldsymbol n$
* - `"sphere"`, centre $\boldsymbol p$, radius $R$
  - $\lvert\boldsymbol d\rvert - R$, $\boldsymbol d = \boldsymbol x_s - \boldsymbol p$
  - $\boldsymbol d/\lvert\boldsymbol d\rvert$
* - `"cylinder"`, axis $\boldsymbol a$ through $\boldsymbol p$, radius $R$
  - $\lvert\boldsymbol d_\perp\rvert - R$, $\boldsymbol d_\perp = \boldsymbol d - (\boldsymbol d\cdot\boldsymbol
    a)\,\boldsymbol a$
  - $\boldsymbol d_\perp/\lvert\boldsymbol d_\perp\rvert$
```

**Limits.** In a planar model `"sphere"` is a circle, and `"cylinder"` is refused. On a sphere or a cylinder the gap is
linearized. A tangential displacement $u_t$ makes an error of about
$u_t^2/(2R)$.

(th-ct-penalty)=
## Penalty

**Formulation.** A spring resists the penetration of each pair. With $\langle x\rangle = \max(x, 0)$:

$$
N = k\,\langle -g\rangle,\qquad k = \frac{c\,E}{h}\,w,\qquad
E_c = \sum_{\text{pairs}}\tfrac12\,k\,\langle -g\rangle^2 .
$$ (eq-ct-penalty)

* $c$ is `penalty=`, a number without unit, 10 by default (1 with the Lagrange multipliers, where it is only a scale).
* $E$ is Young's modulus of the master cell, or of the slave cell against a rigid body (the mean of the three moduli of
  an orthotropic material).
* $h$ is the size of the slave facets around the node.
* $w = \int N_s\,\dd S$ is the area of the slave node, so that $N/w$ is the pressure.

The stiffness $cE/h$ is $c$ times that of a layer of thickness $h$. Under a pressure $p$ the penetration is about
$p\,h/(cE)$: with $c = 10$, a tenth of the compression of this layer.

Without friction and in small sliding the forces derive from the energy $E_c$, which is convex. The tangent is
symmetric, and Newton's method with full steps finds the solution ({ref}`th-ns-newton`).

**Choice of $c$.** A larger $c$ reduces the penetration but makes the system harder to solve. When the penetration
matters, take the augmented Lagrangian rather than a very large $c$.

(th-ct-quadratic)=
### Quadratic facets

On a tri6 or a quad8, $\int N_a\,\dd S$ is zero or negative at the corners, and cannot be an area.
The pairs take other weights, positive and of sum one. At a corner with the two middle nodes $m$ and $m'$ beside it, and
at a middle node:

$$
\begin{gathered}
\hat N_{\text{corner}} = N_{\text{corner}} + \alpha\,(N_m + N_{m'}), \\[4pt]
\hat N_m = (1 - 2\alpha)\,N_m, \\[4pt]
\alpha = \tfrac14\ \text{(tri6)},\ \tfrac38\ \text{(quad8)} .
\end{gathered}
$$ (eq-ct-positive-basis)

The gap of a pair is then the mean of the gap over points $P$ of the facets, $g = \sum_P\hat N(P)\,\dd S_P\,g_P/w$, and
a uniform pressure on a plane surface is exact against a rigid body or on matching meshes.

(th-ct-friction)=
## Friction

**Formulation.** The tangential spring has the stiffness $k$ of the normal one. Let $\boldsymbol r$ be the motion of the
slave relative to the master point, $\boldsymbol s$ the slip already accumulated, and $\mathbf P = \boldsymbol I -
\boldsymbol n\boldsymbol n^{\mathsf T}$ the projector on the tangent plane. The trial force $\boldsymbol t^*$ is that
of a pair that sticks; it is cut at Coulomb's limit {footcite}`wriggers2006,simo1998`:

$$
\begin{gathered}
\boldsymbol e = \mathbf P(\boldsymbol r - \boldsymbol s), \\[4pt]
\boldsymbol t^* = -k\,\boldsymbol e, \\[4pt]
\boldsymbol t =
\begin{cases}
\boldsymbol t^* & \text{if } |\boldsymbol t^*| < \mu N\quad\text{(sticking)}\\
\mu N\,\boldsymbol t^*/|\boldsymbol t^*| & \text{otherwise (sliding)} .
\end{cases}
\end{gathered}
$$ (eq-ct-coulomb)

**Algorithm.** Newton solves the increment with the slip $\boldsymbol s_n$ of its start. At the end the slip is updated:

$$
\boldsymbol s_{n+1} = \boldsymbol s_n + \boldsymbol e + \boldsymbol t/k .
$$ (eq-ct-slip)

A sticking pair keeps its slip; a sliding one moves it, so that the spring carries exactly $\mu N$. An open pair takes
its current position, and sticks where it lands when it closes again.

The friction derives from no energy: the tangent of a sliding pair is not symmetric, and the damped Newton of
{ref}`th-ns-damped` is used.

**Limits.** Without a load path the friction sees one increment from rest. Give a path when the order of the loads
matters, for instance a press then a drag ({ref}`th-ns-path`). One coefficient $\mu$: there is no distinction between
the static and the dynamic friction.

:::{admonition} In DynaJAX
:class: tip
`friction=` of {py:meth}`~dyna_jax.model.Setup.contact`. The states of the pairs are
{py:data}`~dyna_jax.model.OPEN`, {py:data}`~dyna_jax.model.STUCK` and {py:data}`~dyna_jax.model.SLIDING`.
:::

(th-ct-solvers)=
## Exact contact

(th-ct-augmented)=
### Augmented Lagrangian

**Formulation.** Each pair has a multiplier $L_N$, and $\boldsymbol L_T$ with friction, which shift the penalty law
{footcite}`simo1992`:

$$
N = \langle L_N - k\,g\rangle,\qquad \boldsymbol t^* = \mathbf P\boldsymbol L_T - k\,\boldsymbol e .
$$ (eq-ct-augmented)

**Algorithm.**

1. Solve the equilibrium with the multipliers fixed.
2. Replace them by the forces found: $L_N\leftarrow N$, $\boldsymbol L_T\leftarrow\boldsymbol t$.
3. Repeat until the change of the multipliers, divided by $k\,h$, is below `contact_tol` ($10^{-4}$ by default): it is
   $|g|/h$ on a closed pair and $|\boldsymbol e|/h$ on a sticking one. In a time step the contact forces must also
   settle, to `contact_tol` times the largest one.

With friction the multiplier already carries the force of a sticking pair, so it is taken off the update of the slip
{eq}`eq-ct-slip`: $\boldsymbol s_{n+1} = \boldsymbol s_n + \boldsymbol e + (\boldsymbol t - \mathbf P\boldsymbol
L_T)/k$. The Lagrange multipliers below follow the same rule, with $\boldsymbol\lambda_T$.

When the multipliers no longer change, the closed pairs have a zero gap, whatever $k$. The updates are accelerated by
Anderson's method, which combines the last five {footcite}`anderson1965,walker2011`.

**Limits.** It costs a few equilibria per increment. For gradients, take a smaller `contact_tol`, as $10^{-9}$. On
quadratic facets take $10^{-8}$.

(th-ct-lagrange)=
### Lagrange multipliers

**Formulation.** The contact forces are unknowns, and the conditions are equations {footcite}`alart1991`. For a pair:

$$
\lambda_N - \langle\lambda_N - k\,g\rangle = 0,\qquad
\boldsymbol\lambda_T - \operatorname{proj}_{|\cdot|\le\mu\langle\lambda_N - kg\rangle}
\left(\mathbf P\boldsymbol\lambda_T - k\,\boldsymbol e\right) = \boldsymbol 0 .
$$ (eq-ct-complementarity)

The first one is equivalent to {eq}`eq-ct-signorini`. $k$ is only a scale here: the solution does not depend on it.

**Algorithm.** A semi-smooth Newton method {footcite}`qi1993,hintermuller2002` solves the equilibrium and these
equations together. With $\mathbf w$ the gaps and the slips, $\mathbf G$ the matrix that gives them from the
displacement, and $s$ a scale factor, each iteration factorizes

$$
\begin{bmatrix}\K & \mathbf 0 & -s\,\mathbf G^{\mathsf T}\\ -s\,\mathbf G & s\,\mathbf I & \mathbf 0\\
\mathbf 0 & \mathbf C_w & \mathbf C_\lambda\end{bmatrix} ,
$$ (eq-ct-bordered)

where $\mathbf C_w$ and $\mathbf C_\lambda$ are the derivatives of {eq}`eq-ct-complementarity`.

**Limits.** Small sliding only. The factorization is done on the CPU at each iteration. The matrix is singular when two
contacts constrain the same motion twice. The other contacts of the model must be in small sliding too, by penalty or by
Lagrange multipliers.

```{list-table} The three methods
:header-rows: 1
:widths: 20 26 27 27

* - `method=`
  - Gap of a closed pair
  - Cost
  - Large sliding, explicit
* - `"penalty"` (default)
  - $-p\,h/(cE)$
  - one equilibrium
  - yes, yes
* - `"augmented"`
  - below `contact_tol` $\times h$
  - a few equilibria
  - yes, no
* - `"lagrange"`
  - zero to round-off
  - one factorization per iteration
  - no, no
```

(th-ct-large)=
## Large sliding

**Hypotheses.** The slave may move along the master over several facets. Both surfaces are meshed, and the strains
remain small.

**Algorithm.** At each increment the facets near each slave node are searched again. At each iteration the closest
point {eq}`eq-ct-closest-point` is computed in the current position, and its derivative enters the tangent. The contact
force follows a smoothed normal, the mean of the normals of the facets around each master node where they meet at less
than 30 degrees, so that it does not jump from one facet to the next.

**Limits.** Keep the sliding below one master facet per increment: the analysis stops when a slave node in contact
leaves the facets found at the start of the increment. The tangent is not symmetric, even without friction.

:::{admonition} In DynaJAX
:class: tip
`sliding="large"` of {py:meth}`~dyna_jax.model.Setup.contact`, with `method="penalty"` or `"augmented"`.
:::

(th-ct-steady)=
## Steady sliding

**Formulation.** A disc that turns under a pad keeps the same shape: its matter moves, its mesh does not. `drive=` gives
the velocity $\boldsymbol V$ of the matter of the master. In statics every closed pair then slides, in the known
direction of $\boldsymbol V$:

$$
\boldsymbol t = \mu N\,\frac{\mathbf P\boldsymbol V}{|\mathbf P\boldsymbol V|} ,\qquad
\boldsymbol V = \omega\,\boldsymbol a\times(\boldsymbol x - \boldsymbol c)\ \text{ for }\ \texttt{drive="rotation"} .
$$ (eq-ct-steady)

$\boldsymbol t$ is the force on the slave, which is dragged along. This equilibrium is the start of the stability
analysis ({ref}`th-ep-linearize`). In a transient the anchor of each pair moves with the matter, by
$h\,(\boldsymbol V_n + \boldsymbol V_{n+1})/2$ per step: the pairs may then stick, slide or open.

**Limits.** Small sliding, with friction. The deformation of the master does not travel with the rotation.

:::{admonition} In DynaJAX
:class: tip
`drive="rotation"` with `omega=`, `axis=`, `centre=`, or `drive=` a velocity, of
{py:meth}`~dyna_jax.model.Setup.contact`. A rigid body that turns by a given angle is `angle=` and `rotation_axis=` of
{py:meth}`~dyna_jax.model.Setup.rigid`.
:::

(th-ct-time)=
## Contact in time

**Implicit.** Each step of generalized-alpha is an equilibrium of the same form as in statics
({ref}`th-ti-galpha`), and every method of this page is available. An impact excites high frequencies that the step does
not resolve: the default $\rho_\infty = 0.5$ damps them.

**Explicit.** The central differences take the penalty only, with the lumped mass. Each contact spring reduces the
stable step ({ref}`th-ti-stable-step`).

(th-ct-outputs)=
## Outputs

For each pair: the gap, the normal force $N$, the tangential force $\boldsymbol t$, the pressure $N/w$, the traction
$\boldsymbol t/w$, the slip and the state. On quadratic facets the pressure and the traction are the values of their
fields at the node. The resultants are the sums of the forces of the pairs.

:::{admonition} In DynaJAX
:class: tip
{py:class}`~dyna_jax.model.ContactState`: `result.contact`, and `result.contact["name"]` for one contact.
:::

## Derivatives

The equilibrium is differentiated with the final state of the pairs ({ref}`th-ad-nonsmooth`). The gradient is therefore
one-sided when a pair is about to open, to close or to slide. The penalty solution depends on $c$, and so does its
gradient; the two exact methods do not.

## Limits

* Small strains, node to facet, no self-contact, no shells nor beams.
* Coulomb's friction with one coefficient.
* Validation on the problems of Hertz {footcite}`johnson1985,konter2006`: {doc}`/verification/validation`.

```{footbibliography}
```
