"""Node-to-facet contact: the penalty law of the pairs, Coulomb's friction, and the projection of a point on a facet.

A pair (a slave node, a point of a master surface, paired by `model.contact`) has the normal gap g, positive
when open, negative when the node has entered the master. The law is

    <-g> = max(-g, 0)                         penetration
    p = kappa <-g>,  kappa = c E / h          pressure (c the dimensionless penalty, E Young's modulus of
                                              the master, h the size of the slave facets: `model.contact`)
    E_c = sum_i 1/2 k_i <-g_i>^2              energy, k_i the stiffness of pair i (kappa times the weight of
                                              its node: `model.contact`)

in one pass (the slave nodes against the master surface). The penetration takes the open branch at g = 0
(``jnp.where(g < 0, -g, 0)``): a node that just touches carries no force and no tangent stiffness, so a contact
closed at g = 0 never sticks. E_c is convex and C1 in the gaps; its second derivative jumps at g = 0, where
Newton's method takes the open side.

**Coulomb's friction** (`coulomb`), with the penalty: the tangential stiffness of a pair is its normal one k, and its
tangential force t (on the slave node, [d]) follows the elastic slip e (the tangential motion of the slave node
relative to the master since its last slip: `model.contact`) by the radial return on Coulomb's disc of radius
mu N, N = k <-g> the normal force:

    t* = -k e                                   trial force (the pair stuck)
    t = t*                  if |t*| < mu N      stuck
    t = mu N t* / |t*|      otherwise           sliding: on the disc, along the trial force

An open pair (N = 0) is on the sliding side with t = 0, and so is a closed one without friction (mu = 0): no force
and no tangent, whatever its trial force. The slip that the radial return adds to the state of a pair, e + t / k,
is along the trial force (`model.contact`, its ``update``).

**The projection** (`projection`): the one closest point of a facet to a point, for every facet of the library,
line2 and line3 (the facets of the planar cells, in plane or in space), tri3, quad4, tri6 and quad8 (those of the
solid cells), in JAX (``jit``, ``vmap``, ``grad`` to any order). It minimizes f(xi) = 1/2 |y(xi) - x|^2 over the
parent domain of the facet (the segment [-1, 1], the square [-1, 1]^2, the unit triangle), y(xi) = sum N_a(xi) y_a
the point of parameter xi (`ReferenceElement.shape_functions` on JAX arrays):

* **Newton's method in a fixed number of iterations** (`ITERATIONS`, one program whatever the point), from the
  centre of the parent domain and from each of its vertices, the closest of their limits kept (a start on a
  stationary point that is no minimum, the middle of a curved facet seen from beyond its centre of curvature, does
  not hold xi there), on the gradient g = T^T (y(xi) - x) (T = dy/dxi) with the Hessian of f, or with the
  Gauss-Newton matrix T^T T where that Hessian is not positive (a point farther than the radius of curvature of a
  curved facet); a step longer than the parent domain (a facet thin in one direction, a point far from it) is
  shortened to it, and each iteration takes the first of the fractions 1, 1/2, ..., 1/64 of its step that does not
  increase f (none: it stays), so that the iterates never cycle, but a whole step below `_SMALL` = 1e-6 always
  (there the decrease of f is below its round-off, and Newton converges quadratically);
* **xi brought back into the facet** at each iteration: the constraints of the parent domain on whose boundary xi
  lies and that the gradient pushes out of it are held (the step is the Newton step along the free directions: an
  edge, or none at a vertex), and the new iterate is projected on the parent domain (clamped on a segment or a
  square, the nearest point of the triangle). An affine facet (line2, tri3) converges in one or two iterations inside,
  in two to four on its boundary;
* **xi put on a node of the facet** when it lies within `SNAP` of it (parent coordinates, max norm): its vertices,
  and the middles of the edges of the quadratic facets. A point on a node of the facet (the coincident nodes of
  two meshes) then gives exact shape functions (1 at that node, 0 at the others), and exact zero gaps;
* **outside**: the closest point lies on the boundary of the facet and the unconstrained one beyond it by more than
  `XI_TOLERANCE` (parent coordinates): the point is beyond an edge or a vertex of the facet (the pairing of
  `model.contact` keeps the facets on which a slave node projects inside);
* **the derivative of xi** (a ``jax.custom_jvp``) is that of the stationarity: at the solution, P g(xi, y, x) = 0
  with P the projector on the free directions (the identity inside; along the edge on an edge where the point is
  outside; zero at a vertex where it is outside), so dxi = -P (P H P + I - P)^-1 P (dg/dy dy + dg/dx dx), H the
  Hessian of f in xi. Never through the iterations (`_iterated`, under ``jax.lax.stop_gradient``): the rule is
  `_stationary`, the identity on a solution found without derivative, so that large sliding (`model.contact`) gives it
  the xi of the facet it chose among its candidates without iterating again. The tangent of Newton and the implicit
  adjoint of `analysis.static_analysis` keep the terms dxi/du of a projection made at each evaluation (large
  sliding), to any order (the rule is written in JAX on the primal xi).
"""
from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.elements import reference as _reference

#: Newton iterations of `projection` (a fixed number: one program, vmappable). Measured on 2000 random facets of each
#: type (the middle nodes of the quadratic ones moved off their place, a few percent of the facet size), the point
#: within half the facet size: xi within 2e-14 of its limit (80 iterations) after 12 iterations (tri6: 20); affine
#: facets in 2 to 4. At twice the facet size from a curved tri6 or quad8, 2 points in 2000 still move after 20.
ITERATIONS = 20
#: A closest point is `projection`'s ``outside`` when the unconstrained one lies beyond its facet by more than this
#: (parent coordinates): on a segment, |xi| > 1 + XI_TOLERANCE.
XI_TOLERANCE = 1e-8
#: A projection within this distance (parent coordinates, max norm) of a node of its facet is put on that node.
SNAP = 1e-10
#: On the boundary of the parent domain within this distance (an iterate projected on the hypotenuse of a
#: triangle lies on it to round-off).
_ON = 1e-12
#: A Newton step is shortened to this length at most (max norm, parent coordinates: the diameter of [-1, 1]).
_REACH = 2.0
#: The fractions of a Newton step tried in turn, the first that does not increase the distance taken.
_FRACTIONS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625)
#: A whole step below this (parent coordinates) is always taken: near the solution, the decrease of the distance
#: (the square of the step) is below its round-off, and Newton converges quadratically there.
_SMALL = 1e-6


def penetration(gap):
    """Return the penetration of each pair, zero where it is open.

    Parameters
    ----------
    gap : array
        The normal gaps (negative: penetration).

    Returns
    -------
    array
        max(-gap, 0), in the shape of ``gap``.

    Notes
    -----
    <-g>: the penetration of each pair, 0 where it is open; the open branch at g = 0 (zero derivative).
    """
    return jnp.where(gap < 0.0, -gap, 0.0)


def penalty(c, E, length):
    """Return the penalty of a pair, c E / h.

    Parameters
    ----------
    c : float
        The dimensionless penalty factor.
    E : float
        Young's modulus (stress).
    length : float or array
        h, the size of the slave facet.

    Returns
    -------
    float or array
        kappa, a pressure per unit penetration.

    Notes
    -----
    kappa = c E / h, the penalty of a pair (force per unit area and per unit penetration): ``c``
    dimensionless, ``E`` Young's modulus, ``length`` h the size of the slave facets (a length in plane, the side
    of the square of their area in 3D: `model.contact`).
    """
    return c * E / length


def energy(gap, stiffness):
    """Return the elastic energy of the pairs.

    Parameters
    ----------
    gap : array [n]
        The normal gaps.
    stiffness : array [n]
        The stiffness of each pair (force per unit penetration).

    Returns
    -------
    scalar array
        The sum over the pairs.

    Notes
    -----
    E_c = sum_i 1/2 k_i <-g_i>^2 of the pairs, gaps ``gap`` [n] and stiffnesses ``stiffness`` [n] (k_i, a
    force per unit penetration). Its derivative in g_i is -k_i <-g_i>: the normal force of the pair.
    """
    return 0.5 * jnp.sum(stiffness * penetration(gap) ** 2)


def coulomb(trial, limit):
    """Return the friction force of each pair by Coulomb's law.

    Parameters
    ----------
    trial : array [p, d]
        The trial force of each pair, as if it stuck.
    limit : array [p]
        mu N >= 0, the largest tangential force.

    Returns
    -------
    tuple of array
        The tangential forces [p, d], and whether each pair slides [p].

    Notes
    -----
    See ``docs/guide/elements.md#contactcoulomb``.
    """
    square = jnp.sum(trial * trial, axis=-1)
    positive = square > 0.0
    size = jnp.where(positive, jnp.sqrt(jnp.where(positive, square, 1.0)), 0.0)
    sliding = (size >= limit) | jnp.isnan(limit)
    scale = jnp.where(sliding, limit / jnp.where(positive, size, 1.0), 1.0)
    return scale[..., None] * trial, sliding


def projection(ref, y, x):
    """Return the closest point of a facet to a point, and whether the point is beyond the facet.

    Parameters
    ----------
    ref : ReferenceElement
        That of the facet: line2, line3, tri3, quad4, tri6 or quad8.
    y : array [n_nodes, D]
        The coordinates of the nodes of the facet (D = 2 in plane, 3 in space).
    x : array [D]
        The point.

    Returns
    -------
    tuple of array
        ``(xi, outside)``: the parent coordinates [ref.dim] of the closest point, and whether the unconstrained one lies
        beyond the boundary of the facet by more than `XI_TOLERANCE`.

    Notes
    -----
    See ``docs/guide/elements.md#contactprojection``.
    """
    domain = _domain(ref)
    y, x = jnp.asarray(y, dtype=jnp.float64), jnp.asarray(x, dtype=jnp.float64)
    if y.shape[0] != ref.n_nodes or y.ndim != 2 or x.shape != y.shape[1:] or y.shape[1] < ref.dim:
        raise ValueError(f"projection: y is [{ref.n_nodes}, D] and x [D] (D >= {ref.dim}), got {list(y.shape)} "
                         f"and {list(x.shape)}")
    sg = jax.lax.stop_gradient
    xi = _stationary(ref, y, x, sg(_iterated(ref, y, x)))
    return xi, jnp.any(_held(ref, domain, sg(y), sg(x), sg(xi)))


class _Domain(NamedTuple):
    """The parent domain of a facet, the convex polygon (a segment for a line) ``A xi <= b``: its vertices [v, k]
    (counter-clockwise for k = 2), the unit outward normals of its edges ``A`` [c, k] (of its ends for a segment),
    ``b`` [c], its centre [k] (the start of Newton), and ``box`` (a segment or a square: clamped coordinate by
    coordinate)."""

    vertices: np.ndarray
    A: np.ndarray
    b: np.ndarray
    centre: np.ndarray
    box: bool


def _domain(ref) -> _Domain:
    """The `_Domain` of the reference element of a facet (host)."""
    family, k = ref.family, ref.dim
    if family in (_reference.hypercube_linear, _reference.hypercube_serendipity):
        corners, box = ref.nodes[np.all(np.abs(ref.nodes) == 1.0, axis=1)], True
    elif family in (_reference.simplex_linear, _reference.simplex_quadratic):
        corners, box = ref.nodes[:k + 1], False
    else:
        corners = None
    if corners is None or k not in (1, 2):
        raise ValueError(f"projection: a facet is a line2, line3, tri3, quad4, tri6 or quad8, got {ref.name}")
    centre = corners.mean(axis=0)
    if k == 1:
        vertices = np.sort(corners, axis=0)
        A, b = np.array([[-1.0], [1.0]]), np.array([-vertices[0, 0], vertices[1, 0]])
    else:
        vertices = corners[np.argsort(np.arctan2(corners[:, 1] - centre[1], corners[:, 0] - centre[0]))]
        edges = np.roll(vertices, -1, axis=0) - vertices
        A = np.stack([edges[:, 1], -edges[:, 0]], axis=1)
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        b = np.sum(A * vertices, axis=1)
    return _Domain(vertices, A, b, centre, box)


def _point(ref, y, xi):
    """y(xi) [D], the point of the facet of nodes ``y`` at the parent coordinates ``xi`` [k]."""
    return ref.shape_functions(xi)[0] @ y


def _distance(ref, y, x, xi):
    """f(xi) = 1/2 |y(xi) - x|^2."""
    return 0.5 * jnp.sum((_point(ref, y, xi) - x) ** 2)


def _gradient(ref, y, x, xi):
    """g = T^T (y(xi) - x) [k], the gradient of f = 1/2 |y(xi) - x|^2 in xi (T = dy/dxi)."""
    T = jax.jacfwd(partial(_point, ref, y))(xi)
    return T.T @ (_point(ref, y, xi) - x)


def _curvatures(ref, y, x, xi):
    """(g, H, G): the gradient of f, its Hessian and the Gauss-Newton matrix T^T T, at ``xi``."""
    T = jax.jacfwd(partial(_point, ref, y))(xi)
    g = T.T @ (_point(ref, y, xi) - x)
    H = jax.jacfwd(lambda z: _gradient(ref, y, x, z))(xi)
    return g, H, T.T @ T


def _definite(M):
    """Whether the symmetric matrix ``M`` [k, k] (k = 1 or 2) is positive definite."""
    if M.shape[0] == 1:
        return M[0, 0] > 0.0
    return (M[0, 0] > 0.0) & (M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0] > 0.0)


def _projector(domain: _Domain, held):
    """P [k, k], the projector on the directions that the constraints ``held`` [c] leave free: the identity
    without one, along the edge with one (its normal unit), zero with two (a vertex) or one on a segment."""
    k = domain.A.shape[1]
    count = jnp.sum(held)
    if k == 1:
        return jnp.where(count > 0, 0.0, 1.0) * jnp.eye(1)
    normal = jnp.sum(jnp.where(held[:, None], domain.A, 0.0), axis=0)
    along = jnp.eye(2) - jnp.outer(normal, normal)
    return jnp.where(count == 0, jnp.eye(2), jnp.where(count == 1, along, jnp.zeros((2, 2))))


def _into(domain: _Domain, xi):
    """The nearest point of the parent domain to ``xi``: clamped on a segment or a square, the nearest point of the
    edges of a triangle that ``xi`` is outside of."""
    if domain.box:
        return jnp.clip(xi, domain.vertices.min(axis=0), domain.vertices.max(axis=0))
    start = domain.vertices
    edge = np.roll(start, -1, axis=0) - start
    t = jnp.clip(jnp.sum((xi - start) * edge, axis=1) / np.sum(edge * edge, axis=1), 0.0, 1.0)
    candidates = start + t[:, None] * edge                                       # the nearest point of each edge
    nearest = candidates[jnp.argmin(jnp.sum((candidates - xi) ** 2, axis=1))]
    return jnp.where(jnp.all(domain.A @ xi <= domain.b), xi, nearest)


def _iteration(ref, domain: _Domain, y, x, xi):
    """One Newton iteration on the parent domain: the step along the free directions (the constraints on whose
    boundary xi lies and that the gradient pushes out held), with the Hessian or, where it is not positive along
    them, the Gauss-Newton matrix, shortened to `_REACH`; the iterate brought back into the domain, at the first
    fraction of the step (`_FRACTIONS`) that does not increase f (none: xi stays), so that the iterates never cycle;
    a whole step below `_SMALL` is taken."""
    g, H, G = _curvatures(ref, y, x, xi)
    on = domain.A @ xi >= domain.b - _ON
    P = _projector(domain, on & (domain.A @ g < 0.0))
    rest = jnp.eye(xi.shape[0]) - P
    M = P @ H @ P + rest
    M = jnp.where(_definite(M), M, P @ G @ P + rest)
    step = -P @ jnp.linalg.solve(M, P @ g)
    step = step * jnp.minimum(1.0, _REACH / jnp.maximum(jnp.max(jnp.abs(step)), _REACH))
    trials = jax.vmap(lambda t: _into(domain, xi + t * step))(jnp.asarray(_FRACTIONS))
    lower = jax.vmap(lambda z: _distance(ref, y, x, z))(trials) <= _distance(ref, y, x, xi)
    lower = lower.at[0].set(lower[0] | (jnp.max(jnp.abs(step)) <= _SMALL))
    return jnp.where(jnp.any(lower), trials[jnp.argmax(lower)], xi)


def _held(ref, domain: _Domain, y, x, xi):
    """[c] bool: the constraints that hold the solution ``xi``: on their boundary, with the unconstrained Newton step
    (the Hessian, or the Gauss-Newton matrix) beyond it by more than `XI_TOLERANCE`."""
    g, H, G = _curvatures(ref, y, x, xi)
    step = -jnp.linalg.solve(jnp.where(_definite(H), H, G), g)
    return (domain.A @ xi >= domain.b - _ON) & (domain.A @ step > XI_TOLERANCE)


def _snapped(ref, xi):
    """``xi``, or the parent node of the facet within `SNAP` of it (max norm)."""
    distance = jnp.max(jnp.abs(ref.nodes - xi), axis=1)
    nearest = jnp.argmin(distance)
    return jnp.where(distance[nearest] <= SNAP, jnp.asarray(ref.nodes)[nearest], xi)


def _iterated(ref, y, x):
    """xi of `projection`, without its derivative (`_stationary` gives it): the iterations from the centre and from
    each vertex of the parent domain, the closest of their limits kept."""
    domain = _domain(ref)
    starts = jnp.asarray(np.vstack([domain.centre, domain.vertices]), dtype=y.dtype)
    run = lambda start: jax.lax.fori_loop(0, ITERATIONS, lambda _, z: _iteration(ref, domain, y, x, z), start)
    limits = jax.vmap(run)(starts)
    return _snapped(ref, limits[jnp.argmin(jax.vmap(lambda z: _distance(ref, y, x, z))(limits))])


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _stationary(ref, y, x, xi):
    """``xi`` itself, the closest point of the facet ``y`` to ``x`` found without derivative (`_iterated`, or the
    facet chosen among candidates by `model.contact` in large sliding: given under ``jax.lax.stop_gradient``), with
    the derivative of the projection (`_stationary_jvp`), to any order."""
    return xi


@_stationary.defjvp
def _stationary_jvp(ref, primals, tangents):
    """dxi = -P (P H P + I - P)^-1 P dg: the derivative of the stationarity P g(xi, y, x) = 0 along the free
    directions P of the solution (the constraints that hold it: `_held`); the tangent of the given xi is not used (it
    is a constant). Written in JAX on the primal xi, itself `_stationary` again: the next order differentiates it."""
    y, x, given = primals
    dy, dx, _ = tangents
    xi = _stationary(ref, y, x, given)
    P = _projector(_domain(ref), _held(ref, _domain(ref), y, x, xi))
    _, dg = jax.jvp(lambda y, x: _gradient(ref, y, x, xi), (y, x), (dy, dx))
    H = jax.jacfwd(lambda z: _gradient(ref, y, x, z))(xi)
    dxi = -P @ jnp.linalg.solve(P @ H @ P + jnp.eye(xi.shape[0]) - P, P @ dg)
    return xi, dxi
