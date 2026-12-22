"""Reference (parent) element: shape functions, quadrature rule and their tables at the points.

The shape functions are written once per family, for any dimension, as functions of the parent node
table (``family(nodes, xi) -> (N, dN)``):

* `hypercube_linear`: line2, quad4, hex8 (corners of [-1, 1]^dim);
* `hypercube_serendipity`: line3, quad8, hex20 (corners, then one node in the middle of each edge);
* `simplex_linear`: tri3, tet4 (vertices 0, e_1, ..., e_dim of the unit simplex);
* `simplex_quadratic`: tri6, tet10 (vertices, then one node in the middle of each edge).

A family reads the structure (dimension, which nodes are corners, which corners an edge node joins)
from the node table, so the node order of each element is that of its table (VTK order).

The families take NumPy or JAX parent points (`ReferenceElement.shape_functions`, `shape_gradients`): NumPy points
give NumPy tables, computed on the host (the tables of an element, bit for bit those of a NumPy-only writing); a JAX
array, traced too (``jit``, ``vmap``, ``grad``, ``jacfwd``), gives JAX arrays, differentiable in the points: the
projection of a point on a facet (`elements.contact.projection`) differentiates them. The node table stays NumPy.

``ReferenceElement.extrapolation`` takes values at the quadrature points to the nodes (the stresses of
`model.Structure.stress_state`): the pseudo-inverse of N, or of the corner element for a reduced rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True, eq=False)
class ReferenceElement:
    """Tables of an isoparametric element on its parent domain.

    ``eq=False``: instances compare and hash by identity, so they can be static data of a JAX pytree.

    Attributes
    ----------
    name : str
        Element type name, e.g. ``"hex8"``.
    nodes : [n_nodes, dim]
        Parent coordinates of the nodes.
    family : callable
        Its shape functions, ``family(nodes, xi [n, dim]) -> (N [n, n_nodes], dN [n, n_nodes, dim])``
        (one of the families of this module).
    points : [n_points, dim]
        Quadrature points.
    weights : [n_points]
        Quadrature weights.
    N : [n_points, n_nodes]
        Shape functions at the quadrature points (computed).
    dN : [n_points, n_nodes, dim]
        Derivatives of the shape functions with respect to the parent coordinates (computed).
    extrapolation : [n_nodes, n_points]
        From values at the quadrature points to values at the nodes (computed, `_extrapolation`): the nodal
        field of a cell is ``extrapolation @ values``.

    Another rule on the same element: ``dataclasses.replace(ref, points=..., weights=...)``.
    """

    name: str
    nodes: np.ndarray
    family: Callable
    points: np.ndarray
    weights: np.ndarray
    N: np.ndarray = field(init=False)
    dN: np.ndarray = field(init=False)
    extrapolation: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        N, dN = self.family(self.nodes, self.points)
        object.__setattr__(self, "N", N)
        object.__setattr__(self, "dN", dN)
        object.__setattr__(self, "extrapolation", _extrapolation(self.nodes, self.family, N, self.points))

    @property
    def dim(self) -> int:
        """Dimension of the parent domain: 3 for a solid, 2 for a planar cell, 1 for a segment."""
        return self.nodes.shape[1]

    @property
    def n_nodes(self) -> int:
        """The number of nodes of the reference element."""
        return self.nodes.shape[0]

    @property
    def n_points(self) -> int:
        """The number of quadrature points of the reference element (``points``)."""
        return self.points.shape[0]

    def shape_functions(self, xi: np.ndarray | jax.Array) -> np.ndarray | jax.Array:
        """Return the shape functions at the parent points ``xi``, [n, n_nodes].

        Parameters
        ----------
        xi : array [n, dim]
            Parent points. NumPy or lists give NumPy; a JAX array gives JAX (differentiable in ``xi``).

        Returns
        -------
        array [n, n_nodes]
            ``N_a(xi)``, NumPy or JAX as ``xi``. Each row sums to 1.
        """
        return self.family(self.nodes, _points(xi, self.dim))[0]

    def shape_gradients(self, xi: np.ndarray | jax.Array) -> np.ndarray | jax.Array:
        """Return the derivatives ``dN_a / dxi_d`` at the parent points ``xi``, [n, n_nodes, dim].

        Parameters
        ----------
        xi : array [n, dim]
            Parent points, NumPy or JAX as `shape_functions`.

        Returns
        -------
        array [n, n_nodes, dim]
            ``dN_a / dxi_d``, NumPy or JAX as ``xi``.
        """
        return self.family(self.nodes, _points(xi, self.dim))[1]


def _namespace(xi):
    """``jax.numpy`` for a JAX array (a tracer too), ``numpy`` otherwise: the module the families compute with."""
    return jnp if isinstance(xi, jax.Array) else np


def _points(xi, dim: int):
    xp = _namespace(xi)
    xi = xp.asarray(xi, dtype=xp.float64)
    xi = xi.reshape(-1, dim) if xi.ndim < 2 else xi
    if xi.shape[1] != dim:
        raise ValueError(f"parent points must have shape [n, {dim}], got {xi.shape}")
    return xi


def _others(dim: int, d: int) -> np.ndarray:
    """The directions other than ``d`` (an index array, empty in 1D)."""
    return np.array([e for e in range(dim) if e != d], dtype=np.int64)


# ------------------------------------------------------------------------------------------- rules
def gauss_legendre(order: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor-product Gauss-Legendre rule on [-1, 1]^dim: points [order^dim, dim], weights [order^dim].

    Exact for polynomials of degree ``2 order - 1`` in each direction. The first coordinate varies
    slowest.
    """
    if order < 1:
        raise ValueError(f"quadrature order must be >= 1, got {order}")
    if dim < 1:
        raise ValueError(f"dimension must be >= 1, got {dim}")
    x, w = np.polynomial.legendre.leggauss(order)
    points = np.stack(np.meshgrid(*[x] * dim, indexing="ij"), axis=-1).reshape(-1, dim)
    weights = np.prod(np.stack(np.meshgrid(*[w] * dim, indexing="ij"), axis=-1).reshape(-1, dim), axis=1)
    return points, weights


# -------------------------------------------------------------------------------- shape functions
def hypercube_linear(nodes: np.ndarray, xi) -> tuple:
    """Multilinear functions on [-1, 1]^dim, ``N_a = prod_d (1 + xi_d xi_a[d]) / 2^dim``, at points
    ``xi`` [n, dim] (NumPy or JAX): N [n, n_nodes] and dN [n, n_nodes, dim]. ``nodes``: the corners, in any
    order."""
    xp = _namespace(xi)
    dim = nodes.shape[1]
    factors = 1.0 + xi[:, None, :] * nodes[None]                 # [n, n_nodes, dim], one per direction
    scale = 2.0 ** dim
    grads = xp.stack([nodes[None, :, d] * xp.prod(factors[..., _others(dim, d)], axis=-1) / scale
                      for d in range(dim)], axis=-1)            # loop over the directions only
    return xp.prod(factors, axis=-1) / scale, grads


def hypercube_serendipity(nodes: np.ndarray, xi) -> tuple:
    """Quadratic serendipity functions on [-1, 1]^dim, at points ``xi`` [n, dim] (NumPy or JAX): N [n, n_nodes]
    and dN [n, n_nodes, dim].

    ``nodes``: corners (every coordinate +-1) and edge nodes (one coordinate 0, the direction ``d`` of
    their edge), in any order. Corner ``a``: ``N = prod_e (1 + xi_e xi_a[e]) (sum_e xi_e xi_a[e] - dim + 1)
    / 2^dim``; edge node ``a``: ``N = (1 - xi_d^2) prod_{e != d} (1 + xi_e xi_a[e]) / 2^(dim - 1)``. In 1D
    (line3) these are the Lagrange polynomials of the nodes -1, 1, 0.
    """
    xp = _namespace(xi)
    dim = nodes.shape[1]
    corner = np.all(np.abs(nodes) == 1.0, axis=1)
    direction = np.argmax(nodes == 0.0, axis=1)                  # of the edge nodes
    if not np.all(corner | (np.sum(nodes == 0.0, axis=1) == 1)):
        raise ValueError("serendipity nodes are corners (coordinates +-1) or edge nodes (one coordinate 0)")
    factors = 1.0 + xi[:, None, :] * nodes[None]                 # [n, n_nodes, dim]
    linear = (xi[:, None, :] * nodes[None]).sum(-1) - (dim - 1)  # [n, n_nodes], corners
    # an edge node's factor along its own direction is (1 - xi_d^2) instead of (1 + xi_d * 0) = 1
    along = xp.where((direction[None, :, None] == np.arange(dim)) & ~corner[None, :, None],
                     1.0 - xi[:, None, :] ** 2, factors)
    product = xp.prod(along, axis=-1)
    N = xp.where(corner[None], product * linear / 2.0 ** dim, product / 2.0 ** (dim - 1))
    columns = []
    for d in range(dim):
        others = xp.prod(along[..., _others(dim, d)], axis=-1)  # product over the other directions
        d_corner = nodes[None, :, d] * others * (linear + factors[..., d]) / 2.0 ** dim
        own = (direction == d) & ~corner                         # edge nodes along d: d/dxi_d (1 - xi_d^2)
        d_edge = xp.where(own[None], -2.0 * xi[:, None, d], nodes[None, :, d]) * others / 2.0 ** (dim - 1)
        columns.append(xp.where(corner[None], d_corner, d_edge))
    return N, xp.stack(columns, axis=-1)


def _barycentric(nodes: np.ndarray, xi) -> tuple:
    """Barycentric coordinates of the unit simplex (vertices 0, e_1, ..., e_dim, the first rows of
    ``nodes``) at ``xi`` [n, dim] (NumPy or JAX), and their constant gradients [dim + 1, dim] (NumPy)."""
    xp = _namespace(xi)
    dim = nodes.shape[1]
    if not np.array_equal(nodes[:dim + 1], np.vstack([np.zeros(dim), np.eye(dim)])):
        raise ValueError("simplex nodes start with the vertices 0, e_1, ..., e_dim of the unit simplex")
    return xp.concatenate([1.0 - xi.sum(axis=1, keepdims=True), xi], axis=1), np.vstack([-np.ones(dim), np.eye(dim)])


def simplex_linear(nodes: np.ndarray, xi) -> tuple:
    """Linear functions of the unit simplex, the barycentric coordinates ``(1 - sum xi, xi_1, ...,
    xi_dim)``, at points ``xi`` [n, dim] (NumPy or JAX): N [n, dim + 1] and dN [n, dim + 1, dim] (constant)."""
    xp = _namespace(xi)
    lam, grad = _barycentric(nodes, xi)
    return lam, xp.array(np.broadcast_to(grad, (xi.shape[0],) + grad.shape))


def simplex_quadratic(nodes: np.ndarray, xi) -> tuple:
    """Quadratic functions of the unit simplex at points ``xi`` [n, dim] (NumPy or JAX): vertices
    ``lam_i (2 lam_i - 1)``, edge nodes ``4 lam_i lam_j``. ``nodes``: the dim + 1 vertices, then the edge nodes,
    each in the middle of the two vertices ``i, j`` it is read to join."""
    xp = _namespace(xi)
    dim = nodes.shape[1]
    lam, grad = _barycentric(nodes, xi)
    corners = nodes[:dim + 1]
    middles = (corners[:, None] + corners[None]) / 2.0                       # [dim + 1, dim + 1, dim]
    pairs = [np.argwhere(np.all(middles == m, axis=-1)) for m in nodes[dim + 1:]]      # (i, j) sorted
    if any(p.size == 0 or p[0, 0] == p[0, 1] for p in pairs):
        raise ValueError("a node after the vertices of a quadratic simplex is not the middle of an edge")
    i, j = np.array([p[0] for p in pairs]).T
    N = xp.concatenate([lam * (2.0 * lam - 1.0), 4.0 * lam[:, i] * lam[:, j]], axis=1)
    dN = xp.concatenate([(4.0 * lam - 1.0)[:, :, None] * grad[None],
                         4.0 * (lam[:, i, None] * grad[None, j] + lam[:, j, None] * grad[None, i])], axis=1)
    return N, dN


# ----------------------------------------------------------------------------------- extrapolation
#: The linear family of the corners of each quadratic family.
_LINEAR = {hypercube_serendipity: hypercube_linear, simplex_quadratic: simplex_linear}


def _extrapolation(nodes: np.ndarray, family: Callable, N: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Matrix [n_nodes, n_points] from values at the quadrature ``points`` to values at the ``nodes`` of an
    element of shape functions ``family`` (``N`` [n_points, n_nodes] at the points).

    * At least as many points as nodes (every default rule: hex8 8 points for 8 nodes, hex20 27 for 20, tet10
      14 for 10, quad8 9 for 8, tri6 7 for 6...): the pseudo-inverse of N, the nodal field whose values at the
      points are closest to the given ones (least squares; the inverse of N when there are as many points as
      nodes). The rule must determine the element's field (N of full column rank, as every rule here).
    * A reduced rule (fewer points than nodes, hex20 or quad8 at 2 x 2 (x 2)): the pseudo-inverse of the linear
      element of the corners (hex8, quad4, tet4, tri3), whose field is then read at every node: each mid-edge
      node takes the mean of its two corners.

    A field constant over the points gives that constant at every node, for every rule of the elements of this
    library, the reduced ones and the one-point rules of hex8 and quad4 too (the pseudo-inverse of the single
    row of N is the constant). A field of the element, or of its corner element under a reduced rule, is given
    back exactly at its nodes when the points determine it (a one-point rule gives back constants only).
    """
    if N.shape[0] >= N.shape[1] or family not in _LINEAR:
        return np.linalg.pinv(N)
    dim = nodes.shape[1]
    corners = np.all(np.abs(nodes) == 1.0, axis=1) if family is hypercube_serendipity \
        else np.arange(nodes.shape[0]) < dim + 1
    linear = _LINEAR[family]
    return linear(nodes[corners], nodes)[0] @ np.linalg.pinv(linear(nodes[corners], points)[0])
