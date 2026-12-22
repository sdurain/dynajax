"""Shells of six dofs per node in 3D, the flat facets of the linear cells (quad4 and tri3, task T04.4, decision
``docs/decisions/2026-12-13-linear-shells.md``) and the curved cells (quad8 and tri6, task T04.5, decision
``docs/decisions/2026-12-13-quadratic-shells.md``): the local frame, the strain operators, the stiffness, the mass, the
stresses through the thickness and the stress resultants.

Each function computes one cell, in pure JAX, differentiable in the coordinates and every value; `model.Structure` maps
them over a block of cells (``jax.vmap``). ``Setup.elements(..., formulation="shell", thickness=...)`` declares them on
the surface cells of a 3D model (the shells of the decks). Small displacements and rotations; the theory of
Reissner-Mindlin: straight fibres of the thickness t that turn independently of the surface.

The flat facets
---------------
- **The frame** (`frame`): the cell is projected on its mean plane, through the normal of Newell n = S / |S|, S =
  sum_a (x_a - c) x (x_{a+1} - c), c the mean of the nodes (the normal of a flat cell, by the right-hand rule on the
  order of its nodes: the *positive* side). Axis 1 is the global x projected on the plane, or the first edge (from
  node 0 to node 1) projected where the global x is normal to the cell (`PARALLEL`); axis 2 = n x axis 1. R has the
  rows (e1, e2, n).
- **A warped quad4** is computed flat, its projected corners tied to its nodes by rigid arms along n (`operators`): a
  corner at the height -h of its node moves by u - h r x n, so that the six rigid motions strain no cell. Without them
  a rigid rotation strains a warped cell (the projection alone): the twisted beam of MacNeal and
  Harder in 12 x 2 cells, out of their planes by 2.4 % of their size, then bends 0.27 times what it should. The
  curvature of the warping within a cell stays neglected (`warping`).
- **The dofs**: (u, v, w, tx, ty, tz) of each node in the frame, small rotations by the right-hand rule: the
  displacement at the height z is (u + z ty, v - z tx, w). `Operators` apply to the global dofs (u_x, u_y, u_z, r_x,
  r_y, r_z), node-major.
- **The generalized strains** at the points of the stiffness (`REFERENCES`: 2 x 2 Gauss points for a quad4, the
  centroid for a tri3): the membrane strain (u,x ; v,y ; u,y + v,x), the curvature (ty,x ; -tx,y ; ty,y - tx,x), the
  transverse shear (w,x + ty ; w,y - tx).
- **The transverse shear without locking**: for a quad4, MITC4 (Dvorkin and Bathe 1984): the covariant shear strains
  are sampled at the middles of the edges and interpolated linearly; for a tri3, the discrete shear gap DSG3 (Bletzinger
  et al. 2000) averaged over its three orders of the nodes (it no longer depends on the first node), with the relaxed
  shear factor of Krysl (2022), `shear_factor`.
- **The rotation about the normal** (drilling) has no stiffness in a flat shell: a penalty ties tz to the rotation of
  the membrane (v,x - u,y) / 2 at each node (Hughes and Brezzi 1989, simplified), of coefficient ``drilling``, a
  fraction of the transverse shear stiffness t G (`DRILLING`). It also carries the part of the moments that is normal
  to the next facet. Too weak, it gives way, and the displacements are too large, the more so as the mesh is refined, on
  two kinds of surfaces: one that twists by tau per unit length, by about 0.18 (t tau)^2 / ``drilling`` (the twisted
  beam of MacNeal and Harder, t tau = 0.042: 32 % with 1e-3, 3 % with the default 1e-2, 0.2 % with 0.1), and one of
  radius R, without twist, loaded out of its plane (a cylindrical strip pushed along its axis, which bends and twists),
  by the order of 0.04 (t / R)^2 / ``drilling`` (the hook of Raasch, t / R = 0.14 then 0.04: 24 %, 3 % and 0 %). Too
  strong, it stiffens the coarse meshes of the curved surfaces (the pinched hemisphere in 8 x 8 cells: 0.982 of the
  reference with 1e-3, 0.945 by default, 0.693 with 0.1; in 32 x 32, 0.991 to 0.992 with the three).
- **The law** (`tangents`): the plane-stress tangent C of the law of the material (`materials.plane_stress`), integrated
  exactly through the thickness for a homogeneous linear law: N = t C eps, M = t^3 / 12 C kappa, Q = k t G gamma, k =
  5/6 (`SHEAR_FACTOR`).
- **The mass** (`mass_matrix`): rho t on the translations, rho t^3 / 12 on the two rotations of the fibre, the
  consistent one by a rule exact on a flat tri3 and a parallelogram, the lumped one its shares by node. The rotation
  about the normal has no inertia in the theory; it takes ``drilling`` times rho t^3 / 12, which keeps M regular and
  the modes of the penalty alone above those of the plate, at omega^2 = 12 G / (rho t^2), the order of the first mode of
  shear through the thickness. With rho t^3 / 12 whole on it they are at ``drilling`` times that: ten of
  them hide the first mode of a clamped plate of a / t = 10.
- **The layers** (`strain_and_stress`): the bottom (z = -t/2), the middle and the top (z = t/2) along n: the in-plane
  strain eps + z kappa, the transverse shear stress of the equilibrium, parabolic: 3/2 Q / t in the middle, zero on the
  faces; sigma_33 = 0.

The curved cells
----------------
The same theory, degenerated from the solid (Ahmad, Irons and Zienkiewicz 1970) on the surface of the 8 or 6 nodes,
which follows the curvature within a cell. The middle nodes must be on the surface.

- **The directors** (`_directors`): at each node the unit normal d_a of the surface of the cell itself, dx/dxi x
  dx/deta, computed in JAX (the shape derivatives pass through them). No average between the cells of a node: each cell
  stays a function of its own nodes, as in a batch, and a fold, a branch or a change of thickness needs no case apart;
  two cells of a smooth surface differ by the error of its geometry only.
- **The kinematics**: x = sum N_a (x_a + z d_a), u = sum N_a (u_a + z r_a x d_a), z in [-t/2, t/2]: the six rigid
  motions strain no cell, whatever its shape, without rigid arms. The dofs, the side of the normal and the layers are
  those of the flat facets; the axes (`frames`) are those of each point.
- **The in-plane strains without membrane locking** (`_assumed_quad8`, `_assumed_tri6`): the compatible ones lock (the
  pinched hemisphere in 8 x 8 quad8: 0.28 of the reference; 0.987 here). The covariant components are sampled on lines
  where they can cancel (the idea of MITC8 and MITC6: Bucalem and Bathe 1993, Lee and Bathe 2004), at every height of
  the fibre, each as a tensor carried to the tangents of the points of the rule (a uniform strain stays uniform on a
  cell of curved edges); the mean over the cell is then that of the compatible strains, at each height (`_layer`),
  which the patch tests of membrane and bending need on a distorted mesh. The strain along xi of a quad8 keeps its part
  in eta^2, the membrane of a strip one cell wide that twists or whose section is curved, and loses that in xi eta^2,
  which locks. The rule 2 x 2 (reduced) loses both: 8 motions without energy instead of 6, refused.
- **The transverse shear without locking**: sampled along xi and eta at the points of MITC8 (Bathe and Dvorkin 1986) for
  a quad8, but at the centre, where the mean of two Gauss points replaces the value at the centre (which leaves a
  pinched cylinder 5 % too soft); for a tri6, that of the plate element MITC7 (Brezzi, Bathe and Fortin 1989): the
  tangential values along the edges and the means over the cell, with a bubble of the rotation of the fibre, zero on the
  edges, which is eliminated in the cell (`_condensed`). Without the bubble the means lock on a thin clamped plate (a /
  t = 1000 in 4 x 4 x 2 cells: 0.70, 0.94 with it); the values at the centroid in their place (MITC6) do not, but leave
  the cell too soft, and stiff once distorted (the hemisphere in 16 x 16 x 2 distorted cells: 0.88, 0.98 here).
- **What one cell does not follow**: the membrane of a strip one cell wide whose surface twists (a blade) or whose
  section is curved (a gutter), however fine along its length; three cells across do. Said by the build.
- **The thickness**: two Gauss heights with the metric of each, so that the curvature of the section (t / R) counts; a
  thickness of 2 R and more is refused at the build (`curvature`).
- **The rotation about the director**: the same penalty, r . d - d . curl u / 2 at each node; a curved cell carries the
  out-of-plane moments by itself and nearly does not depend on ``drilling``: between 1e-4 and 0.1 the hemisphere loses
  0.1 % in 8 x 8 quad8, 4 % in 8 x 8 x 2 tri6 (0.4 % up to the default), where the facets lose 30 %. The default serves
  all.
- **The mass**: rho t and rho t^3 / 12 on the rotations of the fibre about the directors of its two nodes; the lumped
  one shares the mass of the cell as int N_a^2 dA (Hinton, Rock and Zienkiewicz 1976), positive at each node.
- **The resultants** (`resultants`): the integrals through the thickness of the stresses on the sections of the
  deformed fibre, those of the equilibrium; the stresses (`strain_and_stress`) vary through the thickness as in a curved
  beam, larger on the inner side.

References: E.N. Dvorkin, K.-J. Bathe, *A continuum mechanics based four-node shell element for general non-linear
analysis*, Engineering Computations 1 (1984) 77-88, doi:10.1108/eb023562; K.-U. Bletzinger, M. Bischoff, E. Ramm, *A
unified approach for shear-locking-free triangular and rectangular shell finite elements*, Computers & Structures 75
(2000) 321-334, doi:10.1016/S0045-7949(99)00140-6; P. Krysl, *Robust flat-facet triangular shell finite element*,
International Journal for Numerical Methods in Engineering 123 (2022) 2399-2423, doi:10.1002/nme.6944; T.J.R. Hughes, F.
Brezzi, *On drilling degrees of freedom*, Computer Methods in Applied Mechanics and Engineering 72 (1989) 105-121,
doi:10.1016/0045-7825(89)90124-2; S. Ahmad, B.M. Irons, O.C. Zienkiewicz, *Analysis of thick and thin shell structures
by curved finite elements*, International Journal for Numerical Methods in Engineering 2 (1970) 419-451,
doi:10.1002/nme.1620020310; M.L. Bucalem, K.-J. Bathe, *Higher-order MITC general shell elements*, International Journal
for Numerical Methods in Engineering 36 (1993) 3729-3754, doi:10.1002/nme.1620362109; K.-J. Bathe, E.N. Dvorkin, *A
formulation of general shell elements: the use of mixed interpolation of tensorial components*, the same journal 22
(1986) 697-722, doi:10.1002/nme.1620220312; F. Brezzi, K.-J. Bathe, M. Fortin, *Mixed-interpolated elements for
Reissner-Mindlin plates*, the same journal 28 (1989) 1787-1801, doi:10.1002/nme.1620280806; P.-S. Lee, K.-J. Bathe,
*Development of MITC isotropic triangular shell finite elements*, Computers & Structures 82 (2004) 945-962,
doi:10.1016/j.compstruc.2004.02.004; E. Hinton, T. Rock, O.C. Zienkiewicz, *A note on mass lumping and related processes
in the finite element method*, Earthquake Engineering & Structural Dynamics 4 (1976) 245-249,
doi:10.1002/eqe.4290040305. The flat facets, but the rigid arms and the inertia of the normal rotation, are
after torch-fem 0.13.0 (N. Meyer, MIT licence).
"""
# Their code comes from hytwin_solver (preprocess/elements/shells.py), the oracle of the tests
# (tests/data/hytwin_shell_reference.npz).
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.elements import quad4, quad8, tri3, tri6
from dyna_jax.elements.materials import _plane_stress_strain, _positive, _root, isotropic_elastic, plane_stress
from dyna_jax.elements.reference import (ReferenceElement, gauss_legendre, hypercube_linear, hypercube_serendipity,
                                         simplex_linear, simplex_quadratic)
from dyna_jax.elements.solid import material_tangent

#: The cell types of the shells: flat facets, then curved cells.
TYPES = ("quad4", "tri3", "quad8", "tri6")
#: The curved ones, which follow the curvature of the surface (task T04.5).
CURVED = ("quad8", "tri6")
#: The keywords of ``formulation="shell"`` (the named values ``"<name>.<keyword>"``).
KEYWORDS = ("thickness", "drilling")
#: The default coefficient of the penalty of the rotation about the normal, a fraction of t G.
DRILLING = 1e-2
#: The bounds of the inertia of the rotation about the normal over rho t^3 / 12 (`mass_matrix`): ``drilling`` between
#: them. The lower one only keeps M regular.
_TURNING = (1e-6, 1.0)
#: The transverse shear factor k of a homogeneous section.
SHEAR_FACTOR = 5.0 / 6.0
#: The layers of `strain_and_stress`, the heights z / t: bottom, middle, top along the normal.
LAYERS = (-0.5, 0.0, 0.5)
#: The components of `resultants`, in the frame of the cell.
RESULTANTS = ("N11", "N22", "N12", "M11", "M22", "M12", "Q1", "Q2")
#: The global x is normal to a cell when its part in the plane of the cell is below this fraction of it (0.06 degrees,
#: above the round-off of the coordinates of a file): axis 1 is then the first edge.
PARALLEL = 1e-3

#: The reference elements of the stiffness and of the results: 2 x 2 Gauss points, one point at the centroid, 3 x 3
#: Gauss points, the 7 points of Radon.
REFERENCES = {"quad4": ReferenceElement("quad4", quad4.NODES, hypercube_linear, *gauss_legendre(2, 2)),
              "tri3": ReferenceElement("tri3", tri3.NODES, simplex_linear, np.full((1, 2), 1.0 / 3.0),
                                       np.array([0.5])),
              "quad8": ReferenceElement("quad8", quad8.NODES, hypercube_serendipity, *gauss_legendre(3, 2)),
              "tri6": ReferenceElement("tri6", tri6.NODES, simplex_quadratic, tri6.POINTS, tri6.WEIGHTS)}
_STIFFNESS = {ref.n_nodes: ref for ref in REFERENCES.values()}
#: Those of the mass and of the loads per unit area: the three points of the tri3, exact for N_a N_b.
_LOADS = {**_STIFFNESS, 3: ReferenceElement("tri3", tri3.NODES, simplex_linear, tri3.POINTS, tri3.WEIGHTS)}

#: The sampling points of MITC4, the middles of the edges 0-1, 1-2, 2-3, 3-0, and the weights [n_points, 2, 4] of the
#: sampled covariant strains (xi, eta) at the Gauss points: the strain of xi from the edges of constant eta, and back.
_TYING = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
_XI, _ETA = REFERENCES["quad4"].points.T
_ZERO = np.zeros(4)
_TYING_WEIGHTS = np.stack([np.stack([1.0 - _ETA, _ZERO, 1.0 + _ETA, _ZERO], axis=-1),
                           np.stack([_ZERO, 1.0 + _XI, _ZERO, 1.0 - _XI], axis=-1)], axis=1) / 2.0
_TYING_N, _TYING_DN = hypercube_linear(quad4.NODES, _TYING)
#: The relaxation of the shear of the tri3 (Krysl 2022): alpha of k t^2 / (t^2 + alpha h^2), h^2 twice the area.
_RELAXATION = SHEAR_FACTOR / (2.0 * (1.0 + 0.5))


class Operators(NamedTuple):
    """The operators of one cell, what `operators` returns: they act on its displacements u_e [6 n].

    u_e is in the global axes, node after node (u_x, u_y, u_z, r_x, r_y, r_z); the strains are in the frame of the cell,
    the shears as gamma.

    Attributes
    ----------
    rotation : array [3, 3]
        The rows (e1, e2, n) of the frame (`frame`).
    area : array [n_points]
        The quadrature weight times the area element: their sum is the area of the projected cell.
    membrane : array [n_points, 3, 6 n]
        Gives the membrane strain (11, 22, 12).
    bending : array [n_points, 3, 6 n]
        Gives the curvature (11, 22, 12).
    shear : array [n_points, 2, 6 n]
        Gives the transverse shear (1, 2).
    drilling : array [n, 6 n]
        Gives at each node the rotation about the normal minus that of the membrane.
    """

    rotation: jax.Array
    area: jax.Array
    membrane: jax.Array
    bending: jax.Array
    shear: jax.Array
    drilling: jax.Array


# ------------------------------------------------------------------------------------------ geometry
def frame(x_e):
    """Return the axes of a shell cell and its nodes in them.

    Parameters
    ----------
    x_e : array [n, 3]
        The coordinates of the nodes of the cell.

    Returns
    -------
    tuple of array
        ``(R, y)``: the rotation [3, 3] of rows (e1, e2, n), and the coordinates [n, 2] along e1 and e2 from node 0.

    Notes
    -----
    See ``docs/guide/elements.md#shellframe``.
    """
    d = x_e - jnp.mean(x_e, axis=0)
    S = jnp.sum(jnp.cross(d, jnp.roll(d, -1, axis=0)), axis=0)
    n = S / _positive(_root(jnp.dot(S, S)))
    R = _axes(n, x_e[1] - x_e[0])
    return R, (x_e - x_e[0]) @ R[:2].T


def _axes(n, edge):
    """The rows (e1, e2, n) of the axes of the unit normal ``n`` [3]: e1 the global x projected on its plane, or the
    vector ``edge`` [3] projected where the global x is normal to it (`PARALLEL`)."""
    in_plane = lambda v: v - jnp.dot(v, n) * n
    ex = in_plane(jnp.array([1.0, 0.0, 0.0], dtype=n.dtype))
    e1 = jnp.where(jnp.dot(ex, ex) > PARALLEL ** 2, ex, in_plane(edge))
    e1 = e1 / _positive(_root(jnp.dot(e1, e1)))
    e1 = in_plane(e1)                                        # twice: orthogonal to the round-off near `PARALLEL` too
    e1 = e1 / _positive(_root(jnp.dot(e1, e1)))
    return jnp.stack([e1, jnp.cross(n, e1), n])


def frames(x_e):
    """Return the axes of a shell cell at each of its points.

    Parameters
    ----------
    x_e : array [n, 3]
        The coordinates of the nodes of the cell.

    Returns
    -------
    array [n_points, 3, 3]
        The rows (e1, e2, n) at each point.

    Notes
    -----
    See ``docs/guide/elements.md#shellframes``.
    """
    ref = _STIFFNESS[x_e.shape[0]]
    if ref.name not in CURVED:
        return jnp.broadcast_to(frame(x_e)[0], (ref.n_points, 3, 3))
    a = jnp.einsum("qki,kc->qic", ref.dN, x_e)
    return jax.vmap(_axes)(_unit(jnp.cross(a[:, 0], a[:, 1])), a[:, 0])


def _unit(v):
    """The vectors ``v`` [..., 3] over their lengths."""
    return v / _positive(_root(jnp.sum(v * v, axis=-1, keepdims=True)))


def corner_determinants(coords: np.ndarray) -> np.ndarray:
    """Return the area elements at the corners of shell cells, to check a mesh.

    Parameters
    ----------
    coords : array [n_cells, n, 3]
        The coordinates of the nodes of the cells (NumPy).

    Returns
    -------
    numpy.ndarray [n_cells, n]
        Relative to the size of the cell, positive for a valid cell; [n_cells, n + n_points] for curved cells.

    Notes
    -----
    See ``docs/guide/elements.md#shellcorner_determinants``.
    """
    d = coords - coords.mean(axis=1, keepdims=True)
    size = np.maximum((d * d).sum(axis=-1).mean(axis=-1, keepdims=True), np.finfo(float).tiny)
    if coords.shape[1] in _ASSUMED:
        ref = _STIFFNESS[coords.shape[1]]
        elements = _elements(ref, coords)
        S = np.einsum("q,eqi->ei", ref.weights, elements[:, ref.n_nodes:])
        corners = elements
    else:
        S = np.cross(d, np.roll(d, -1, axis=1)).sum(axis=1)
        corners = np.cross(np.roll(d, -1, axis=1) - d, np.roll(d, 1, axis=1) - d)
    normal = S / np.maximum(np.linalg.norm(S, axis=-1, keepdims=True), np.finfo(float).tiny)
    return np.einsum("eai,ei->ea", corners, normal) / size


def _elements(ref: ReferenceElement, coords: np.ndarray) -> np.ndarray:
    """dx / dxi x dx / deta of the curved cells ``coords`` [n_cells, n, 3] at their nodes, then at their points
    [n_cells, n + n_points, 3] (NumPy, on the host)."""
    a = np.einsum("pki,ekc->epic", np.concatenate([ref.shape_gradients(ref.nodes), ref.dN]), coords)
    return np.cross(a[:, :, 0], a[:, :, 1])


def normals(coords: np.ndarray) -> np.ndarray:
    """Return the unit normals of curved shell cells at their nodes.

    Parameters
    ----------
    coords : array [n_cells, n, 3]
        The coordinates of the nodes of the cells (NumPy).

    Returns
    -------
    numpy.ndarray [n_cells, n, 3]
        One normal per node of each cell.

    Notes
    -----
    The directors of the curved cells ``coords`` [n_cells, n, 3] (n = 8, 6), [n_cells, n, 3] (NumPy, used to check
    meshes on the host): the unit normals of each cell at its nodes.
    """
    S = _elements(_STIFFNESS[coords.shape[1]], coords)[:, :coords.shape[1]]
    return S / np.maximum(np.linalg.norm(S, axis=-1, keepdims=True), np.finfo(float).tiny)


def curvature(coords: np.ndarray) -> np.ndarray:
    """Return the largest curvature of curved shell cells.

    Parameters
    ----------
    coords : array [n_cells, n, 3]
        The coordinates of the nodes of the cells (NumPy).

    Returns
    -------
    numpy.ndarray [n_cells]
        1 / R, the largest over the points, in absolute value.

    Notes
    -----
    The largest principal curvature 1 / R, in absolute value, of the curved cells ``coords`` [n_cells, n, 3] (n = 8,
    6) at their points, [n_cells] (NumPy, on the host): a thickness of 2 R or more folds the section on itself.
    """
    ref = _STIFFNESS[coords.shape[1]]
    a, change = (np.einsum("qki,ekc->eqic", ref.dN, v) for v in (coords, normals(coords)))
    metric, second = (np.einsum("eqic,eqjc->eqij", v, a) for v in (a, change))
    mixed = np.linalg.solve(metric, second)
    half, det = np.trace(mixed, axis1=-2, axis2=-1) / 2.0, np.linalg.det(mixed)
    return (np.abs(half) + np.sqrt(np.maximum(half ** 2 - det, 0.0))).max(axis=1)


def warping(coords: np.ndarray) -> np.ndarray:
    """Return the warping of quadrilateral shell cells.

    Parameters
    ----------
    coords : array [n_cells, n, 3]
        The coordinates of the nodes of the cells (NumPy).

    Returns
    -------
    numpy.ndarray [n_cells]
        0 for a flat cell and every tri3.

    Notes
    -----
    The warping of the flat cells ``coords`` [n_cells, n, 3] (n = 4, 3), [n_cells] (NumPy, on the host): the largest
    distance of a node to the mean plane over the square root of the area; 0 for a flat cell and every tri3.
    """
    d = coords - coords.mean(axis=1, keepdims=True)
    S = np.cross(d, np.roll(d, -1, axis=1)).sum(axis=1)
    size = np.maximum(np.linalg.norm(S, axis=-1), np.finfo(float).tiny)                           # twice the area
    return np.abs(np.einsum("eai,ei->ea", d, S / size[:, None])).max(axis=1) / np.sqrt(size / 2.0)


def _gradients(dN, y):
    """(dN/dy [..., n, 2], det J [...], J^-1 [..., 2, 2]) of the parent gradients ``dN`` [..., n, 2] on the local
    coordinates ``y`` [n, 2], J[i, j] = dy_j / dxi_i."""
    det, inverse = _inverse(jnp.einsum("...ai,aj->...ij", dN, y))
    return jnp.einsum("...ji,...ai->...aj", inverse, dN), det, inverse


def _inverse(J):
    """``(det J, J^-1)`` of the matrices ``J`` [..., 2, 2]."""
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    inverse = jnp.stack([jnp.stack([J[..., 1, 1], -J[..., 0, 1]], axis=-1),
                         jnp.stack([-J[..., 1, 0], J[..., 0, 0]], axis=-1)], axis=-2) / det[..., None, None]
    return det, inverse


def _rows(shape, terms):
    """The operators [*shape, rows, n, 6] of the ``terms`` ((row, component, values [*shape, n]), ...)."""
    n, rows = terms[0][2].shape[-1], 1 + max(row for row, _, _ in terms)
    out = jnp.zeros((*shape, rows, n, 6), dtype=jnp.result_type(*(v for _, _, v in terms)))
    for row, component, values in terms:
        out = out.at[..., row, :, component].set(values)
    return out


def _mitc4(y, inverse):
    """The transverse shear [4, 2, 4, 6] of a quad4 at its Gauss points (MITC4): the covariant strains w,i + ty x,i -
    tx y,i at the middles of the edges, interpolated, then pushed by J^-1 (``inverse`` [4, 2, 2])."""
    J = jnp.einsum("pai,aj->pij", _TYING_DN, y)
    sampled = _rows((4,), [term for i in range(2) for term in
                           ((i, 2, jnp.asarray(_TYING_DN[:, :, i])), (i, 3, -_TYING_N * J[:, i, 1:2]),
                            (i, 4, _TYING_N * J[:, i, 0:1]))])
    covariant = jnp.einsum("qip,pias->qias", _TYING_WEIGHTS, sampled)
    return jnp.einsum("qij,qjas->qias", inverse, covariant)


def _dsg3(y, det):
    """The transverse shear [1, 2, 3, 6] of a tri3 (constant): the discrete shear gap of each of the three circular
    orders (i, j, k) of its nodes, averaged; ``det`` = 2 A."""
    out = jnp.zeros((1, 2, 3, 6), dtype=y.dtype)
    zero = jnp.zeros_like(det)
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        (a, b), (c, d) = y[j] - y[i], y[k] - y[i]
        for node, block in ((i, [[b - d, zero, det / 2.0], [c - a, -det / 2.0, zero]]),
                            (j, [[d, -b * d / 2.0, a * d / 2.0], [-c, b * c / 2.0, -a * c / 2.0]]),
                            (k, [[-b, b * d / 2.0, -b * c / 2.0], [a, -a * d / 2.0, a * c / 2.0]])):
            out = out.at[0, :, node, 2:5].add(jnp.array(block) / (3.0 * det))
    return out


def operators(x_e) -> Operators:
    """Return the strain operators of one shell cell at its points.

    Parameters
    ----------
    x_e : array [n, 3]
        The coordinates of the nodes of the cell.

    Returns
    -------
    Operators
        The frame, the area elements, and the operators of the membrane, bending, shear and drilling strains.

    Notes
    -----
    The `Operators` of one cell of nodes ``x_e`` [n, 3] (n = 4: quad4, 3: tri3) at the points of `REFERENCES`: the
    frame, the area elements, and the operators of the membrane strain, the curvature, the transverse shear (MITC4 or
    the averaged DSG3) and the drilling rotation, on the global dofs of the cell (a warped quad4 by its rigid arms).
    """
    R, y = frame(x_e)
    n = x_e.shape[0]
    ref = _STIFFNESS[n]
    G, det, inverse = _gradients(ref.dN, y)                                      # [q, n, 2], [q], [q, 2, 2]
    dx, dy = G[..., 0], G[..., 1]
    q = (ref.n_points,)
    membrane = _rows(q, ((0, 0, dx), (1, 1, dy), (2, 0, dy), (2, 1, dx)))
    bending = _rows(q, ((0, 4, dx), (1, 3, -dy), (2, 3, -dx), (2, 4, dy)))
    shear = _mitc4(y, inverse) if n == 4 else _dsg3(y, det[0])
    corner = _gradients(ref.shape_gradients(ref.nodes), y)[0]                    # [n, n, 2], at the nodes
    zero = jnp.zeros((n, n), dtype=corner.dtype)
    drilling = jnp.stack([corner[..., 1] / 2.0, -corner[..., 0] / 2.0, zero, zero, zero,
                          jnp.eye(n, dtype=corner.dtype)], axis=-1)              # tz - (v,x - u,y) / 2 at each node
    if n == 4:                                              # the rigid arms of a warped cell: u - h ty, v + h tx
        height = (x_e - jnp.mean(x_e, axis=0)) @ R[2]
        membrane, drilling = (B.at[..., 3].add(height * B[..., 1]).at[..., 4].add(-height * B[..., 0])
                              for B in (membrane, drilling))
    to_dofs = lambda B: jnp.einsum("...asi,ij->...asj", B.reshape(*B.shape[:-1], 2, 3),
                                   R).reshape(*B.shape[:-2], 6 * n)
    return Operators(R, ref.weights * det, *(to_dofs(B) for B in (membrane, bending, shear, drilling)))


# ------------------------------------------------------------------------------------------ the curved cells
class _Assumed(NamedTuple):
    """The sampling of the strains of a curved cell (static tables, NumPy): ``strains`` three sets ``(N, dN, weights
    [q, p])``, one per sampled strain; ``form`` [3, 3] the sampled strains on (e_11, e_22, 2 e_12); ``shear`` ``(N, dN,
    directions [p, 2], weights [q, 2, p])``: the strain of direction v is v_1 gamma_1z + v_2 gamma_2z; ``bubble`` (b
    [q], db [q, 2], field [q, 2, 2]) the bubble of a tri6, its derivatives and the shears of a unit mean of gamma_1z,
    of gamma_2z, without tangential value on the edges."""
    strains: tuple
    form: np.ndarray
    shear: tuple
    bubble: tuple | None = None


def _lagrange(x, nodes):
    """The polynomials of Lagrange of the ``nodes`` [k] at the points ``x`` [q]: [q, k]."""
    return np.stack([np.prod([(x - b) / (a - b) for b in nodes if b != a], axis=0) for a in nodes], axis=-1)


def _assumed_quad8() -> _Assumed:
    """e_11 in {1, xi, eta, xi eta, eta^2}: its mean along xi from 2 x 3 Gauss points (quadratic along eta), its part
    linear along xi from 2 x 2 (linear along eta); e_22 the transpose; e_12 bilinear, from 2 x 2. The transverse shear
    along xi in the same space, from (+-1/sqrt 3, +-1) and at the centre the mean of (+-1/sqrt 3, 0); the transpose
    along eta."""
    ref = REFERENCES["quad8"]
    xi, eta = ref.points.T
    two, three = (gauss_legendre(k, 1)[0][:, 0] for k in (2, 3))
    grid = lambda a, b: np.array([(x, y) for x in a for y in b])
    product = lambda a, b: np.einsum("qi,qj->qij", a, b).reshape(len(a), -1)

    def stretch(x, y):
        low = _lagrange(x, two)
        mean, slope = np.full_like(low, 0.5), low - 0.5
        return (np.concatenate([grid(two, three), grid(two, two)]),
                np.hstack([product(mean, _lagrange(y, three)), product(slope, _lagrange(y, two))]))

    def slide(x, y):
        points = np.array([[a, b] for b in (-1.0, 1.0, 0.0) for a in two])
        edges = [(1.0 + 3.0 * x * a) * (1.0 + y * b) / 4.0 - (1.0 - y ** 2) / 4.0 for a, b in points[:4]]
        return points, np.stack(edges + 2 * [(1.0 - y ** 2) / 2.0], axis=-1)
    (first, w1), (second, w2) = stretch(xi, eta), stretch(eta, xi)
    strains = ((*ref.family(ref.nodes, first), w1), (*ref.family(ref.nodes, second[:, ::-1]), w2),
               (*ref.family(ref.nodes, grid(two, two)), product(_lagrange(xi, two), _lagrange(eta, two))))
    (first, w1), (second, w2) = slide(xi, eta), slide(eta, xi)
    points = np.concatenate([first, second[:, ::-1]])
    weights = np.stack([np.hstack([w1, 0.0 * w2]), np.hstack([0.0 * w1, w2])], axis=1)
    return _Assumed(strains, np.eye(3), (*ref.family(ref.nodes, points), np.repeat(np.eye(2), 6, axis=0), weights))


def _assumed_tri6() -> _Assumed:
    """The strains along the three edges, e_11, e_22 and that of (-1, 1), e_11 + e_22 - 2 e_12, each linear from its
    values at the two Gauss points of its edge and its mean over those of the line that joins the middles of the two
    others; the transverse shear in {(1, 0), (0, 1)} x {1, xi, eta} + {(xi eta, -xi^2), (eta^2, -xi eta)} from its
    tangential values at the two Gauss points of each edge and its two means over the cell (three points); the bubble 27
    xi eta (1 - xi - eta)."""
    ref = REFERENCES["tri6"]
    low, high = 0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)
    linear = lambda p: np.stack([np.ones(len(p)), p[:, 0], p[:, 1]], axis=1)

    def samples(points):
        points, mean = np.array(points), np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 0.5, 0.5]])
        return (*ref.family(ref.nodes, points), linear(ref.points) @ np.linalg.inv(mean @ linear(points)) @ mean)
    strains = (samples([[low, 0.0], [high, 0.0], [low / 2.0, 0.5], [high / 2.0, 0.5]]),
               samples([[0.0, low], [0.0, high], [0.5, low / 2.0], [0.5, high / 2.0]]),
               samples([[low, high], [high, low], [low / 2.0, high / 2.0], [high / 2.0, low / 2.0]]))

    def space(p):
        x, y, zero, one = p[:, 0], p[:, 1], np.zeros(len(p)), np.ones(len(p))
        return np.stack([np.stack([one, x, y, zero, zero, zero, x * y, y * y], axis=1),
                         np.stack([zero, zero, zero, one, x, y, -x * x, -x * y], axis=1)], axis=1)
    inside = np.array([[1.0, 1.0], [4.0, 1.0], [1.0, 4.0]]) / 6.0
    points = np.vstack([[[low, 0.0], [high, 0.0], [0.0, low], [0.0, high], [low, high], [high, low]], inside, inside])
    directions = np.repeat([[1.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], (2, 2, 2, 3, 3), axis=0)
    means = np.zeros((8, 12))
    means[:6, :6], means[6, 6:9], means[7, 9:] = np.eye(6), 1.0 / 3.0, 1.0 / 3.0
    fields = space(ref.points) @ np.linalg.inv(means @ np.einsum("pi,pik->pk", directions, space(points)))

    (x, y), third = ref.points.T, 1.0 - ref.points.sum(axis=1)
    bubble = (27.0 * x * y * third, 27.0 * np.stack([y * (third - x), x * (third - y)], axis=-1), fields[:, :, 6:])
    return _Assumed(strains, np.array([[1.0, 0, 0], [0, 1.0, 0], [1.0, 1.0, -1.0]]),
                    (*ref.family(ref.nodes, points), directions, fields @ means), bubble)


_ASSUMED = {8: _assumed_quad8(), 6: _assumed_tri6()}


class _Curve(NamedTuple):
    """One curved cell at the points of its rule (`_curve`); ``[m]`` its 6 n dofs, as those of `Operators`, then, for a
    tri6, the two of its bubble (but for ``drilling``), until `_condensed` eliminates them."""
    #: [q, 3, 3], the axes (e1, e2, n) of the surface (`frames`)
    rotation: jax.Array
    #: [q], the area elements of the surface of the nodes
    area: jax.Array
    #: [q, 2, 2], the tangents a_alpha on (e1, e2), and their change with the height, D,alpha
    base: jax.Array
    change: jax.Array
    #: [q, 3, 3, m], the strains (11, 22, 2 x 12) on the tangents at the height z, the factors of 1, z and z^2: assumed,
    #: and those of the displacements
    assumed: jax.Array
    compatible: jax.Array
    #: [q, 2, m], the transverse shear (1, 2) in the axes
    shear: jax.Array
    #: [n, m], at each node the rotation about its director minus that of the surface
    drilling: jax.Array


def _directors(x_e):
    """The directors d_a [n, 3] of one curved cell: at each node the unit normal of its own surface (no average between
    cells), and the tangents [n, 2, 3] there."""
    ref = _STIFFNESS[x_e.shape[0]]
    a = jnp.einsum("pki,kc->pic", ref.shape_gradients(ref.nodes), x_e)
    return _unit(jnp.cross(a[:, 0], a[:, 1])), a


def _dual(a):
    """The vectors a^alpha [..., 2, 3] of the plane of the tangents ``a`` [..., 2, 3], a^alpha . a_beta = delta."""
    return jnp.einsum("...ij,...jc->...ic", _inverse(jnp.einsum("...ic,...jc->...ij", a, a))[1], a)


def _change_of_base(A):
    """The matrices [..., 3, 3] of E = A e A^T on the strains (11, 22, 2 x 12), ``A`` [..., 2, 2]."""
    a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    return jnp.stack([jnp.stack(row, axis=-1) for row in ((a * a, b * b, a * b), (c * c, d * d, c * d),
                                                          (2 * a * c, 2 * b * d, a * d + b * c))], axis=-2)


def _strains(x_e, d, N, dN):
    """The tangents a [p, 2, 3], the fibre D [p, 3], its derivatives [p, 2, 3] and the strains (11, 22, 2 x 12) [p, 3,
    3, 6 n] of the displacements of one curved cell of directors ``d`` at parent points of tables ``N``, ``dN``: with
    g_alpha = a_alpha + z D,alpha and u = sum_k N_k (u_k + z r_k x d_k), g_alpha . u,beta + g_beta . u,alpha over two,
    the factors of 1, z and z^2."""
    a, D, dD = jnp.einsum("pki,kc->pic", dN, x_e), N @ d, jnp.einsum("pki,kc->pic", dN, d)

    def rows(g):                                           # g_alpha . v,beta of v = sum_k N_k v_k, g [p, 2, 1 or n, 3]
        of = lambda i, j: dN[:, :, j, None] * g[:, i]
        return jnp.stack([of(0, 0), of(1, 1), of(0, 1) + of(1, 0)], axis=1)                      # [p, 3, n, 3]
    moves, turns = (lambda g: rows(g[:, :, None])), (lambda g: rows(jnp.cross(d, g[:, :, None])))
    zero = jnp.zeros((len(N), 3, len(d), 3), dtype=a.dtype)           # g . (r x d) = r . (d x g)
    orders = [jnp.concatenate(pair, axis=-1) for pair in ((moves(a), zero), (moves(dD), turns(a)), (zero, turns(dD)))]
    return a, D, dD, jnp.stack(orders, axis=1).reshape(len(N), 3, 3, -1)


def _curve(x_e) -> _Curve:
    """The `_Curve` of one quad8 or tri6 of nodes ``x_e`` [n, 3]."""
    n = x_e.shape[0]
    ref, tables = _STIFFNESS[n], _ASSUMED[n]
    d, nodal = _directors(x_e)
    a, D, dD, compatible = _strains(x_e, d, ref.N, ref.dN)
    R = frames(x_e)
    base, change = (jnp.einsum("qic,qjc->qij", g, R[:, :2]) for g in (a, dD))
    det, inverse = _inverse(base)

    # the strains sampled at the points of each set, as tensors, taken on the tangents of the points of the rule
    sampled = []
    for (N, dN, weights), form in zip(tables.strains, tables.form):
        there, _, _, strains = _strains(x_e, d, N, dN)
        turn = _change_of_base(jnp.einsum("qic,pjc->qpij", a, _dual(there)))
        sampled.append(jnp.einsum("qpt,potm->qom", jnp.einsum("qp,s,qpst->qpt", weights, form, turn), strains))
    assumed = jnp.einsum("st,tqom->qosm", np.linalg.inv(tables.form), jnp.stack(sampled))

    # the transverse shear g_alpha . du/dz + D . u,alpha at z = 0, sampled along its directions
    N, dN, directions, weights = tables.shear
    g = jnp.einsum("pki,kc->pic", dN, x_e)
    along, g = jnp.einsum("pi,pki->pk", directions, dN), jnp.einsum("pi,pic->pc", directions, g)
    gamma = jnp.concatenate([along[:, :, None] * (N @ d)[:, None], N[:, :, None] * jnp.cross(d, g[:, None])], axis=-1)
    gamma = jnp.einsum("qip,pm->qim", weights, gamma.reshape(len(N), -1))
    fibre = jnp.einsum("qjc,qc->qj", R, D)                                  # D in the axes: not exactly the normal
    tilt = jnp.einsum("qj,qji->qi", fibre[:, :2], inverse)
    e = assumed[:, 0]
    gamma = gamma - jnp.stack([2.0 * tilt[:, :1] * e[:, 0] + tilt[:, 1:] * e[:, 2],
                               tilt[:, :1] * e[:, 2] + 2.0 * tilt[:, 1:] * e[:, 1]], axis=1)
    if tables.bubble is not None:                    # the fibre moves by z b (q_1 t_1 + q_2 t_2), t the mean tangents
        b, db, field = tables.bubble
        weights = ref.weights / ref.weights.sum()
        plane = jnp.einsum("q,qic->ic", weights, a)
        gamma = jnp.concatenate([gamma, field @ jnp.einsum("q,qic,jc->ij", weights * b, a, plane)], axis=-1)

        def rows(g):
            g = jnp.einsum("qic,jc->qij", g, plane)
            return jnp.stack([g[:, 0] * db[:, :1], g[:, 1] * db[:, 1:], g[:, 0] * db[:, 1:] + g[:, 1] * db[:, :1]],
                             axis=1)
        bending = jnp.stack([jnp.zeros((*db.shape[:1], 3, 2)), rows(a), rows(dD)], axis=1)
        assumed, compatible = (jnp.concatenate([e, bending], axis=-1) for e in (assumed, compatible))
    shear = jnp.einsum("qij,qjm->qim", inverse, gamma) / fibre[:, 2, None, None]

    # r . d - d . curl u / 2 at the nodes
    gradient = jnp.einsum("pic,pki->pkc", _dual(nodal), ref.shape_gradients(ref.nodes))
    drilling = jnp.concatenate([-jnp.cross(d[:, None], gradient) / 2.0, jnp.eye(n, dtype=a.dtype)[:, :, None]
                                * d[:, None]], axis=-1).reshape(n, -1)
    return _Curve(R, ref.weights * det, base, change, assumed, compatible, shear, drilling)


def _condensed(cell: _Curve, C, G, thickness) -> _Curve:
    """The cell on its 6 n dofs: the two of the bubble of a tri6 replaced by the values that minimize its energy, the
    shear and the bending of the surface of the nodes (the static condensation; a quad8 has none). The matrices and the
    stresses come from the same operators."""
    m = cell.drilling.shape[-1]
    if cell.shear.shape[-1] == m:
        return cell
    curvature = jnp.einsum("qst,qtm->qsm", _change_of_base(_inverse(cell.base)[1]), cell.assumed[:, 1])
    K = sum(jnp.einsum("q,qia,ij,qjb->ab", cell.area, B[..., m:], S, B, optimize="optimal") for B, S in
            ((cell.shear, SHEAR_FACTOR * thickness * G), (curvature, thickness ** 3 / 12.0 * C)))
    values = -_inverse(K[:, m:])[1] @ K[:, :m]
    return cell._replace(**{name: getattr(cell, name)[..., :m] + getattr(cell, name)[..., m:] @ values
                            for name in ("assumed", "compatible", "shear")})


def _layer(cell: _Curve, z):
    """``(B, dA, F)`` of one curved cell at the height ``z`` (a scalar) along its fibres: the operator [q, 3, m] of the
    in-plane strain (11, 22, 12) in the axes of the surface, the area elements [q] there, and the stretch F [q, 2, 2] of
    the tangents, dx(z) = dx F. The mean of B over the layer is that of the strains of the displacements: a constant
    stress is then in equilibrium, whatever the shape of the cell (the patch test)."""
    stretched = cell.base + z * cell.change
    det, inverse = _inverse(stretched)
    reference, back = _inverse(cell.base)
    turn = _change_of_base(inverse)
    powers = jnp.stack([jnp.ones_like(z), z, z * z])
    assumed, compatible = (jnp.einsum("o,qst,qotm->qsm", powers, turn, e) for e in (cell.assumed, cell.compatible))
    dA = cell.area * det / reference
    e1, e2 = cell.rotation[:, 0], cell.rotation[:, 1]
    outer = lambda a, b: jnp.einsum("qi,qj->qij", a, b)
    tensors = jnp.stack([outer(e1, e1), outer(e2, e2), (outer(e1, e2) + outer(e2, e1)) / 2.0], axis=1)
    mean = jnp.einsum("q,qsij,qsm->ijm", dA / jnp.sum(dA), tensors, compatible - assumed)
    B = assumed + jnp.einsum("s,qsij,ijm->qsm", np.array([1.0, 1.0, 2.0]), tensors, mean)
    return B, dA, jnp.einsum("qij,qjk->qik", back, stretched)


#: The heights z / t and the weights of the two Gauss points through the thickness of a curved cell.
_HEIGHTS = (-0.5 / np.sqrt(3.0), 0.5 / np.sqrt(3.0))


# ------------------------------------------------------------------------------------------ section
def tangents(*parameters, density=isotropic_elastic):
    """Return the section tangents of a law for a shell.

    Parameters
    ----------
    *parameters : float
        The parameters of the law, in its order (``E, nu`` for the default).
    density : callable, default `materials.isotropic_elastic`
        The law: its strain energy per volume, ``density(eps, *parameters)``.

    Returns
    -------
    tuple of array
        ``(C, G)``: the plane-stress tangent [3, 3] and the transverse shear tangent [2, 2].

    Notes
    -----
    ``(C, G)`` of the law ``density`` (its ``parameters``: ``E, nu`` for the default) at zero strain, in its axes:
    the plane-stress tangent C [3, 3] on (eps_11, eps_22, gamma_12) and the transverse shear tangent G [2, 2] on
    (gamma_13, gamma_23), from `materials.plane_stress` and `solid.material_tangent` (one definition of each law).
    """
    full = material_tangent(jnp.zeros((3, 3)), *parameters, density=plane_stress(density))
    i, j = np.array([0, 1, 0]), np.array([0, 1, 1])
    C = full[i[:, None], j[:, None], i[None, :], j[None, :]]
    return C, full[jnp.array([0, 1])[:, None], 2, jnp.array([0, 1])[None, :], 2]


def shear_factor(n_nodes: int, thickness, area):
    """Return the transverse shear factor of a cell.

    Parameters
    ----------
    n_nodes : int
        The number of nodes of the cell.
    thickness : float
        Thickness of the shell (length).
    area : float
        Area of the cell.

    Returns
    -------
    float
        k of Q = k t G gamma.

    Notes
    -----
    The factor k of Q = k t G gamma: 5/6, but for a tri3 (``n_nodes`` 3) relaxed (Krysl 2022), 5/6 t^2 / (t^2 +
    alpha h^2), h^2 = 2 ``area`` and alpha = (5/6) / 3: it tends to 5/6 as the mesh is refined, and bounds the shear
    stiffness of a triangle large before its thickness.
    """
    if n_nodes != 3:
        return SHEAR_FACTOR * jnp.ones_like(thickness)
    return SHEAR_FACTOR * thickness ** 2 / (thickness ** 2 + _RELAXATION * 2.0 * area)


def _section(x_e, ops: Operators, C, G, thickness):
    """The section stiffnesses (t C, t^3 / 12 C, k t G) of one flat cell."""
    k = shear_factor(x_e.shape[0], thickness, jnp.sum(ops.area))
    return thickness * C, thickness ** 3 / 12.0 * C, k * thickness * G


# ------------------------------------------------------------------------------------------ matrices
def stiffness_matrix(x_e, C, G, thickness, drilling=DRILLING):
    """Return the stiffness matrix of one shell cell in the global axes.

    Parameters
    ----------
    x_e : array [n, 3]
        The coordinates of the nodes of the cell.
    C : array [3, 3]
        Plane-stress tangent on (eps_11, eps_22, gamma_12), from `tangents`.
    G : array [2, 2]
        Transverse shear tangent on (gamma_13, gamma_23), from `tangents`.
    thickness : float
        Thickness of the shell (length).
    drilling : float, default 0.01
        Factor of the stiffness that holds the rotation about the normal.

    Returns
    -------
    array [6 n, 6 n]
        Symmetric; three translations and three rotations per node.

    Notes
    -----
    See ``docs/guide/elements.md#shellstiffness_matrix``.
    """
    quadratic = lambda B, S, dA: jnp.einsum("q,qia,ij,qjb->ab", dA, B, S, B, optimize="optimal")
    if x_e.shape[0] in _ASSUMED:
        cell = _condensed(_curve(x_e), C, G, thickness)
        in_plane = 0.0
        for height in _HEIGHTS:
            B, dA, _ = _layer(cell, height * thickness)
            in_plane = in_plane + quadratic(B, C, thickness / 2.0 * dA)
        K = in_plane + quadratic(cell.shear, SHEAR_FACTOR * thickness * G, cell.area)
        ops = cell
    else:
        ops = operators(x_e)
        A, D, As = _section(x_e, ops, C, G, thickness)
        K = (quadratic(ops.membrane, A, ops.area) + quadratic(ops.bending, D, ops.area)
             + quadratic(ops.shear, As, ops.area))
    penalty = drilling * thickness * (G[0, 0] + G[1, 1]) / 2.0 * jnp.sum(ops.area) / x_e.shape[0]
    return K + penalty * ops.drilling.T @ ops.drilling


def _areas(x_e):
    """The tables of the loads per unit area of one cell and its area elements [q] at their points."""
    ref = _LOADS[x_e.shape[0]]
    if ref.name in CURVED:
        a = jnp.einsum("qki,kc->qic", ref.dN, x_e)
        S = jnp.cross(a[:, 0], a[:, 1])
        return ref, ref.weights * _root(jnp.sum(S * S, axis=-1))
    return ref, ref.weights * _gradients(ref.dN, frame(x_e)[1])[1]


def nodal_areas(x_e):
    """Return the share of each node of a uniform load per area on a shell cell.

    Parameters
    ----------
    x_e : array [n, 3]
        The coordinates of the nodes of the cell.

    Returns
    -------
    array [n]
        Their sum is the area of the cell.

    Notes
    -----
    ``int N_a dA`` [n] of one cell of nodes ``x_e`` [n, 3] (a flat one projected on its mean plane): the share of
    each node of a load per unit area (the weight rho t g) and, but for a curved cell, of the lumped mass; their sum is
    the area. Negative at the corners of a quad8 (-A / 12 on a flat square), zero at those of a flat tri6.
    """
    ref, dA = _areas(x_e)
    return jnp.einsum("qa,q->a", ref.N, dA)


def mass_matrix(x_e, rho, thickness, drilling=DRILLING, lumped: bool = False):
    """Return the mass matrix of one shell cell in the global axes.

    Parameters
    ----------
    x_e : array [n, 3]
        The coordinates of the nodes of the cell.
    rho : float
        Density (mass per volume).
    thickness : float
        Thickness of the shell (length).
    drilling : float, default 0.01
        The share of the rotary inertia about the normal.
    lumped : bool, default False
        Return the diagonal mass.

    Returns
    -------
    array [6 n, 6 n]
        The consistent mass; with ``lumped``, its diagonal [6 n].

    Notes
    -----
    See ``docs/guide/elements.md#shellmass_matrix``.
    """
    d = jnp.clip(drilling, *_TURNING)
    ref, dA = _areas(x_e)
    if ref.name in CURVED:
        directors = _directors(x_e)[0]
        inertia = rho * thickness ** 3 / 12.0
        if lumped:
            squares = jnp.einsum("qa,q->a", ref.N ** 2, dA)
            shares = jnp.sum(dA) / jnp.sum(squares) * squares
            turning = inertia * (1.0 - (1.0 - d) * directors ** 2)
            return (shares[:, None] * jnp.concatenate([jnp.full_like(turning, rho * thickness), turning],
                                                      axis=1)).reshape(-1)
        outer = jnp.einsum("ai,bj->abij", directors, directors)
        turning = inertia * (jnp.einsum("abii,jk->abjk", outer, jnp.eye(3)) - jnp.swapaxes(outer, 2, 3) + d * outer)
        density = jnp.zeros((*turning.shape[:2], 6, 6)).at[..., :3, :3].set(rho * thickness * jnp.eye(3))
        shares = jnp.einsum("qa,qb,q->ab", ref.N, ref.N, dA)
        return jnp.einsum("ab,abij->aibj", shares, density.at[..., 3:, 3:].set(turning)).reshape(2 * (6 * ref.n_nodes,))
    R = frame(x_e)[0]
    turning = rho * thickness ** 3 / 12.0 * (jnp.eye(3) - (1.0 - d) * jnp.outer(R[2], R[2]))
    if lumped:
        density = jnp.concatenate([jnp.full(3, rho * thickness), jnp.diag(turning)])
        return (nodal_areas(x_e)[:, None] * density).reshape(-1)
    density = jax.scipy.linalg.block_diag(rho * thickness * jnp.eye(3), turning)
    return jnp.kron(jnp.einsum("qa,qb,q->ab", ref.N, ref.N, dA), density)


# ------------------------------------------------------------------------------------------ results
def resultants(x_e, u_e, C, G, thickness):
    """Return the section forces of one shell cell at its points.

    Parameters
    ----------
    x_e : array [n, 3]
        The coordinates of the nodes of the cell.
    u_e : array [6 n]
        The displacements and rotations of the nodes, node by node.
    C : array [3, 3]
        Plane-stress tangent on (eps_11, eps_22, gamma_12), from `tangents`.
    G : array [2, 2]
        Transverse shear tangent on (gamma_13, gamma_23), from `tangents`.
    thickness : float
        Thickness of the shell (length).

    Returns
    -------
    array [n_points, 8]
        (N11, N22, N12, M11, M22, M12, Q1, Q2) per unit length, in the axes of the cell.

    Notes
    -----
    See ``docs/guide/elements.md#shellresultants``.
    """
    if x_e.shape[0] in _ASSUMED:
        cell = _condensed(_curve(x_e), C, G, thickness)
        N = M = 0.0
        for height in _HEIGHTS:
            B, _, F = _layer(cell, height * thickness)
            s = (B @ u_e) @ C
            s = jnp.stack([jnp.stack([s[:, 0], s[:, 2]], axis=-1), jnp.stack([s[:, 2], s[:, 1]], axis=-1)], axis=-2)
            det, back = _inverse(F)
            s = thickness / 2.0 * det[:, None, None] * jnp.einsum("qik,qkj->qij", s, back)
            s = jnp.stack([s[:, 0, 0], s[:, 1, 1], (s[:, 0, 1] + s[:, 1, 0]) / 2.0], axis=-1)
            N, M = N + s, M + height * thickness * s
        return jnp.concatenate([N, M, SHEAR_FACTOR * thickness * (cell.shear @ u_e) @ G], axis=-1)
    ops = operators(x_e)
    A, D, As = _section(x_e, ops, C, G, thickness)
    return jnp.concatenate([(ops.membrane @ u_e) @ A, (ops.bending @ u_e) @ D, (ops.shear @ u_e) @ As], axis=-1)


def strain_and_stress(x_e, u_e, *parameters, thickness, density=isotropic_elastic):
    """Return the strain and the stress of one shell cell, in three layers.

    Parameters
    ----------
    x_e : array [n, 3]
        The coordinates of the nodes of the cell.
    u_e : array [6 n]
        The displacements and rotations of the nodes, node by node.
    *parameters : float
        The parameters of the law, in its order (``E, nu`` for the default).
    thickness : float
        Thickness of the shell (length).
    density : callable, default `materials.isotropic_elastic`
        The law: its strain energy per volume, ``density(eps, *parameters)``.

    Returns
    -------
    tuple of array
        Strain and stress, [n_points, 3, 3, 3] each: the layers bottom, middle and top, then the tensor in the global
        axes.

    Notes
    -----
    See ``docs/guide/elements.md#shellstrain_and_stress``.
    """
    z = jnp.asarray(LAYERS)
    if x_e.shape[0] in _ASSUMED:
        ops, k = _condensed(_curve(x_e), *tangents(*parameters, density=density), thickness), SHEAR_FACTOR
        in_plane = jnp.stack([_layer(ops, height * thickness)[0] @ u_e for height in LAYERS], axis=1)
    else:
        ops = operators(x_e)
        k = shear_factor(x_e.shape[0], thickness, jnp.sum(ops.area))
        in_plane = (ops.membrane @ u_e)[:, None, :] + (z * thickness)[:, None] * (ops.bending @ u_e)[:, None, :]
    gamma = k * 1.5 * (1.0 - (2.0 * z) ** 2)[:, None] * (ops.shear @ u_e)[:, None, :]           # [q, 3, 2]

    def tensor(e, g):
        eps = jnp.array([[e[0], e[2] / 2.0, g[0] / 2.0], [e[2] / 2.0, e[1], g[1] / 2.0], [g[0] / 2.0, g[1] / 2.0, 0.0]])
        eps = _plane_stress_strain(density, eps, *parameters)
        stress = jax.grad(lambda H: density(0.5 * (H + H.T), *parameters))(eps)
        return eps, stress
    strain, stress = jax.vmap(jax.vmap(tensor))(in_plane, gamma)
    axes = "qki,qlkm,qmj->qlij" if x_e.shape[0] in _ASSUMED else "ki,qlkm,mj->qlij"
    to_global = lambda t: jnp.einsum(axes, ops.rotation, t, ops.rotation)
    return to_global(strain), to_global(stress)
