"""Structured box meshes (hex8, tet4 or both; `box`, and `graded_box` refined toward a corner), sectors of a
thick tube (`tube`, linear or quadratic with its middle nodes on the arcs), a whole annulus (`ring`, a brake disc)
and rectangles (quad4, tri3 or both) for the tests, notebooks and benchmarks; ``mesh.with_degree(2)``
(`dyna_jax.model.Mesh.with_degree`) makes them quadratic. `line_load`: a uniform force along the edges of quadratic
cells.

Not part of the library, which has no mesher: real meshes come from files. Import with
``sys.path`` pointing at this folder (tests/conftest.py, bench/*.py do it).
"""
from __future__ import annotations

import numpy as np

from dyna_jax.model import Mesh

#: Split of a quad4 into 2 tri3 along its diagonal 0-2, both counter-clockwise.
QUAD_TO_TRIS = np.array([[0, 1, 2], [0, 2, 3]])
#: Kuhn split of a hex8 into 6 tet4 around its diagonal 0-6. All 6 have a positive volume, and the
#: split is conforming between neighbouring cells of a structured grid (same diagonal everywhere).
HEX_TO_TETS = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]])


def box(nx: int, ny: int, nz: int, lx: float = 1.0, ly: float = 1.0, lz: float = 1.0,
        origin=(0.0, 0.0, 0.0), cell_type: str = "hex8", tet_from_x=None) -> Mesh:
    """Structured mesh of the box ``origin + [0, lx] x [0, ly] x [0, lz]``.

    ``cell_type``: ``"hex8"``, or ``"tet4"`` (each hex split into 6 tetrahedra). With ``tet_from_x``,
    the hexes whose centre lies beyond that x are split, the others kept: a mixed hex8 + tet4 mesh.
    At the interface a hex face meets two triangles, so displacements are continuous for linear
    fields only (enough for patch tests).

    Node ``(i, j, k)`` of the grid has index ``i + (nx + 1) * (j + (ny + 1) * k)``. Cells follow
    the hex8 node order (bottom face counter-clockwise, then the top face).

    Node sets: ``"x0"``, ``"x1"``, ``"y0"``, ``"y1"``, ``"z0"``, ``"z1"`` for the six faces.
    """
    if min(nx, ny, nz) < 1:
        raise ValueError(f"need at least one cell per direction, got {(nx, ny, nz)}")
    if min(lx, ly, lz) <= 0.0:
        raise ValueError(f"box lengths must be positive, got {(lx, ly, lz)}")
    axes = [origin[d] + np.linspace(0.0, length, n + 1) for d, (length, n) in enumerate(((lx, nx), (ly, ny), (lz, nz)))]
    return _grid(axes, cell_type, tet_from_x)


def graded_box(lx: float, ly: float, lz: float, size: float, *, fine: float = 0.0, growth: float = 1.2,
               cell_type: str = "hex8") -> Mesh:
    """Structured mesh of the box ``[0, lx] x [0, ly] x [-lz, 0]``, refined toward its top corner at the
    origin: the quarter of a half-space under a contact at the origin (symmetry planes x = 0 and y = 0).

    Along each axis the cells are ``size`` long over a length ``fine`` from the origin, then each is
    ``growth`` times longer than the previous one (`graded`): a box of n x n x n cells with n about
    fine / size + log(length / fine) / log(growth). Away from the corner the cells are long along the
    surface and thin across it (a tensor grid). ``cell_type`` as for `box`; the node numbering and the node
    sets are those of `box`: ``"z1"`` is the top face z = 0, ``"z0"`` the bottom.
    """
    if min(lx, ly, lz) <= 0.0:
        raise ValueError(f"box lengths must be positive, got {(lx, ly, lz)}")
    depth = graded(lz, size, fine, growth)
    return _grid([graded(lx, size, fine, growth), graded(ly, size, fine, growth), -depth[::-1]], cell_type, None)


def tube(nr: int, nt: int, nz: int, inner: float, outer: float, length: float, angle: float = np.pi / 2,
         cell_type: str = "hex8", degree: int = 1) -> Mesh:
    """Structured mesh of the sector of a thick tube ``inner <= r <= outer``, ``0 <= theta <= angle``,
    ``0 <= z <= length`` (r, theta the polar coordinates of (x, y)): the image of the `box` of (r, theta, z) by
    the polar map, ``nr x nt x nz`` cells. ``cell_type`` as for `box`; ``degree`` 2 makes the box quadratic
    before the map (`Mesh.with_degree`), so that its middle nodes lie on the arcs and the cylinders (the mean of
    the polar coordinates of their corners). The polar map keeps the orientation of the cells (its Jacobian is
    r > 0). A whole turn is refused: its seam would be two rows of nodes, never merged.

    Node sets: ``"inner"`` and ``"outer"`` (the cylinders), ``"start"`` (theta = 0, the plane y = 0) and ``"end"``
    (theta = angle; the plane x = 0 for a quarter), ``"z0"`` and ``"z1"``.
    """
    if not 0.0 < inner < outer or not 0.0 < angle < 2.0 * np.pi:
        raise ValueError(f"need 0 < inner < outer and 0 < angle < 2 pi, got inner={inner!r}, outer={outer!r}, "
                         f"angle={angle!r}")
    polar = box(nr, nt, nz, outer - inner, angle, length, origin=(inner, 0.0, 0.0), cell_type=cell_type)
    polar = polar.with_degree(degree)
    r, theta, z = polar.nodes.T
    names = {"x0": "inner", "x1": "outer", "y0": "start", "y1": "end", "z0": "z0", "z1": "z1"}
    sets = {names[key]: value for key, value in polar.node_sets.items()}
    return Mesh(np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1), polar.cells, sets)


def ring(nr: int, nt: int, nz: int, inner: float, outer: float, thickness: float) -> Mesh:
    """Structured hex8 mesh of a whole annulus ``inner <= r <= outer``, ``0 <= z <= thickness`` (a disc with a hole: a
    brake disc), ``nr x nt x nz`` cells: the box of (r, theta, z) of `tube` over the whole turn, its nodes at theta = 2
    pi merged with those at theta = 0, so that the seam is one row of nodes ((nr + 1) nt (nz + 1) nodes). Node
    ``(i, j, k)`` (radius, angle, height) has index ``i + (nr + 1) * (j + nt * k)``, at the angle 2 pi j / nt.

    Node sets: ``"inner"`` and ``"outer"`` (the cylinders), ``"z0"`` and ``"z1"`` (the faces)."""
    if not 0.0 < inner < outer or thickness <= 0.0 or nt < 3 or min(nr, nz) < 1:
        raise ValueError(f"need 0 < inner < outer, thickness > 0, nt >= 3 and nr, nz >= 1, got inner={inner!r}, "
                         f"outer={outer!r}, thickness={thickness!r}, nt={nt!r}, nr={nr!r}, nz={nz!r}")
    polar = box(nr, nt, nz, outer - inner, 2.0 * np.pi, thickness, origin=(inner, 0.0, 0.0))
    ni, nj = nr + 1, nt + 1
    old = np.arange(polar.n_nodes)
    i, j, k = old % ni, (old // ni) % nj, old // (ni * nj)
    new = i + ni * ((j % nt) + nt * k)                         # theta = 2 pi on theta = 0
    r, theta, z = polar.nodes.T
    nodes = np.empty((ni * nt * (nz + 1), 3))
    first = j < nt
    nodes[new[first]] = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)[first]
    sets = {"inner": i == 0, "outer": i == nr, "z0": k == 0, "z1": k == nz}
    return Mesh(nodes, {"hex8": new[polar.cells["hex8"]]}, {name: np.unique(new[on]) for name, on in sets.items()})


def graded(length: float, size: float, fine: float = 0.0, growth: float = 1.2) -> np.ndarray:
    """The node coordinates from 0 to ``length`` of cells ``size`` long up to ``fine``, then each ``growth``
    (1 to 2) times longer than the previous one; the last cell takes what remains: between 1 / (2 growth) and
    3 / 2 times its planned length (the loop stops when what remains is at most 3 / 2 of the next step, which
    the previous step left above half of itself)."""
    if not 0.0 < size <= length or fine < 0.0 or not 1.0 <= growth <= 2.0:
        raise ValueError(f"need 0 < size <= length, fine >= 0 and growth in [1, 2], got size={size!r}, "
                         f"length={length!r}, fine={fine!r}, growth={growth!r}")
    points, step = [0.0], size
    while length - points[-1] > 1.5 * step:
        points.append(points[-1] + step)
        if points[-1] >= fine - 1e-9 * size:
            step *= growth
    return np.array(points + [length])


def _grid(axes, cell_type: str, tet_from_x) -> Mesh:
    """The structured mesh of the node coordinates ``axes`` (three increasing arrays) of `box`."""
    nx, ny, nz = (a.size - 1 for a in axes)
    grid = np.meshgrid(*axes, indexing="ij")                      # each [nx+1, ny+1, nz+1]
    nodes = np.stack([g.ravel(order="F") for g in grid], axis=1)  # Fortran order: i varies fastest

    def node_id(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    i, j, k = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))
    cells = np.stack([node_id(i, j, k), node_id(i + 1, j, k), node_id(i + 1, j + 1, k), node_id(i, j + 1, k),
                      node_id(i, j, k + 1), node_id(i + 1, j, k + 1), node_id(i + 1, j + 1, k + 1),
                      node_id(i, j + 1, k + 1)], axis=1)

    gi, gj, gk = (a.ravel(order="F") for a in np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1),
                                                          indexing="ij"))
    sets = {"x0": np.flatnonzero(gi == 0), "x1": np.flatnonzero(gi == nx),
            "y0": np.flatnonzero(gj == 0), "y1": np.flatnonzero(gj == ny),
            "z0": np.flatnonzero(gk == 0), "z1": np.flatnonzero(gk == nz)}
    if cell_type == "tet4":
        tet_from_x = -np.inf
    elif cell_type != "hex8":
        raise ValueError(f"cell_type must be 'hex8' or 'tet4', got {cell_type!r}")
    if tet_from_x is None:
        return Mesh(nodes, {"hex8": cells}, sets)
    split = nodes[cells][:, :, 0].mean(axis=1) > tet_from_x
    blocks = {"hex8": cells[~split]} if (~split).any() else {}
    if split.any():
        blocks["tet4"] = cells[split][:, HEX_TO_TETS].reshape(-1, 4)
    return Mesh(nodes, blocks, sets)


def rectangle(nx: int, ny: int, lx: float = 1.0, ly: float = 1.0, origin=(0.0, 0.0), cell_type: str = "quad4",
              tri_from_x=None) -> Mesh:
    """Structured planar mesh of the rectangle ``origin + [0, lx] x [0, ly]`` in z = 0 (x is the radius r
    of an axisymmetric model, y its axis).

    ``cell_type``: ``"quad4"``, or ``"tri3"`` (each quad split into 2 triangles along the same diagonal).
    With ``tri_from_x``, the quads whose centre lies beyond that x are split, the others kept: a mixed
    quad4 + tri3 mesh, conforming (a quad edge is a triangle edge).

    Node ``(i, j)`` has index ``i + (nx + 1) * j``; cells are counter-clockwise. Node sets: ``"x0"``,
    ``"x1"``, ``"y0"``, ``"y1"`` for the four edges.
    """
    if min(nx, ny) < 1:
        raise ValueError(f"need at least one cell per direction, got {(nx, ny)}")
    if min(lx, ly) <= 0.0:
        raise ValueError(f"rectangle lengths must be positive, got {(lx, ly)}")
    gx, gy = np.meshgrid(origin[0] + np.linspace(0.0, lx, nx + 1), origin[1] + np.linspace(0.0, ly, ny + 1),
                         indexing="ij")
    nodes = np.stack([gx.ravel(order="F"), gy.ravel(order="F")], axis=1)    # i varies fastest
    i, j = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))
    node_id = lambda i, j: i + (nx + 1) * j
    cells = np.stack([node_id(i, j), node_id(i + 1, j), node_id(i + 1, j + 1), node_id(i, j + 1)], axis=1)
    gi, gj = np.arange(nodes.shape[0]) % (nx + 1), np.arange(nodes.shape[0]) // (nx + 1)
    sets = {"x0": np.flatnonzero(gi == 0), "x1": np.flatnonzero(gi == nx),
            "y0": np.flatnonzero(gj == 0), "y1": np.flatnonzero(gj == ny)}
    if cell_type == "tri3":
        if tri_from_x is not None:
            raise ValueError("tri_from_x makes a mixed mesh from quad4 cells: give cell_type='quad4'")
        tri_from_x = -np.inf
    elif cell_type != "quad4":
        raise ValueError(f"cell_type must be 'quad4' or 'tri3', got {cell_type!r}")
    if tri_from_x is None:
        return Mesh(nodes, {"quad4": cells}, sets)
    split = nodes[cells][:, :, 0].mean(axis=1) > tri_from_x
    blocks = {"quad4": cells[~split]} if (~split).any() else {}
    if split.any():
        blocks["tri3"] = cells[split][:, QUAD_TO_TRIS].reshape(-1, 3)
    return Mesh(nodes, blocks, sets)


def line_load(mesh: Mesh, nodes) -> np.ndarray:
    """The shares [n_nodes] of a unit force spread uniformly along the straight edges of the quad8 or tri6 of ``mesh``
    (one cell type) whose three nodes are among ``nodes``: 1/6, 2/3, 1/6 of each, by its length."""
    (kind, cells), = mesh.cells.items()
    k = {"quad8": 4, "tri6": 3}[kind]
    edges = np.stack([cells[:, :k], np.roll(cells[:, :k], -1, axis=1), cells[:, k:]], axis=-1).reshape(-1, 3)
    edges = edges[np.isin(edges, nodes).all(axis=1)]
    length = np.linalg.norm(mesh.nodes[edges[:, 1]] - mesh.nodes[edges[:, 0]], axis=1)
    shares = length[:, None] / length.sum() * np.array([1.0, 1.0, 4.0]) / 6.0
    return np.bincount(edges.ravel(), shares.ravel(), mesh.n_nodes)
