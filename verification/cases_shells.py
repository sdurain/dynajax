"""The cases of the shells: the plates FV12, FV13, FV16 and LE6 and the hemisphere LE3 of NAFEMS in quad4 and tri3
cells (task T04.4, decision ``docs/decisions/2026-12-13-linear-shells.md``); LE3 again, the cylindrical patch LE2, the
Z-section LE5 and the rhombic plate FV15 in quad8 and tri6 (task T04.5, decision
``docs/decisions/2026-12-13-quadratic-shells.md``).

Only the published reference values are quoted, with their source (`verification.registry.SOURCES`); the geometries are
described by their data, the meshes are ours. SI units. The curved problems of MacNeal and Harder (the roof of
Scordelis-Lo, the pinched cylinder and hemisphere, the twisted beam) are in ``tests/test_shells.py`` and
``tests/test_quadratic_shells.py``.

Device: as `verification.cases_nafems`.
"""
from __future__ import annotations

import numpy as np

import dyna_jax as dj
from verification.cases_nafems import STEEL, _modes, _unique
from verification.registry import Case, Level, Reference

from box import line_load, rectangle                     # meshes/, put on the path by `verification.cases_nafems`

CLAMP = dict(x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
#: The linear cells of which the quadratic ones have the corners.
_CORNERS = {"quad8": "quad4", "tri6": "tri3"}


def _curved(mesh, at):
    """The mesh of quad8 or tri6 of a mesh of plane linear cells, its nodes, the middle ones too, at ``at(x, y)``."""
    mesh = mesh.with_degree(2)
    return dj.model.Mesh(np.stack(np.broadcast_arrays(*at(*mesh.nodes[:, :2].T)), axis=1), mesh.cells, mesh.node_sets)


# ---------------------------------------------------------------------------------------------------- FV12, 13, 16
FV12_REF = (1.622, 2.360, 2.922, 4.233, 4.233, 7.416)
FV13_REF = (2.377, 5.942, 5.942, 9.507, 11.884, 11.884)
FV15_REF = (7.938, 12.835, 17.941, 19.133, 24.009, 27.922)
FV16_REF = (0.421, 1.029, 2.582, 3.306, 3.753, 6.555)


def _plate(level, hold):
    """A square plate of 10 x 10 x 0.05 m, ``n`` x ``n`` cells, its displacements in its plane and its normal rotations
    held but for the clamped one; ``hold(setup)`` declares its supports."""
    p = level.params
    setup = dj.model.Setup(rectangle(p["n"], p["n"], 10.0, 10.0, cell_type=p["cell"]))
    setup.material("steel", **STEEL)
    setup.elements("plate", formulation="shell", thickness=0.05)
    hold(setup)
    return setup.build()


def _in_plane(setup):
    setup.displacement("plane", nodes=np.arange(setup.mesh.n_nodes), x=0.0, y=0.0, rz=0.0)


def _fv12(level):
    f = _modes(_plate(level, _in_plane), 9)
    return {"rigid": float(f[2])} | {f"f{i + 4}": float(f[i + 3]) for i in range(6)}


def _fv13(level):
    def hold(setup):
        _in_plane(setup)
        for edge, tangent in (("x0", "rx"), ("x1", "rx"), ("y0", "ry"), ("y1", "ry")):
            setup.displacement(f"support_{edge}", nodes=edge, z=0.0, **{tangent: 0.0})
    f = _modes(_plate(level, hold), 6)
    return {f"f{i + 1}": float(f[i]) for i in range(6)}


def _fv16(level):
    f = _modes(_plate(level, lambda setup: setup.displacement("clamp", nodes="x0", **CLAMP)), 6)
    return {f"f{i + 1}": float(f[i]) for i in range(6)}


# ---------------------------------------------------------------------------------------------------- LE3 and LE6
def _octant(n: int, cell: str):
    """The eighth of a sphere of radius 10: three patches of ``n`` x ``n`` cells, one at each corner of the triangle of
    the axes, the points of their planes pushed on the sphere; the normals outwards."""
    corners = np.eye(3)
    s, t = (a.ravel() for a in np.meshgrid(*2 * [np.linspace(0.0, 1.0, n + 1)], indexing="ij"))
    i, j = (a.ravel() for a in np.meshgrid(*2 * [np.arange(n)], indexing="ij"))
    first = i * (n + 1) + j
    points, cells = [], []
    for k in range(3):
        a, b, c = corners[k], corners[(k + 1) % 3], corners[(k + 2) % 3]
        square = [a, (a + b) / 2, (a + b + c) / 3, (a + c) / 2]
        weights = [(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t]
        points.append(sum(w[:, None] * x for w, x in zip(weights, square)))
        cells.append(k * (n + 1) ** 2 + np.stack([first, first + n + 1, first + n + 2, first + 1], axis=1))
    points = np.concatenate(points)
    nodes, index = np.unique(np.round(points, 12), axis=0, return_inverse=True)
    quads = index.reshape(-1)[np.concatenate(cells)]
    linear = _CORNERS.get(cell, cell)
    if linear == "tri3":
        quads = np.stack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=1).reshape(-1, 3)
    mesh = dj.model.Mesh(nodes, {linear: quads})
    if cell in _CORNERS:
        mesh = mesh.with_degree(2)
    return dj.model.Mesh(10.0 * mesh.nodes / np.linalg.norm(mesh.nodes, axis=1, keepdims=True), mesh.cells)


def _le3(level):
    mesh = _octant(level.params["n"], level.params["cell"])
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=68.25e9, nu=0.3)
    setup.elements("sphere", formulation="shell", thickness=0.04)
    setup.displacement("symmetry_y", nodes=mesh.nodes_where(lambda x, y, z: abs(y) < 1e-9), y=0.0, rx=0.0, rz=0.0)
    setup.displacement("symmetry_x", nodes=mesh.nodes_where(lambda x, y, z: abs(x) < 1e-9), x=0.0, ry=0.0, rz=0.0)
    a, c, e = (_unique(mesh, "LE3", lambda x, y, z, k=k: (x, y, z)[k] > 10.0 - 1e-9) for k in range(3))
    setup.displacement("pole", nodes=[e], z=0.0)
    setup.force("out", nodes=[a], x=2000.0)
    setup.force("in", nodes=[c], y=-2000.0)
    return {"u_x_A": float(dj.analysis.static_analysis(setup.build()).displacement[a, 0])}


def _le6(level):
    p = level.params
    square = rectangle(p["n"], p["n"], 1.0, 1.0, cell_type=p["cell"])
    x, y = square.nodes[:, 0], square.nodes[:, 1]
    nodes = np.stack([x + y * np.cos(np.pi / 6), y * np.sin(np.pi / 6), 0.0 * x], axis=1)
    mesh = dj.model.Mesh(nodes, square.cells, square.node_sets)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3)
    setup.elements("plate", formulation="shell", thickness=0.01)
    setup.displacement("edges", nodes=["x0", "x1", "y0", "y1"], z=0.0)
    setup.displacement("plane", nodes=np.arange(mesh.n_nodes), x=0.0, y=0.0, rz=0.0)
    setup.pressure("push", facets=np.stack([np.arange(mesh.n_cells), np.full(mesh.n_cells, -1)], axis=1), p=700.0)
    structure = setup.build()
    state = structure.stress_state(dj.analysis.static_analysis(structure).displacement)
    centre = nodes.mean(axis=0)
    around = np.argsort(np.linalg.norm(nodes[mesh.cells[p["cell"]]].mean(axis=1) - centre, axis=1))
    near = around[:4 if p["cell"] == "quad4" else 6]                          # the cells of the node at the centre
    bottom = np.asarray(state.point_stress[0])[near, :, 0].mean(axis=(0, 1))
    return {"sigma_1_E": float(np.linalg.eigvalsh(bottom)[-1])}


# ---------------------------------------------------------------------------------------------------- LE2, LE5 and FV15
def _le2(level):
    """A patch of cylinder (R = 1 m, 30 degrees, 0.5 m long, t = 0.01 m), n x n cells, its inner corners moved; clamped
    along a straight edge, its two arcs in planes of symmetry. A line moment of 1 kN m/m on the other straight edge,
    then a pressure of 0.6 MPa inside and the tension of 60 MPa that balances it there: sigma_tt of the outer layer, the
    mean over the points of the cells (within 6 % of it on 2 x 2 quad8, 3 % on 4 x 4)."""
    p = level.params
    flat = rectangle(p["n"], p["n"], np.pi / 6, 0.5, cell_type=_CORNERS[p["cell"]])
    inner = flat.nodes_where(lambda x, y, z: (x > 1e-9) & (x < np.pi / 6 - 1e-9) & (y > 1e-9) & (y < 0.5 - 1e-9))
    moved = flat.nodes.copy()
    moved[inner, :2] += 0.2 / p["n"] * np.array([np.pi / 6, -0.5]) * np.cos(3.0 * inner)[:, None]
    mesh = _curved(dj.model.Mesh(moved, flat.cells, flat.node_sets), lambda a, y: (np.cos(a), np.sin(a), y))
    out = {}
    for name in ("moment", "pressure"):
        setup = dj.model.Setup(mesh)
        setup.material("steel", E=210e9, nu=0.3)
        setup.elements("shell", formulation="shell", thickness=0.01)
        setup.displacement("clamp", nodes="x0", **CLAMP)
        setup.displacement("planes", nodes=["y0", "y1"], z=0.0, rx=0.0, ry=0.0)
        shares = 0.5 * line_load(mesh, mesh.node_sets["x1"])
        if name == "moment":                                               # about the axis, the outer face stretched
            setup.force("edge", nodes="x1", rz=1e3 * shares)
        else:
            a = np.pi / 6
            setup.force("edge", nodes="x1", x=-60e6 * 0.01 * np.sin(a) * shares, y=60e6 * 0.01 * np.cos(a) * shares)
            setup.pressure("inside", facets=np.stack([np.arange(mesh.n_cells), np.full(mesh.n_cells, -1)], axis=1),
                           p=-0.6e6)
        structure = setup.build()
        state = structure.stress_state(dj.analysis.static_analysis(structure).displacement)
        N = np.asarray(dj.elements.shell.REFERENCES[p["cell"]].N)
        x = np.einsum("qa,eac->eqc", N, mesh.nodes[mesh.cells[p["cell"]]])
        around = np.stack([-x[..., 1], x[..., 0], 0.0 * x[..., 0]], axis=-1) / np.hypot(x[..., 0], x[..., 1])[..., None]
        sigma = np.einsum("eqi,eqij,eqj->eq", around, np.asarray(state.point_stress[0])[:, :, 2], around)
        out[f"sigma_tt_{name}"] = float(sigma.mean())
    return out


def _le5(level):
    """A cantilever of Z section (10 m long, a web of 2 m, flanges of 1 m, t = 0.1 m) under a torque of 1.2 MN m, two
    opposite forces of 0.6 MN along the end edges of its flanges; 4 n cells along it and 4 n around its section: the
    axial stress of the middle surface at the free edge of a flange, 2.5 m from the clamp."""
    p = level.params
    plane = rectangle(4 * p["n"], 4 * p["n"], 10.0, 4.0, cell_type=_CORNERS[p["cell"]])
    mesh = _curved(plane, lambda x, s: (x, np.minimum(s - 1.0, 0.0) + np.maximum(s - 3.0, 0.0),
                                        np.clip(s - 2.0, -1.0, 1.0)))
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3)
    setup.elements("shell", formulation="shell", thickness=0.1)
    setup.displacement("clamp", nodes="x0", **CLAMP)
    for side, name in ((1.0, "over"), (-1.0, "under")):
        edge = mesh.nodes_where(lambda x, y, z, side=side: (x > 10.0 - 1e-9) & (z * side > 1.0 - 1e-9))
        setup.force(name, nodes=edge, y=side * 0.6e6 * line_load(mesh, edge))
    structure = setup.build()
    state = structure.stress_state(dj.analysis.static_analysis(structure).displacement)
    a = _unique(mesh, "LE5", lambda x, y, z: (abs(x - 2.5) < 1e-9) & (y > 1.0 - 1e-9))
    return {"sigma_xx_A": float(state.stress[a, 0, 0])}


def _fv15(level):
    """A rhombic plate of 10 m, 45 degrees, t = 0.05 m, clamped; in tri6 each rhombic cell is cut along its short
    diagonal."""
    p = level.params
    square = rectangle(p["n"], p["n"], 10.0, 10.0, cell_type=_CORNERS[p["cell"]])
    c = np.sqrt(0.5)
    mesh = _curved(square, lambda x, y: (x - c * y, c * y, 0.0 * x))
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("plate", formulation="shell", thickness=0.05)
    _in_plane(setup)
    setup.displacement("clamp", nodes=["x0", "x1", "y0", "y1"], z=0.0, rx=0.0, ry=0.0)
    f = _modes(setup.build(), 6)
    return {f"f{i + 1}": float(f[i]) for i in range(6)}


# ---------------------------------------------------------------------------------------------------- the registry
_THIN = ("the values converged with the mesh are those of the thin plate in the literature (34.80 for the first pair "
         "of equal modes, in sqrt(D / (rho t)) / a^2: 4.190 Hz), 1 % under the published one")


def _references(values, first: int = 1, note: str = "") -> dict:
    return {f"f{i + first}": Reference(v, "Hz", "NAFEMS-R0015", note) for i, v in enumerate(values)}


def _levels(*rows) -> tuple:
    """The levels of a case: (cells along an edge, cell type, tier, the tolerance of every quantity, {quantity: gap
    measured})."""
    return tuple(Level(f"{n}x{n}-{cell}", tier, dict(n=n, cell=cell), {q: (0.01 if q == "rigid" else tolerance)
                                                                       for q in gaps},
                       {q: f"{gap:g}, 2026-12-13" for q, gap in gaps.items()})
                 for n, cell, tier, tolerance, gaps in rows)


def _gaps(first: int, *values) -> dict:
    return {f"f{i + first}": v for i, v in enumerate(values)}


CASES = [
    Case("nafems-fv12-shells", "FV12 free thin square plate, natural frequencies, shells", "modal",
         {"rigid": Reference(0.0, "Hz", "NAFEMS-R0015", "the third rigid mode, absolute gap")}
         | _references(FV12_REF, 4, _THIN),
         _levels((16, "quad4", "fast", 0.02, {"rigid": 2e-5}
                  | _gaps(4, 0.00141, 0.00444, 0.00738, -0.00449, -0.00449, 0.01432)),
                 (32, "tri3", "slow", 0.015, {"rigid": 2e-5}
                  | _gaps(4, -0.00275, 0.00043, 0.00108, -0.01172, -0.01089, -0.0051))), _fv12),
    Case("nafems-fv13-shells", "FV13 simply supported thin square plate, natural frequencies, shells", "modal",
         _references(FV13_REF),
         _levels((32, "quad4", "fast", 0.01, _gaps(1, 0.00087, 0.00364, 0.00364, 0.00393, 0.00923, 0.00923)),
                 (48, "tri3", "slow", 0.005, _gaps(1, 0.00053, 0.00123, 0.00192, 0.00257, 0.00318, 0.00319))), _fv13),
    Case("nafems-fv16-shells", "FV16 cantilevered thin square plate, natural frequencies, shells", "modal",
         _references(FV16_REF),
         _levels((16, "quad4", "fast", 0.01, _gaps(1, -0.00656, -0.00333, 0.00151, -0.00331, 0.0009, 0.0047)),
                 (32, "tri3", "slow", 0.01, _gaps(1, -0.00741, -0.00636, -0.00686, -0.00927, -0.00744, -0.00457))),
         _fv16),
    Case("nafems-le3-shells", "LE3 hemisphere under point loads, shells", "static",
         {"u_x_A": Reference(0.185, "m", "NAFEMS-TNSB")},
         _levels((16, "quad4", "fast", 0.01, {"u_x_A": -0.00301}), (32, "tri3", "slow", 0.005, {"u_x_A": -7.5e-5}),
                 (4, "quad8", "fast", 0.015, {"u_x_A": -0.01214}), (8, "quad8", "slow", 0.002, {"u_x_A": -0.00099}),
                 (8, "tri6", "slow", 0.005, {"u_x_A": -0.00278})),
         _le3),
    Case("nafems-le2-shells", "LE2 cylindrical shell patch under a moment, then a pressure, curved shells", "static",
         {q: Reference(60e6, "Pa", "NAFEMS-TNSB", "sigma_tt of the outer face, its mean over the patch")
          for q in ("sigma_tt_moment", "sigma_tt_pressure")},
         _levels((2, "quad8", "fast", 0.02, {"sigma_tt_moment": -0.01606, "sigma_tt_pressure": 0.0043}),
                 (4, "tri6", "slow", 0.01, {"sigma_tt_moment": -0.00321, "sigma_tt_pressure": 0.0007})), _le2),
    Case("nafems-le5-shells", "LE5 Z-section cantilever under a torque, shells", "static",
         {"sigma_xx_A": Reference(-108e6, "Pa", "NAFEMS-TNSB", "the theory of Vlasov of a thin open section (-107.9 "
                                  "MPa); the values of shells converged with the mesh are 2.5 % above")},
         _levels((2, "quad8", "fast", 0.03, {"sigma_xx_A": 0.02068}), (4, "tri6", "slow", 0.03,
                                                                       {"sigma_xx_A": 0.02632})), _le5),
    Case("nafems-fv15-shells", "FV15 clamped thin rhombic plate, natural frequencies, curved shells", "modal",
         _references(FV15_REF, 1, "the values converged with the mesh are 0.2 to 1.4 % under"),
         _levels((8, "quad8", "fast", 0.025, _gaps(1, -0.003, 0.00502, 0.01175, -0.00575, 0.02055, 0.00697)),
                 (16, "tri6", "slow", 0.02, _gaps(1, -0.00473, -0.0016, -0.00531, -0.01122, -0.01384, -0.01132))),
         _fv15),
    Case("nafems-le6-shells", "LE6 skew plate under a pressure, shells", "static",
         {"sigma_1_E": Reference(0.802e6, "Pa", "NAFEMS-TNSB", "the largest principal stress of the bottom at the "
                                 "centre, the mean of the cells around it; converges slowly (the moment is singular at "
                                 "the obtuse corners)")},
         _levels((32, "quad4", "fast", 0.03, {"sigma_1_E": -0.01769}), (48, "quad4", "slow", 0.005,
                                                                       {"sigma_1_E": -0.00133})), _le6),
]
