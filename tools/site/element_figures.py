"""Draw the cells of the library, their numbered nodes and their integration points: the figures of the pages of the
elements, ``docs/site/_static/reference/<cell>.svg``.

    JAX_PLATFORMS=cpu python tools/site/element_figures.py      # a few seconds

Every position comes from the tables that the computation reads (``elements.reference_element`` for the solid and
planar cells, ``elements.shell.REFERENCES`` for the points of the shells, ``elements.beam.frame`` for the axes of a
beam): nothing is copied by hand. The SVG is written directly, so that the same tables give the same bytes
(``tests/test_site_figures.py`` draws them again and compares).
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import dyna_jax as dj

OUT = Path(__file__).resolve().parents[2] / "docs" / "site" / "_static" / "reference"
SOLIDS = ("hex8", "hex20", "tet4", "tet10")
PLANAR = ("quad4", "quad8", "tri3", "tri6")
NODE, POINT, EDGE = "#1f6f9f", "#d9730d", "#7b8d98"          # read on a light and on a dark background
AXES = ("ξ", "η", "ζ")
WIDTH, HEIGHT, MARGIN = 280, 240, 34
#: The views (azimuth, elevation) that keep the nodes and the points of a cell apart in the image; the quadratic cells
#: are drawn larger.
VIEWS = {"hex8": (-66, 20), "hex20": (-64, 18), "tet4": (38, 14), "tet10": (38, 14)}
LARGE = {"hex20": 1.4, "tet10": 1.2}


def view(azimuth: float, elevation: float) -> np.ndarray:
    """The rows (right, up, towards the eye) of an orthographic view, in degrees."""
    a, e = np.radians(azimuth), np.radians(elevation)
    eye = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.stack([right, np.cross(eye, right), eye])


class Drawing:
    """An SVG drawing of points of space under a view, scaled to fit ``extent`` in the frame."""

    def __init__(self, rows: np.ndarray, extent: np.ndarray, title: str, size: float = 1.0):
        flat = extent @ rows[:2].T
        low, high = flat.min(0), flat.max(0)
        self.rows, self.width, self.height = rows, round(size * WIDTH), round(size * HEIGHT)
        self.scale = min((self.width - 2 * MARGIN) / (high - low)[0], (self.height - 2 * MARGIN) / (high - low)[1])
        self.middle = (low + high) / 2
        self.lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
                      f'width="{self.width}" height="{self.height}" role="img" font-family="sans-serif">',
                      f"<title>{title}</title>"]

    def at(self, x) -> tuple[float, float]:
        u, v = (np.asarray(x, dtype=float) @ self.rows[:2].T - self.middle) * self.scale
        return self.width / 2 + u, self.height / 2 - v

    def line(self, a, b, colour=EDGE, width=1.6, dashed=False) -> None:
        (x1, y1), (x2, y2) = self.at(a), self.at(b)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.lines.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{colour}" '
                          f'stroke-width="{width}"{dash}/>')

    def text(self, x: float, y: float, text: str, colour=EDGE, size=13, style="") -> None:
        self.lines.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{colour}" font-size="{size}" text-anchor="middle" '
                          f'dominant-baseline="central"{style}>{text}</text>')

    def node(self, x, number) -> None:
        u, v = self.at(x)
        self.lines.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="9" fill="{NODE}"/>')
        self.text(u, v, str(number), "#ffffff", 11, ' font-weight="bold"')

    def cross(self, x) -> None:
        u, v = self.at(x)
        self.lines.append(f'<path d="M{u - 4:.1f} {v - 4:.1f}l8 8m0 -8l-8 8" stroke="{POINT}" stroke-width="2"/>')

    def arrow(self, origin, vector, name: str, colour=EDGE, length=34.0, below=False) -> None:
        """An arrow from ``origin`` (of space) along ``vector``, ``length`` pixels for a unit vector of the image."""
        u, v = self.at(origin)
        self.arrow_at(u, v, vector, name, colour, length, below)

    def arrow_at(self, u: float, v: float, vector, name: str, colour=EDGE, length=34.0,
                 below=False) -> None:
        d = np.asarray(vector, dtype=float) @ self.rows[:2].T * np.array([1.0, -1.0]) * length
        tip, size = np.array([u, v]) + d, np.linalg.norm(d)
        along = d / size
        across = np.array([-along[1], along[0]])
        left, right = tip - 7 * along + 3 * across, tip - 7 * along - 3 * across
        self.lines.append(f'<line x1="{u:.1f}" y1="{v:.1f}" x2="{tip[0]:.1f}" y2="{tip[1]:.1f}" stroke="{colour}" '
                          f'stroke-width="1.6"/>')
        self.lines.append(f'<path d="M{tip[0]:.1f} {tip[1]:.1f}L{left[0]:.1f} {left[1]:.1f}L{right[0]:.1f} '
                          f'{right[1]:.1f}Z" fill="{colour}"/>')
        label = tip + 10 * along + (12 * across if below else 0)
        self.text(label[0], label[1], name, colour)

    def svg(self) -> str:
        return "\n".join([*self.lines, "</svg>"]) + "\n"


def corners_and_edges(nodes: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The corners of a cell and its edges, from its parent nodes: on a square or a cube the corners have every
    coordinate at -1 or 1 and an edge changes one of them; on a simplex any two corners make an edge."""
    if nodes.min() < 0:
        corners = np.flatnonzero((np.abs(nodes) == 1.0).all(1))
        edges = [(a, b) for a, b in combinations(corners, 2) if np.count_nonzero(nodes[a] != nodes[b]) == 1]
    else:
        corners = np.flatnonzero(np.isin(nodes, (0.0, 1.0)).all(1))
        edges = list(combinations(corners, 2))
    return corners, edges


def hidden(nodes: np.ndarray, corners: np.ndarray, edge: tuple[int, int], eye: np.ndarray) -> bool:
    """Whether the two faces of a solid cell that share ``edge`` look away from the eye."""
    a, b = nodes[edge[0]], nodes[edge[1]]
    centre = nodes[corners].mean(0)
    visible = []
    for c in corners:                                  # the planes through the edge that leave the cell on one side
        normal = np.cross(b - a, nodes[c] - a)
        side = (nodes[corners] - a) @ normal
        if np.linalg.norm(normal) > 1e-9 and (np.all(side <= 1e-9) or np.all(side >= -1e-9)):
            visible.append(normal @ eye * np.sign((a - centre) @ normal) > 0)
    return not any(visible)


def cell(name: str) -> str:
    """The figure of a solid or planar cell: its nodes and the points of its full rule."""
    ref = dj.elements.reference_element(name)
    nodes, points = (np.asarray(x) for x in (ref.nodes, ref.points))
    kind = f"{name}: {ref.n_nodes} nodes, {ref.n_points} integration points"
    if ref.dim == 3:
        return solid(nodes, points, view(*VIEWS[name]), kind, LARGE.get(name, 1.0))
    drawing = Drawing(np.eye(3)[:2, :2], nodes, kind)
    for a, b in corners_and_edges(nodes)[1]:
        drawing.line(nodes[a], nodes[b])
    for x in points:
        drawing.cross(x)
    for number, x in enumerate(nodes):
        drawing.node(x, number)
    for axis, label in zip(np.eye(2), AXES):
        drawing.arrow_at(16, HEIGHT - 16, axis, label, length=22)
    return drawing.svg()


def solid(nodes, points, rows, title, size) -> str:
    drawing = Drawing(rows, nodes, title, size)
    corners, edges = corners_and_edges(nodes)
    for edge in edges:
        drawing.line(nodes[edge[0]], nodes[edge[1]], dashed=hidden(nodes, corners, edge, rows[2]))
    for x in points:
        drawing.cross(x)
    for number in np.argsort(nodes @ rows[2], kind="stable"):                # the nearest last, on top
        drawing.node(nodes[number], number)
    corner = (drawing.width - 48, drawing.height - 22) if nodes.min() < 0 else (40, 50)           # where no node is
    for axis, label in zip(np.eye(3), AXES):
        drawing.arrow_at(*corner, axis, label, length=24)
    return drawing.svg()


def shell(name: str) -> str:
    """The figure of a shell: its middle surface, the points of its rule, its positive normal."""
    ref = dj.elements.shell.REFERENCES[name]
    flat, points = (np.c_[np.asarray(x), np.zeros(len(x))] for x in (ref.nodes, ref.points))
    rows = view(-66, 38)
    corners, edges = corners_and_edges(flat[:, :2])
    centre = flat[corners].mean(0)
    square = flat.min() < 0
    top = centre + np.array([0.0, 0.0, 1.3 if square else 0.3])
    drawing = Drawing(rows, np.vstack([flat, top]), f"{name} shell: {len(flat)} nodes, {len(points)} points")
    for a, b in edges:
        drawing.line(flat[a], flat[b])
    for x in points:
        drawing.cross(x)
    drawing.arrow(centre, [0.0, 0.0, 1.0], "n", length=100 if square else 55)
    for number, x in enumerate(flat):
        drawing.node(x, number)
    return drawing.svg()


def beam() -> str:
    """The figure of a beam: its two nodes and its local axes, those of ``elements.beam.frame``."""
    x_e = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    frame, _ = dj.elements.beam.frame(x_e, np.array([0.0, 1.0, 0.0]))
    rows = view(-62, 22)
    extent = np.vstack([x_e, [0.5, 0.0, 0.45], [0.5, 0.45, 0.0]])
    drawing = Drawing(rows, extent, "beam2: 2 nodes and the local axes")
    drawing.line(x_e[0], x_e[1], width=3)
    for number, x in enumerate(x_e):
        drawing.node(x, number)
    for axis, label in zip(np.asarray(frame), ("e1", "e2", "e3")):
        drawing.arrow([0.5, 0.0, 0.0], axis, label, colour=POINT, length=70, below=label == "e1")
    return drawing.svg()


def figures() -> dict[str, str]:
    """``{file name: SVG}`` of every figure."""
    drawn = {f"{name}.svg": cell(name) for name in (*SOLIDS, *PLANAR)}
    drawn.update({f"shell_{name}.svg": shell(name) for name in dj.elements.shell.REFERENCES})
    return {**drawn, "beam2.svg": beam()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in figures().items():
        (OUT / name).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
