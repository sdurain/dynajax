"""The figure of matplotlib (steps 2 and 3 of the plan ``docs/plans/2026-11-21-viewer-style-vector.md``):
``view.figure`` and the vector suffixes of ``view.shot``.

Without rendering: the sub-triangles through the mid-side nodes (their count per cell type, the centre of a quad8
exact for a quadratic field), what each format receives (the shading of the PDF and the EPS, an SVG of paths only with
``raster=False``, a PGF with one image beside it), the texts of the viewer escaped for LaTeX while the texts given
pass, the bounds that leave out the cells outside (Hertz's zoom of notebook 09), the height that follows the view, the
style in the figure, the panels of a figure of several (``ax=``) and the refusals; step 3: the rest of a selection in
pale grey (``outside="ghost"``), and the dots and lines of `Style`. With TeX: a minimal LaTeX document
that ``\\input``'s the PGF of Hertz's zoom compiles with pdflatex (its time is logged), and a PDF typeset by LaTeX
(usetex). The tests marked ``render`` draw a 3D figure (an image of pyvista in the figure, its colour bar vector) and
compare the primitives of the figure with the actors of pyvista (of a model; of a selection, its rest and its
arrows: step 3), under the probe of ``conftest.py``.
"""
import dataclasses
import logging
import re
import shutil
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle
from disc import disc
from dyna_jax.exchange import Field, Scene
from dyna_jax.view import _matplotlib as figures
from dyna_jax.view._look import _look
from dyna_jax.view._staging import LEVELS, _Glyphs, _Lines, _Points, _View
from test_render import beam_modes, planar_model, planar_result
from test_view_select import zones

matplotlib = pytest.importorskip("matplotlib")
from matplotlib.collections import LineCollection, PathCollection, PolyCollection  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as Curve  # noqa: E402

_log = logging.getLogger(__name__)

#: Hertz's cylinder of notebook 09 (radius 10 mm, cells of 0.05 mm near the contact) and its zoom.
R = 10.0
ZOOM = (0.0, 1.5, -R - 0.1, -R + 1.25)
PDFLATEX = shutil.which("pdflatex") is not None
needs_pdflatex = pytest.mark.skipif(not PDFLATEX, reason="no pdflatex (TeX Live)")
needs_latex = pytest.mark.skipif(shutil.which("latex") is None, reason="no latex (TeX Live)")


def view_of(scene, **options):
    return _View(scene, _look(scene, options))


def drawn(scene, step=0, size=(3.5, None), dpi=300, raster="auto", ax=None, **options):
    """``(figure, panel)`` of a scene."""
    return figures._drawn_figure(view_of(scene, **options), step, size, dpi, raster, ax)


def hertz():
    """Hertz's quarter disc of quad8 (notebook 09's mesh), with a smooth stress-like field, a node set whose name LaTeX
    must escape and the contact's slave nodes: what its zoom draws, without solving it."""
    mesh = disc(R, 0.05, fine=0.75, cell_type="quad8")
    x = mesh.nodes
    depth = np.hypot(x[:, 0], x[:, 1] + R)
    von_mises = 48.0 * np.exp(-((depth - 0.4) / 0.6) ** 2) + 2.0 * x[:, 0]
    fields = {"von_mises": Field(von_mises, static=True, unit="MPa")}
    sets = {"node": {"ARC_&_50%": mesh.node_sets["ARC"]}}
    meta = {"dimension": 2, "title": "Hertz #1",
            "contacts": [{"slave": mesh.node_sets["ARC"].tolist(), "penalty": 100.0,
                          "master": {"kind": "plane", "point": [0.0, -R], "normal": [0.0, 1.0]}}]}
    return Scene(x, mesh.cells, fields=fields, sets=sets, meta=meta)


def one_of_each():
    """A tri3, a quad4, a tri6 and a quad8 side by side, a quadratic field on their nodes."""
    blocks, nodes, start = {}, [], 0
    for cell_type, shift in (("tri3", 0.0), ("quad4", 2.0), ("tri6", 4.0), ("quad8", 6.0)):
        linear = rectangle(1, 1, lx=1.0, ly=1.0, origin=(shift, 0.0),
                           cell_type="tri3" if cell_type.startswith("tri") else "quad4")
        mesh = linear.with_degree(2) if cell_type in ("tri6", "quad8") else linear
        conn = mesh.cells[cell_type][:1]
        used = np.unique(conn)
        renumber = np.full(mesh.n_nodes, -1)
        renumber[used] = np.arange(used.size) + start
        blocks[cell_type] = renumber[conn]
        nodes.append(mesh.nodes[used])
        start += used.size
    x = np.concatenate(nodes)
    field = 1.0 + 2.0 * x[:, 0] - x[:, 1] + 3.0 * x[:, 0] ** 2 - x[:, 0] * x[:, 1] + 0.5 * x[:, 1] ** 2
    return Scene(x, blocks, fields={"f": Field(field, static=True)}, meta={"dimension": 2})


def quadratic_field(x, y):
    return 1.0 + 2.0 * x - y + 3.0 * x ** 2 - x * y + 0.5 * y ** 2


# ------------------------------------------------------------------------------------- the 2D drawing
def test_the_sub_triangles_go_through_the_mid_side_nodes():
    """1 triangle per tri3, 2 per quad4, 4 per tri6, 8 per quad8 around its centre; they tile each cell; the values
    are those of the nodes, and the centre of a quad8, a parallelogram here, has the exact value of a quadratic
    field."""
    scene = one_of_each()
    values = np.asarray(scene.fields["f"].values, dtype=float)
    kept = np.ones(scene.n_cells, bool)
    for cell_type, count in (("tri3", 1), ("quad4", 2), ("tri6", 4), ("quad8", 8)):
        only = np.zeros(scene.n_cells, bool)
        start = sum(c.shape[0] for t, c in scene.cells.items() if list(scene.cells).index(t) <
                    list(scene.cells).index(cell_type))
        only[start] = True
        xy, triangles, field = figures._subtriangles(scene, only, scene.nodes, values)
        assert triangles.shape == (count, 3)
        a, b, c = (xy[triangles[:, k]] for k in range(3))
        u, v = b - a, c - a
        area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
        assert area == pytest.approx(0.5 if cell_type.startswith("tri") else 1.0)
    xy, triangles, field = figures._subtriangles(scene, kept, scene.nodes, values)
    assert triangles.shape == (15, 3) and xy.shape[0] == scene.n_nodes + 1        # one centre, that of the quad8
    assert np.array_equal(field[:scene.n_nodes], values)
    centre = xy[-1]
    assert centre == pytest.approx([6.5, 0.5])
    assert field[-1] == pytest.approx(quadratic_field(*centre), rel=1e-13)
    # sheared: still exact (an affine map keeps a quadratic quadratic)
    sheared = Scene(scene.nodes + np.column_stack([0.3 * scene.nodes[:, 1], 0.1 * scene.nodes[:, 0],
                                                   np.zeros(scene.n_nodes)]), scene.cells, meta={"dimension": 2})
    x, y = sheared.nodes[:, 0], sheared.nodes[:, 1]
    xy, _, field = figures._subtriangles(sheared, kept, sheared.nodes, quadratic_field(x, y))
    assert field[-1] == pytest.approx(quadratic_field(*xy[-1]), rel=1e-13)


def colour_images(pdf: bytes) -> int:
    """The colour images of a PDF (an image with transparency adds its mask, a grey image)."""
    return len(re.findall(rb"/Subtype /Image[^>]*?/ColorSpace /DeviceRGB", pdf))


def test_each_format_receives_the_field_it_draws_well(tmp_path):
    """PDF and EPS keep the shading vector (Gouraud: ``/ShadingType 4``, ``shfill``), an SVG and a PGF get the field as
    one image (``raster="auto"``); ``raster=False`` writes an SVG of paths and no image, ``raster=True`` an image in the
    PDF. The colour bar stays vector. The PGF where pdflatex is installed."""
    scene = planar_result()
    paths = {}
    for name, suffix, raster in (("auto", ".pdf", None), ("image", ".pdf", True), ("auto", ".eps", None),
                                 ("auto", ".svg", None), ("vector", ".svg", False), ("vector", ".pgf", False)):
        if suffix == ".pgf" and not PDFLATEX:
            continue
        paths[name + suffix] = dj.view.shot(scene, tmp_path / f"{name}{suffix}", field="von_mises", step=2,
                                            raster=raster)
    pdf = paths["auto.pdf"].read_bytes()
    assert b"/ShadingType 4" in pdf and b"/Subtype /Image" not in pdf
    image = paths["image.pdf"].read_bytes()
    assert b"/ShadingType 4" not in image and colour_images(image) == 1
    eps = paths["auto.eps"].read_text(errors="replace")
    assert eps.startswith("%!PS-Adobe-3.0 EPSF") and "shfill" in eps and "colorimage" not in eps
    svg = paths["auto.svg"].read_text()
    assert svg.count("<image") == 1 and "<path" in svg
    flat = paths["vector.svg"].read_text()
    _, panel = drawn(scene, step=2, field="von_mises", raster=False)
    assert "<image" not in flat and flat.count("<path") > panel.counts["triangles"]
    if PDFLATEX:
        assert "includegraphics" not in paths["vector.pgf"].read_text()


def test_the_field_layer_follows_the_renderer():
    """The rule of ``raster=`` by renderer: shaded vector for PDF and PostScript, an image for the others with
    "auto", flat sub-triangles with False, an image everywhere with True (Agg draws a raster anyway)."""
    _, panel = drawn(planar_result(), field="von_mises")
    layer = panel.field_layer
    renderers = {name: type(name, (), {})() for name in ("RendererPdf", "RendererPS", "RendererSVG", "RendererPgf",
                                                         "RendererAgg")}
    mixed = type("MixedModeRenderer", (), {"_vector_renderer": renderers["RendererPgf"]})()
    expected = {"auto": {"RendererPdf": ("shaded", False), "RendererPS": ("shaded", False),
                         "RendererSVG": ("shaded", True), "RendererPgf": ("shaded", True),
                         "RendererAgg": ("shaded", False)},
                False: {"RendererPdf": ("shaded", False), "RendererPS": ("shaded", False),
                        "RendererSVG": ("flat", False), "RendererPgf": ("flat", False),
                        "RendererAgg": ("shaded", False)},
                True: {"RendererPdf": ("shaded", True), "RendererPS": ("shaded", True), "RendererSVG": ("shaded", True),
                       "RendererPgf": ("shaded", True), "RendererAgg": ("shaded", False)}}
    for raster, table in expected.items():
        layer.raster = raster
        for name, (which, rasterized) in table.items():
            artist, image = layer.chosen(renderers[name])
            assert (artist is getattr(layer, which), image) == (True, rasterized), (raster, name)
        assert layer.chosen(mixed) == layer.chosen(renderers["RendererPgf"])
    _, cells = drawn(planar_model())                                  # a cell field: polygons only
    assert cells.field_layer.shaded is None and cells.field_layer.chosen(renderers["RendererSVG"])[1]


def test_the_figure_draws_what_the_staging_gives(tmp_path):
    """The annotations, arrows, sets, contacts, edges and numbers of the staging, one polygon or dot each; the legend
    in its order, the categories on the colour bar; a selection of the staging (the masks of step 1) keeps its
    cells."""
    scene = planar_model()
    view = view_of(scene, sets=True, labels="nodes", arrows=["loads", "imposed"])
    fig, panel = figures._drawn_figure(view, 0, (3.5, None), 300, "auto")
    for item in view.primitives(0):
        assert panel.counts[item.name] == (len(item.segments) if isinstance(item, _Lines) else len(item.points))
    assert panel.counts["fixed"] == 6 and panel.counts["arrows loads"] == 9 and panel.counts["arrows imposed"] == 5
    assert panel.counts["edges"] == len(view.segments()) == 44 and panel.counts["labels"] == scene.n_nodes
    assert panel.counts["cells"] == panel.counts["faces"] == scene.n_cells
    glyphs = [c for c in fig.axes[0].collections if isinstance(c, PolyCollection) and c.get_zorder() == 1.0 + 4.0]
    assert sorted(len(c.get_paths()) for c in glyphs) == [5, 6, 9]              # imposed, supports, loads
    for item in view.primitives(0):
        if isinstance(item, _Glyphs):                     # the tips of the loads and supports, the tails of the rest
            polygons = figures._glyph_polygons(item)
            anchors = np.array([p[3] if item.shape == "arrow" and item.anchor == "tip" else p[1] if item.anchor ==
                                "tip" else (p[0] + p[-1]) / 2 for p in polygons])
            assert np.allclose(anchors, item.points[:, :2]), item.name
            lengths = np.array([np.linalg.norm(p[3 if item.shape == "arrow" else 1] - (p[0] + p[-1]) / 2)
                                for p in polygons])
            assert np.allclose(lengths, item.lengths), item.name
    assert [t.get_text() for t in panel.legend.get_texts()] == [text for text, _, _ in view.legend(0)]
    assert panel.bar is None                              # the cell sets on a grey mesh: no field
    _, parts = drawn(scene)
    assert [t.get_text() for t in parts.bar.long_axis.get_ticklabels()] == ["steel", "rubber"]   # bar "auto"
    # the arrows of arrows= (step 1): primitives of the staging, with their entry of the legend at the step
    result = view_of(planar_result(), field="von_mises", arrows="displacement")
    _, arrows = figures._drawn_figure(result, 2, (3.5, None), 300, "auto")
    glyph = [item for item in result.primitives(2) if item.name == "arrows displacement"][0]
    assert arrows.counts["arrows displacement"] == len(glyph.points) > 0
    assert [t.get_text() for t in arrows.legend.get_texts()] == [text for text, _, _ in result.legend(2)]
    assert arrows.legend.get_texts()[-1].get_text().startswith("displacement, largest ")
    named = view_of(planar_result(), field="von_mises", arrows="displacement",
                    style=dj.view.Style(names={"displacement": r"$u_{x}$"}))
    fig, panel = figures._drawn_figure(named, 2, (3.5, None), 300, "auto")
    assert panel.legend.get_texts()[-1].get_text().startswith(r"$u_{x}$, largest ")  # math, not escaped
    if PDFLATEX:
        fig.savefig(tmp_path / "named.pgf")
        assert r"$u_{x}$, largest " in (tmp_path / "named.pgf").read_text()
    # a selection (the option on= of step 1 fills these masks)
    selected = _View(scene, dataclasses.replace(_look(scene, {}), on=(("cell", "RIGHT"),)))
    _, part = figures._drawn_figure(selected, 0, (3.5, None), 300, "auto")
    assert part.counts["cells"] == part.counts["faces"] == len(scene.sets["cell"]["RIGHT"])
    assert part.counts["edges"] == len(selected.segments()) < 44


def test_bounds_leave_out_the_cells_outside_hertz_zoom():
    """Hertz's zoom of notebook 09 keeps the cells whose box meets the bounds: 435 of 2732 quad8, 8 sub-triangles
    each; the edges and the slave nodes within; the limits are the bounds."""
    scene = hertz()
    fig, panel = drawn(scene, field="von_mises", bounds=ZOOM, edges=True, annotate="contacts", sets=True)
    assert scene.n_cells == 2732 and panel.counts["cells"] == 435 and panel.counts["triangles"] == 8 * 435
    ax = fig.axes[0]
    assert ax.get_xlim() == pytest.approx(ZOOM[:2]) and ax.get_ylim() == pytest.approx(ZOOM[2:])
    _, whole = drawn(scene, field="von_mises", edges=True)
    assert whole.counts["cells"] == 2732 and panel.counts["edges"] < whole.counts["edges"] / 4


def test_the_window_of_bounds_zoomed_and_its_edges():
    """``camera={"zoom": z}`` narrows or widens the window of ``bounds`` about its centre and keeps the cells that
    meet it; an edge on the border of the window, to round-off, is kept with its face."""
    scene = hertz()
    _, plain = drawn(scene, field="von_mises", bounds=ZOOM)
    fig, wide = drawn(scene, field="von_mises", bounds=ZOOM, camera={"zoom": 0.5})
    assert np.ptp(fig.axes[0].get_xlim()) == pytest.approx(2 * np.ptp(ZOOM[:2]))
    assert wide.counts["cells"] > plain.counts["cells"]
    exact, rounded = (drawn(planar_model(), edges=True, bounds=(0.0, right, 0.0, 2.0))[1]
                      for right in (1.0, 1.0 - 1e-13))
    assert rounded.counts["edges"] == exact.counts["edges"] and rounded.counts["cells"] == exact.counts["cells"]


def test_the_nodes_selected_alone_are_dots_and_segments():
    """``on=`` a node set (step 1): its nodes as dots, the sides between them as segments, coloured by a node field,
    in the colour of the mesh without one; they are framed."""
    scene = hertz()
    arc = scene.sets["node"]["ARC_&_50%"]
    fig, panel = drawn(scene, field="von_mises", on=("node", "ARC_&_50%"), annotate=False)
    assert panel.counts["lone"] == arc.size == 115 and panel.counts["cells"] == 0
    dots = [c for c in panel.ax.collections if c.get_offsets().shape[0] == arc.size]
    assert len(dots) == 1 and len({tuple(c) for c in dots[0].get_facecolors()}) > 10      # coloured by the field
    (x0, x1), (y0, y1) = fig.axes[0].get_xlim(), fig.axes[0].get_ylim()
    x = scene.nodes[arc]
    assert x0 < x[:, 0].min() and x[:, 0].max() < x1 and y0 < x[:, 1].min() and x[:, 1].max() < y1
    _, grey = drawn(planar_model(), on=("node", "TOP"))
    assert grey.counts["lone"] == 9 and grey.field_layer is None


def test_the_height_follows_the_view_and_the_size_is_kept():
    """``size=(w, None)``: the Axes laid out has the proportions of its limits; a given height is kept; a long view
    keeps its vertical colour bar as long as its title."""
    for scene, options in ((planar_result(), {"field": "von_mises", "style": dj.view.Style(bar="right")}),
                           (hertz(), {"bounds": ZOOM}),
                           (planar_model(), {"style": dj.view.Style(bar="bottom", font_size=8, legend="upper left")})):
        fig, _ = drawn(scene, **options)
        fig.draw_without_rendering()
        ax = fig.axes[0]
        box = ax.get_position(original=True)
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        assert fig.get_figwidth() == 3.5
        assert box.height * fig.get_figheight() / (box.width * 3.5) == pytest.approx((y1 - y0) / (x1 - x0),
                                                                                       rel=0.02)
    fig, _ = drawn(planar_result(), size=(5.0, 2.0))
    assert tuple(fig.get_size_inches()) == (5.0, 2.0)
    whole, zoomed = drawn(hertz(), bounds=ZOOM)[0].axes[0], drawn(hertz(), bounds=ZOOM, camera={"zoom": 2})[0].axes[0]
    for limits, half in ((whole.get_xlim(), zoomed.get_xlim()), (whole.get_ylim(), zoomed.get_ylim())):
        assert np.mean(half) == pytest.approx(np.mean(limits)) and np.ptp(half) == pytest.approx(np.ptp(limits) / 2)
    long = Scene(np.array([[0, 0], [20, 0], [20, 0.5], [0, 0.5]], float), {"quad4": [[0, 1, 2, 3]]},
                 fields={"a_long_name_for_a_field": Field(np.arange(4.0), static=True, unit="MPa")},
                 meta={"dimension": 2})
    fig, panel = drawn(long, field="a_long_name_for_a_field", style=dj.view.Style(bar="right"))   # "auto": bottom
    fig.draw_without_rendering()
    label = panel.bar.ax.yaxis.label.get_window_extent()
    assert panel.bar.ax.get_position().height * fig.get_figheight() * fig.dpi >= label.height


def test_the_style_reaches_the_figure():
    """The font file, the size, the colours, the place of the colour bar, its numbers, the corner of the legend, the
    names of the fields, the edges, the transparent background."""
    style = dj.view.Style(font="serif", font_size=9, text_color="navy", background=None, bar="bottom",
                          bar_format="%.1f", bar_ticks=[1, 2, 3], legend="lower right", edge_color="red",
                          edge_width=0.8, names={"von_mises": r"$\sigma_\mathrm{VM}$"}, mesh_color="0.6",
                          nan_color="black")
    fig, panel = drawn(planar_result(), field="von_mises", edges=True, sets=True, annotate=False, style=style)
    title = fig.axes[0].title if fig.axes[0].title.get_text() else fig.axes[0]._left_title
    assert title.get_fontsize() == 9 and title.get_color() == "#000080"
    assert title.get_fontfamily() == ["DejaVu Serif"]
    assert fig.get_facecolor()[3] == 0.0
    bar = panel.bar
    assert bar.orientation == "horizontal" and bar.ax.get_position().y1 < fig.axes[0].get_position().y0
    assert [t.get_text() for t in bar.ax.get_xticklabels()] == ["1.0", "2.0", "3.0"]
    assert bar.ax.xaxis.label.get_text() == r"$\sigma_\mathrm{VM}$ [MPa]"
    assert bar.ax.xaxis.label.get_fontsize() == 9 and bar.ax.xaxis.label.get_color() == "#000080"
    assert matplotlib.colors.to_hex(panel.edges.get_edgecolor()) == "#ff0000" and panel.edges.get_linewidth() == 0.8
    assert np.count_nonzero(panel.edges.get_path().codes == 1) == panel.counts["edges"] == 44   # one path, 44 moves
    fig, panel = drawn(planar_model(), sets=True, style=dj.view.Style(legend="lower right", bar=None))
    assert panel.bar is None and len(fig.axes) == 1 and panel.legend._loc == 4          # lower right
    _, panel = drawn(planar_result(), field="contact_pressure", step=3, style=dj.view.Style(mesh_color="0.6"))
    grey = [p for p in panel.ax.patches if p.get_zorder() == 1.0][0]
    assert matplotlib.colors.to_hex(grey.get_facecolor()) == "#999999"
    assert panel.counts["field dots"] == 9 and panel.counts["field segments"] == 8
    fig, panel = drawn(planar_result(), field="von_mises", style=dj.view.Style(bar=None, legend=None),
                       title=False)
    assert len(fig.axes) == 1 and panel.legend is None and not fig.axes[0].get_title(loc="left")


# ----------------------------------------------------------------------------------------------- LaTeX
def test_texts_for_latex():
    """`_tex` escapes TeX's special characters; the numbers go in ``$...$`` with a power of ten; a text given by the
    user passes, the rest of the viewer's is escaped."""
    assert figures._tex(r"von_mises 50% #1 & {a} ~b^c $ \ <|>") == (
        r"von\_mises 50\% \#1 \& \{a\} \~{}b\^{}c \$ \textbackslash{} \textless{}\textbar{}\textgreater{}")
    assert figures._tex_numbers("-1.5e+03 MPa_x") == r"$-1.5\times10^{3}$ MPa\_x"
    assert figures._tex_numbers("0.707") == "$0.707$" and figures._tex_numbers("nan") == "nan"
    assert figures._composed(r"$\sigma$ x [MPa_1]", r"$\sigma$") == (r"$\sigma$ x [MPa_1]",
                                                                      r"$\sigma$ x [MPa\_1]")
    assert figures._composed("a_b", None) == ("a_b", r"a\_b") and figures._plain("5$") == r"5\$"


@pytest.mark.slow
def test_a_pgf_has_one_image_beside_it_and_texts_for_latex(tmp_path):
    """A PGF in "auto": the field one image beside the file, the texts in the font of the document, those of the viewer
    escaped (field, unit, set, title of the scene), the title given as it is, the numbers in ``$...$``; the texts of
    the figure come back as they were, and no TeX process is left."""
    path = dj.view.shot(hertz(), tmp_path / "zoom.pgf", field="von_mises", bounds=ZOOM, sets=True,
                        title=r"Hertz: $p_0$ at 50\%", style=dj.view.Style(font_size=9, bar="bottom"))
    text = path.read_text()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["zoom-img0.png", "zoom.pgf"]
    assert text.count(r"\includegraphics") == 1 and "{zoom-img0.png}" in text
    assert r"\fontfamily{\familydefault}" in text and r"\sffamily" not in text
    for written in (r"von\_mises [MPa]", r"nodes ARC\_\&\_50\% (", r"Hertz: $p_0$ at 50\%"):
        assert written in text, written
    assert len(re.findall(r"\\def%\{\\%\}\$[^$]+\$\}", text)) == 5            # the 5 numbers of the bar
    assert "von_mises" not in text.split("\\begin{pgfpicture}")[1]
    pgf = sys.modules["matplotlib.backends.backend_pgf"]
    assert pgf.LatexManager._get_cached_or_new_impl.cache_info().currsize == 0
    fig = dj.view.figure(planar_result(), field="von_mises", title="My", style=dj.view.Style(bar="right"))
    label = fig.axes[1].yaxis.label
    assert label.get_text() == "von_mises [MPa]"
    fig.axes[0].set_title("Custom title", loc="left")                # changed by the user: kept
    fig.savefig(tmp_path / "result.pgf")
    text = (tmp_path / "result.pgf").read_text()
    assert label.get_text() == "von_mises [MPa]" and r"von\_mises [MPa]" in text
    assert "Custom title" in text and "}My" not in text and fig.axes[0].get_title(loc="left") == "Custom title"


@needs_pdflatex
@pytest.mark.slow
def test_a_latex_document_inputs_the_pgf_of_hertz_zoom(tmp_path):
    """A minimal LaTeX document ``\\input``'s the PGF of Hertz's zoom (in "auto", and all vector), its names that
    TeX must escape, and compiles with pdflatex; the times are logged (measured: 0.4 s in "auto", 3.3 s all vector,
    on this server)."""
    scene = hertz()
    for raster in ("auto", False):
        dj.view.shot(scene, tmp_path / f"zoom_{raster}.pgf", field="von_mises", bounds=ZOOM, sets=True, edges=True,
                     annotate="contacts", raster=raster, style=dj.view.Style(font_size=9, bar="bottom"))
        document = tmp_path / f"document_{raster}.tex"
        document.write_text("\\documentclass{article}\n\\usepackage{pgf}\n\\begin{document}\n\\begin{figure}"
                            f"\\centering\\input{{zoom_{raster}.pgf}}\\caption{{Hertz}}\\end{{figure}}\n"
                            "\\end{document}\n")
        started = time.perf_counter()
        done = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", document.name], cwd=tmp_path,
                              capture_output=True, text=True, timeout=300)
        seconds = time.perf_counter() - started
        assert done.returncode == 0, done.stdout[-3000:]
        assert document.with_suffix(".pdf").stat().st_size > 10_000
        _log.info("pdflatex on Hertz's zoom, raster=%s: %.2f s, the PGF %.0f kB", raster, seconds,
                  (tmp_path / f"zoom_{raster}.pgf").stat().st_size / 1e3)


@needs_latex
def test_a_pdf_typeset_by_latex(tmp_path, monkeypatch):
    """``Style(latex=True)``: the PDF keeps its vector shading, its texts are LaTeX's (Computer Modern), the viewer's
    escaped, the names given read by LaTeX with the packages of the preamble."""
    style = dj.view.Style(latex=True, font_size=9, preamble=r"\usepackage{amsmath}",
                          names={"von_mises": r"$\sigma_\text{VM}$"})
    fig, panel = drawn(planar_model(), sets=True, style=style)
    assert [t.get_text() for t in panel.legend.get_texts()][:1] == [r"nodes LEFT (5)"]
    assert all(t.get_usetex() for t in panel.legend.get_texts())
    path = dj.view.shot(hertz(), tmp_path / "zoom.pdf", field="von_mises", bounds=ZOOM, sets=True, style=style)
    pdf = path.read_bytes()
    assert b"/ShadingType 4" in pdf and re.search(rb"/BaseFont /[A-Z]{6}\+CMR", pdf)
    fig, panel = drawn(hertz(), field="von_mises", sets=True, style=style)
    assert panel.legend.get_texts()[0].get_text().startswith(r"nodes ARC\_\&\_50\%")
    found = shutil.which
    for program, suffix in (("dvipng", "png"), ("dvips", "eps"), ("gs", "eps")):
        monkeypatch.setattr(figures.shutil, "which", lambda name: None if name == program else found(name))
        with pytest.raises(RuntimeError, match=f"with Style.latex=True. needs {program}, which is not installed"):
            fig.savefig(tmp_path / f"zoom.{suffix}")


# --------------------------------------------------------------------------------------- panels, refusals
@needs_latex
def test_panels_of_a_figure_of_several(tmp_path):
    """``ax=`` draws in the Axes given and returns its figure, written under the caller's rcParams (its PGF preamble
    kept), the texts of the viewer escaped in a PGF; a panel added to a figure of the viewer must share the LaTeX
    settings of its style."""
    fig = Figure(figsize=(7.0, 2.5), layout="constrained")
    left, right = fig.subplots(1, 2)
    tex = dj.view.Style(latex=True, font_size=8)                     # typeset by LaTeX, without cm-super here
    assert dj.view.figure(planar_result(), field="von_mises", ax=left, style=tex) is fig
    assert dj.view.figure(planar_model(), ax=right, sets="RIGHT", style=dataclasses.replace(tex, bar=None)) is fig
    assert len(fig.axes) == 3                                         # two panels and a colour bar
    right.set_xlabel("x_1")                                           # the caller's own text
    fig.savefig(tmp_path / "panels.pdf")
    with matplotlib.rc_context({"pgf.preamble": r"\usepackage{amsmath}"}):
        fig.savefig(tmp_path / "panels.pgf")
    text = (tmp_path / "panels.pgf").read_text()
    assert r"%%   \usepackage{amsmath}" in text                       # the caller's preamble, not the style's
    assert r"von\_mises [MPa]" in text and "cells RIGHT (4)" in text
    own = dj.view.figure(planar_result(), field="von_mises")
    with pytest.raises(ValueError, match="share the LaTeX settings of their style"):
        dj.view.figure(planar_model(), ax=own.add_axes((0.0, 0.0, 0.2, 0.2)),
                       style=dj.view.Style(texsystem="lualatex"))


def test_the_arguments_are_checked(tmp_path, monkeypatch):
    scene = planar_result()
    refusals = [
        (ValueError, "width in [0.5, 50]", dict(size=(0.4, None))),
        (ValueError, "width in [0.5, 50]", dict(size=(60, None))),
        (ValueError, "height None", dict(size=(3.5, 51))),
        (ValueError, "size is (width, height) in inches", dict(size="big")),
        (ValueError, "dpi is the resolution", dict(dpi=5)),
        (ValueError, "dpi is the resolution", dict(dpi="300")),
        (ValueError, "raster is 'auto', True or False", dict(raster="yes")),
        (TypeError, "ax is a matplotlib Axes", dict(ax="left")),
        (ValueError, "leave size and dpi out", dict(ax=Figure().add_subplot(), size=(5, None))),
        (ValueError, "LaTeX chooses the font", dict(style=dj.view.Style(font="DejaVu Sans", latex=True))),
        (TypeError, "unexpected keyword argument 'sizes'", dict(sizes=(3, 2))),
    ]
    with monkeypatch.context() as installed:               # the arguments, not the LaTeX of the machine
        installed.setattr(figures.shutil, "which", lambda program: f"/usr/bin/{program}")
        for error, text, arguments in refusals:
            with pytest.raises(error, match=re.escape(text)):
                dj.view.figure(scene, **arguments)
    with pytest.raises(ValueError, match="raster=False is for 2D scenes"):
        dj.view.figure(beam_modes(), raster=False)
    with pytest.raises(ValueError, match=re.escape("in inches, width in [0.5, 50]")):
        dj.view.shot(scene, tmp_path / "pixels.pdf", size=(1600, 1200))
    with pytest.raises(ValueError, match="dpi and raster are those of a vector figure"):
        dj.view.shot(scene, tmp_path / "image.png", dpi=300)
    monkeypatch.setattr(figures.shutil, "which", lambda program: None)
    with pytest.raises(RuntimeError, match="a PGF figure needs pdflatex, which is not installed"):
        dj.view.shot(scene, tmp_path / "no_tex.pgf")
    assert not (tmp_path / "no_tex.pgf").exists() or (tmp_path / "no_tex.pgf").stat().st_size == 0
    with pytest.raises(RuntimeError, match=re.escape("Style(latex=True) needs latex, which is not installed")):
        dj.view.figure(scene, style=dj.view.Style(latex=True))


def test_the_figure_needs_no_pyplot():
    """A figure and its files without pyplot (no global state of matplotlib); ``import dyna_jax`` loads no matplotlib
    (``tests/test_view.py``), the figure loads it."""
    code = ("import sys; sys.path[:0] = ['tests', 'meshes']\n"
            "import dyna_jax as dj, io\n"
            "assert 'matplotlib' not in sys.modules\n"
            "from test_render import planar_result\n"
            "fig = dj.view.figure(planar_result(), field='von_mises')\n"
            "fig.savefig(io.BytesIO(), format='pdf')\n"
            "png, size = fig._repr_png_()\n"                  # what a notebook displays, without pyplot
            "assert png[:4] == b'\\x89PNG' and size['width'] == 420\n"
            "assert 'matplotlib' in sys.modules and 'matplotlib.pyplot' not in sys.modules\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                          env={**__import__("os").environ, "JAX_PLATFORMS": "cpu"})
    assert done.returncode == 0, done.stderr[-2000:]


# ----------------------------------------------------------------------------------------------- 3D
@pytest.mark.render
def test_a_3d_figure_is_an_image_with_a_vector_colour_bar(tmp_path, plotters):
    """A 3D scene: one image of pyvista, cropped to what it shows, over the background; the title, the colour bar and
    the legend vector; a PGF with one image beside it (where pdflatex is installed); no plotter left open."""
    scene = beam_modes()
    fig, panel = drawn(scene, step=1, field="von_mises", sets=True, style=dj.view.Style(font_size=8))
    width, height = panel.counts["image"]
    rendered = round(3.5 * 300 * figures.OVERSAMPLE)
    assert width < rendered and height < 0.75 * rendered                           # cropped around the beam
    images = fig.axes[0].get_images()
    assert len(images) == 1 and images[0].get_array().shape == (height, width, 3)
    assert panel.bar is not None and not panel.bar.solids.get_rasterized()
    assert [t.get_text() for t in panel.legend.get_texts()] == ["nodes END (21)", "cells MID (4)"]
    path = dj.view.shot(scene, tmp_path / "beam.pdf", step=1, field="von_mises")
    pdf = path.read_bytes()
    assert pdf.count(b"/Subtype /Image") == colour_images(pdf) == 1 and b"/ShadingType" not in pdf
    if PDFLATEX:
        dj.view.shot(scene, tmp_path / "beam.pgf", step=1, style=dj.view.Style(background=None))
        assert sorted(p.name for p in tmp_path.iterdir()) == ["beam-img0.png", "beam.pdf", "beam.pgf"]
    _, transparent = drawn(scene, style=dj.view.Style(background=None))
    assert transparent.ax.get_images()[0].get_array().shape[2] == 4


@pytest.mark.render
def test_the_figure_and_pyvista_draw_the_same_primitives(plotters):
    """The arrows, cones, dots and lines of a 2D model: as many in the figure as pyvista draws (its glyphs counted by
    their geometry, its dots and lines by their points and lines)."""
    from dyna_jax.view._pyvista import _drawn, _shape

    scene = planar_model()
    view = view_of(scene, sets=True)
    _, panel = figures._drawn_figure(view, 0, (3.5, None), 300, "auto")
    plotter, _ = _drawn(view, (400, 300), 0)
    try:
        for item in view.primitives(0):
            data = plotter.actors[item.name].mapper.dataset
            if isinstance(item, _Glyphs):
                drawn_by_pyvista = data.n_cells // _shape(item.shape, item.anchor).n_cells
            elif isinstance(item, _Points):
                drawn_by_pyvista = data.n_points
            else:
                drawn_by_pyvista = data.n_lines
            assert panel.counts[item.name] == drawn_by_pyvista > 0, item.name
    finally:
        plotter.close()


# ------------------------------------------------------------------- the selection and the arrows (step 3)
def rest_of(panel):
    """The patches of the rest of a selection (``outside="ghost"``): one path, at the level ``outside``."""
    return [p for p in panel.ax.patches if isinstance(p, PathPatch) and p.get_zorder() == 1.0 + LEVELS["outside"]]


def test_the_rest_of_a_selection_is_pale_grey():
    """``outside="ghost"`` (default): the cells not selected, in `Style.ghost_color` blended over the background at
    `Style.ghost_opacity` (opaque: the EPS has no transparency), one path behind the field, the limits those of the
    selection; those within ``bounds`` only; the whole model under a node set, whose flat view keeps its title and its
    colour bar at the bottom in the figure (its first layout collapsed before `_Panel.around`); ``outside="hidden"``
    and no ``on`` draw no rest."""
    scene = zones()
    near = scene.sets["cell"]["NEAR"]
    style = dj.view.Style(ghost_color="blue", ghost_opacity=0.5)
    _, panel = drawn(scene, field="energy", on="NEAR", style=style)
    assert panel.counts["cells"] == near.size == 2 and panel.counts["outside"] == scene.n_cells - 2 == 6
    (rest,) = rest_of(panel)
    assert to_hex(rest.get_facecolor(), keep_alpha=True) == "#8080ffff"
    assert np.count_nonzero(rest.get_path().codes == Curve.MOVETO) == 6
    assert rest.get_zorder() < panel.field_layer.get_zorder()
    x0, x1 = panel.ax.get_xlim()
    assert x1 < 2.0                                          # framed on the selection (column 0), not on the rest
    _, dark = drawn(scene, field="energy", on="NEAR", style=dataclasses.replace(style, background="black"))
    assert to_hex(rest_of(dark)[0].get_facecolor()) == "#000080"
    _, window = drawn(scene, field="energy", on="NEAR", bounds=(0.0, 2.0, 0.0, 2.0), warp=None)
    assert window.counts["outside"] == 4                    # columns 1 and 2, which touches x = 2
    with warnings.catch_warnings():                          # a flat view: the layout does not collapse
        warnings.simplefilter("error", UserWarning)
        fig, nodes = drawn(scene, field="von_mises", on="TOP")
    assert nodes.counts["outside"] == scene.n_cells and nodes.counts["lone"] == scene.sets["node"]["TOP"].size
    fig.draw_without_rendering()
    assert nodes.places["bar"] == "bottom" and all(fig.bbox.y0 <= label.get_window_extent().y0 for label in
                                                   nodes.bar.ax.get_xticklabels() + [nodes.bar.ax.xaxis.label])
    for options in ({"on": "NEAR", "outside": "hidden"}, {}):
        _, none = drawn(scene, field="energy", **options)
        assert "outside" not in none.counts and not rest_of(none)


def test_the_dots_and_lines_of_the_style(monkeypatch):
    """`Style.point_size` and `Style.line_width`, in points: the dots of the node sets and of the slave nodes, the
    lines of the master; 3 points and 1 point in a figure by default, also in the image of a 3D figure (in its
    pixels); the point cells beside nodes alone coloured by a field at 1.2 times a dot, as in pyvista; the two fields
    last in `Style`, so that a style given by position is read as before."""
    scene = planar_model()
    for style, dot, line in ((dj.view.Style(), figures.DOT, figures.LINE_WIDTH),
                             (dj.view.Style(point_size=5.0, line_width=0.4), 5.0, 0.4)):
        view = view_of(scene, sets=["TOP"], annotate="contacts", style=style)
        _, panel = figures._drawn_figure(view, 0, (3.5, None), 300, "auto")
        dots = [c for c in panel.ax.collections if isinstance(c, PathCollection)]
        assert len(dots) == 2 and all(np.allclose(c.get_sizes(), dot ** 2) for c in dots)       # TOP, slave nodes
        (master,) = [c for c in panel.ax.collections if isinstance(c, LineCollection)
                     and c.get_zorder() == 1.0 + LEVELS["contacts"]]
        assert np.allclose(master.get_linewidths(), line)
    with pytest.raises(ValueError, match="point_size"):
        dj.view.Style(point_size=0)
    with pytest.raises(ValueError, match="line_width"):
        dj.view.Style(line_width=-1.0)
    # the last fields: a Style given by position keeps the fields it had
    fields = [f.name for f in dataclasses.fields(dj.view.Style) if f.init]
    assert fields[-3:] == ["preamble", "point_size", "line_width"]
    # the point cells beside nodes alone coloured by a field: 1.2 times a dot, as pyvista draws them
    x = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0], [2, 1]], float)
    masses = Scene(x, {"quad4": [[0, 1, 2, 3]], "mass": [[4]]}, fields={"f": Field(x[:, 0], static=True)},
                   sets={"node": {"FAR": [5]}, "cell": {"BOTH": [0, 1]}}, meta={"dimension": 2})
    _, panel = drawn(masses, field="f", on=["BOTH", "FAR"], annotate=False)
    (dots,) = [c for c in panel.ax.collections if isinstance(c, PathCollection)]
    assert panel.counts["lone"] == 1 and np.allclose(dots.get_sizes(), (1.2 * figures.DOT) ** 2)
    # a 3D figure: pyvista's image drawn with the dots and the lines of a figure, in its pixels
    seen = []

    def image(view, size, step, axes):
        seen.append(view.style)
        axes.append(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)))
        return np.zeros((size[1], size[0], 4), np.uint8)

    monkeypatch.setattr(figures, "_image", image)
    drawn(beam_modes(), step=1, style=dj.view.Style(line_width=0.5))
    scale = round(3.5 * 300 * figures.OVERSAMPLE) / (3.5 * 72.0)
    assert seen[0].point_size == pytest.approx(figures.DOT * scale) and seen[0].line_width == pytest.approx(0.5 * scale)


def pyvista_count(plotter, item) -> int:
    """How many glyphs, dots or segments the actor of a primitive holds in pyvista (none: no actor)."""
    from dyna_jax.view._pyvista import _shape

    if item.name not in plotter.actors:
        return 0
    data = plotter.actors[item.name].mapper.dataset
    if isinstance(item, _Glyphs):
        return data.n_cells // _shape(item.shape, item.anchor).n_cells
    return data.n_points if isinstance(item, _Points) else data.n_lines


@pytest.mark.render
def test_the_figure_and_pyvista_draw_the_same_selection_and_arrows(plotters):
    """Under ``on=``, the figure draws as many cells, cells of the pale rest, nodes alone, sides between them and
    edges as pyvista's actors hold, and the same arrows: those of ``arrows=`` and the annotations, kept to the
    selection."""
    from dyna_jax.view._pyvista import _drawn

    scene = zones()
    cases = (({"field": "energy", "on": "NEAR", "edges": True}, 0),
             ({"field": "energy", "on": "NEAR", "outside": "hidden"}, 0),
             ({"field": "von_mises", "on": "TOP"}, 0),
             ({"field": "von_mises", "on": "disc", "arrows": "contact_force", "annotate": True}, 2),
             ({"field": None, "on": ["NEAR", "TOP"], "arrows": ["contact_force", "displacement"]}, 1))
    arrows = 0
    for options, step in cases:
        view = view_of(scene, **options)
        _, panel = figures._drawn_figure(view, step, (3.5, None), 300, "auto")
        plotter, _ = _drawn(view, (400, 300), step)
        try:
            actors = plotter.actors
            shown = actors["field" if view.field is not None else "mesh"].mapper.dataset
            types = np.asarray(shown.celltypes)
            assert panel.counts["cells"] == np.count_nonzero(types == 23), options              # the quad8
            assert panel.counts["lone"] == np.count_nonzero(types == 1), options
            assert panel.counts.get("lone segments", 0) == np.count_nonzero(types == 3), options
            rest = actors["outside"].mapper.dataset.n_cells if "outside" in actors else 0
            assert panel.counts.get("outside", 0) == rest, options
            if options.get("edges"):
                assert panel.counts["edges"] == actors["edges"].mapper.dataset.n_cells == 14
            for item in view.primitives(step):
                assert panel.counts[item.name] == pyvista_count(plotter, item), (options, item.name)
                arrows += panel.counts[item.name] if item.name.startswith("arrows ") else 0
        finally:
            plotter.close()
    assert arrows > 0
