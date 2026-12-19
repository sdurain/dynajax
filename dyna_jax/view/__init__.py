"""The viewer of dyna_jax: a model or its results drawn with pyvista, in the notebooks.

``scene`` (``_scene.py``) builds an ``exchange.Scene`` from a structure and a result; ``show``, ``shot`` and ``film``
(``_render.py``) draw a scene in the notebook, as an image and as a GIF:

    scene = dj.view.scene(structure)                      # the model of setup.build()
    scene = dj.view.scene(structure, result)              # the results, with the stresses of their values
    dj.view.show(scene)                                   # a PNG image in the cell; backend="html": vtk.js
    dj.view.show(scene, arrows=["loads", "imposed"])      # the loads and the imposed displacements as arrows
    dj.view.show(scene, frames=True)                      # the local frames of the materials and of the supports
    dj.view.show(scene, field="von_mises", bounds=(-1, 1, -1, 0.5), sliders=True)
    dj.view.shot(scene, "results/deformed.png", step=3, field="stress", component="yy")
    dj.view.film(scene, "results/sweep.gif")              # the steps; mode=k, images=36: the oscillation of a mode
    dj.exchange.write_scene(scene, "results/hertz.vtkhdf")                     # ParaView 5.12 or newer opens it

``Style`` says how a scene is drawn (fonts, colour bar, colours, legend), the option ``camera`` where it is seen
from (decision ``docs/decisions/2026-11-21-viewer-style-camera.md``):

    paper = dj.view.Style(font="serif", font_size=9, bar="bottom", names={"von_mises": "von Mises"})
    dj.view.shot(scene, "results/vm.png", field="von_mises", style=paper, camera={"azimuth": 30, "zoom": 1.5})

``figure`` gives the figure of matplotlib, vector in 2D, and ``shot`` writes it by its suffix (``.pdf``, ``.svg``,
``.eps``, ``.pgf`` for LaTeX; decision ``docs/decisions/2026-11-21-viewer-vector-figures.md``):

    dj.view.shot(scene, "results/vm.pdf", field="von_mises", bounds=ZOOM, style=paper)   # 3.5 inches wide
    dj.view.shot(scene, "results/vm.pgf", field="von_mises", size=(3.2, None))           # \\import{results/}{vm.pgf}
    fig = dj.view.figure(scene, field="von_mises", style=paper)   # a matplotlib Figure: fig.savefig(...), panels (ax=)

``mac_figure`` draws a MAC matrix (``analysis.mac``) in the format ``mac-squares`` (squares of side
0.8 x value in coolwarm, 12 x 12 in; task T02.13), a matplotlib Figure that a notebook displays:

    dj.view.mac_figure(dj.analysis.mac(fom.modes), title="AutoMAC of the FOM", xlabel="FOM mode",
                       ylabel="FOM mode").savefig("results/automac.pdf")

The options of ``show``, ``shot``, ``film`` and ``figure`` are the same in the four, keyword arguments of each with a
line of docstring (what an editor shows under the cursor; task E14). In detail:

* ``field``: the coloured field; ``"auto"`` (default): ``displacement``, or for a scene without it ``part``,
  ``material`` or ``cell_type``; None draws the mesh in grey.
* ``component``: a component of a vector (``"x"``, ``"y"``, ``"1"``) or of a tensor (``"yy"``, ``"xy"``), by name or
  position; None (default) colours a scalar, or the norm of a vector or a tensor.
* ``warp``: ``"auto"`` (default: the largest displacement takes ``WARP_FRACTION`` of the diagonal, per mode or over
  all the steps), a factor (1.0: the true displacements) or None (no deformation).
* ``cmap``: a colour map of matplotlib (default ``viridis``, ``tab10`` for categories).
* ``edges``: True draws the edges of the cells (of the skin in 3D, mid-side nodes included); ``"auto"`` (default): for
  a scene without displacement.
* ``clim``: (low, high), the colour range; default: over all the steps, per mode for modes (refused for a categorical
  field: one colour per category).
* ``title``: True (default: the title of the scene, the step, the amplification), False, or a text.
* ``bounds``: (xmin, xmax, ymin, ymax[, zmin, zmax]): the camera frames this box (a zoom on a contact).
* ``sets``: True (every node set and cell set of the scene), or regions by the rule of the regions of the library
  (``model._regions``, as ``on``): a name among the part paths (an assembly takes its parts), the cell sets and the
  node sets, ``("part", path)``, ``("cell", name)``, ``("node", name)``, or a list of them. A node set is drawn as
  dots, a cell set or a part in colour (on a grey mesh when no field is given).
* ``annotate``: ``"auto"`` (default: everything the scene holds for a scene without displacement, nothing for a
  result), True, False, or kinds among ``ANNOTATIONS``: supports (``"fixed"``, a cone per blocked component),
  contacts (``"contacts"``: slave nodes, master facets or rigid plane). The loads and the imposed displacements are
  arrows: ``arrows="loads"``, ``arrows="imposed"``.
* ``labels``: ``"nodes"`` or ``"cells"`` draws their numbers (indices of the scene), at most ``LABELS_MAX`` in view.
* ``style``: a ``Style``, how the scene is drawn: fonts, colour bar, colours, legend, the size of the dots and the
  width of the lines (default ``Style()``); the html page writes its title and legends in its font, size and
  colours, while vtk.js draws its colour bar in its own font, and a transparent background is white there.
* ``camera``: a view among ``VIEWS`` (``"xy"``, ``"xz"``, ``"yz"``, ``"iso"``, the default in 3D), ``{"view",
  "azimuth", "elevation", "roll", "zoom"}`` (degrees; applied after the framing, in that order; zoom > 1 comes
  closer), or an exact camera ``{"position", "focal_point", "up", "parallel"}`` (up (0, 0, 1) by default; ``zoom``
  too); a 2D scene takes ``"xy"`` and ``zoom`` only. ``film`` and the sliders frame every step, then apply it.
* ``on``: restricts the drawing to a selection: a region, by the rule of the regions of the library
  (``model._regions``): a name, searched among the part paths (exact, or a prefix up to a ``/``: an assembly takes
  its parts), the cell sets and the node sets (a name found in several that do not give the same items is a
  ValueError that lists the explicit forms); ``("part", path)``, ``("cell", name)``, ``("node", name)``; or
  ``(categorical field, category)`` such as ``("material", "Steel")``; or a list of these, their union. Selected
  cells bring their nodes; a node set gives its nodes only, drawn as dots and the segments between them (a node field
  coloured on them, as ``contact_pressure``). The field, the edges, the sets, the annotations, the arrows and the
  numbers keep to the selection; the colour range, the length of the arrows and the framing are those of the
  selection (unless ``clim``, ``bounds`` or an exact ``camera``).
* ``outside``: what becomes of the rest of the model under ``on``: ``"ghost"`` (default), drawn in a pale grey
  (``Style.ghost_color``, ``Style.ghost_opacity``); ``"hidden"``, not drawn.
* ``arrows``: vector fields on the nodes drawn as arrows (their first ``dimension`` components): a field name
  (``"contact_force"``), ``{"field", "scale", "color", "anchor"}``, or a list of these. On the nodes where the norm
  passes 1e-12 of its largest; ``scale="auto"`` (default) draws the largest arrow, over the steps (per mode for
  modes) and the phases, 2.5 reference lengths, a number is a length per unit of the field; ``anchor`` ``"tip"`` (the
  forces: ``loads``, ``reactions``, ``contact_force``: the arrow ends on its node) or ``"tail"`` (the others,
  ``imposed`` among them); one ``color`` (default ``Style.colors`` of the field, red loads and orange imposed
  displacements, else in turn among ``ARROW_COLORS``), and an entry of the legend with the largest value at the step.
  They follow the phase of a mode, the steps of ``film`` and the sliders.
* ``frames``: the local frames of the model (``Setup.frame``) that a material (``assign(..., frame=)``) or a support
  (``displacement``, ``force``, ``initial_velocity`` with ``frame=``) uses, as three arrows each, x' red, y' green,
  z' blue (the colours of the triad): True (all of them), a name or a list of names. A frame of a material: at the
  centre of a sample of its cells (at most 200, evenly spread in the order of the cells; ``view.scene(structure,
  frames=n)`` sets the bound, None keeps none; a cylindrical frame is evaluated at each centre: its radial and
  tangential directions turn from one cell to the next); a frame of the supports: at its nodes. In 2D two arrows (the
  axes in the plane of the view: x' and y' in plane, the radius x' and the axis z' in axisymmetry); on a deformed
  shape the arrows start from the displaced centres and nodes and keep the axes of the model (they do not turn with
  the deformation); a 3D mesh with the frames of its materials is drawn at 0.35 opacity, their arrows being inside
  its cells; the legend gives ``frame <name> (count)``. The length is 1.2 reference lengths. The scene holds them in
  ``meta["frames"]`` (decision ``docs/decisions/2026-12-15-view-frames.md``).
* ``triad``: True (default) draws the x, y, z axes (red, green, blue) in a corner: the lower left, or the lower right
  when ``Style(legend="lower left")`` puts the legend there; the legend ``"auto"`` and the framing keep clear of it.
  In the html page it turns with the view (vtk.js draws no letters); in ``figure`` it is vector arrows with their
  letters, x and y in 2D, x, y and z in 3D as the camera sees them.

``show(backend="html")`` is an interactive vtk.js page in the cell (trame-pyvista, extra ``notebooks``): it turns and
zooms in VSCode without a port; its title and legends are written in HTML above the view; about 1 MB and more per
view (vtk.js is embedded), no ``labels``. A 2D scene turned there is seen from both sides, its supports and arrows on
their nodes. ``sliders=True`` adds ipywidgets sliders (extra ``notebooks``): the step or the mode, the amplification
of the deformed shape (a factor of ``warp``) and, for a mode, its phase in degrees; each move renders a new image,
the camera framing the deformed shapes of every step and phase at the amplification chosen.

LaTeX: in a PGF file of ``shot`` or ``figure`` (``\\import{results/}{fig.pgf}``, with ``\\usepackage{pgf}`` and
``\\usepackage{import}``) the texts take the font of the document, and every text the viewer writes (names of fields,
sets, categories, units, the legend) is escaped, its numbers in ``$...$``; the texts given (``title=``,
``Style.names``) pass as they are, so formulas work. ``Style(latex=True)`` typesets the texts of every format with
LaTeX (usetex: the PDF keeps its vector shading; a PNG and the notebook's display need dvipng); ``Style.preamble``
loads the packages those texts need (also in the document, for a PGF file). A ``.pgf`` is measured by
``Style.texsystem`` (pdflatex), a RuntimeError without it; the image of its field is written beside it
(``<name>-img0.png``). With ``ax=``, the caller's rcParams rule the writing of ``figure``; the LaTeX settings of the
style apply where the caller left matplotlib's defaults, and the panels of one figure share them.

The package sits at the top of the layers, beside ``doe`` (``.importlinter``, ``docs/architecture.md``).
pyvista, vtk, h5py, matplotlib, trame and ipywidgets are optional (extras ``view`` and ``notebooks``) and are imported
inside the functions that use them, never at the import of the package: ``import dyna_jax`` loads none of
them (decision ``docs/decisions/2026-11-20-viewer-pyvista.md``).
"""
from dyna_jax.view._look import Style
from dyna_jax.view._mac import mac_figure
from dyna_jax.view._render import figure, film, shot, show
from dyna_jax.view._scene import scene

__all__ = ["Style", "figure", "film", "mac_figure", "scene", "shot", "show"]
