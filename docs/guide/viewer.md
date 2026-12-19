# The viewer

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## figure

The ``matplotlib.figure.Figure`` of a step, for a paper: vector in 2D, an image of pyvista in 3D, its title,
colour bar and legend vector. ``fig.savefig`` writes it to PDF, SVG, EPS or PGF (LaTeX); `shot` does it by the
suffix. The options in detail, and LaTeX: ``help(dj.view)``.

Parameters
----------
scene : Scene
    What to draw: ``dj.view.scene(model)``, or ``dj.view.scene(model, result)`` for the results.
step : int, default 0
    The step drawn: a load case, a mode or an instant, counted from 0.
size : (width, height), default (3.5, None)
    In inches (at most 50); a height None follows the proportions of the view. 3.5: a column of a paper.
dpi : float, default 300
    The resolution of what becomes an image: the shaded field, or the 3D view.
raster : "auto" or bool, default "auto"
    What becomes an image in the file: "auto", the shaded field in SVG and PGF only; True, the field in every
    format; False, nothing (2D only). Edges, arrows, texts and the colour bar stay vector.
ax : matplotlib Axes or None, default None
    Draw in this Axes (a panel of a figure of yours), whose figure is returned; ``size`` and ``dpi`` are then
    left out.
field : str or None, default "auto"
    The field coloured on the mesh: "displacement", "von_mises", "stress", "material", "part"...
    "auto": the displacement of a result, else the parts or the materials. None: a grey mesh.
component : str, int or None, default None
    A component of a vector or tensor field: "x", "y", "z", "yy", "xy"..., or its index.
    None: the magnitude.
warp : float, "auto" or None, default "auto"
    The scale of the deformed shape. "auto": the largest displacement drawn at 10 % of the size of
    the model. 1.0: true scale. None: undeformed.
cmap : str or None, default None
    A colour map of matplotlib ("viridis", "coolwarm", "Reds"...). None: viridis, tab10 for categories.
edges : bool or "auto", default "auto"
    Draw the edges of the cells. "auto": on a model, not on a result.
clim : (low, high) or None, default None
    The colour range. None: the range over all the steps (per mode for modes).
title : bool or str, default True
    True: the title of the scene, the step and the amplification. False: no title. A text: that title.
bounds : (xmin, xmax, ymin, ymax[, zmin, zmax]) or None, default None
    Zoom on this box.
sets : bool, str, tuple, list or None, default None
    Highlight sets: node sets as dots, cell sets and parts in colour. A name, ("node", name),
    ("cell", name), ("part", path), a list of them, or True for all of them.
annotate : "auto", bool, str or list, default "auto"
    Draw the supports ("fixed": a cone per blocked direction) and the contacts ("contacts").
    "auto": on a model, not on a result.
labels : "nodes", "cells" or None, default None
    Write the numbers of the nodes or of the cells (at most 1000 in view: zoom in with ``bounds``).
style : Style or None, default None
    How it looks: fonts, colours, colour bar, legend, background: ``dj.view.Style(...)``.
camera : str, dict or None, default None
    Where it is seen from: "iso" (3D default), "xy" (2D), "xz", "yz"; or {"view", "azimuth",
    "elevation", "roll", "zoom"} (degrees; zoom > 1 comes closer); or {"position", "focal_point", "up"}.
on : str, tuple, list or None, default None
    Draw only part of the model: a part, a cell set or a node set by its name, ("material", "Steel"),
    or a list of them.
outside : "ghost" or "hidden", default "ghost"
    With ``on``: the rest of the model in pale grey ("ghost") or not drawn ("hidden").
arrows : str, dict, list or None, default None
    Vector fields drawn as arrows on the nodes: "loads", "imposed", "reactions", "contact_force"...;
    or {"field": name, "scale": "auto" or a length per unit, "color": a colour, "anchor": "tip" or "tail"};
    or a list of them.
frames : bool, str, list or None, default None
    Draw the local frames of the model (``Setup.frame``) as three arrows, x' red, y' green, z' blue: True
    for all of them, a name, or a list of names. A frame of a material: at the centre of a sample of its
    cells; of a support: at its nodes (at most 200 of each: ``dj.view.scene(..., frames=200)``).
triad : bool, default True
    Show the x, y, z axes in a corner.

## film

Write a GIF: the steps one after the other, or the oscillation of modes. The camera frames every image, the
colour range is fixed; no transparent background (a GIF has none), no MP4 (ffmpeg is under the GPL). Returns
the path, or with ``path=None`` an ``IPython.display.Image`` of the GIF, which a notebook plays without a file. Several modes (``mode=[0, 1]``) are drawn side by side in each image, one panel each, with one
colour range (the widest of their ranges, unless ``clim`` is given) and one frame, each panel its own deformed
scale and each in phase with the first (its oscillation shifted by -arg(<z_1, z_k>), z = Re + i Im of the
displacement: the scene turns each mode by its own phase, defined up to pi); ``panels`` titles them (the
operating shapes of a full and a reduced model: ``docs/guide/spectral-analyses.md#operating_shapes``). The
options in detail: ``help(dj.view)``.

Parameters
----------
scene : Scene
    What to draw: ``dj.view.scene(model, result)``.
path : str, Path or None
    The .gif file to write. None: no file, an ``IPython.display.Image`` of the GIF that a notebook plays.
steps : list of int or None, default None
    The steps filmed, in this order. None: all of them.
mode : int, list of int or None, default None
    Film the oscillation of this step (a mode), ``Re cos p - Im sin p``, in place of a sweep of the steps. A list:
    these modes side by side, in one colour range and one frame, in phase with the first.
images : int, default 36
    With ``mode``: the images of one period.
cycles : int, default 1
    With ``mode``: the periods filmed.
fps : float, default 12
    Images per second.
size : (width, height), default (960, 720)
    The size of the images in pixels (of each panel).
panels : list of str or None, default None
    With a list of modes: the title of each panel (``"FOM"``, ``"ROM"``), in place of that of the scene.
field : str or None, default "auto"
    The field coloured on the mesh: "displacement", "von_mises", "stress", "material", "part"...
    "auto": the displacement of a result, else the parts or the materials. None: a grey mesh.
component : str, int or None, default None
    A component of a vector or tensor field: "x", "y", "z", "yy", "xy"..., or its index.
    None: the magnitude.
warp : float, "auto" or None, default "auto"
    The scale of the deformed shape. "auto": the largest displacement drawn at 10 % of the size of
    the model. 1.0: true scale. None: undeformed.
cmap : str or None, default None
    A colour map of matplotlib ("viridis", "coolwarm", "Reds"...). None: viridis, tab10 for categories.
edges : bool or "auto", default "auto"
    Draw the edges of the cells. "auto": on a model, not on a result.
clim : (low, high) or None, default None
    The colour range. None: the range over all the steps (per mode for modes).
title : bool or str, default True
    True: the title of the scene, the step and the amplification. False: no title. A text: that title.
bounds : (xmin, xmax, ymin, ymax[, zmin, zmax]) or None, default None
    Zoom on this box.
sets : bool, str, tuple, list or None, default None
    Highlight sets: node sets as dots, cell sets and parts in colour. A name, ("node", name),
    ("cell", name), ("part", path), a list of them, or True for all of them.
annotate : "auto", bool, str or list, default "auto"
    Draw the supports ("fixed": a cone per blocked direction) and the contacts ("contacts").
    "auto": on a model, not on a result.
labels : "nodes", "cells" or None, default None
    Write the numbers of the nodes or of the cells (at most 1000 in view: zoom in with ``bounds``).
style : Style or None, default None
    How it looks: fonts, colours, colour bar, legend, background: ``dj.view.Style(...)``.
camera : str, dict or None, default None
    Where it is seen from: "iso" (3D default), "xy" (2D), "xz", "yz"; or {"view", "azimuth",
    "elevation", "roll", "zoom"} (degrees; zoom > 1 comes closer); or {"position", "focal_point", "up"}.
on : str, tuple, list or None, default None
    Draw only part of the model: a part, a cell set or a node set by its name, ("material", "Steel"),
    or a list of them.
outside : "ghost" or "hidden", default "ghost"
    With ``on``: the rest of the model in pale grey ("ghost") or not drawn ("hidden").
arrows : str, dict, list or None, default None
    Vector fields drawn as arrows on the nodes: "loads", "imposed", "reactions", "contact_force"...;
    or {"field": name, "scale": "auto" or a length per unit, "color": a colour, "anchor": "tip" or "tail"};
    or a list of them.
frames : bool, str, list or None, default None
    Draw the local frames of the model (``Setup.frame``) as three arrows, x' red, y' green, z' blue: True
    for all of them, a name, or a list of names. A frame of a material: at the centre of a sample of its
    cells; of a support: at its nodes (at most 200 of each: ``dj.view.scene(..., frames=200)``).
triad : bool, default True
    Show the x, y, z axes in a corner.

## mac_figure

A MAC matrix (``analysis.mac``) drawn in the format of the app, its preset ``mac-squares`` (``hytwin_blocks/
figures.py``), which is the author's script: on 12 x 12 in at
100 dpi, a square per value, of side 0.8 x value and centred in its cell, coloured by ``coolwarm`` on [0, 1], its
edge black on 0.5 pt (the author, 17/12/2026; the setting ``edge`` of the app); ticks 1 to m at 14 pt, title 18 pt,
axis labels 14 pt, the colour bar "MAC Value" (``fraction=0.046``, ``pad=0.04``, ticks 12 pt), the first row at
the top, ``tight_layout``. A test draws the author's script beside it: the same image, pixel for pixel.

Parameters
----------
matrix : the MAC [m_rows, m_columns], real finite values (a NaN, from a zero mode, is refused)
title : the title (18 pt), or None (the default): none
xlabel : the label of the columns, the modes of the second argument of ``analysis.mac`` (default "Experimental
    mode", that of the app)
ylabel : the label of the rows, the modes of its first argument (default "Numerical mode")
cmap : a colour map of matplotlib on [0, 1] (default "coolwarm")
scale : the side of the square of a MAC of 1, in cells, in (0, 1] (default 0.8)
edgecolor : the edge of the squares (default "black"): a colour of matplotlib, or "face" for the colour of the
    square, which is what the script draws (its ``color=`` overrides its ``edgecolor='black'``)
linewidth : the width of the edges, pt (default 0.5)
title_size, label_size, tick_size : the font sizes of the title, the axis labels and the mode numbers, pt
    (defaults 18, 14, 14)
bar_label : the label of the colour bar (default "MAC Value"), or None: none
bar_label_size, bar_tick_size : the font sizes of that label and of the numbers of the bar, pt (defaults 10, 12)
size : (width, height) in inches, or None (the default): 12 x 12; left out with ``ax``
dpi : the resolution of the figure, of a PNG written (default 100); left out with ``ax``
ax : a matplotlib Axes (2D) of a figure of yours: the squares there, its figure returned, its layout kept
path : a file where the figure is written, its format by the suffix (.pdf, .svg, .png, .pgf), or None (the
    default): not written

Every default is the format of the app: change one keyword, the rest stays. For many modes (50 and more on
12 in), a smaller ``tick_size`` keeps the numbers apart::

    dj.view.mac_figure(auto, title="AutoMAC of the FOM", xlabel="FOM mode", ylabel="FOM mode", tick_size=8,
                       path="results/automac.pdf")

Returns the matplotlib ``Figure``, which a notebook displays as is (without pyplot) and ``fig.savefig`` writes
(PDF, SVG, PNG, PGF). Two MAC side by side::

    from matplotlib.figure import Figure
    fig = Figure(figsize=(24, 12), layout="constrained")
    left, right = fig.subplots(1, 2)
    dj.view.mac_figure(dj.analysis.mac(fom_shapes), ax=left, title="AutoMAC", xlabel="FOM mode",
                       ylabel="FOM mode")
    dj.view.mac_figure(dj.analysis.mac(fom_shapes, rom_shapes), ax=right, title="FOM / ROM",
                       xlabel="ROM mode", ylabel="FOM mode")

## scene

The `exchange.Scene` of a model or of its results: the mesh, its sets, the fields of the model and those
of the result, one step per case, mode or instant.

Parameters
----------
structure : the `model.Structure` of ``setup.build()``: its mesh (``structure.mesh``: the nodes, the cells, the
    node sets and the element sets of the scene), its tree (``structure.tree``), its declarations and its
    values. Or a `model.Mesh` alone, without result: its cells and its sets (and its parts with ``tree=``)
result : None (the model alone), or
    * a `analysis.StaticResult`, or several grouped by ``jax.vmap`` (a leading axis of cases): a step per
      case, the fields ``displacement``, ``reactions`` and, with contact, ``contact_force``,
      ``contact_gap``, ``contact_pressure`` (NaN on the nodes of no pair: drawn grey), ``contact_status``
      (``("open", "closed", "stuck", "sliding")``, -1 on the nodes of no pair: open where the pressure is
      zero, else closed without friction, stuck or sliding with it), ``contact_traction`` (the tangential
      traction on the slave, zero without friction) and ``contact_slip`` (the slip of the pair: its plastic
      slip with friction, its tangential motion without), both [d] and NaN on the nodes of no pair; the Newton
      iterations in the data of each step. A node in several pairs shows the smallest gap and the largest
      pressure, and the status, traction and slip of its pair of largest pressure. The values of the result
      (``result.values``, per case under ``jax.vmap``) merged with the declared ones (``structure.values``)
      give its stresses, its loads, its imposed displacements and its rigid masters: they are never given
      twice;
    * a `analysis.StaticResult` of a load path (``static_analysis(structure, values, path)``, one case): a step
      per increment, numbered 1, 2, ... (kind ``"increment"``), the same fields; each increment takes the
      values of the result with its slice of the path (``result.path``), so that the loads, the imposed
      displacements and the rigid masters follow the path. Several cases on a path (``jax.vmap``) are refused
      (one scene per case: ``jax.tree.map(lambda a: a[i], result)``), as one increment taken out of a path
      (draw the path: a step per increment);
    * a `analysis.ModalResult`, its modes [n_free, k] on the free dofs of ``structure``: a step per mode
      (1, 2, ...), its frequency and eigenvalue in the data of the step. Complex modes (the modes of a
      first-order system, lambda = sigma + i omega, frequencies omega / 2 pi, in a ``ModalResult`` built by
      the caller): each mode turned by the phase that makes it the most real (hytwin's rotation), its real
      part in ``displacement`` and its imaginary part in ``displacement_imag`` (the motion at the phase p is
      Re cos p - Im sin p); with complex eigenvalues, the data of a step hold ``growth_rate`` (sigma),
      ``damping_ratio`` (-sigma / |lambda|) and ``unstable`` (-damping_ratio > 1e-6) instead of the
      eigenvalue;
    * a `analysis.TransientResult` (``transient_analysis``, one case, without ``observe``): a step per instant of
      its path (``result.time``, kind ``"time"``), the fields ``displacement``, ``velocity``, ``acceleration``
      and ``reactions`` and, with contact, the contact fields above (from ``result.contact``, at each instant);
      the data of each instant hold its Newton iterations and steps since the previous one (``iterations``,
      ``steps``) and its energies (``energy``: ``result.energy`` at the instant); each instant takes the values
      of the result with the path there, so that the loads, the imposed displacements and the rigid masters
      follow the path. A run stopped by a failure (``transient_settings(throw=False)``: its fields NaN from the
      instant of the step that failed) gives the instants before it (every field finite), its status in
      ``meta["steps"]["status"]`` (a WARNING says so; ``point_data`` and ``cell_data`` over the steps then
      give those instants only); refused: a result with ``observe`` (no field: run it without, the observations stay
      in ``result.observed``), several cases (``jax.vmap``: one scene per case, ``jax.tree.map(lambda a: a[i],
      result)``).

    A `analysis.StaticResult` and a `analysis.TransientResult` give the fields ``stress``, ``strain`` ([3, 3]),
    ``von_mises``, ``principal`` ([3], largest first) and ``pressure`` (-tr(sigma) / 3) of each step, at the
    nodes (`model.Structure.stress_state`), with their values. A modal result keeps no values (its operators K, M
    were given to the analysis): its scene has no stress, which neither a wrong value nor the memory of every
    mode would give; ``structure.stress_state(u, values)`` computes those of a
    mode with the values of its analysis, and ``point_data=`` adds them under other names
steps : the cases of a `analysis.StaticResult` grouped by ``jax.vmap``, or the increments of a load path: None
    (the cases 0, 1, ...; the increments 1, 2, ...), their values [n_steps] or ``{name: values [n_steps]}``
    (``{"delta": deltas}``: the label of the steps, and the value of each in its data), or the name of a value
    of the result (``steps="press.y"``: its values, from ``result.values`` for cases, from ``result.path`` for
    increments: one number each). Increasing values are the step values; others leave the case or increment
    numbers there (ParaView animates the steps by value). Refused for modes and instants, numbered by the
    result, and without result
tree : a `model.ProductTree`, with a mesh alone (a structure has its own, ``structure.tree``)
point_data, cell_data : ``{name: values}``, more fields on the nodes or the cells, kept as they are: values
    [n_steps, n, ...] over the steps of the scene, [n, ...] once for all (an `exchange.Field` to say it
    otherwise); a name of the fields of the scene (the schema's) is refused, and one name in both
frames : the most samples kept of each local frame of the structure (``Setup.frame``), default
    `FRAMES_MAX` (200); None keeps none. The frames that an assignment (``assign(..., frame=)``) or a support
    (``displacement``, ``force``, ``initial_velocity`` with ``frame=``) names are written in
    ``meta["frames"]``, which ``view.show(scene, frames=)`` draws

Returns
-------
`exchange.Scene`: ``cell_type`` (the types of the cells) always, and

* with a tree: ``part`` (the part paths, ``ProductTree.part_index``: a cell in several parts takes the first in
  the order of the tree, -1 in none) and ``material`` (the material of each cell: the one the structure
  resolved, ``Setup.material``, for a structure; that of its part in the tree for a mesh alone);
* with a structure: ``fixed`` (int8 [n_nodes, d], 1 for a prescribed component: the supports and the imposed
  displacements of ``Setup.displacement``; those in a frame are in ``meta["supports"]``, ``{"nodes": [m],
  "directions": [m, d]}``, the direction that each one holds, when there are any); for the model alone, a static and
  a transient result, ``loads`` (the external forces of the declarations, its forces, pressures and gravities, on
  every dof [n_nodes, d], the prescribed ones included) and ``imposed`` (the values of the displacements on the dofs
  they prescribe, zero elsewhere), each when it is not zero, once for all or over the steps when the values of the
  cases, the increments or the instants change it; ``meta["contacts"]``, the slave nodes, the master's facets or its
  rigid plane, sphere or cylinder, the penalty, the method, the sliding and the friction coefficient (None without
  friction): the values of a result of one case, the declared ones for several cases, increments or instants,
  with the rigid master of each step (``master["steps"]``) when the steps move it;
* the fields of the result above;

and ``meta`` with ``frames`` (the local frames that a material or a support names, a list of items ``name``,
``kind`` ``"material"`` or ``"support"``, ``cells`` [m] (global indices) or ``nodes`` [m] of the samples and
``axes`` [m, k, d], the rows x', y', z' of the frame there in global components; at most ``frames=`` samples
of each, `_frames_meta`; absent without), ``dimension`` (that of the structure; for a mesh, 2 when every node lies
in z = 0),
``hypothesis`` (the formulation of a planar structure whose elements share one), ``steps`` (``kind``
``"case"``, ``"increment"``, ``"mode"`` or ``"time"``, ``label``, ``unit`` and ``data``; ``status`` for a
transient run stopped by a failure) and ``contacts``. Vectors have d components (x, y; r, z in
axisymmetry). No unit is written: those of the mesh and of the values. Draw it with ``view.show`` (the loads
and the imposed displacements as arrows: ``arrows="loads"``), write it with ``exchange.write_scene``.

## shot

Write a step to a file: an image (PNG, JPEG...) rendered by pyvista or, by the suffix of ``path``, a vector
figure (PDF, SVG, EPS, or PGF for LaTeX) drawn by matplotlib, as `figure`. Returns the path. The options in
detail: ``help(dj.view)``.

Parameters
----------
scene : Scene
    What to draw: ``dj.view.scene(model)``, or ``dj.view.scene(model, result)`` for the results.
path : str or Path
    The file to write; its suffix says its format.
step : int, default 0
    The step drawn: a load case, a mode or an instant, counted from 0.
size : (width, height) or None, default None
    In pixels for an image (default (1600, 1200)); in inches for a vector figure (default (3.5, None): a
    column of a paper, the height following the view).
dpi : float or None, default None
    Vector figures only: the resolution of what becomes an image in them (default 300).
raster : "auto", bool or None, default None
    Vector figures only: what becomes an image in them, as in `figure` (default "auto").
field : str or None, default "auto"
    The field coloured on the mesh: "displacement", "von_mises", "stress", "material", "part"...
    "auto": the displacement of a result, else the parts or the materials. None: a grey mesh.
component : str, int or None, default None
    A component of a vector or tensor field: "x", "y", "z", "yy", "xy"..., or its index.
    None: the magnitude.
warp : float, "auto" or None, default "auto"
    The scale of the deformed shape. "auto": the largest displacement drawn at 10 % of the size of
    the model. 1.0: true scale. None: undeformed.
cmap : str or None, default None
    A colour map of matplotlib ("viridis", "coolwarm", "Reds"...). None: viridis, tab10 for categories.
edges : bool or "auto", default "auto"
    Draw the edges of the cells. "auto": on a model, not on a result.
clim : (low, high) or None, default None
    The colour range. None: the range over all the steps (per mode for modes).
title : bool or str, default True
    True: the title of the scene, the step and the amplification. False: no title. A text: that title.
bounds : (xmin, xmax, ymin, ymax[, zmin, zmax]) or None, default None
    Zoom on this box.
sets : bool, str, tuple, list or None, default None
    Highlight sets: node sets as dots, cell sets and parts in colour. A name, ("node", name),
    ("cell", name), ("part", path), a list of them, or True for all of them.
annotate : "auto", bool, str or list, default "auto"
    Draw the supports ("fixed": a cone per blocked direction) and the contacts ("contacts").
    "auto": on a model, not on a result.
labels : "nodes", "cells" or None, default None
    Write the numbers of the nodes or of the cells (at most 1000 in view: zoom in with ``bounds``).
style : Style or None, default None
    How it looks: fonts, colours, colour bar, legend, background: ``dj.view.Style(...)``.
camera : str, dict or None, default None
    Where it is seen from: "iso" (3D default), "xy" (2D), "xz", "yz"; or {"view", "azimuth",
    "elevation", "roll", "zoom"} (degrees; zoom > 1 comes closer); or {"position", "focal_point", "up"}.
on : str, tuple, list or None, default None
    Draw only part of the model: a part, a cell set or a node set by its name, ("material", "Steel"),
    or a list of them.
outside : "ghost" or "hidden", default "ghost"
    With ``on``: the rest of the model in pale grey ("ghost") or not drawn ("hidden").
arrows : str, dict, list or None, default None
    Vector fields drawn as arrows on the nodes: "loads", "imposed", "reactions", "contact_force"...;
    or {"field": name, "scale": "auto" or a length per unit, "color": a colour, "anchor": "tip" or "tail"};
    or a list of them.
frames : bool, str, list or None, default None
    Draw the local frames of the model (``Setup.frame``) as three arrows, x' red, y' green, z' blue: True
    for all of them, a name, or a list of names. A frame of a material: at the centre of a sample of its
    cells; of a support: at its nodes (at most 200 of each: ``dj.view.scene(..., frames=200)``).
triad : bool, default True
    Show the x, y, z axes in a corner.

## show

Display a scene in the notebook: an image, or an interactive view that turns and zooms. The options in
detail: ``help(dj.view)``.

Parameters
----------
scene : Scene
    What to draw: ``dj.view.scene(model)``, or ``dj.view.scene(model, result)`` for the results.
step : int, default 0
    The step drawn first: a load case, a mode or an instant, counted from 0.
backend : "static" or "html", default "static"
    "static": a PNG image. "html": an interactive view in the cell (turn, zoom, pan; about 1 MB; no
    ``labels``).
sliders : bool, default False
    Add sliders for the step, the amplification and the phase of a mode (with "static").
size : (width, height), default (1024, 768)
    The size of the image in pixels.
field : str or None, default "auto"
    The field coloured on the mesh: "displacement", "von_mises", "stress", "material", "part"...
    "auto": the displacement of a result, else the parts or the materials. None: a grey mesh.
component : str, int or None, default None
    A component of a vector or tensor field: "x", "y", "z", "yy", "xy"..., or its index.
    None: the magnitude.
warp : float, "auto" or None, default "auto"
    The scale of the deformed shape. "auto": the largest displacement drawn at 10 % of the size of
    the model. 1.0: true scale. None: undeformed.
cmap : str or None, default None
    A colour map of matplotlib ("viridis", "coolwarm", "Reds"...). None: viridis, tab10 for categories.
edges : bool or "auto", default "auto"
    Draw the edges of the cells. "auto": on a model, not on a result.
clim : (low, high) or None, default None
    The colour range. None: the range over all the steps (per mode for modes).
title : bool or str, default True
    True: the title of the scene, the step and the amplification. False: no title. A text: that title.
bounds : (xmin, xmax, ymin, ymax[, zmin, zmax]) or None, default None
    Zoom on this box.
sets : bool, str, tuple, list or None, default None
    Highlight sets: node sets as dots, cell sets and parts in colour. A name, ("node", name),
    ("cell", name), ("part", path), a list of them, or True for all of them.
annotate : "auto", bool, str or list, default "auto"
    Draw the supports ("fixed": a cone per blocked direction) and the contacts ("contacts").
    "auto": on a model, not on a result.
labels : "nodes", "cells" or None, default None
    Write the numbers of the nodes or of the cells (at most 1000 in view: zoom in with ``bounds``).
style : Style or None, default None
    How it looks: fonts, colours, colour bar, legend, background: ``dj.view.Style(...)``.
camera : str, dict or None, default None
    Where it is seen from: "iso" (3D default), "xy" (2D), "xz", "yz"; or {"view", "azimuth",
    "elevation", "roll", "zoom"} (degrees; zoom > 1 comes closer); or {"position", "focal_point", "up"}.
on : str, tuple, list or None, default None
    Draw only part of the model: a part, a cell set or a node set by its name, ("material", "Steel"),
    or a list of them.
outside : "ghost" or "hidden", default "ghost"
    With ``on``: the rest of the model in pale grey ("ghost") or not drawn ("hidden").
arrows : str, dict, list or None, default None
    Vector fields drawn as arrows on the nodes: "loads", "imposed", "reactions", "contact_force"...;
    or {"field": name, "scale": "auto" or a length per unit, "color": a colour, "anchor": "tip" or "tail"};
    or a list of them.
frames : bool, str, list or None, default None
    Draw the local frames of the model (``Setup.frame``) as three arrows, x' red, y' green, z' blue: True
    for all of them, a name, or a list of names. A frame of a material: at the centre of a sample of its
    cells; of a support: at its nodes (at most 200 of each: ``dj.view.scene(..., frames=200)``).
triad : bool, default True
    Show the x, y, z axes in a corner.
