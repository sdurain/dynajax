"""The figure of a MAC matrix in the format ``mac-squares``, ``view.mac_figure`` (task T02.13).

Decision ``docs/decisions/2026-12-17-mac.md``. The format is the preset ``mac-squares`` of the app
(``hytwin_blocks/figures.py``), the author's script: on 12 x 12
in, a square per value of side 0.8 x value, centred in its cell, in ``coolwarm`` on [0, 1], its edge black on 0.5 pt
(the author, 17/12/2026: the setting ``edge`` of the app; ``edgecolor="face"``: in its own colour, as the script
draws); ticks 1 to m at 14 pt; title 18 pt; axis labels 14 pt; the colour bar "MAC Value" (fraction 0.046, pad 0.04,
ticks 12 pt); the first row at the top. matplotlib is imported inside the function (``view/__init__.py``).
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

#: The colour bar of ``mac-squares`` in the app: its share of the axes and its gap.
BAR = {"fraction": 0.046, "pad": 0.04}


def mac_figure(matrix: np.ndarray, *, title: str | None = None, xlabel: str = "Experimental mode",
               ylabel: str = "Numerical mode", cmap: str = "coolwarm", scale: float = 0.8, edgecolor: str = "black",
               linewidth: float = 0.5, title_size: float = 18.0, label_size: float = 14.0, tick_size: float = 14.0,
               bar_label: str | None = "MAC Value", bar_label_size: float = 10.0, bar_tick_size: float = 12.0,
               size: tuple[float, float] | None = None, dpi: float = 100.0, ax: matplotlib.axes.Axes | None = None,
               path: str | os.PathLike | None = None) -> matplotlib.figure.Figure:
    """Draw a MAC matrix in the format ``mac-squares``: a square of side 0.8 x value per cell.

    Parameters
    ----------
    matrix : array [m_rows, m_columns]
        The MAC, values in [0, 1] (`analysis.mac`): row i at the top is drawn first.
    title : str or None, default None
        The title. None: no title.
    xlabel : str, default "Experimental mode"
        The label of the columns (the modes of the second argument of `analysis.mac`).
    ylabel : str, default "Numerical mode"
        The label of the rows (the modes of its first argument).
    cmap : str, default "coolwarm"
        A colour map of matplotlib, on [0, 1].
    scale : float, default 0.8
        The side of the square of a MAC of 1, in cells, in (0, 1].
    edgecolor : str, default "black"
        The edge of the squares: a colour of matplotlib, or "face" for the colour of the square.
    linewidth : float, default 0.5
        The width of the edges (pt).
    title_size : float, default 18.0
        The font size of the title (pt).
    label_size : float, default 14.0
        The font size of the axis labels (pt).
    tick_size : float, default 14.0
        The font size of the mode numbers (pt).
    bar_label : str or None, default "MAC Value"
        The label of the colour bar. None: no label.
    bar_label_size : float, default 10.0
        The font size of that label (pt).
    bar_tick_size : float, default 12.0
        The font size of the numbers of the colour bar (pt).
    size : (width, height) or None, default None
        Inches. None: 12 x 12, the format ``mac-squares``. Left out with ``ax``.
    dpi : float, default 100.0
        The resolution of the figure (of a PNG written). Left out with ``ax``.
    ax : matplotlib Axes or None, default None
        Draw in this Axes (a panel of a figure of yours), whose figure is returned.
    path : str or Path or None, default None
        Write the figure there, its format by the suffix (.pdf, .svg, .png, .pgf). None: not written.

    Returns
    -------
    matplotlib.figure.Figure
        Displayed by a notebook as is; ``fig.savefig(...)`` writes it again.

    Notes
    -----
    The defaults are the format ``mac-squares``. See ``docs/guide/viewer.md#mac_figure``.

    Examples
    --------
    >>> dj.view.mac_figure(dj.analysis.mac(fom.modes), title="AutoMAC", xlabel="FOM mode", ylabel="FOM mode",
    ...                    tick_size=8, path="results/automac.pdf")
    """
    import matplotlib
    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    from dyna_jax.view._matplotlib import _Figure

    values = np.asarray(matrix)
    if values.ndim != 2 or values.size == 0:
        raise ValueError(f"view.mac_figure: matrix is a MAC [m_rows, m_columns]; got the shape {values.shape}")
    if np.iscomplexobj(values) or not np.all(np.isfinite(values)):
        raise ValueError("view.mac_figure: matrix holds real finite values in [0, 1] (analysis.mac; a zero mode "
                         "gives NaN)")
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"view.mac_figure: scale is the side of a square of 1 in cells, in (0, 1]; got {scale}")
    values = values.astype(float)
    own = ax is None
    if own:
        width, height = (12.0, 12.0) if size is None else size
        fig = _Figure(figsize=(width, height), dpi=dpi)
        ax = fig.add_subplot()
    else:
        if not isinstance(ax, Axes) or ax.name != "rectilinear":
            raise TypeError(f"view.mac_figure: ax is a matplotlib Axes (2D), got {type(ax).__name__}")
        if size is not None or dpi != 100.0:
            raise ValueError("view.mac_figure: with ax=, the size and the dpi are those of the figure of the Axes; "
                             "leave size and dpi out")
        fig = ax.get_figure(root=True)
    colours, norm = matplotlib.colormaps[cmap], Normalize(vmin=0.0, vmax=1.0)
    rows, columns = values.shape
    for i in range(rows):
        for j in range(columns):
            side = values[i, j] * scale
            colour = colours(norm(values[i, j]))
            ax.add_patch(Rectangle((j + 0.5 - side / 2, i + 0.5 - side / 2), side, side, facecolor=colour,
                                   edgecolor=colour if edgecolor == "face" else edgecolor, linewidth=linewidth))
    ax.set_xticks(np.arange(columns) + 0.5)
    ax.set_xticklabels(range(1, columns + 1), fontsize=tick_size)
    ax.set_yticks(np.arange(rows) + 0.5)
    ax.set_yticklabels(range(1, rows + 1), fontsize=tick_size)
    ax.set_xlim(0, columns)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal", adjustable="box")
    mappable = ScalarMappable(cmap=colours, norm=norm)
    mappable.set_array([])
    bar = fig.colorbar(mappable, ax=ax, fraction=BAR["fraction"], pad=BAR["pad"])
    if bar_label is not None:
        bar.set_label(bar_label, fontsize=bar_label_size)
    bar.ax.tick_params(labelsize=bar_tick_size)
    if title is not None:
        ax.set_title(title, fontsize=title_size)
    ax.set_xlabel(xlabel, fontsize=label_size)
    ax.set_ylabel(ylabel, fontsize=label_size)
    ax.invert_yaxis()
    if own:
        fig.tight_layout()                                 # annex A; a figure of yours keeps its layout
    if path is not None:
        fig.savefig(path)
    return fig
