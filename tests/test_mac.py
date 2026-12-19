"""The modal assurance criterion, ``analysis.mac``, and its figure, ``view.mac_figure`` (task T02.13).

Decision ``docs/decisions/2026-12-17-mac.md``. The references are independent of the code: the definition written
column by column with ``np.vdot``, the orthonormal eigenvectors of ``np.linalg.eigh`` (MAC = identity), central finite
differences, and the author's script of the format ``mac-squares`` replayed on a matplotlib Figure for the drawing.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj

RNG = np.random.default_rng(13)


def _modes(n, m, complex_=True):
    a = RNG.normal(size=(n, m))
    return a + 1j * RNG.normal(size=(n, m)) if complex_ else a


def _by_hand(a, b):
    out = np.empty((a.shape[1], b.shape[1]))
    for i in range(a.shape[1]):
        for j in range(b.shape[1]):
            out[i, j] = abs(np.vdot(a[:, i], b[:, j])) ** 2 / (np.vdot(a[:, i], a[:, i]).real
                                                               * np.vdot(b[:, j], b[:, j]).real)
    return out


@pytest.mark.parametrize("complex_", [True, False])
def test_mac_is_the_definition_written_mode_by_mode(complex_):
    """Complex and real modes [30, 5] and [30, 4] against |a_i^H b_j|^2 / (|a_i|^2 |b_j|^2) by ``np.vdot``: rtol
    1e-13 (measured 1.1e-15 complex, 5.4e-15 real)."""
    a, b = _modes(30, 5, complex_), _modes(30, 4, complex_)
    got = np.asarray(dj.analysis.mac(a, b))
    assert got.shape == (5, 4) and got.dtype == np.float64
    np.testing.assert_allclose(got, _by_hand(a, b), rtol=1e-13)


def test_the_automac_has_a_unit_diagonal_and_is_symmetric():
    """``mac(a)`` is ``mac(a, a)`` exactly, symmetric and its diagonal 1: atol 1e-14 (measured 6.7e-16 on the
    diagonal, 1.4e-17 for the symmetry)."""
    a = _modes(25, 6)
    auto = np.asarray(dj.analysis.mac(a))
    np.testing.assert_array_equal(auto, np.asarray(dj.analysis.mac(a, a)))
    np.testing.assert_allclose(np.diag(auto), 1.0, atol=1e-14)
    np.testing.assert_allclose(auto, auto.T, atol=1e-14)


def test_orthonormal_modes_give_the_identity_and_a_scaling_changes_nothing():
    """The eigenvectors of a symmetric matrix (``np.linalg.eigh``) are orthonormal: their AutoMAC is the identity,
    atol 1e-13 (measured 4.4e-16). Each mode times a complex factor (a phase and a norm): the same MAC, atol 1e-14
    (measured 4.9e-17)."""
    s = RNG.normal(size=(12, 12))
    vectors = np.linalg.eigh(s + s.T)[1]
    np.testing.assert_allclose(np.asarray(dj.analysis.mac(vectors)), np.eye(12), atol=1e-13)
    a, b = _modes(20, 3), _modes(20, 4)
    scaled = a * (RNG.normal(size=3) * np.exp(1j * RNG.uniform(0, 2 * np.pi, size=3)))
    np.testing.assert_allclose(np.asarray(dj.analysis.mac(scaled, b)), np.asarray(dj.analysis.mac(a, b)),
                               atol=1e-14)


def test_mac_passes_jit_vmap_and_eval_shape():
    """``jax.jit`` equals the call (atol 1e-15, measured 4.2e-17); ``jax.vmap`` over 3 cases equals the loop (atol
    1e-15, measured 0); ``jax.eval_shape`` gives [m_a, m_b] float64; the result's ``repr`` is that of an array."""
    a, b = _modes(15, 3), _modes(15, 2)
    np.testing.assert_allclose(np.asarray(jax.jit(dj.analysis.mac)(a, b)), np.asarray(dj.analysis.mac(a, b)),
                               atol=1e-15)
    cases_a, cases_b = np.stack([_modes(15, 3) for _ in range(3)]), np.stack([_modes(15, 2) for _ in range(3)])
    batched = np.asarray(jax.vmap(dj.analysis.mac)(cases_a, cases_b))
    loop = np.stack([np.asarray(dj.analysis.mac(x, y)) for x, y in zip(cases_a, cases_b)])
    np.testing.assert_allclose(batched, loop, atol=1e-15)
    shape = jax.eval_shape(dj.analysis.mac, jnp.asarray(a), jnp.asarray(b))
    assert shape.shape == (3, 2) and shape.dtype == jnp.float64
    assert repr(dj.analysis.mac(a, b)).startswith("Array(")


def test_the_gradient_of_the_mac_is_that_of_finite_differences():
    """d(sum w * MAC)/d(Re a, Im a) by ``jax.grad`` against central differences (h 1e-6) on 6 entries: rtol 1e-6
    (measured 6.7e-9); ``jax.jvp`` along a direction equals the gradient's dot product, rtol 1e-12 (measured
    1.6e-15)."""
    a, b = _modes(10, 3), _modes(10, 2)
    weights = RNG.normal(size=(3, 2))

    def scalar(re, im):
        return jnp.sum(weights * dj.analysis.mac(re + 1j * im, b))

    re, im = jnp.asarray(a.real), jnp.asarray(a.imag)
    g_re, g_im = jax.grad(scalar, argnums=(0, 1))(re, im)
    h = 1e-6
    for k, (i, j) in enumerate([(0, 0), (3, 1), (9, 2)]):
        e = np.zeros(a.shape)
        e[i, j] = h
        fd_re = (scalar(re + e, im) - scalar(re - e, im)) / (2 * h)
        fd_im = (scalar(re, im + e) - scalar(re, im - e)) / (2 * h)
        np.testing.assert_allclose(float(g_re[i, j]), float(fd_re), rtol=1e-6)
        np.testing.assert_allclose(float(g_im[i, j]), float(fd_im), rtol=1e-6)
    direction = jnp.asarray(RNG.normal(size=a.shape))
    tangent = jax.jvp(lambda x: scalar(x, im), (re,), (direction,))[1]
    np.testing.assert_allclose(float(tangent), float(jnp.sum(g_re * direction)), rtol=1e-12)


def test_mac_refuses_what_is_not_two_sets_of_modes_on_the_same_dofs():
    """A vector, and modes on different numbers of dofs: a ValueError that gives the shapes."""
    with pytest.raises(ValueError, match=r"modes in columns, \[n, m\]; got the shape \(10,\)"):
        dj.analysis.mac(np.ones(10))
    with pytest.raises(ValueError, match="on the same dofs"):
        dj.analysis.mac(np.ones((10, 2)), np.ones((11, 2)))


@pytest.mark.gpu
def test_mac_on_the_gpu_equals_the_cpu():
    """[3000, 50] complex modes against [3000, 40]: the GPU equals the CPU, rtol 1e-12 (measured 5.6e-14; compiled,
    0.58 ms on the V100S shared, 4.1 ms on the CPU)."""
    from devices import gpu_equals_cpu

    a, b = jnp.asarray(_modes(3000, 50)), jnp.asarray(_modes(3000, 40))
    gpu_equals_cpu(jax.jit(dj.analysis.mac), a, b, rtol=1e-12)


def _annex_a(fig, ax, matrix, title, edge):
    """the author's script (annex A of the app's plan ``2026-11-18-bloc-figure``), ``plt`` replaced by the objects;
    ``edge``: the edge of the squares (the script's ``color=`` overrides its ``edgecolor='black'``: ``"face"``)."""
    import matplotlib
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            size = matrix[i, j] * 0.8
            colour = matplotlib.colormaps["coolwarm"](matrix[i, j])
            square = Rectangle((j + 0.5 - size / 2, i + 0.5 - size / 2), size, size, facecolor=colour,
                               edgecolor=colour if edge == "face" else edge, linewidth=0.5)
            ax.add_patch(square)
    ax.set_xticks(np.arange(matrix.shape[1]) + 0.5)
    ax.set_xticklabels(range(1, matrix.shape[1] + 1), fontsize=14)
    ax.set_yticks(np.arange(matrix.shape[0]) + 0.5)
    ax.set_yticklabels(range(1, matrix.shape[0] + 1), fontsize=14)
    ax.set_xlim(0, matrix.shape[1])
    ax.set_ylim(0, matrix.shape[0])
    ax.set_aspect("equal", adjustable="box")
    sm = ScalarMappable(cmap="coolwarm", norm=Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, label="MAC Value", fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=12)
    ax.set_title(title, fontsize=18)
    ax.set_xlabel("Experimental mode", fontsize=14)
    ax.set_ylabel("Numerical mode", fontsize=14)
    ax.invert_yaxis()
    fig.tight_layout()


def _pixels(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


@pytest.mark.parametrize("edge", ["black", "face"])
def test_mac_figure_draws_the_mac_squares_format_pixel_for_pixel(edge):
    """The figure of a 7 x 5 MAC (with a 0 and a 1) against annex A replayed on a Figure of 12 x 12 in at 100 dpi
    (Agg), with black edges (the default) and edges of the colour of the square (the script as it draws): the same
    RGBA image, every pixel equal (measured: 0 pixels differ in both). Its parts: 35 squares, the colour bar
    "MAC Value", ticks 1 to m, the first row at the top."""
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    matrix = RNG.uniform(size=(7, 5))
    matrix[0, 0], matrix[6, 4] = 1.0, 0.0
    fig = dj.view.mac_figure(matrix, title="AutoMAC", edgecolor=edge)
    reference = Figure(figsize=(12, 12), dpi=100)
    _annex_a(reference, reference.add_subplot(), matrix, "AutoMAC", edge)
    assert np.array_equal(_pixels(fig), _pixels(reference))
    ax, bar = fig.axes
    assert len(ax.patches) == 35 and bar.get_ylabel() == "MAC Value"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "3", "4", "5"]
    assert ax.yaxis_inverted() and fig.get_size_inches().tolist() == [12.0, 12.0]
    assert isinstance(fig._repr_png_()[0], bytes)                  # a notebook displays it as is


def test_mac_figure_draws_in_an_axes_of_yours_and_refuses_what_it_cannot_draw():
    """``ax=``: the squares in that Axes, its figure returned, its size kept; ``size`` with ``ax``, a matrix that is
    not 2D, complex or NaN, an Axes that is not 2D: refused by a message that says what to give."""
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    mine = Figure(figsize=(8, 4))
    left, right = mine.subplots(1, 2)
    assert dj.view.mac_figure(np.eye(3), ax=right, xlabel="ROM mode", ylabel="FOM mode") is mine
    assert len(right.patches) == 9 and len(left.patches) == 0 and right.get_xlabel() == "ROM mode"
    assert mine.get_size_inches().tolist() == [8.0, 4.0]
    with pytest.raises(ValueError, match="leave size and dpi out"):
        dj.view.mac_figure(np.eye(3), ax=left, size=(4, 4))
    with pytest.raises(ValueError, match=r"\[m_rows, m_columns\]"):
        dj.view.mac_figure(np.ones(3))
    with pytest.raises(ValueError, match="real finite"):
        dj.view.mac_figure(np.full((2, 2), np.nan))
    with pytest.raises(ValueError, match="real finite"):
        dj.view.mac_figure(np.eye(2) * (1 + 1j))
    with pytest.raises(TypeError, match="matplotlib Axes"):
        dj.view.mac_figure(np.eye(2), ax="right")


def test_mac_figure_takes_its_settings_and_writes_its_file(tmp_path):
    """Every setting reaches the figure (fonts, colour map, scale, edges, bar label, size, dpi), ``path`` writes it
    in the format of its suffix (a PDF, a PNG of 4 x 3 in at 50 dpi: 200 x 150 pixels), a ``scale`` out of (0, 1]
    and a ``dpi`` with ``ax`` are refused."""
    pytest.importorskip("matplotlib")
    import matplotlib
    from matplotlib.figure import Figure

    fig = dj.view.mac_figure(np.array([[1.0, 0.5], [0.5, 1.0]]), title="T", title_size=9, label_size=8, tick_size=7,
                             bar_label="MAC", bar_label_size=6, bar_tick_size=5, cmap="viridis", scale=0.5,
                             edgecolor="red", linewidth=2.0, size=(4, 3), dpi=50, path=tmp_path / "mac.pdf")
    ax, bar = fig.axes
    assert ax.title.get_fontsize() == 9 and ax.xaxis.label.get_fontsize() == 8
    assert ax.get_xticklabels()[0].get_fontsize() == 7 and bar.get_yticklabels()[0].get_fontsize() == 5
    assert bar.get_ylabel() == "MAC" and bar.yaxis.label.get_fontsize() == 6
    square = ax.patches[1]                                                 # row 1, column 2: 0.5
    assert square.get_width() == pytest.approx(0.25) and square.get_linewidth() == 2.0
    assert square.get_edgecolor() == matplotlib.colors.to_rgba("red")
    assert square.get_facecolor() == matplotlib.colormaps["viridis"](0.5)
    assert (tmp_path / "mac.pdf").read_bytes()[:5] == b"%PDF-"
    dj.view.mac_figure(np.eye(2), size=(4, 3), dpi=50, path=tmp_path / "mac.png")
    assert matplotlib.image.imread(tmp_path / "mac.png").shape[:2] == (150, 200)
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        dj.view.mac_figure(np.eye(2), scale=1.5)
    with pytest.raises(ValueError, match="leave size and dpi out"):
        dj.view.mac_figure(np.eye(2), ax=Figure().add_subplot(), dpi=200)
