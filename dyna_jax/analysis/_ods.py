"""The operating deflection shapes of a transient, ``analysis.operating_shapes`` (task T02.14).

Decision ``docs/decisions/2026-12-18-operating-shapes.md``. The shapes are the complex amplitudes of the displacement
of the free dofs at the peaks of its spectrum over a window of time (a Hann window), returned as a `ModalResult`, so
that ``view.scene``, ``view.film`` and ``analysis.mac`` take them as they take complex modes.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.analysis.modal import ModalResult
from dyna_jax.analysis.transient import TransientResult
from dyna_jax.model import Structure
from dyna_jax.reduction import ReducedModel

#: The relative spread of the steps of ``result.time`` under which they are one step: the instants of
#: ``jnp.arange(n) * h`` or ``jnp.linspace`` spread by round-off only (1e-12 relative at 30,001 instants).
UNIFORM = 1e-6
#: A local maximum within the side lobes of a larger peak is one of them unless its power exceeds this factor times
#: their bound, 1 / (pi d (d^2 - 1))^2 of the larger at d bins of the window (the Hann window: -31.5 dB at d = 2.5,
#: then 18 dB per octave); within d < 2, the main lobe, it is the larger peak.
LOBES = 10.0


def _concrete(x) -> np.ndarray | None:
    """``x`` as a NumPy array, or None under a trace (where the checks of the values are left out)."""
    try:
        return np.asarray(x)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return None


def _free(structure) -> np.ndarray:
    """The free dofs among the flat field [n_nodes * d] of the results of ``structure``."""
    if isinstance(structure, ReducedModel):
        nodes = np.asarray(structure.nodes)
        whole = structure.structure.mesh.nodes.shape[0]
        if nodes.shape != (whole,) or np.any(nodes != np.arange(whole)):
            raise ValueError(f"analysis.operating_shapes: the reduced model keeps {nodes.size} nodes of {whole}: its "
                             "results are not given at every node; reduce it with every node, "
                             "reduction.reduce(basis, structure, keep=\"all\")")
        structure = structure.structure
    if not isinstance(structure, Structure):
        raise TypeError(f"analysis.operating_shapes: structure is a model.Structure or a reduction.ReducedModel, got "
                        f"{type(structure).__name__}")
    return np.asarray(structure.dofmap.free)


def _displacement(result) -> jax.Array:
    """The displacement [n_t, n_nodes, d] of ``result``: its field, or ``observed["displacement"]`` with observe."""
    if not isinstance(result, TransientResult):
        raise TypeError(f"analysis.operating_shapes: result is a TransientResult, got {type(result).__name__}")
    if result.displacement is not None:
        return jnp.asarray(result.displacement)
    if result.observed is not None and "displacement" in result.observed:
        return jnp.asarray(result.observed["displacement"])
    raise ValueError("analysis.operating_shapes: the result has no displacement: with observe=, keep it, "
                     "observe={..., \"displacement\": lambda r: r.displacement}")


def operating_shapes(structure: Structure | ReducedModel, result: TransientResult, *,
                     window: tuple[float, float] | None = None, band: tuple[float, float] | None = None,
                     count: int = 1) -> ModalResult:
    """Return the operating deflection shapes of a transient, its complex amplitudes at its spectral peaks.

    Parameters
    ----------
    structure : Structure or ReducedModel
        The model of the analysis; a reduced model reduced with every node (``reduce(..., keep="all")``).
    result : TransientResult
        Its ``displacement``, or with ``observe`` its ``observed["displacement"]``, at instants of one step.
    window : (t_start, t_end), optional
        The instants analysed, under a Hann window. Default None: all of them.
    band : (f_low, f_high), optional
        The frequencies (Hz) where the peaks are sought. Default None: above 0, to the Nyquist frequency.
    count : int, default 1
        The peaks kept, the largest first.

    Returns
    -------
    ModalResult
        ``modes`` [n_free, count] complex (m: the amplitude, the phase at ``result.time[0]``), ``frequencies`` [count]
        (Hz), ``eigenvalues`` (2 pi f)^2. Differentiable in the displacement.

    Notes
    -----
    The peaks: the local maxima of the power summed over the free dofs out of the side lobes of larger ones, on a grid
    of 1 / (n_t h) Hz. More: ``docs/guide/spectral-analyses.md#operating_shapes``.

    Examples
    --------
    >>> ods = dj.analysis.operating_shapes(structure, motion, window=(13e-3, 17e-3))
    >>> dj.view.film(dj.view.scene(structure, ods), None, mode=0)
    """
    free = _free(structure)
    u = _displacement(result)
    time = jnp.asarray(result.time)
    if u.ndim != 3 or time.ndim != 1 or u.shape[0] != time.shape[0]:
        raise ValueError(f"analysis.operating_shapes: one case at a time (jax.vmap for several): time [n_t] and the "
                         f"displacement [n_t, n_nodes, d]; got {time.shape} and {u.shape}")
    n_t = time.shape[0]
    if u.shape[1] * u.shape[2] <= free.max(initial=-1):
        raise ValueError(f"analysis.operating_shapes: the displacement {u.shape} is not on the nodes of the structure "
                         f"({free.max() + 1} dofs at least)")
    if int(count) != count or count < 1:
        raise ValueError(f"analysis.operating_shapes: count is a positive integer, got {count!r}")
    count = int(count)
    if n_t < 4:
        raise ValueError(f"analysis.operating_shapes: at least 4 instants, got {n_t}")
    instants = _concrete(time)
    if instants is not None:
        steps = np.diff(instants)
        if steps.min() <= 0 or np.ptp(steps) > UNIFORM * steps.mean():
            raise ValueError(f"analysis.operating_shapes: the instants are of one step (a spectrum), got steps from "
                             f"{steps.min():.6g} to {steps.max():.6g}: give path={{\"time\": t0 + h * arange(n)}}")
    step = (time[-1] - time[0]) / (n_t - 1)
    start, end = (time[0], time[-1]) if window is None else window
    bounds = _concrete(jnp.asarray([start, end]))
    if window is not None and bounds is not None and (len(window) != 2 or not bounds[0] < bounds[1]):
        raise ValueError(f"analysis.operating_shapes: window is (t_start, t_end) with t_start < t_end, got {window!r}")
    inside = (time >= start) & (time <= end)
    weight = jnp.where(inside, jnp.sin(jnp.pi * (time - start) / (end - start)) ** 2, 0.0)      # Hann
    counted = _concrete(jnp.count_nonzero(weight > 0))
    if counted is not None and int(counted) < 4:
        raise ValueError(f"analysis.operating_shapes: the window {window!r} holds fewer than 4 instants of the "
                         f"result")
    x = u.reshape(n_t, -1)[:, free]
    broken = _concrete(jnp.any(~jnp.isfinite(x), axis=1) & inside)
    if broken is not None and broken.any():
        first = int(np.argmax(broken))
        at = f"t = {instants[first]:.6g}" if instants is not None else f"the instant {first}"
        raise ValueError(f"analysis.operating_shapes: the displacement is not finite from {at} in the window (a "
                         f"transient that failed, throw=False: result.message); take a window before it")
    x = jnp.where(inside[:, None], x, 0.0)            # the instants outside (NaN after a failure) weigh nothing
    total = jnp.sum(weight)
    mean = jnp.einsum("t,tn->n", weight, x) / total
    spectrum = jnp.fft.rfft((x - mean) * weight[:, None], axis=0)                  # [n_f, n_free]
    frequencies = jnp.arange(spectrum.shape[0]) / (n_t * step)
    power = jnp.sum(jnp.real(spectrum * jnp.conj(spectrum)), axis=1)
    low, high = (0.0, jnp.inf) if band is None else band
    if band is not None and _concrete(jnp.asarray(band)) is not None and (len(band) != 2 or not 0 <= low < high):
        raise ValueError(f"analysis.operating_shapes: band is (f_low, f_high) in Hz with 0 <= f_low < f_high, got "
                         f"{band!r}")
    padded = jnp.concatenate([jnp.array([-jnp.inf]), power, jnp.array([-jnp.inf])])
    peak = (power > padded[:-2]) & (power >= padded[2:])
    level = jnp.where(peak & (frequencies > 0) & (frequencies >= low) & (frequencies <= high), power, -jnp.inf)
    level = jax.lax.stop_gradient(level)              # the choice of the peaks: constant under a small change
    picked, found = [], []
    for _ in range(count):                            # the largest peak, then those out of its lobes (greedy)
        k = jnp.argmax(level)
        picked.append(k)
        found.append(level[k])
        d = jnp.abs(frequencies - frequencies[k]) * (end - start)         # in bins of the window
        lobes = LOBES * level[k] / (jnp.pi * d * jnp.abs(d * d - 1.0)) ** 2
        level = jnp.where((d < 2.0) | (level < lobes), -jnp.inf, level)
    index, found = jnp.stack(picked), jnp.stack(found)
    real = jnp.isfinite(found)
    kept = _concrete(real)
    if kept is not None and not kept.all():
        raise ValueError(f"analysis.operating_shapes: {int(kept.sum())} peak(s) of {count} asked in the band "
                         f"{band!r}: ask count={int(kept.sum())} (a peak within the side lobes of a larger one is "
                         f"one of its lobes)")
    shapes = jnp.where(real[None, :], 2.0 * spectrum[index].T / total, jnp.nan)
    hertz = jnp.where(real, frequencies[index], jnp.nan)
    return ModalResult(eigenvalues=(2.0 * jnp.pi * hertz) ** 2, modes=shapes, frequencies=hertz)
