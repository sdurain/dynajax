"""The modal assurance criterion between two sets of modes, ``analysis.mac`` (task T02.13).

Drawn by ``view.mac_figure`` in the format of the app. The definition
is that of Allemang and Brown (1982), for real and complex modes, as in the correlation of hytwin
(``hytwin/domains/vibration/correlation.py``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def mac(a: jax.Array, b: jax.Array | None = None) -> jax.Array:
    """Return the modal assurance criterion between the modes of ``a`` and those of ``b``.

    ``MAC[i, j] = |a_i^H b_j|^2 / ((a_i^H a_i) (b_j^H b_j))``, in [0, 1], for real or complex modes.

    Parameters
    ----------
    a : array [n, m_a]
        Modes in columns (``ModalResult.modes``, ``LinearizedSystem.free_dofs(modes.modes)``), real or complex.
    b : array [n, m_b] or None, default None
        Modes on the same n dofs. None: ``a`` itself, the AutoMAC (its diagonal is 1).

    Returns
    -------
    jax.Array [m_a, m_b]
        Real. Row i: the mode i of ``a``; column j: the mode j of ``b``. Differentiable in ``a`` and ``b``.

    Notes
    -----
    A zero column gives NaN. Several cases: ``jax.vmap``. `view.mac_figure` draws it. See
    ``docs/guide/spectral-analyses.md#mac``.

    Examples
    --------
    >>> auto = dj.analysis.mac(fom.modes)                       # the AutoMAC of the FOM
    >>> cross = dj.analysis.mac(rom.modes, fom.modes)           # rows: the ROM, columns: the FOM
    """
    a = jnp.asarray(a)
    b = a if b is None else jnp.asarray(b)
    for name, x in (("a", a), ("b", b)):
        if x.ndim != 2:
            raise ValueError(f"analysis.mac: {name} holds modes in columns, [n, m]; got the shape {x.shape}")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"analysis.mac: a and b are modes on the same dofs, [n, m_a] and [n, m_b]; got {a.shape} "
                         f"and {b.shape}")
    cross = jnp.matmul(jnp.conj(a).T, b, precision=jax.lax.Precision.HIGHEST)     # a_i^H b_j
    norm_a = jnp.real(jnp.sum(a * jnp.conj(a), axis=0))
    norm_b = jnp.real(jnp.sum(b * jnp.conj(b), axis=0))
    return jnp.real(cross * jnp.conj(cross)) / (norm_a[:, None] * norm_b[None, :])
