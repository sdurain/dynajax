"""Exact natural frequencies of a thick rectangular plate, simply supported in the sense of Navier, in 3D elasticity.

The plate ``a x b x h`` has, on its lateral faces, ``u_y = u_z = 0`` at ``x = +-a/2`` and ``u_x = u_z = 0`` at
``y = +-b/2``; the faces ``z = +-h/2`` are free. The field separates (Srinivas, Joga Rao and Rao, J. Sound Vib. 12(2),
1970, 187-199): with ``x' = x + a/2``, ``y' = y + b/2``, ``alpha = m pi / a``, ``beta = n pi / b`` and
``k = (alpha^2 + beta^2)^(1/2)``, the three displacements go as ``cos(alpha x') sin(beta y')``,
``sin(alpha x') cos(beta y')`` and ``sin(alpha x') sin(beta y')`` times a function of z: the problem of an
infinite layer of wave number k (the Rayleigh-Lamb equation, Graff, *Wave Motion in Elastic Solids*, 1975,
chapter 8). With
``c_L^2 = (lambda + 2 G) / rho``, ``c_T^2 = G / rho``, ``p^2 = w^2 / c_L^2 - k^2``, ``q^2 = w^2 / c_T^2 - k^2`` and
``d = h / 2``, the angular frequencies w are the roots of

* flexure (antisymmetric), m, n >= 1: ``(q^2 - k^2)^2 sin(p d) / p cos(q d) + 4 k^2 q sin(q d) cos(p d) = 0``;
* extension (symmetric), m, n >= 1: ``(q^2 - k^2)^2 cos(p d) sin(q d) / q + 4 k^2 p sin(p d) cos(q d) = 0``;
* horizontal shear, m + n >= 1: ``w = c_T (k^2 + (j pi / h)^2)^(1/2)``, j = 0, 1, 2...

(real forms even where p or q is imaginary). Not part of the library: an oracle for `verification/`.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def _flexure(w, k, d, cl, ct):
    """The flexure equation divided by the sum of the moduli of its two terms (in [-1, 1]; the signs are those of the
    equation, and the round-off of the cancellation at low frequency stays visible as a value near zero)."""
    p, q = _root(w / cl, k), _root(w / ct, k)
    first, second = (q ** 2 - k ** 2) ** 2 * _sinc(p, d) * np.cos(q * d), 4 * k ** 2 * q * np.sin(q * d) * np.cos(p * d)
    return ((first + second) / (np.abs(first) + np.abs(second))).real


def _extension(w, k, d, cl, ct):
    """The extension equation, normalized as `_flexure`."""
    p, q = _root(w / cl, k), _root(w / ct, k)
    first, second = (q ** 2 - k ** 2) ** 2 * np.cos(p * d) * _sinc(q, d), 4 * k ** 2 * p * np.sin(p * d) * np.cos(q * d)
    return ((first + second) / (np.abs(first) + np.abs(second))).real


#: below this, a normalized value is the round-off of a cancellation, not a sign
NOISE = 1e-13


def _root(ratio, k):
    """``sqrt(ratio^2 - k^2)``, imaginary below the cut-off (a complex array)."""
    return np.sqrt(np.asarray(ratio ** 2 - k ** 2, dtype=complex))


def _sinc(p, d):
    """``sin(p d) / p`` without the division by zero."""
    safe = np.where(np.abs(p) < 1e-12, 1.0, p)
    return np.where(np.abs(p) < 1e-12, d, np.sin(safe * d) / safe)


def _roots(fun, k, d, cl, ct, w_max):
    """The roots of ``fun(w, k, d, cl, ct)`` on (0, w_max]: sign changes on a fine grid, then Brent."""
    grid = np.unique(np.concatenate([np.geomspace(1e-7 * w_max, w_max, 6000), np.linspace(1e-7 * w_max, w_max, 24000)]))
    values = fun(grid, k, d, cl, ct)
    found = []
    real = np.maximum(np.abs(values[:-1]), np.abs(values[1:])) > NOISE            # not a change of sign of round-off
    for i in np.flatnonzero((np.sign(values[:-1]) * np.sign(values[1:]) < 0) & real):
        found.append(brentq(lambda w: float(fun(np.float64(w), k, d, cl, ct)), grid[i], grid[i + 1], xtol=1e-12,
                            rtol=1e-14))
    return found


def frequencies(a: float, b: float, h: float, E: float, nu: float, rho: float, f_max: float) -> np.ndarray:
    """All the frequencies (Hz) of the plate below ``f_max``, sorted; each pair (m, n) counted once (the pairs (1, 2)
    and (2, 1) of a square give two equal frequencies)."""
    G = E / (2.0 * (1.0 + nu))
    cl, ct = np.sqrt((E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))) / rho), np.sqrt(G / rho)
    w_max, d = 2.0 * np.pi * f_max, 0.5 * h
    found = []
    reach = int(w_max / ct * max(a, b) / np.pi) + 2            # shear: w >= c_T k
    for m in range(reach + 1):
        for n in range(reach + 1):
            k = np.hypot(m * np.pi / a, n * np.pi / b)
            j = 0
            while m + n > 0 and (w := ct * np.hypot(k, j * np.pi / h)) <= w_max:
                found.append(w)
                j += 1
    # flexure and extension, by increasing k: the lowest root of the plate at k grows with k, so the first k with no
    # root below w_max ends the search (valid while k h > 1e-3: below, the round-off of the cancellation of the
    # flexure equation hides its root, NOISE)
    pairs = sorted(((np.hypot(m * np.pi / a, n * np.pi / b), m, n) for m in range(1, 4 * reach + 6)
                    for n in range(1, 4 * reach + 6)))
    for k, m, n in pairs:
        roots = _roots(_flexure, k, d, cl, ct, w_max) + _roots(_extension, k, d, cl, ct, w_max)
        if not roots:
            break
        found += roots
    return np.sort(np.asarray(found)) / (2.0 * np.pi)
