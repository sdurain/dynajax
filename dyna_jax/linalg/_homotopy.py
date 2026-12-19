"""The complex modes by the homotopy perturbation of a symmetric problem: the method ``"homotopy"`` of
`analysis.modal_analysis` (private; task T02.11, decision ``docs/decisions/2026-12-16-homotopy-cea.md``).

The quadratic eigenproblem T(lambda) phi = (lambda^2 M + lambda C + K) phi = 0 is projected on a basis T made of the
real modes of a symmetric **nominal** problem (K0, M0) and of the perturbed modes of the homotopy perturbation method
(HPM): with K = K0 + eps K_A, M = M0 + eps M_A, C = eps C_A, each eigenpair is a series in eps,

    s = s0 + eps s1 + ... + eps^d sd,      psi = psi0 + eps psi1 + ... + eps^d psid,

s0 = i omega and psi0 = phi a real mode of (K0, M0) (K0 phi = omega^2 M0 phi, phi^T M0 phi = 1). The coefficient of
eps^n of T(s(eps)) psi(eps) = 0, with q_j = sum_a s_a s_(j-a) (the Cauchy square of s), is

    (K0 + s0^2 M0) psi_n = F_n = -2 s0 s_n M0 psi0 - G_n,
    G_n = K_A psi_(n-1) + C_A sum_j s_j psi_(n-1-j) + M_A sum_c q_(n-1-c) psi_c
          + M0 (sum_(c>=1) q_(n-c) psi_c + (q_n - 2 s0 s_n) psi0),

whose solvability gives s_n = -psi0^T G_n / (2 s0). The singular system is solved by the modal method with a static
correction (B. P. Wang, AIAA J. 29 (1991)): psi_n = sum_j c_j phi_j + Gamma, Gamma = P^-1 F_n - sum_j phi_j phi_j^T F_n
/ (omega_j^2 - tau), P = K0 - tau M0 factorized **once** for every mode and order (tau = -`STATIC_SHIFT` times the
lowest elastic omega^2 of the real modes: a free body too, and small beside the omega^2 of the modes left out), c_j =
phi_j^T F_n / (omega_j^2 - omega^2) over the real modes of the basis, and c = -phi^T M_A psi_(n-1) on the mode itself
(the normalization psi0^T M psi = 1). A real mode within `DEGENERATE_GAP` of the perturbed one (the twin of a doublet of
a disc) has c_j = 0: its direction is in the basis already.

The basis T spans [phi_1..phi_nm, Re psi_1, Im psi_1, ..., Re psi_d, Im psi_d] (nm real modes, the n_modes perturbed
ones nearest the target) and, unless ``symmetric``, the same vectors of the transposed problem (K_A^T, M_A^T, C^T: the
left modes; the same factorization): without them the left modes, which the derivatives use, stay those of the order 0
(backward errors 2e-2 on the small brake), and with them the error of lambda falls as the product of the errors
of the right and left modes (7e-9 against 8e-6 at the order 3). It is built of the real and imaginary parts of the Gamma
of each order, the same span (psi_n - Gamma is a combination of the real modes of the basis), whose new direction does
not drown in the large combinations of a series that diverges (a mode coupled by the friction to a close one: the
perturbation series of a mode coupling). It is made M0-orthonormal one order at a time, by a block Gram-Schmidt done
twice, each pass followed by the eigenvectors of the Gram matrix of the block (SVQB): a unit column whose part new to
the previous ones has an M0-norm at most `DEPENDENT` (a dependent vector, or an imaginary part zero without damping) is
**set aside** at a fixed size, decoupled with the real eigenvalues -10 w0 and -11 w0 (w0 the largest frequency of the
kept basis), never chosen near the shift. The reduced pencil T^T (K, M, C) T (Galerkin) is solved by the dense
unsymmetric state form of `linalg.eigen_complex` (``jax.lax.linalg.eig`` on the device of the arrays), its left modes
from the rows of V^-1; the modes are lifted, phi = T y, psi = T z, and normalized as those of the other methods
(`_normalized`). Everything is JAX on the device of the arrays but the real modes and the factorization of P, which take
the paths of the device (Lanczos, at a shift that the stiff dofs of bonds do not set, `linalg.eigen._lowest_shift`, and
PARDISO or SuperLU on the CPU; LOBPCG and cuDSS on the GPU): under ``jit`` and ``vmap``.

The derivatives are those of the eigenpairs of (K, M, C), the rule of `linalg.eigen_complex` (the nominal does not
enter them); one host callback (`_reported`) refuses what the other methods refuse and writes the messages, with the
stabilization of the growth rates from the order d - 1 to d (the criterion of the paper: below `STABLE`) and the
backward errors of the modes on the whole matrices.
"""
from __future__ import annotations

import logging
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve
from scipy.optimize import linear_sum_assignment

from dyna_jax.linalg import _devices
from dyna_jax.linalg.eigen import Options, _case, _diagonal, _eigsh, _is_dense, _listed, _method, _scale, _shift, _size
from dyna_jax.linalg.eigen_complex import (ComplexOptions, _check_modes, _default_shift, _normalized, _order, _report,
                                           _summary, _transposed, _typical)
from dyna_jax.linalg.backends import _where, get_backend
from dyna_jax.linalg.factorization import SYMMETRY_TOL, _factorize, _symmetric

_log = logging.getLogger(__name__)

#: The order d of the homotopy when ``modal_settings(homotopy_order=None)``.
ORDER = 3
#: The real modes of the nominal problem when ``modal_settings(real_modes=None)``: this many per complex mode asked
#: (the best basis of the paper, §4.3: twice the modes of interest), at most n - 1.
REAL_PER_MODE = 2
#: Two real modes of the nominal problem whose omega^2 differ by at most this (relative) are a degenerate pair (a
#: doublet of an axisymmetric part): the coefficient of the twin in the modal expansion of a perturbed mode is zero.
DEGENERATE_GAP = 1e-6
#: A real mode with omega^2 at most this times the largest omega^2 of the real modes computed (or at most `ROUNDOFF`
#: times max(diag K0 / diag M0)) is a rigid motion: it is in the basis, without perturbed vectors (s0 = 0 has no
#: expansion). Not relative to max(diag K0 / diag M0) alone: the spurious modes of bonds (``method="lagrange"``) put
#: it at 7.5e18 on case 48 of the pin-disc, above the omega^2 of its lowest modes divided by 1e-10.
RIGID = 1e-10
#: The round-off of the omega^2 of the real modes, relative to max(diag K0 / diag M0) (LOBPCG: about eps times the
#: largest eigenvalue of the pencil): a mode below it is a rigid motion (`RIGID`).
ROUNDOFF = 1e-13
#: The shift tau of the factorization K0 - tau M0 of the static corrections, as a fraction of the lowest elastic
#: omega^2 of the real modes, negative: K0 - tau M0 positive definite with rigid motions, and |tau| small beside the
#: omega^2 of the modes left out, which the correction of Wang takes at omega^2 - tau instead of omega^2 - omega_i^2
#: (small brake of meshes/brake.py, order 3: |d lambda| / |lambda| 6e-9 to 1.3e-8 from 1e-6 to 1, without a trend).
STATIC_SHIFT = 1e-2
#: A unit column of the basis whose part M0-orthogonal to the previous columns has a norm at most this is dependent on
#: them: set aside (round-off is near 1e-15; a direction kept at 1e-8 is still exact to 1e-8).
DEPENDENT = 1e-8
#: The growth rates are stabilized when they change by less than this from the order d - 1 to d (the criterion of the
#: paper, 5 %), relative to max(|Re lambda|, `FLOOR` |lambda|); otherwise a WARNING.
STABLE = 0.05
#: The floor of the relative change of a growth rate, as a fraction of |lambda| (a damping ratio of 0.1 %): a mode with
#: Re lambda near zero is not compared to zero.
FLOOR = 1e-3
#: A chosen mode lying in the directions set aside for more than this fraction of its reduced vector is not a mode of
#: the problem: the basis holds too few of them (refused).
ASIDE_SHARE = 0.5


def _defaults(options: ComplexOptions, k: int, n: int) -> ComplexOptions:
    """The settings of ``"homotopy"`` with their defaults resolved for k modes of n dofs (`ORDER`, `REAL_PER_MODE`);
    others unchanged."""
    if options.method != "homotopy":
        return options
    order = ORDER if options.homotopy_order is None else options.homotopy_order
    real = min(max(REAL_PER_MODE * k, 1), n - 1) if options.real_modes is None else options.real_modes
    return options._replace(homotopy_order=order, real_modes=real)


def _real_options(K, M, options: ComplexOptions) -> Options:
    """The settings of the real modes of the nominal problem: the method of the device (`linalg.eigen._method`: Lanczos
    on the CPU, LOBPCG on the GPU, dense for dense matrices) with the settings of ARPACK given, the lowest modes
    (Lanczos at the shift of `linalg.eigen._lowest_shift`, which the stiff dofs of bonds do not set); a backend of the
    device factorizes K0 - tau M0 alone (LOBPCG takes none, Lanczos a backend of the host)."""
    backend = options.backend
    if backend is not None and _where(get_backend(backend)) == "device":
        backend = None
    return _method(K, M, Options(None, None, options.tol, options.max_iterations, options.lanczos_vectors, backend,
                                 "lowest"), _devices.platform((K, M)), options.real_modes)


def _symmetric_part(A):
    """(A + A^T) / 2, on the pattern of A for a sparse one (structurally symmetric: `_check`)."""
    if _is_dense(A):
        A = jnp.asarray(A)
        return 0.5 * (A + jnp.swapaxes(A, -1, -2))
    return A.with_values(0.5 * (A.values + A.values[..., A.pattern.csr[0]]))


def _times(A, x, transposed: bool = False):
    """``A @ x`` (``A^T @ x`` when ``transposed``, never conjugated) for x [n, k], real or complex: a complex x as its
    real and imaginary columns, which take the compressed-row kernel of `SparseMatrix.__matmul__` on the CPU (complex
    columns take the scatter-add, 30 times slower: 114 against 3.6 ms on 27 804 dofs and 12 columns); A^T on a
    structurally symmetric pattern as A with its values permuted (`_symmetric_part`), the same kernel."""
    if _is_dense(A):
        A = jnp.asarray(A)
        return (jnp.swapaxes(A, -1, -2) if transposed else A) @ x
    if transposed and A.pattern.csr is not None and len(A.pattern.csr) == 2:
        A, transposed = A.with_values(A.values[..., A.pattern.csr[0]]), False
    product = _transposed if transposed else (lambda A, x: A @ x)
    if not jnp.iscomplexobj(x):
        return product(A, x)
    y = product(A, jnp.concatenate([x.real, x.imag], axis=-1))
    return y[..., :x.shape[-1]] + 1j * y[..., x.shape[-1]:]


def _minus(A, B):
    """A - B, sparse on one pattern or dense."""
    if _is_dense(A):
        return jnp.asarray(A) - jnp.asarray(B)
    return A.with_values(A.values - B.values)


def _check(K, M, C, nominal, k: int, options: ComplexOptions) -> None:
    """The refusals of ``"homotopy"`` that depend on the matrices, the defaults resolved (`_defaults`)."""
    n = _size(K)
    real, order = options.real_modes, options.homotopy_order
    if not k <= real < n:
        raise ValueError(f"method='homotopy' needs n_modes <= real_modes < n: n_modes = {k}, real_modes = {real}, "
                         f"n = {n} (the basis holds real_modes real modes of the nominal problem, and the n_modes "
                         "perturbed ones among them)")
    if nominal is None:
        if not _is_dense(K) and (K.pattern.csr is None or len(K.pattern.csr) != 2):
            raise ValueError("method='homotopy' without nominal= takes the symmetric parts (K + K^T) / 2 and (M + M^T) "
                             "/ 2, on the pattern of K, which is not structurally symmetric: give the nominal problem, "
                             "nominal=(K0, M0)")
    else:
        if not isinstance(nominal, tuple) or len(nominal) != 2:
            raise ValueError(f"nominal is the pair (K0, M0) of the symmetric nominal problem, got "
                             f"{type(nominal).__name__}")
        K0, M0 = nominal
        if any(_is_dense(A) != _is_dense(K) for A in (K0, M0)):
            raise ValueError(f"nominal: K0 and M0 must be of the kind of K ({type(K).__name__}), got "
                             f"{type(K0).__name__} and {type(M0).__name__}")
        if _is_dense(K):
            shapes = [tuple(np.shape(A)) for A in (K0, M0)]
            if any(shape != (n, n) for shape in shapes):
                raise ValueError(f"nominal: K0 and M0 must be [n, n] = [{n}, {n}] like K, got shapes {shapes}")
        elif any(A.pattern.csc is not K.pattern.csc for A in (K0, M0)):
            raise ValueError("nominal: K0 and M0 must be on the sparse pattern of K (as linearize(..., friction=False) "
                             "gives them for the K_T of linearize)")
    if order < 0:
        raise ValueError(f"homotopy_order must be >= 0, got {order}")
    K0, M0 = (K, M) if nominal is None else nominal
    _real_options(K0, M0, options)                 # the refusals of the method of the real modes on this device


# --------------------------------------------------------------------------------------------- the forward pass
def _series(KA, MA, CA, M0, lam, Phi, chosen, order: int, solve, tau, moving, transposed: bool = False):
    """``(S [order + 1, k], Psi [order + 1, n, k], Gamma [order, n, k])``: the coefficients s_j and the vectors psi_j
    of the homotopy of the real modes ``chosen`` [k] of ``(lam [nm], Phi [n, nm])`` (module docstring), and the static
    corrections Gamma_j (j >= 1) of their modal expansions, M0-orthogonal to Phi; ``solve(F)`` = (K0 - tau M0)^-1 F;
    ``moving`` [k]: False for a rigid motion, whose s_j, psi_j and Gamma_j (j >= 1) are zero; ``transposed``: the
    series of the transposed problem (KA^T, MA^T, CA^T: the left modes)."""
    times = partial(_times, transposed=transposed)
    nm = lam.shape[-1]
    omega2 = lam[chosen]
    s0 = jnp.where(moving, 1j * jnp.sqrt(jnp.maximum(omega2, 0.0)), 1.0)     # 1: a placeholder, no division by 0
    psi0 = Phi[:, chosen].astype(jnp.complex128)
    own = jnp.arange(nm)[:, None] == chosen[None, :]                         # [nm, k]
    gaps = lam[:, None] - omega2[None, :]
    floor = jnp.maximum(jnp.abs(omega2), jnp.max(jnp.abs(lam)) * RIGID)[None, :]
    degenerate = (jnp.abs(gaps) <= DEGENERATE_GAP * floor) & ~own
    skipped = own | degenerate
    inverse = jnp.where(skipped, 0.0, 1.0 / jnp.where(skipped, 1.0, gaps))
    static = 1.0 / (lam - tau)                                               # [nm]
    M0_psi0 = _times(M0, psi0)
    S, Psi, Gamma = [s0], [psi0], []

    def square(j):                                                           # q_j = sum_a s_a s_(j - a)
        return sum(S[a] * S[j - a] for a in range(j + 1))

    for n in range(1, order + 1):
        previous = times(MA, Psi[n - 1])
        damped = sum(S[j] * Psi[n - 1 - j] for j in range(n))
        massed = sum(square(n - 1 - c) * Psi[c] for c in range(n - 1))         # c = n - 1 below: q_0 psi_(n-1)
        G = times(KA, Psi[n - 1]) + times(CA, damped) + square(0) * previous + (times(MA, massed) if n > 1 else 0.0)
        if n > 1:
            inner = sum(square(n - c) * Psi[c] for c in range(1, n))
            rest = sum(S[a] * S[n - a] for a in range(1, n))                  # q_n - 2 s0 s_n
            G = G + _times(M0, inner) + rest * M0_psi0
        s_n = -jnp.sum(psi0 * G, axis=0) / (2.0 * s0)
        F = -2.0 * s0 * s_n * M0_psi0 - G
        projected = Phi.T @ F                                                # [nm, k]
        c = jnp.where(own, -jnp.sum(psi0 * previous, axis=0)[None, :], projected * inverse)
        correction = jnp.where(moving[None, :], solve(F) - Phi @ (projected * static[:, None]), 0.0)
        S.append(jnp.where(moving, s_n, 0.0))
        Psi.append(jnp.where(moving[None, :], Phi @ c, 0.0) + correction)
        Gamma.append(correction)
    S[0] = jnp.where(moving, s0, 0.0)
    return jnp.stack(S), jnp.stack(Psi), jnp.stack(Gamma) if Gamma else jnp.zeros((0,) + psi0.shape, psi0.dtype)


def _width(options: ComplexOptions, k: int) -> int:
    """The columns of the basis per order: the real and imaginary parts of the k perturbed modes, and of those of the
    transposed problem unless ``symmetric``."""
    return (2 if options.symmetric else 4) * k


def _norm1(A):
    """The largest column sum of |A| (sparse or dense)."""
    if _is_dense(A):
        return jnp.max(jnp.sum(jnp.abs(A), axis=-2), axis=-1)
    return jnp.max(jax.ops.segment_sum(jnp.abs(A.values), A.pattern.cols, num_segments=A.n))


def _backward(K, M, C, lam, phi, transposed: bool = False):
    """|T(lambda) phi| / ((|K|_1 + |lambda| |C|_1 + |lambda|^2 |M|_1) |phi|) per mode, in JAX (T^T for the left
    modes)."""
    times = partial(_times, transposed=transposed)
    residual = jnp.linalg.norm(times(K, phi) + lam * times(C, phi) + lam ** 2 * times(M, phi), axis=0)
    size = jnp.abs(lam)
    scale = (_norm1(K) + size * _norm1(C) + size ** 2 * _norm1(M)) * jnp.linalg.norm(phi, axis=0)
    return residual / jnp.maximum(scale, np.finfo(float).tiny)


def _orthonormal(Phi, blocks, M0):
    """``(T [n, p], aside [p])``: the basis [Phi, blocks...] made M0-orthonormal one block at a time (module docstring),
    ``Phi`` M0-orthonormal already; a column set aside (`DEPENDENT`) is zero."""
    T, M0_T, aside = [Phi], [M0 @ Phi], [jnp.zeros(Phi.shape[1], bool)]
    for X in blocks:
        M0_X = M0 @ X
        norms = jnp.sqrt(jnp.maximum(jnp.sum(X * M0_X, axis=0), 0.0))
        X = X * jnp.where(norms > 0.0, 1.0 / jnp.where(norms > 0.0, norms, 1.0), 0.0)
        before, M0_before = jnp.concatenate(T, axis=1), jnp.concatenate(M0_T, axis=1)
        for floor in (DEPENDENT ** 2, 0.5):              # twice is enough; the second pass keeps the kept ones (w ~ 1)
            X = X - before @ (M0_before.T @ X)
            gram = X.T @ (M0 @ X)
            values, U = jnp.linalg.eigh(0.5 * (gram + gram.T))
            kept = values > floor
            X = X @ (U * jnp.where(kept, 1.0 / jnp.sqrt(jnp.where(kept, values, 1.0)), 0.0)[None, :])
        T.append(X)
        M0_T.append(M0 @ X)
        aside.append(~kept)
    return jnp.concatenate(T, axis=1), jnp.concatenate(aside)


def _level(raw, aside, p: int):
    """The reduced pencil (K_r, M_r, C_r [p, p]) on the first p columns of the basis (``raw`` = T^T (K, M, C) T), the
    directions ``aside`` given decoupled roots far from the shift (module docstring); with ``w0`` (rad/s)."""
    aside = aside[:p]
    Kr, Mr, Cr = (R[:p, :p] for R in raw)
    top = jnp.max(jnp.where(aside, 0.0, jnp.abs(jnp.diagonal(Kr))))
    w0 = jnp.sqrt(jnp.where(top > 0.0, top, 1.0))
    # set aside: lambda^2 + 21 w0 lambda + 110 w0^2 = 0, the roots -10 w0 and -11 w0, decoupled
    Kr = Kr + jnp.diag(jnp.where(aside, 110.0 * w0 ** 2, 0.0))
    Cr = Cr + jnp.diag(jnp.where(aside, 21.0 * w0, 0.0))
    Mr = Mr + jnp.diag(jnp.where(aside, 1.0, 0.0))
    return Kr, Mr, Cr, w0


def _solved(Kr, Mr, Cr, w0, shift, k: int, typical, vectors: bool):
    """The k eigenvalues of the reduced pencil closest to ``shift`` (`_order`), with their right and left reduced
    vectors when ``vectors`` (else None): the dense unsymmetric state form of `linalg.eigen_complex`."""
    p = Kr.shape[0]
    lu = lu_factor(Mr)
    state = jnp.block([[jnp.zeros((p, p)), jnp.eye(p)], [-lu_solve(lu, Kr) / w0 ** 2, -lu_solve(lu, Cr) / w0]])
    if not vectors:
        mu = jax.lax.linalg.eig(state, compute_left_eigenvectors=False, compute_right_eigenvectors=False)[0]
        everything = w0 * mu
        chosen, found = _order(everything, shift, k, typical, jnp)
        return everything[chosen], None, None, found
    mu, V = jax.lax.linalg.eig(state, compute_left_eigenvectors=False)
    everything = w0 * mu
    chosen, found = _order(everything, shift, k, typical, jnp)
    rows = jnp.linalg.solve(V.T, jnp.zeros((2 * p, k), V.dtype).at[chosen, jnp.arange(k)].set(1.0))   # rows of V^-1
    return everything[chosen], V[:p, chosen], lu_solve(lu, rows[p:], trans=1), found


def _arrays(K, M, C, nominal) -> tuple:
    """``(K, M, C, nominal)`` as JAX arrays when K is dense (a reduced model), as they are when sparse."""
    if not _is_dense(K):
        return K, M, C, nominal
    return (*(jnp.asarray(A) for A in (K, M, C)), None if nominal is None else tuple(jnp.asarray(A) for A in nominal))


def _basis(K, M, C, nominal, k: int, options: ComplexOptions) -> tuple:
    """``(T [n, p], aside [p], checks [4], shift, typical)`` of method ``"homotopy"`` (module docstring): the basis
    M0-orthonormal, its columns set aside (`DEPENDENT`) zero and marked in ``aside``; ``checks`` what `_check_nominal`
    reads (the lowest omega^2 of the real modes and of the Ritz values of (K0, M0) on T, the threshold of the rigid
    motions, the largest omega^2 of the real modes, 1 when the nominal is symmetric); the shift of the modes (rad/s)
    and the typical eigenvalue. ``options`` with its defaults resolved (`_defaults`), C a matrix (zero without
    damping), the matrices as `_arrays` gives them. Shared by `_homotopy_modes` and `reduction.homotopy_basis`."""
    K0, M0 = (_symmetric_part(K), _symmetric_part(M)) if nominal is None else nominal
    KA, MA = _minus(K, K0), _minus(M, M0)
    order, nm = options.homotopy_order, options.real_modes
    k_diag, m_diag = _diagonal(K), _diagonal(M)
    typical = _typical(k_diag, m_diag, jnp)
    shift = _default_shift(k_diag, m_diag, jnp) if options.sigma is None else options.sigma
    # the real modes of the nominal problem, and the k of them perturbed: the lowest, or those nearest |Im sigma|
    lam, Phi = _eigsh(K0, M0, nm, _real_options(K0, M0, options))
    target = abs(options.sigma.imag) if isinstance(options.sigma, complex) else 0.0
    chosen = jnp.sort(jnp.argsort(jnp.abs(jnp.sqrt(jnp.maximum(lam, 0.0)) - target))[:k])
    k0_diag, m0_diag = _diagonal(K0), _diagonal(M0)
    rigid = jnp.maximum(RIGID * jnp.max(jnp.abs(lam)), ROUNDOFF * _scale(k0_diag, m0_diag, jnp))
    elastic = lam > rigid
    moving = elastic[chosen]
    # the shift of the static correction (`STATIC_SHIFT`): not the default shift of the real modes, -1e-8 max(diag K0 /
    # diag M0), which the spurious modes of bonds raise above them; without an elastic mode, that default shift
    lowest = jnp.min(jnp.where(elastic, lam, jnp.inf))
    tau = jnp.where(jnp.isfinite(lowest), -STATIC_SHIFT * jnp.where(jnp.isfinite(lowest), lowest, 0.0),
                    _shift(k0_diag, m0_diag, jnp))
    P = K0 - tau * M0 if _is_dense(K0) else K0.with_values(K0.values - tau * M0.values)
    factors = _factorize(P, options.backend, definite=True)
    # the basis: the real modes, then the real and imaginary parts of the static corrections Gamma_j of each order (the
    # span of Phi and psi_j: psi_j - Gamma_j is a combination of Phi, which may be large where the series diverges, a
    # mode coupled to a close one; Gamma_j alone keeps the new direction to the round-off), of the problem and of its
    # transposed (the left modes) unless symmetric
    sides = (False,) if options.symmetric else (False, True)
    Gammas = [_series(KA, MA, C, M0, lam, Phi, chosen, order, factors.solve, tau, moving, side)[2] for side in sides]
    blocks = [jnp.concatenate([part for G in Gammas for part in (G[j].real, G[j].imag)], axis=1) for j in range(order)]
    T, aside = _orthonormal(Phi, blocks, M0)
    # the Ritz values of (K0, M0) on the basis (M0-orthonormal): one below zero proves K0 indefinite (refused); the
    # real modes alone, about zero, do not see the negative eigenvalues far from it (the symmetric part of a tangent)
    ritz = jnp.linalg.eigvalsh(T.T @ (K0 @ T))
    # a nominal given: symmetric (`linalg.factorization._symmetric`), which Lanczos and the factorization assume
    symmetric = jnp.asarray(True)
    if nominal is not None:
        symmetric = jnp.all(jnp.stack([_symmetric(A, A if _is_dense(A) else A.values) for A in (K0, M0)]))
    checks = jnp.stack([jnp.minimum(jnp.min(lam), ritz[0]), rigid, jnp.max(lam), symmetric.astype(lam.dtype)])
    return T, aside, checks, jnp.asarray(shift), typical


def _homotopy_modes(K, M, C, nominal, k: int, options: ComplexOptions):
    """``(lam [k], phi [n, k], psi [n, k])`` of method ``"homotopy"`` (module docstring), without derivative rule;
    ``options`` with its defaults resolved (`_defaults`), C a matrix (zero without damping)."""
    K, M, C, nominal = _arrays(K, M, C, nominal)
    T, aside, checks, shift, typical = _basis(K, M, C, nominal, k, options)
    order, nm = options.homotopy_order, options.real_modes
    raw = tuple(T.T @ (A @ T) for A in (K, M, C))
    Kr, Mr, Cr, w0 = _level(raw, aside, T.shape[1])
    lam_c, y, z, found = _solved(Kr, Mr, Cr, w0, shift, k, typical, True)
    weight = jnp.abs(y) ** 2
    share = jnp.sum(weight * aside[:, None], axis=0) / jnp.maximum(jnp.sum(weight, axis=0), np.finfo(float).tiny)
    phi, psi = T @ y, T @ z
    if order > 0:                                               # the order d - 1: the leading columns of the basis
        previous = _solved(*_level(raw, aside, nm + _width(options, k) * (order - 1)), shift, k, typical, False)[0]
    else:
        previous = jnp.full_like(lam_c, jnp.nan)
    phi, psi, simple, split, norm = _normalized(K, M, C, lam_c, phi, psi, jnp)
    errors = jnp.stack([_backward(K, M, C, lam_c, phi), _backward(K, M, C, lam_c, psi, transposed=True)])
    return _reported(options, shift, typical, lam_c, phi, psi, found, simple, split, norm, errors, previous,
                     jnp.sum(aside), share, checks)


# ------------------------------------------------------------------------------------------------ the report
def _reported(options, shift, typical, lam, phi, psi, found, simple, split, norm, errors, previous, aside, share,
              nominal):
    """``(lam, phi, psi)`` unchanged, through a host callback that refuses what `_check_modes` refuses, a shortage of
    modes, a mode of the directions set aside, a nominal problem not symmetric or with a negative eigenvalue and a
    shift above the real modes (``nominal`` = [the lowest omega^2 of its real modes and Ritz values, the threshold of
    the rigid motions, the largest omega^2 of its real modes, 1 when symmetric]), and writes the messages at every
    execution (`_report_homotopy`)."""
    shapes = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in (lam, phi, psi))
    return _devices.callback("the report of the homotopy (its checks and messages)", partial(_report_homotopy, options),
                             shapes, shift, typical, lam, phi, psi, found, simple, split, norm, errors, previous,
                             aside, share, nominal, vmap_method="expand_dims")


def _change(lam, previous) -> tuple:
    """``(largest, index)``: the largest relative change of the growth rates from ``previous`` (order d - 1) to ``lam``
    (order d), each mode paired with the closest previous one (`linear_sum_assignment`), relative to max(|Re lambda|,
    `FLOOR` |lambda|)."""
    rows, columns = linear_sum_assignment(np.abs(lam[:, None] - previous[None, :]))
    change = np.zeros(lam.size)
    change[rows] = (np.abs(lam[rows].real - previous[columns].real) /
                    np.maximum(np.abs(lam[rows].real), FLOOR * np.abs(lam[rows])))
    index = int(np.argmax(change))
    return float(change[index]), index


def _check_nominal(name: str, checks, shift, real: int) -> None:
    """Refuse, on the host, a nominal problem that is not symmetric or has a negative eigenvalue, and a shift above
    the real modes: ``checks`` [4] of `_basis`, ``shift`` (rad/s), ``real`` the real modes; ``name`` starts the
    messages."""
    if not checks[3]:
        raise ValueError(f"{name}: the nominal problem (K0, M0) is not symmetric (to {SYMMETRY_TOL:g}), and the "
                         "homotopy perturbs a symmetric one; give the tangent without friction, nominal=(K0, M0) of "
                         "linearize(..., friction=False), or no nominal (the symmetric parts of K and M)")
    target = abs(complex(shift).imag)
    if target ** 2 > checks[2]:
        raise ValueError(f"{name}: the shift |Im sigma| = {target / (2.0 * np.pi):.6g} Hz lies above the {real} real "
                         f"modes of the basis, the lowest of the nominal problem (up to "
                         f"{np.sqrt(max(checks[2], 0.0)) / (2.0 * np.pi):.6g} Hz): raise real_modes")
    if checks[0] < -checks[1]:
        raise ValueError(f"{name}: the nominal problem (K0, M0) has a negative eigenvalue, omega^2 = {checks[0]:.4g}: "
                         "K0 is not positive semidefinite (the symmetric part of the tangent of a sliding contact, "
                         "whose mu k (s n^T + n s^T) / 2 is indefinite); give the tangent without friction, "
                         "nominal=(K0, M0) of linearize(..., friction=False)")


def _report_homotopy(options: ComplexOptions, shift, typical, lam, phi, psi, found, simple, split, norm, errors,
                     previous, aside, share, nominal):
    """Host side of `_reported`, for all leading batch axes."""
    arrays = [np.asarray(a) for a in (shift, typical, lam, phi, psi, found, simple, split, norm, errors, previous,
                                      aside, share, nominal)]
    shift, typical, lam, phi, psi, found, simple, split, norm, errors, previous, aside, share, nominal = arrays
    batch_shape = np.broadcast_shapes(shift.shape, typical.shape, lam.shape[:-1], phi.shape[:-2], psi.shape[:-2],
                                      found.shape, simple.shape[:-1], split.shape[:-1], norm.shape[:-1],
                                      errors.shape[:-2], previous.shape[:-1], aside.shape, share.shape[:-1],
                                      nominal.shape[:-1])
    n_cases, k = int(np.prod(batch_shape, dtype=np.int64)), lam.shape[-1]
    broadcast = [np.broadcast_to(a, batch_shape + a.shape[len(a.shape) - extra:])
                 for a, extra in ((shift, 0), (typical, 0), (lam, 1), (phi, 2), (psi, 2), (found, 0), (simple, 1),
                                  (split, 1), (norm, 1), (errors, 2), (previous, 1), (aside, 0), (share, 1),
                                  (nominal, 1))]
    shift, typical, lam_b, phi_b, psi_b, found, simple, split, norm, errors, previous, aside, share, nominal = broadcast
    level = logging.INFO if n_cases == 1 else logging.DEBUG
    order, real = options.homotopy_order, options.real_modes
    basis = real + _width(options, k) * order
    worst = []
    for case, index in enumerate(np.ndindex(batch_shape)):
        name = _case("homotopy", case, n_cases)
        _check_nominal(name, nominal[index], shift[index], real)
        if found[index] < k:
            raise ValueError(f"{name}: {int(found[index])} eigenvalues of Im lambda >= 0, fewer than n_modes = {k}")
        if np.any(share[index] > ASIDE_SHARE):
            raise ValueError(f"{name}: n_modes = {k} is more than the basis of {basis - int(aside[index])} independent "
                             f"vectors holds near the shift: raise real_modes (now {real})")
        _check_modes(name, lam_b[index], simple[index], split[index], float(typical[index]), norm[index], options)
        _report(name, level, shift[index], lam_b[index], f", {real} real modes, order {order}, a basis of "
                f"{basis - int(aside[index])} vectors ({int(aside[index])} dependent set aside)")
        if _log.isEnabledFor(level):
            _log.log(level, "%s: backward errors %s (right), %s (left)", name, _listed(errors[index][0], "%.1e"),
                     _listed(errors[index][1], "%.1e"))
        if order > 0:
            change, j = _change(lam_b[index], previous[index])
            worst.append(change)
            if _log.isEnabledFor(level):
                _log.log(level, "%s: the growth rates change by %.3g %% at most from the order %d to %d (mode %d, "
                         "%.6g Hz)", name, 100.0 * change, order - 1, order, j + 1,
                         lam_b[index][j].imag / (2.0 * np.pi))
    _summary("homotopy", n_cases, k, lam_b)
    if worst and max(worst) > STABLE:
        _log.warning("homotopy: the growth rates change by %.3g %% from the order %d to %d (more than %g %%%s): the "
                     "modes are not stabilized; raise homotopy_order or real_modes (now %d and %d)",
                     100.0 * max(worst), order - 1, order, 100.0 * STABLE,
                     f", in {sum(w > STABLE for w in worst)} of {n_cases} cases" if n_cases > 1 else "", order, real)
    return np.array(lam_b), np.array(phi_b), np.array(psi_b)
