"""LOBPCG: the lowest eigenpairs of K phi = lambda M phi in JAX, on the device of the arrays (private): the method
``"lobpcg"`` of `analysis.modal_analysis` (`linalg.eigen`, task T01.4, decision
``docs/decisions/2026-12-11-lobpcg.md``).

    out = lobpcg(K, M, k, shift, tol, max_iterations, seed)       # Outcome: lam [k], phi [n, k], the tests
    dphi = tangents(K, M, lam, phi, M @ phi, rhs, c, shift)        # the bordered systems of linalg.eigen, by CG

**The method** (A. V. Knyazev, "Toward the optimal preconditioned eigensolver: locally optimal block preconditioned
conjugate gradient method", SIAM J. Sci. Comput. 23 (2001) 517-541; the basis of U. Hetmaniuk and R. Lehoucq, "Basis
selection in LOBPCG", J. Comput. Phys. 218 (2006) 324-332; the orthonormalization SVQB of A. Stathopoulos and K. Wu,
"A block orthogonalization procedure with constant synchronization requirements", SIAM J. Sci. Comput. 23 (2002)
2165-2182; the robustness checks of J. A. Duersch, M. Shao, C. Yang, M. Gu, "A robust and efficient implementation of
LOBPCG", SIAM J. Sci. Comput. 40 (2018) C655-C676). K symmetric semi-definite (rigid-body modes allowed), M symmetric
positive definite: the k lowest eigenpairs (on an indefinite K, the most negative eigenvalues, where the shift-invert
of Lanczos gives those closest to its shift; `linalg.eigen`). What it cannot take is said by `Outcome.fault` (`FAULTS`),
and the iterations stop at once on a fault of the matrices or on results that are no longer finite. A block X of
m = `block` (k) columns (k + max(`GUARD_MIN`, ceil(`GUARD_FRACTION` k)) guard vectors, which need not converge)
starts from ``jax.random.normal`` of the key ``seed`` (the same on every device), M-orthonormalized, then each
iteration of a ``lax.while_loop`` (fixed shapes: ``jit``, ``vmap``):

1. R = K X - M X diag(theta) and the tests of each of the k first pairs (below);
2. W = T R, T the Jacobi preconditioner of K - shift M (the inverse of its diagonal; the shift of `linalg.eigen`, below
   zero: K - shift M is positive definite for a free structure too); the columns of the converged pairs set to zero
   (soft locking by a mask: X keeps them, no direction is sought for them), and those of P too;
3. Y = [W, P] made M-orthogonal to X (Y - X (X^T M Y), Hetmaniuk and Lehoucq) and M-orthonormal by SVQB, twice
   ("twice is enough"): G = Y^T M Y, D = diag(G)^-1/2, D G D = U L U^T, the columns of L < `DROP` max L masked (zero:
   the shapes stay fixed), Y <- Y D U L^-1/2;
4. Rayleigh-Ritz on S = [X, Y] (M-orthonormal): the m lowest eigenpairs of S^T K S (``eigh``), the masked columns
   given a diagonal penalty above every Ritz value so that none is taken; X <- S C_x, theta the m lowest values;
5. P <- S C_p, C_p the coefficients of Y in C_x made orthogonal to C_x (P M-orthogonal to the new X: Hetmaniuk and
   Lehoucq's basis, which keeps the method stable near convergence, where W and P are nearly parallel);
6. the products of an iteration: M W (for the Gram matrix of SVQB) and K Y, explicit after the orthonormalization
   (SVQB multiplies the columns by up to DROP^-1/2, 2e6: a K Y that followed the transformation kept the round-off
   of K W and K P amplified as much, and the free hex20 beam of the tests stagnated at backward errors of 1e-9);
   M X, K X and M P follow the small transformations of the basis (the drift of K X measured at 1.4e-15 of |K|_1
   |x| after 434 iterations at 46 080 dofs; M Y explicit too changes nothing measurable: 453 iterations against 482
   on the free beam, the same errors).

**The tests** (each pair i of the k first; either suffices): the relative residual rho_i = |r_i| / (|theta_i| |M x_i|)
<= ``tol``, or the backward error eta_i = |r_i| / ((|K|_1 + |theta_i| |M|_1) |x_i|) <= `FLOOR` (1e3 eps). rho alone
cannot pass below about eps lambda_max / theta_i (the round-off of K x): never on the lowest modes of a stiff model nor
on the rigid-body modes (theta = 0), which eta passes at round-off. After the loop the tests are made again on explicit
products K X and M X, with a margin of `MARGIN` for the drift above: their values are the ones reported.

**The derivatives** (`tangents`): the bordered systems of the one rule of `linalg.eigen` (``_eigenpairs_jvp``), solved
without a factorization. dphi_i = sum_j a_j phi_j + w_i over the k modes computed Phi, w_i M-orthogonal to Phi: a_i =
c_i (the normalization row), a_j = phi_j^T rhs_i / (lambda_j - lambda_i) for j != i (the equation projected on phi_j),
and w_i solves P^T (K - lambda_i M) P w = P^T rhs_i, P = I - Phi Phi^T M, positive definite on the M-complement of Phi
(its eigenvalues lambda_j - lambda_i, j > k). The solve takes the invertible A_i = P^T (K - lambda_i M) P + M Phi Phi^T
M (symmetric positive definite; the second term acts on span(Phi) alone, where the solution has no component), so that
``jax.lax.custom_linear_solve`` derives an exact inverse (the transposed and second derivatives follow): its matvec is
differentiable in K, M, lambda and Phi, its solve the conjugate gradient of JAX preconditioned by P T P^T + Phi Phi^T,
then a check of the true residual (below `TANGENT_CHECK` ``TANGENT_TOL |b|``, or at the round-off of the product,
`FLOOR` ``(|K|_1 + lambda_i |M|_1) |x|``: a conjugate gradient with Jacobi may stall there on a slender model, task
T01.8) that raises when it did not converge. The k systems run together
(``jax.vmap``: the loop goes to the slowest). JAX eliminates them when only eigenvalues or frequencies are used.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg

from dyna_jax.linalg.sparse import SparseMatrix

_EPS = float(np.finfo(np.float64).eps)
#: The default ``tol`` of ``method="lobpcg"``: the relative residual |K x - theta M x| / (|theta| |M x|) of each pair.
LOBPCG_TOL = 1e-10
#: The backward error eta under which a pair is converged whatever its relative residual (round-off: 1e3 eps).
FLOOR = 1e3 * _EPS
#: The default ``max_iterations`` of ``method="lobpcg"``; measured with Jacobi on the bench beam (10 modes): 70,
#: 141 to 143, 272 to 274 and 411 to 440 iterations (CPU, GPU) at 576, 2160, 14 520 and 46 080 free dofs (about
#: 1 / h): a margin of 4.5 at 46 080 dofs.
LOBPCG_ITERATIONS = 2000
#: The guard vectors of the block: max(GUARD_MIN, ceil(GUARD_FRACTION k)) beyond the k modes asked.
GUARD_MIN = 4
GUARD_FRACTION = 0.2
#: SVQB masks the columns whose eigenvalue of the scaled Gram matrix is below DROP times the largest (dependent).
DROP = 1e3 * _EPS
#: The final tests on explicit products pass at MARGIN times ``tol`` and `FLOOR` (the drift of the implicit products).
MARGIN = 10.0
#: The conjugate gradients of the eigenvector derivatives stop at this relative residual |b - A x| <= tol |b|.
TANGENT_TOL = 1e-12
#: ... and their true residual is checked against TANGENT_CHECK times TANGENT_TOL |b| (or the round-off of A x).
TANGENT_CHECK = 10.0
#: The faults of an outcome (`Outcome.fault`), the first that applies: none; K or M holds values that are not
#: finite; a dof of M without a positive diagonal; a diagonal of K - shift M not positive (its Jacobi preconditioner:
#: K not positive semi-definite); results that are not finite (M not positive definite, K not semi-definite).
FAULTS = ("none", "not finite", "massless", "preconditioner", "broken")
#: The message of a derivative whose conjugate gradient did not converge.
TANGENT_MESSAGE = ("the derivative of a mode by method='lobpcg': its deflated conjugate gradient did not converge (a "
                   "gap lambda_(k+1) - lambda_i too small: ask for more modes, or take method='lanczos' on the CPU)")


def block(k: int) -> int:
    """The size of the block for k modes: k + max(`GUARD_MIN`, ceil(`GUARD_FRACTION` k))."""
    return k + max(GUARD_MIN, math.ceil(GUARD_FRACTION * k))


class Outcome(NamedTuple):
    """What `lobpcg` returns, one case (leading axes under ``jax.vmap``)."""

    lam: jax.Array           #: [k] the eigenvalues, ascending
    phi: jax.Array           #: [n, k] the modes, M-normalized (their signs left to the caller)
    iterations: jax.Array    #: the iterations made
    residuals: jax.Array     #: [k] rho, the relative residuals (explicit products)
    errors: jax.Array        #: [k] eta, the backward errors (explicit products)
    converged: jax.Array     #: every pair passed a test (with `MARGIN`)
    fault: jax.Array         #: the index in `FAULTS` of what went wrong, 0 for nothing


def _norm_1(A: SparseMatrix):
    """|A|_1, the largest column sum of |A| (that of the rows for a symmetric A), in JAX."""
    return jax.ops.segment_sum(jnp.abs(A.values), A.pattern.cols, num_segments=A.n).max()


def _svqb(Y, MY):
    """Y M-orthonormalized by SVQB (module, step 3), MY transformed alike, and the columns kept [p] (the others are
    zero). Y is M-orthonormal to round-off over the kept columns, whatever the conditioning of Y up to `DROP`."""
    G = Y.T @ MY
    G = 0.5 * (G + G.T)
    d = jnp.diagonal(G)
    scale = jnp.where(d > 0, 1.0 / jnp.sqrt(jnp.where(d > 0, d, 1.0)), 0.0)
    values, U = jnp.linalg.eigh(scale[:, None] * G * scale[None, :])
    kept = values > DROP * jnp.max(values)
    T = scale[:, None] * U * jnp.where(kept, 1.0 / jnp.sqrt(jnp.where(kept, values, 1.0)), 0.0)[None, :]
    return Y @ T, MY @ T, kept


def _orthonormal(Y, MY, X, MX):
    """Y made M-orthogonal to the M-orthonormal X, then M-orthonormalized by SVQB, twice; MY alike."""
    kept = None
    for _ in range(2):
        c = MX.T @ Y                                                # X^T M Y
        Y, MY = Y - X @ c, MY - MX @ c
        Y, MY, kept = _svqb(Y, MY)
    return Y, MY, kept


def lobpcg(K: SparseMatrix, M: SparseMatrix, k: int, shift, tol: float, max_iterations: int, seed) -> Outcome:
    """The k lowest eigenpairs of K phi = lambda M phi (module), without derivative rule: ``shift`` the shift of the
    Jacobi preconditioner of K - shift M (below zero), ``tol`` the relative residual of each pair, ``seed`` the key of
    the start block (a traced integer: the caller makes the iterations wait for its clock). Pure JAX, one case."""
    n, m = K.n, block(k)
    k_diag, m_diag = K.diagonal(), M.diagonal()
    inverse = 1.0 / (k_diag - shift * m_diag)
    norm_k, norm_m = _norm_1(K), _norm_1(M)
    finite = jnp.all(jnp.isfinite(K.values)) & jnp.all(jnp.isfinite(M.values))
    fault = jnp.select([~finite, ~jnp.all(m_diag > 0), ~jnp.all(k_diag - shift * m_diag > 0)], [1, 2, 3], 0)

    def tests(X, MX, KX, theta, margin=1.0):
        R = KX - MX * theta
        r = jnp.linalg.norm(R, axis=0)
        rho = r / (jnp.abs(theta) * jnp.linalg.norm(MX, axis=0))
        eta = r / ((norm_k + jnp.abs(theta) * norm_m) * jnp.linalg.norm(X, axis=0))
        return R, rho, eta, (rho <= margin * tol) | (eta <= margin * FLOOR)

    X = jax.random.normal(jax.random.key(seed), (n, m), K.values.dtype)
    MX = M @ X
    for _ in range(2):
        X, MX, _ = _svqb(X, MX)
    KX = K @ X
    theta, C = jnp.linalg.eigh(0.5 * (X.T @ KX + KX.T @ X))
    X, MX, KX = X @ C, MX @ C, KX @ C
    R, _, _, converged = tests(X, MX, KX, theta)
    zeros = jnp.zeros_like(X)
    guard = jnp.ones(m - k, bool)

    def unfinished(state):                                             # a fault: no iteration, or no more
        return (state[0] < max_iterations) & ~jnp.all(state[-1][:k]) & (fault == 0) & jnp.all(jnp.isfinite(state[4]))

    def iteration(state):
        it, X, MX, KX, theta, P, MP, R, converged = state
        active = jnp.concatenate([~converged[:k], guard]).astype(X.dtype)
        W = inverse[:, None] * R * active
        Y = jnp.concatenate([W, P * active], axis=1)
        MY = jnp.concatenate([M @ W, MP * active], axis=1)
        Y, MY, kept = _orthonormal(Y, MY, X, MX)
        KY = K @ Y                       # explicit: SVQB's transformation would amplify the round-off of K W and K P
        S, MS, KS = (jnp.concatenate(pair, axis=1) for pair in ((X, Y), (MX, MY), (KX, KY)))
        A = S.T @ KS
        A = 0.5 * (A + A.T)
        mask = jnp.concatenate([jnp.ones(m, bool), kept])
        penalty = 2.0 * jnp.max(jnp.sum(jnp.abs(A), axis=1)) + 1.0      # above every eigenvalue (Gershgorin)
        A = jnp.where(mask[:, None] & mask[None, :], A, 0.0) + jnp.diag(jnp.where(mask, 0.0, penalty))
        values, C = jnp.linalg.eigh(A)
        Cx = C[:, :m]
        Cp = Cx.at[:m].set(0.0)
        Cp = Cp - Cx @ (Cx.T @ Cp)                                     # P M-orthogonal to the new X
        X, MX, KX = S @ Cx, MS @ Cx, KS @ Cx
        P, MP = S @ Cp, MS @ Cp
        theta = values[:m]
        R, _, _, converged = tests(X, MX, KX, theta)
        return it + 1, X, MX, KX, theta, P, MP, R, converged

    state = (jnp.asarray(0), X, MX, KX, theta, zeros, zeros, R, converged)
    it, X, MX, KX, theta, *_ = jax.lax.while_loop(unfinished, iteration, state)
    X, theta = X[:, :k], theta[:k]
    MX, KX = M @ X, K @ X                                              # the final tests on explicit products
    _, rho, eta, converged = tests(X, MX, KX, theta, MARGIN)
    norms = jnp.sqrt(jnp.sum(X * MX, axis=0))
    phi = X / norms
    broken = ~(jnp.all(jnp.isfinite(theta)) & jnp.all(jnp.isfinite(norms)))
    fault = jnp.where((fault == 0) & broken, 4, fault)
    return Outcome(theta, phi, it, rho, eta, jnp.all(converged), fault)


@jax.jit
def tangents(K: SparseMatrix, M: SparseMatrix, lam, phi, Mphi, rhs, c, shift):
    """The eigenvector tangents [n, k] of the bordered systems [[K - lam_i M, M phi_i], [phi_i^T M, 0]] [dphi_i; mu] =
    [rhs_i; c_i] (`linalg.eigen`), without a factorization (module): ``lam`` [k], ``phi`` [n, k] the modes computed,
    ``Mphi`` = M phi, ``rhs`` [n, k], ``c`` [k], ``shift`` that of the preconditioner. Differentiable to any order;
    compiled (one program outside ``jax.jit``)."""
    n, k = phi.shape
    inverse = jax.lax.stop_gradient(1.0 / (K.diagonal() - shift * M.diagonal()))
    norm_k, norm_m = jax.lax.stop_gradient((_norm_1(K), _norm_1(M)))
    projected = phi.T @ rhs                                            # [j, i] = phi_j^T rhs_i
    same = jnp.eye(k, dtype=bool)
    a = jnp.where(same, c[None, :], projected / jnp.where(same, 1.0, lam[:, None] - lam[None, :]))
    b = rhs - Mphi @ projected                                         # P^T rhs_i

    def deflated(x):                                                   # P x = x - Phi Phi^T M x
        return x - phi @ (Mphi.T @ x)

    def deflated_t(y):                                                 # P^T y
        return y - Mphi @ (phi.T @ y)

    def one(lam_i, b_i):
        def matvec(x):
            z = deflated(x)
            return deflated_t(K @ z - lam_i * (M @ z)) + Mphi @ (Mphi.T @ x)

        def preconditioner(r):
            return deflated(inverse * deflated_t(r)) + phi @ (phi.T @ r)

        def solve(matvec, b):
            x, _ = cg(matvec, b, M=preconditioner, tol=TANGENT_TOL, atol=0.0, maxiter=10 * n)
            residual = jnp.linalg.norm(b - matvec(x))
            # converged: the residual asked, or that of the round-off of the product A x (|A|_1 >= |A|_2: A symmetric)
            bound = jnp.maximum(TANGENT_CHECK * TANGENT_TOL * jnp.linalg.norm(b),
                                FLOOR * (norm_k + jnp.abs(lam_i) * norm_m) * jnp.linalg.norm(x))
            return eqx.error_if(x, ~(residual <= bound), TANGENT_MESSAGE)

        return jax.lax.custom_linear_solve(matvec, b_i, solve, symmetric=True)

    w = jax.vmap(one, in_axes=(0, 1), out_axes=1)(lam, b)
    return phi @ a + deflated(w)
