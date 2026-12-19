"""Sparse direct solvers ("backends"), on the host or on the device.

A backend has a ``name`` and says where it runs: ``where`` (read by ``getattr(backend, "where", "host")``).

``where = "host"`` (SuperLU, and any backend without the attribute): ``factorize(csc)`` turns a SciPy CSC matrix
into a factorization object, called on the host by a JAX callback (`linalg.factorize`), with

    solve(b, trans)   b [n] or [n, k], trans "N" (A x = b) or "T" (A^T x = b, never the conjugate A^H); b may be
                      read-only (on the CPU it is XLA's buffer, read again after the solve): never written
    nbytes            approximate memory held by the factors

and optionally ``dtypes``, the types of the values it factorizes (`_dtypes`; without the attribute ``("float64",)``):
SuperLU takes ``("float64", "complex128")`` (the matrix Z = K - omega^2 M + i omega C of a harmonic analysis, task
T02.1), its right-hand sides of the type of its factors (`linalg.factorize` solves the real and imaginary parts of a
complex right-hand side on real factors apart); PARDISO and cuDSS take float64 only (a complex matrix with
``backend=None`` goes to SuperLU on the host).

SciPy's SuperLU (BSD-3) ships with the library. Intel MKL PARDISO (`Pardiso`, ``"pardiso"``) is registered when the
optional MKL is installed (``pip install dyna-jax[pardiso]``: Intel Simplified Software License, proprietary), and is
then the default on the CPU from `SMALL` rows on (`_host_default`; SuperLU below, and without MKL). cuDSS (NVIDIA,
the wheel ``nvidia-cudss-cu12`` 1.x, optional) is registered as ``"cudss"`` when its library file is found (it is
loaded at its first factorization, never at import), and is then the default of `linalg.factorize` on the GPU. Other
solvers (MUMPS...) plug in through `register_backend`; the JAX side does not change.

The library calls a backend of the host through `_factorize`: a backend that defines
``_factorize_structure(csc, values)`` (`Pardiso`) receives the host CSC structure of the pattern
(`linalg.sparse._CSCStructure`) and prepares its index arrays once per pattern; any other one receives
``csc.matrix(values)``, by its ``factorize`` or, when it defines it, by the private method ``_factorize_definite(A)``
for a matrix that the calling code of the library builds symmetric and knows positive definite
(`linalg.factorization._factorize` with ``definite=True``: the stiffness of a held structure, the step matrix of
generalized-alpha, K - sigma M at a shift sigma <= 0). It returns the same kind of object as ``factorize`` and raises
the same errors; a matrix that is not positive definite after all is still factorized right (SuperLU falls back to
partial pivoting). `Pardiso` takes no hint: its matrix type is chosen by the values.

``where = "device"`` (cuDSS on the GPU): the factors stay on the device, and the backend gives two **JAX**
functions, traceable, which call the device library from a `jax.experimental.buffer_callback` (its buffers are the
arrays on the device):

    platforms                                   the platforms of JAX where it runs, ("gpu",)
    factorize_device(csc, values, symmetric)    values [..., nnz] (CSC order), symmetric [...] (bool): handles [...]
    solve_device(handles, b, trans)             b [..., n], trans "N" or "T": x [..., n]

their factorization objects, in the store, add ``device_nbytes`` (their memory on the device) and ``release()``
(called when the store evicts them). `linalg.factorize` takes one way or the other by ``where``; a backend of the device
refuses a computation on a platform outside its ``platforms``: `linalg.factorize` on concrete values, the backend itself
when a program traced for it runs elsewhere (tracers carry no device; cuDSS: in its callback). It takes no hint
``definite`` either: cuDSS reads the symmetry from the values (`linalg.factorization._symmetric`) and tries Cholesky
first on a symmetric one.

At DEBUG level, each backend writes one message per factorization (size, fill, pivots, mode, time); at INFO, SuperLU
writes one per fall back from its symmetric mode, with its reason.

SciPy's SuperLU frees the memory of its factors only on the thread that made them (measured with SciPy 1.18.1:
factors dropped by another thread stay allocated, their size and more lost each time). JAX calls the host callbacks
from the threads of its pool, and the store drops an evicted factorization on the thread of a later `put`: so every
``splu`` of `SuperLU` runs on a thread of SuperLU (`_on_superlu_thread`: an idle one, another while several threads
factorize together), and a `SuperLUFactorization` gives its factors back to the thread that made them to be freed
when it is dropped (a ``queue.SimpleQueue``, safe in ``__del__``; task T02.1, decision
``2026-12-02-harmonic-analysis.md``).
"""
from __future__ import annotations

import atexit
import logging
import os
import queue
import threading
import time
import traceback
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from dyna_jax.linalg import _cudss, _pardiso
from dyna_jax.linalg.sparse import _CSCStructure

_log = logging.getLogger(__name__)


class SingularMatrixError(RuntimeError):
    """The matrix is singular up to round-off (typically a structure that is not held)."""


class SuperLUFactorization:
    """LU factors of SciPy's SuperLU, made on a thread of SuperLU and freed there (`__del__`)."""

    def __init__(self, lu: spla.SuperLU, U: sp.csc_matrix | None = None):
        self._lu = lu
        self._worker = getattr(_LOCAL, "worker", None)  # the thread of SuperLU that made them, which frees them
        U = lu.U if U is None else U                      # each read of lu.L and lu.U is a copy: pass U once read
        self._factor_nnz = int(lu.L.nnz + U.nnz)
        # a value (8 bytes real, 16 complex) and a row index (4) per term, and the permutations and scalings
        self.nbytes = self._factor_nnz * (U.dtype.itemsize + 4) + 4 * 8 * lu.shape[0]

    def solve(self, b: np.ndarray, trans: str = "N") -> np.ndarray:
        return self._lu.solve(np.ascontiguousarray(b), trans=trans)

    def __del__(self):
        _free([self.__dict__.pop("_lu", None)], self.__dict__.pop("_worker", None))   # the list: the only reference


class SuperLU:
    """SciPy SuperLU, the default backend.

    ``permc_spec="MMD_AT_PLUS_A"`` orders on the pattern of A + A^T, the right model for finite element
    matrices (symmetric pattern): on a brake tangent hytwin measured 1.75x less fill than COLAMD.

    ``factorize`` pivots by rows (partial pivoting, SuperLU's threshold 1). The library factorizes the matrices it
    builds symmetric positive definite with the private ``_factorize_definite``: SuperLU's symmetric mode (the
    ordering applied to rows and columns, pivots taken on the diagonal), the same fill, 9 to 13 times faster on gmsh
    tetrahedra at one BLAS thread (decision ``2026-11-28-superlu-symmetric-mode.md``). Only with a symmetric
    ordering (`SYMMETRIC_ORDERINGS`); with another ``permc_spec`` (``"COLAMD"``, which orders A^T A) it is
    ``factorize``.
    """

    name = "superlu"
    #: SuperLU factorizes real and complex matrices (``splu`` in complex128: Z of a harmonic analysis), with
    #: partial pivoting for a complex one (the symmetric mode is for the real positive definite ones).
    dtypes = ("float64", "complex128")

    def __init__(self, permc_spec: str = "MMD_AT_PLUS_A", check_singular: bool = True):
        self.permc_spec = permc_spec
        self.check_singular = check_singular

    def factorize(self, A: sp.csc_matrix) -> SuperLUFactorization:
        """Factorize the SciPy sparse matrix ``A`` on the thread of SuperLU.

        Parameters
        ----------
        A : scipy.sparse.csc_matrix
            The matrix, CSC.
        """
        return _on_superlu_thread(self._partial_pivoting, A)

    def _partial_pivoting(self, A: sp.csc_matrix) -> SuperLUFactorization:
        _check_finite(A)
        began = time.perf_counter()
        try:
            lu = spla.splu(A, permc_spec=self.permc_spec)
        except RuntimeError as err:                    # SuperLU only detects exactly zero pivots
            raise SingularMatrixError(str(err)) from err
        factorized = time.perf_counter()
        debug = _log.isEnabledFor(logging.DEBUG)
        U = lu.U if self.check_singular or debug else None
        ratio = _pivot_ratio(U.diagonal()) if U is not None else None
        if self.check_singular:
            _check_regular(lu, A, ratio)
        factorization = SuperLUFactorization(lu, U)
        if debug:
            _debug(A, factorization, ratio, "partial pivoting", began, factorized)
        return factorization

    def _factorize_definite(self, A: sp.csc_matrix) -> SuperLUFactorization:
        """``factorize`` for a matrix built symmetric and known positive definite: SuperLU's symmetric mode.

        ``SymmetricMode`` orders A + A^T and applies the ordering P to the rows and the columns; with
        ``diag_pivot_thresh=0`` each pivot is the diagonal entry of P A P^T. For A symmetric positive definite,
        Gaussian elimination without pivoting exists, is stable, and its pivots (those of LDL^T) are all positive
        (Golub and Van Loan, Matrix Computations, 4.2): no row is exchanged (``perm_r == perm_c``). A pivot <= 0, an
        exchanged row or an exactly zero pivot (``splu`` raises) prove that A is not positive definite: then
        (whatever ``check_singular``) one INFO message gives the reason and A is factorized again by ``factorize``,
        today's factors (its `SingularMatrixError` for a singular matrix). With every pivot positive and no row
        exchanged, the factors are those of a positive definite matrix (no growth without pivoting), and a pivot
        ratio under `PIVOT_RATIO` gets the probes of `_check_regular` on them, as partial pivoting does
        (`SingularMatrixError`, its message, when ``check_singular``). The pivots do not test the symmetry: the hint
        must come from code that builds A symmetric.
        """
        return _on_superlu_thread(self._symmetric_mode, A)

    def _symmetric_mode(self, A: sp.csc_matrix) -> SuperLUFactorization:
        if self.permc_spec not in SYMMETRIC_ORDERINGS:
            return self._partial_pivoting(A)
        _check_finite(A)
        began = time.perf_counter()
        try:
            lu = spla.splu(A, permc_spec=self.permc_spec, diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        except RuntimeError as err:                    # SuperLU's exactly zero pivot ("Factor is exactly singular")
            return self._fall_back(A, f"splu: {err}")
        factorized = time.perf_counter()
        U = lu.U                                       # a copy: read once
        pivots = U.diagonal()
        reason = _not_definite(lu, pivots)
        if reason is not None:
            del lu, U
            return self._fall_back(A, reason)
        ratio = _pivot_ratio(pivots)
        if self.check_singular:
            _check_regular(lu, A, ratio)
        factorization = SuperLUFactorization(lu, U)
        if _log.isEnabledFor(logging.DEBUG):
            _debug(A, factorization, ratio, "symmetric mode", began, factorized)
        return factorization

    def _fall_back(self, A: sp.csc_matrix, reason: str) -> SuperLUFactorization:
        _log.info("superlu: the matrix taken as symmetric positive definite is not (%s; n = %d): factorized again "
                  "with partial pivoting", reason, A.shape[0])
        return self._partial_pivoting(A)


_LOCAL = threading.local()            # .worker: on a thread of SuperLU, its `_Worker`
_POOL = threading.Condition()         # guards _IDLE and _STARTED
_IDLE: list = []                      # the threads of SuperLU waiting for a factorization
_STARTED = 0
_WORKERS: list = []                   # all of them (`_stop_workers`)
_EXITING = False
#: The most threads of SuperLU: factorizations asked together by more threads wait for one.
MAX_SUPERLU_THREADS = os.cpu_count() or 1


class _Worker:
    """A thread of SuperLU: it runs the factorizations given to it (`_on_superlu_thread`) one at a time, and frees the
    factors it made when they are dropped (`SuperLUFactorization.__del__` puts them in its queue)."""

    def __init__(self, number: int):
        self.pid = os.getpid()
        self.queue = queue.SimpleQueue()          # `_Job`s, and lists that hold factors to free
        self.thread = threading.Thread(target=self._run, name=f"dyna_jax-superlu-{number}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        _LOCAL.worker = self
        while True:
            item = self.queue.get()
            if item is None:                       # the interpreter exits (`_stop_workers`)
                return
            if isinstance(item, list):
                item.clear()                       # the only reference to the factors: freed on this thread
            else:
                item.run()
                _give_back(self)                   # idle again before its caller wakes, even one interrupted
                item.done.set()
            del item                               # holds nothing while it waits


class _Job:
    """A factorization ``make(A)`` to run on a thread of SuperLU, and its outcome (``done`` set by whoever runs it,
    after `run`)."""

    __slots__ = ("make", "A", "result", "error", "done")

    def __init__(self, make, A):
        self.make, self.A, self.result, self.error = make, A, None, None
        self.done = threading.Event()

    def run(self) -> None:
        try:
            self.result = self.make(self.A)
        except BaseException as err:
            traceback.clear_frames(err.__traceback__)   # the locals of its frames (factors) freed on this thread
            self.error = err
        finally:
            self.make = self.A = None


def _on_superlu_thread(make, A):
    """``make(A)`` run on a thread of SuperLU, so that the factors made there are freed there (the module
    docstring): an idle one, or a new one while fewer than `MAX_SUPERLU_THREADS` run (factorizations asked by several
    threads together run together, SciPy's ``splu`` releases the GIL); directly on a thread of SuperLU, and once the
    interpreter exits (`_stop_workers`: its threads have ended). The thread puts itself back among the idle ones when
    the factorization ends, not the caller: a caller interrupted while it waits (KeyboardInterrupt) leaves it busy
    until then."""
    if _EXITING or getattr(_LOCAL, "worker", None) is not None:
        return make(A)
    job = _Job(make, A)
    worker = _take_worker()
    try:
        worker.queue.put(job)
    except BaseException:
        _give_back(worker)
        raise
    while not job.done.wait(1.0):
        if not worker.thread.is_alive():       # ended at exit before it took the job: it never will
            job.run()
            job.done.set()
    if job.error is not None:
        error, job.error = job.error, None
        raise error
    result, job.result = job.result, None
    return result


def _take_worker() -> _Worker:
    global _STARTED
    with _POOL:
        while not _IDLE and _STARTED >= MAX_SUPERLU_THREADS:
            _POOL.wait()
        if _IDLE:
            return _IDLE.pop()
        _STARTED += 1
        worker = _Worker(_STARTED - 1)
        _WORKERS.append(worker)
        return worker


def _give_back(worker: _Worker) -> None:
    with _POOL:
        if worker.pid == os.getpid() and not _EXITING:
            _IDLE.append(worker)
        _POOL.notify()


@atexit.register
def _stop_workers() -> None:
    """At exit, before the interpreter is finalized: the threads of SuperLU free what they were given, end, and are
    waited for (10 s at most: one may run a factorization asked by a daemon thread). The factors dropped later, at the
    finalization, are dropped where they are (`_free`): SciPy then frees nothing, but leaves no error behind, their
    thread having ended (an error of SciPy left pending when the thread that made them still runs: Python exits with
    status 120, "Exception ignored in <stdout>: TypeError: an integer is required", measured)."""
    global _EXITING
    _EXITING = True
    with _POOL:
        workers = list(_WORKERS)
        _IDLE.clear()
    for worker in workers:
        worker.queue.put(None)
    deadline = time.monotonic() + 10.0
    for worker in workers:
        worker.thread.join(max(0.0, deadline - time.monotonic()))


def _forget_workers() -> None:
    """In a forked child: no thread of SuperLU (those of the parent are not there), the child starts its own."""
    global _POOL, _IDLE, _STARTED, _WORKERS
    _POOL, _IDLE, _STARTED, _WORKERS = threading.Condition(), [], 0, []


os.register_at_fork(after_in_child=_forget_workers)


def _free(held: list, worker: _Worker | None) -> None:
    """Free the SuperLU factors that ``held`` holds (their only reference) on ``worker``, the thread that made them:
    ``SimpleQueue.put`` is reentrant, safe in ``__del__`` (no lock that a collection could find taken). In place when
    they were made on this thread (or by hand, ``worker`` None), or by the parent of a fork (no thread of theirs is
    here: they stay, a copy of the parent's memory)."""
    if _EXITING or worker is None or worker is getattr(_LOCAL, "worker", None) or worker.pid != os.getpid():
        held.clear()
    else:
        worker.queue.put(held)


#: Orderings of SuperLU that are symmetric permutations (the same for rows and columns): those under which
#: `SuperLU._factorize_definite` takes the symmetric mode.
SYMMETRIC_ORDERINGS = ("MMD_AT_PLUS_A", "NATURAL")


def _check_finite(A: sp.csc_matrix) -> None:
    if not np.all(np.isfinite(A.data)):
        raise ValueError("the matrix has non-finite values")


def _not_definite(lu: spla.SuperLU, pivots: np.ndarray) -> str | None:
    """Why the factors of SuperLU's symmetric mode show that the matrix is not positive definite, or None."""
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return "rows exchanged"
    negative = int(np.count_nonzero(~(pivots > 0.0)))               # NaN too
    if negative:
        return f"{negative} pivot{'s' if negative > 1 else ''} <= 0"
    return None


def _why_not_definite(A: sp.csc_matrix) -> str | None:
    """Why the real symmetric ``A`` is not positive definite, or None when it is: the factorization of SuperLU's
    symmetric mode (`SuperLU._factorize_definite`: diagonal pivots), its pivots read by `_not_definite` (positive and
    no row exchanged: then A is positive definite), an exactly zero pivot too. A check of the matrices that a user
    gives (`model.MatrixModel`'s mass), on a thread of SuperLU; its factors freed there."""
    def check(A):
        try:
            lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        except RuntimeError as err:                    # SuperLU's exactly zero pivot
            return f"splu: {err}"
        return _not_definite(lu, lu.U.diagonal())

    return _on_superlu_thread(check, sp.csc_matrix(A))


def _debug(A, factorization, ratio, mode: str, began: float, factorized: float) -> None:
    _log.debug("superlu: n = %d, nnz %d, factors %.1f MB (fill %.1f), pivot ratio %.1e, %s, in %.3g s "
               "(splu %.3g s, then the checks)", A.shape[0], A.nnz, factorization.nbytes / 1e6,
               factorization._factor_nnz / max(A.nnz, 1), ratio, mode, time.perf_counter() - began,
               factorized - began)


#: Below this ratio min|U_ii| / max|U_ii| the factorization is suspect and gets probed.
PIVOT_RATIO = 1e-12
#: Relative error of A^-1 (A z) = z above which the matrix is declared singular.
PROBE_TOL = 1e-6


def _pivot_ratio(pivots: np.ndarray) -> float:
    """``min |U_ii| / max |U_ii|`` of the pivots ``U.diagonal()`` of SuperLU factors (exactly zero pivots were
    refused by ``splu``)."""
    pivots = np.abs(pivots)
    return float(pivots.min() / pivots.max())


def _check_regular(lu: spla.SuperLU, A: sp.csc_matrix, ratio: float) -> None:
    """Detect a matrix that is singular up to round-off, which SuperLU factors silently.

    A free-floating body leaves a pivot of round-off size instead of zero, and the solution is then
    huge noise. Rule taken from hytwin (solver/CLAUDE.md): the pivot ratio (`_pivot_ratio`) alone
    depends on the scaling, so a small ratio only triggers three probes ``|A^-1 (A z) - z| / |z|``.
    """
    if ratio > PIVOT_RATIO:
        return
    _probe(lu.solve, A, f"pivot ratio {ratio:.1e}")


def _probe(solve, A: sp.csc_matrix, detail: str, equilibrated: bool = False) -> float:
    """The three probes ``|A^-1 (A z) - z| / |z|`` (one solve with three columns); `SingularMatrixError` above
    `PROBE_TOL`, with ``detail`` (what made the factorization suspect) in the message. Returns the largest error.

    ``equilibrated``: the probes of ``D A D``, ``D = diag(1 / sqrt(max_i |a_ij|))`` (a symmetric equilibration;
    1 for an empty column), made with the factors of A: ``z = D z'``, error ``|D^-1 (A^-1 (A z) - z)| / |z'|``. The
    error of a probe is about the condition number times the round-off: equilibrated, it no longer depends on the
    scaling of the unknowns (a regular bordered system whose blocks are 1e11 and 1 gives 4e-12 instead of 6e-7)."""
    z = np.random.default_rng(0).standard_normal((A.shape[0], 3))
    scale = np.ones(A.shape[0])
    if equilibrated:
        largest = abs(A).max(axis=0).toarray().ravel()
        scale = np.where(largest > 0, 1.0 / np.sqrt(np.where(largest > 0, largest, 1.0)), 1.0)
    x = scale[:, None] * z
    error = float((np.linalg.norm((solve(A @ x) - x) / scale[:, None], axis=0) / np.linalg.norm(z, axis=0)).max())
    if not error <= PROBE_TOL:                                 # NaN too
        raise SingularMatrixError(
            f"matrix singular up to round-off ({detail}, "
            f"probe error {error:.1e}): is the structure held by its boundary conditions?")
    return error


# ------------------------------------------------------------------------------------- MKL PARDISO
#: Asymmetry up to which `Pardiso` factorizes A as a symmetric matrix, measured on the equilibrated matrix
#: (`_asymmetry`: ``max |a_ij - a_ji| / sqrt(c_i c_j)``, c the largest magnitude of each column), so that small entries
#: next to a stiffness of 1e11 is tested at its own scale. An assembled stiffness is symmetric to round-off only:
#: measured 7e-17 to 2e-16 (hex8, hex20, tet4, mixed, quad4, K - sigma M).
SYMMETRY = 1e-13
#: Matrix types of PARDISO: real symmetric indefinite (Bunch-Kaufman pivoting), real unsymmetric.
SYMMETRIC, UNSYMMETRIC = -2, 11
_INT32_MAX = 2**31 - 1


def _check_int32(count: int, what: str) -> None:
    if count > _INT32_MAX:
        raise ValueError(f"pardiso: {what} of {count} entries exceeds the 32-bit indices of MKL's LP64 interface "
                         f"({_INT32_MAX}); use backend='superlu'")


def _mirror(csc: _CSCStructure):
    """For each entry (i, j) of the pattern, the position of (j, i), or nnz where the pattern has none [nnz]; the
    column of each entry [nnz]; the non-empty columns. Built once per pattern.

    The rows of each column must be sorted, without duplicates (every pattern of the library is: built by
    ``np.unique`` or in that order; PARDISO needs it too): checked here."""
    column = csc.column_of_entries()
    key = column * csc.n + csc.indices
    if not np.all(np.diff(key) > 0):
        raise ValueError("pardiso: the rows of each column of the pattern must be sorted, without duplicates")
    mirrored = csc.indices * csc.n + column
    position = np.minimum(np.searchsorted(key, mirrored), csc.nnz - 1)
    return np.where(key[position] == mirrored, position, csc.nnz), column, np.flatnonzero(np.diff(csc.indptr))


def _asymmetry(csc: _CSCStructure, values: np.ndarray) -> float:
    """``max |a_ij - a_ji| / sqrt(c_i c_j)`` over the entries (a_ji = 0 where the pattern has none), c the largest
    magnitude of each column: the asymmetry of the equilibrated matrix D A D, D = diag(1 / sqrt(c)), as `_probe`
    equilibrates it (inf for an entry whose row or column is all zero while it differs from its mirror)."""
    mirror, column, nonempty = csc.derived(("pardiso", "mirror"), _mirror)
    magnitude = np.abs(values)
    largest = np.zeros(csc.n)
    if nonempty.size:
        largest[nonempty] = np.maximum.reduceat(magnitude, csc.indptr[nonempty])
    difference = np.abs(values - np.append(values, 0.0)[mirror])
    scale = np.sqrt(largest[csc.indices] * largest[column])
    ratio = np.divide(difference, scale, out=np.where(difference > 0, np.inf, 0.0), where=scale > 0)
    return float(ratio.max(initial=0.0))


def _upper(csc: _CSCStructure):
    """PARDISO's arrays of a symmetric matrix: the upper triangle in CSR, which is the lower triangle of the CSC
    arrays (column j, rows i >= j), with every diagonal entry (PARDISO needs them, zero where the pattern has none).

    Returns ``(ia, ja, take)``: int32 CSR arrays, and the positions in ``append(values, 0)`` of their values."""
    column = csc.column_of_entries()
    kept = np.flatnonzero(csc.indices >= column)
    missing = np.setdiff1d(np.arange(csc.n), column[csc.indices == column])
    rows = np.concatenate([column[kept], missing])                         # CSR rows of the upper triangle
    cols = np.concatenate([csc.indices[kept], missing])
    take = np.concatenate([kept, np.full(missing.size, csc.nnz)])
    order = np.lexsort((cols, rows))
    _check_int32(order.size, "the upper triangle")
    ia = np.searchsorted(rows[order], np.arange(csc.n + 1)).astype(np.int32)
    return ia, cols[order].astype(np.int32), take[order]


def _general(csc: _CSCStructure):
    """PARDISO's arrays of an unsymmetric matrix: the CSC arrays as they are, int32 (the CSR arrays of A^T)."""
    _check_int32(csc.nnz, "the pattern")
    return csc.indptr.astype(np.int32), csc.indices.astype(np.int32)


class PardisoFactorization:
    """Factors of MKL PARDISO: one PARDISO handle, whose memory is released with this object.

    ``mtype`` is -2 (symmetric indefinite) or 11 (unsymmetric). ``nbytes`` is PARDISO's permanent memory, read after
    the factorization: ``iparm(16)`` (kept from the analysis) plus ``iparm(17)`` (the factors and the solve), both in
    KiB, plus the values it keeps for the iterative refinement of the solves.
    """

    def __init__(self, handle: _pardiso.Handle):
        self._handle = handle
        self.mtype = handle.mtype
        iparm = handle.iparm
        self._factor_nnz = int(iparm[17])                                  # iparm(18)
        self.perturbed = int(iparm[13])                                    # iparm(14)
        self.threads = handle.used                                         # MKL threads of its calls
        self.pivot_ratio = handle.pivot_ratio()
        self.nbytes = (int(iparm[15]) + int(iparm[16])) * 1024 + handle.a.nbytes

    def solve(self, b: np.ndarray, trans: str = "N") -> np.ndarray:
        if trans not in ("N", "T"):
            raise ValueError(f"trans must be 'N' or 'T', got {trans!r}")
        # unsymmetric: the arrays are the CSC ones of A, the CSR ones of A^T, so A x = b is their transposed solve
        return self._handle.solve(b, transposed_arrays=self.mtype == UNSYMMETRIC and trans == "N")


class Pardiso:
    """Intel MKL PARDISO, a parallel sparse direct solver (optional: ``pip install dyna-jax[pardiso]``).

    Registered as ``"pardiso"`` when the library ``libmkl_rt`` is found (`_pardiso.find`: ``DYNA_JAX_MKL_RT``, the
    ``lib`` folder of the environment, the system), without loading it; it is loaded, and its interface checked, at
    the first `get_backend` that names it or the first factorization. Each matrix is tested for symmetry
    (`SYMMETRY`, `_asymmetry`): a symmetric one is factorized as symmetric indefinite (``mtype = -2``, LDL^T with
    Bunch-Kaufman pivots: stiffnesses, ``K - sigma M``, the bordered systems of the mode derivatives), any other one as
    unsymmetric (``mtype = 11``: friction, the bordered systems of Lagrange multipliers). A symmetric factorization
    that perturbed pivots (below 1e-8 |A|: a saddle point with zero diagonal entries, a structure that is not held)
    is made again as unsymmetric, whose weighted matching and scaling perturb only below 1e-13 |A|: the solution is
    then that of A, not of a matrix perturbed at 1e-8.

    Parameters
    ----------
    threads : MKL threads during PARDISO's calls (set for the calling thread only, then restored); None: the
        default, ``MKL_NUM_THREADS`` when it is set, else MKL's number of cores up to 8 (`_pardiso.THREADS`: more were
        no faster in the measures of task E0). An integer >= 1. Factorizations that run at the same time (host
        callbacks of concurrent computations) each take that many. Two factorizations and solves of the same matrix
        on the same number of threads give the same bits (the solves are sequential, `_pardiso.SUBSTITUTIONS`). MKL
        starts its OpenMP with ``KMP_BLOCKTIME=0`` unless ``KMP_BLOCKTIME`` or ``OMP_WAIT_POLICY`` is set (the
        variable removed after): its threads sleep after each call instead of spinning (`_pardiso.BLOCKTIME`).
    check_singular : detect a matrix singular up to round-off, which PARDISO factorizes without an error (a
        structure that is not held gives noise): as for SuperLU, a suspect factorization triggers three probes
        ``|A^-1 (A z) - z| / |z|`` (`_probe`, one solve with three columns), `SingularMatrixError` above
        `PROBE_TOL`. Suspect: PARDISO perturbed pivots (``iparm(14) > 0``: those below ``eps |A|`` after its
        scaling, 1e-13 for 11, replaced by that size; with -2, at 1e-8, the matrix is factorized again by 11), or
        the ratio of the diagonal of its
        factors is below `PIVOT_RATIO` (``pardiso_getdiag``; a structure that is not held may leave round-off
        pivots in 2 x 2 blocks of Bunch-Kaufman, unperturbed: 2.2e-15 on the free beam of the tests). The probes are
        those of the equilibrated matrix (``_probe(..., equilibrated=True)``): the 2 x 2 blocks of the regular
        bordered systems of the mode derivatives show a ratio near 1e-19 and their unscaled probe 6e-7, near
        `PROBE_TOL`; equilibrated, 4e-12. A regular matrix with a column of 1e-30 is solved exactly (to 2e-16) by
        PARDISO's scaling, where SuperLU's pivot ratio (9e-31) and its unscaled probe declare it singular.

    Example: ``dj.linalg.register_backend(dj.linalg.Pardiso(threads=4))``, then ``backend="pardiso"`` in
    ``static_analysis``, ``transient_settings``, ``modal_settings`` or ``linalg.factorize`` (or ``DYNA_JAX_SOLVER=
    pardiso`` for the whole process).
    """

    name = "pardiso"

    def __init__(self, threads: int | None = None, check_singular: bool = True):
        if threads is not None and (isinstance(threads, bool) or not isinstance(threads, (int, np.integer))
                                    or threads < 1):
            raise ValueError(f"threads must be None or an integer >= 1, got {threads!r}")
        self.threads = None if threads is None else int(threads)
        self.check_singular = check_singular

    def _load(self) -> None:
        """Load MKL and check its interface (`_pardiso.library`): `get_backend` calls it, so that a library that
        cannot serve raises here, with its cause, rather than in a host callback."""
        _pardiso.library()

    def factorize(self, A: sp.spmatrix) -> PardisoFactorization:
        """Factorize the SciPy sparse matrix ``A``.

        Parameters
        ----------
        A : scipy.sparse.spmatrix
            Its index arrays are prepared for this call only.
        """
        A = sp.csc_matrix(A)
        if not A.has_canonical_format:
            A = A.copy()
            A.sum_duplicates()
        return self._factorize_structure(_CSCStructure(A.shape[0], A.indptr, A.indices), A.data)

    def _factorize_structure(self, csc: _CSCStructure, values: np.ndarray) -> PardisoFactorization:
        values = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("the matrix has non-finite values")
        began = time.perf_counter()
        asymmetry = _asymmetry(csc, values)
        prepared = time.perf_counter()
        factorization = None
        if asymmetry <= SYMMETRY:
            ia, ja, take = csc.derived(("pardiso", "upper"), _upper)
            factorization = self._handle(SYMMETRIC, np.append(values, 0.0)[take], ia, ja)
            if factorization.perturbed:           # solved for a matrix perturbed at 1e-8: LU instead
                _log.debug("pardiso: %d pivots perturbed by the symmetric factorization, made again as unsymmetric",
                           factorization.perturbed)
                factorization._handle.release()
                factorization = None
        if factorization is None:
            ia, ja = csc.derived(("pardiso", "general"), _general)
            # the values are kept for the solves: the callback's buffer may not outlive it
            factorization = self._handle(UNSYMMETRIC, values.copy(), ia, ja)
        mtype = factorization.mtype
        factorized = time.perf_counter()
        error = None
        if self.check_singular and (factorization.perturbed or factorization.pivot_ratio <= PIVOT_RATIO):
            error = _probe(factorization.solve, csc.matrix(values), f"{factorization.perturbed} perturbed pivots, "
                           f"pivot ratio {factorization.pivot_ratio:.1e}", equilibrated=True)
        if _log.isEnabledFor(logging.DEBUG):
            _log.debug("pardiso: n = %d, nnz %d, mtype %d (asymmetry %.1e), factors %d entries (fill %.1f), "
                       "%d perturbed pivots, pivot ratio %.1e, %.1f MB, in %.3g s (preparation %.3g s, "
                       "factorization %.3g s%s)", csc.n, csc.nnz, mtype, asymmetry,
                       factorization._factor_nnz, factorization._factor_nnz / max(csc.nnz, 1),
                       factorization.perturbed, factorization.pivot_ratio, factorization.nbytes / 1e6,
                       time.perf_counter() - began, prepared - began, factorized - prepared,
                       "" if error is None else f", then the probes: error {error:.1e}")
        return factorization

    def _handle(self, mtype: int, a: np.ndarray, ia: np.ndarray, ja: np.ndarray) -> PardisoFactorization:
        threads = _pardiso.default_threads() if self.threads is None else self.threads
        try:
            return PardisoFactorization(_pardiso.Handle(mtype, a, ia, ja, threads))
        except _pardiso.PardisoError as err:
            if err.code in (-4, -7):              # zero pivot; singular diagonal
                raise SingularMatrixError(str(err)) from err
            raise


def _factorize(backend, csc: _CSCStructure, values: np.ndarray, definite: bool = False):
    """``backend``'s factorization of the matrix of structure ``csc`` and ``values`` (the call of the library): by
    ``_factorize_structure`` when the backend defines it, else of ``csc.matrix(values)`` by ``_factorize_definite``
    when ``definite`` and the backend defines it, by ``factorize`` otherwise."""
    by_structure = getattr(backend, "_factorize_structure", None)
    if by_structure is not None:
        return by_structure(csc, values)
    by_definite = getattr(backend, "_factorize_definite", None) if definite else None
    A = csc.matrix(values)
    return backend.factorize(A) if by_definite is None else by_definite(A)


class CuDSS:
    """NVIDIA cuDSS, the sparse direct solver of the GPU (``where = "device"``, ``platforms = ("gpu",)``): the
    values, the factors, the right-hand sides and the solutions stay on the card (`_cudss`).

    A symmetric matrix (values equal to their transpose up to round-off, decided in JAX by `linalg.factorize`) is
    factorized by Cholesky (``CUDSS_MTYPE_SPD``), or by the symmetric indefinite factorization if Cholesky fails or
    has pivots perturbed by cuDSS (K - sigma M, the bordered systems of the modes; the next ones of the pattern start
    with it); another one by LU. ``check_singular``: the checks of a matrix
    singular up to round-off, as `Pardiso`'s: a suspect factorization (pivots perturbed by cuDSS, or a ratio of its
    pivots below `PIVOT_RATIO`) gets the probes of the equilibrated matrix (`_probe`). Factorizations beyond the free
    memory of the GPU or the budget ``STORE.max_device_bytes`` are refused with what they need; an allocation of cuDSS
    that fails evicts the least recently used factorizations of the card (until its estimate fits) and tries once
    more, then is refused the same way.
    """

    name = "cudss"
    where = "device"
    platforms = ("gpu",)
    #: Real matrices only (cuDSS takes complex ones too: not bound yet, deferred by the decision of task T02.1).
    dtypes = ("float64",)

    def __init__(self, check_singular: bool = True):
        self.check_singular = check_singular

    def factorize_device(self, csc, values, symmetric):
        """The handles [...] of the factorizations of the values [..., nnz] on ``csc`` (a JAX function); the kind of
        each case decided in JAX (`_cudss.NONFINITE` where a value is not finite: refused in the callback)."""
        callback = csc.derived(("cudss factorize", self.check_singular),
                               lambda csc: partial(_cudss.factorize_callback, csc, self.check_singular))
        kinds = jnp.where(jnp.all(jnp.isfinite(values), axis=-1),
                          jnp.where(symmetric, _cudss.SYMMETRIC, _cudss.GENERAL), _cudss.NONFINITE).astype(jnp.int8)
        return _buffer_callback()(callback, jax.ShapeDtypeStruct(values.shape[:-1], jnp.int64),
                                  vmap_method="expand_dims")(values, kinds)

    def solve_device(self, handles, b, trans: str):
        """``A^-1 b`` (``trans="N"``) or ``A^-T b`` (``"T"``) for b [..., n] on the factorizations ``handles``."""
        return _buffer_callback()(_SOLVES[trans], jax.ShapeDtypeStruct(b.shape, b.dtype),
                                  vmap_method="expand_dims")(handles, b)


_SOLVES = {trans: partial(_cudss.solve_callback, trans) for trans in ("N", "T")}   # one object: no new compilation


def _buffer_callback():
    """`jax.experimental.buffer_callback` (experimental in JAX: `tests/test_device_backend.py` watches its
    signature)."""
    from jax.experimental.buffer_callback import buffer_callback
    return buffer_callback


_BACKENDS: dict = {"superlu": SuperLU()}
if _pardiso.find() is not None:                   # the file only: MKL is loaded at the first factorization
    _BACKENDS["pardiso"] = Pardiso()
if _cudss.find_library() is not None:                 # the file only: the library loads at its first use
    _BACKENDS["cudss"] = CuDSS()


def register_backend(backend: object) -> None:
    """Make ``backend`` available by name.

    Parameters
    ----------
    backend : object
        An object with ``name`` and ``factorize(csc)``, or a backend of the device.
    """
    _BACKENDS[backend.name] = backend
    if backend.name == "pardiso":
        _MKL_MISSING.clear()


def backend_names() -> tuple[str, ...]:
    """Return the sorted names `get_backend` accepts, registered backends included.

    ``"superlu"`` at least; ``"cudss"`` when its library is found. """
    return tuple(sorted(_BACKENDS))


def get_backend(name: str | None = None) -> object:
    """Return a backend by name.

    Parameters
    ----------
    name : str, optional
        A name of `backend_names`. Default None: the default of the host for a large matrix: ``DYNA_JAX_SOLVER`` if set,
        else PARDISO when Intel MKL loads, else SuperLU.
    """
    if name is None:
        return _host_default()
    try:
        backend = _BACKENDS[name]
    except KeyError:
        needs = ("; pardiso needs Intel MKL (pip install mkl, Intel Simplified Software License)"
                 if name == "pardiso" else "")
        raise ValueError(f"unknown sparse solver {name!r}; available: {sorted(_BACKENDS)}{needs}") from None
    load = getattr(backend, "_load", None)             # Pardiso: MKL loaded and checked when first named
    if load is not None:
        load()
    return backend


#: Below this many rows the default of the host (`_host_default`) takes SuperLU, which factorizes and solves such
#: small matrices faster than PARDISO (its analysis by METIS and its threads cost more than they save there): the
#: crossing measured by task E0 (decision ``docs/decisions/2026-12-02-pardiso-default.md``).
SMALL = 1000


def _host_default(n: int | None = None):
    """The backend of ``backend=None`` for a factorization on the host (the CPU) of a matrix of ``n`` rows (None: a
    large one).

    1. ``DYNA_JAX_SOLVER`` when it is set: that backend, for every size (an explicit choice, honoured); a backend of
       the GPU there raises ValueError (the variable chooses the solver of the host only).
    2. Else SuperLU below `SMALL` rows, without a message.
    3. Else the default of the CPU in `_devices.DEFAULTS` (``"linalg.backend"``): PARDISO when MKL is registered (its
       file found) and loads (`_mkl_failure`); else SuperLU, with one INFO per process saying why and how to install
       it."""
    from dyna_jax.linalg import _devices

    name = os.environ.get("DYNA_JAX_SOLVER")
    if name:
        backend = get_backend(name)
        if _where(backend) == "device":
            hosts = [k for k, b in sorted(_BACKENDS.items()) if _where(b) == "host"]
            raise ValueError(f"DYNA_JAX_SOLVER={name!r} names a backend of the GPU, but the variable chooses the "
                             f"sparse solver of the host (the CPU) only; unset it (on the GPU, backend=None takes "
                             f"cuDSS when it is installed), or name a backend of the host: {hosts}")
        return backend
    if n is not None and n < SMALL:
        return _BACKENDS["superlu"]
    preferred = _devices.DEFAULTS["linalg.backend"]["cpu"]
    if preferred == "pardiso":
        failure = _mkl_failure()
        if failure is not None:
            if not _MKL_MISSING:
                _MKL_MISSING.append(failure)
                _log.info("%s: the sparse factorizations of the CPU take SuperLU; PARDISO, the default when Intel MKL "
                          "is installed, factorizes 3 to 80 times faster from a few thousand dofs on: pip install "
                          "'dyna-jax[pardiso]' (Intel MKL, x86-64 only)", failure)
            return _BACKENDS["superlu"]
    return _BACKENDS.get(preferred, _BACKENDS["superlu"])


_MKL_MISSING: list = []                 # the reason why PARDISO is not the default, once written (`_host_default`)


def _mkl_failure() -> str | None:
    """Why PARDISO cannot be the default of the host, or None: ``"pardiso"`` not registered (``libmkl_rt`` not found
    at import), or its library failing to load (`_pardiso.library`: a broken file, an ILP64 interface chosen before).
    Loads MKL once (its OpenMP runtime starts then, at the first default factorization of the CPU, not at import); a
    failure is kept for the process (`_MKL_MISSING`)."""
    if _MKL_MISSING:
        return _MKL_MISSING[0]
    if "pardiso" not in _BACKENDS:
        return "Intel MKL (libmkl_rt) was not found"
    try:
        _pardiso.library()
    except (OSError, RuntimeError, AttributeError) as err:
        return f"Intel MKL was found but does not load ({err})"
    return None


def _default(platform: str, n: int | None = None):
    """The backend of ``backend=None`` for a matrix of ``n`` rows (None: a large one) on ``platform``
    (`_devices.platform`). On the CPU, that of the host (`_host_default`: ``DYNA_JAX_SOLVER``, else PARDISO when MKL
    is installed, SuperLU below `SMALL` rows or without MKL). On the GPU, the default of the GPU of
    `_devices.DEFAULTS` (``"linalg.backend"``: cuDSS) when it is registered and its library loads, whatever
    ``DYNA_JAX_SOLVER``; else the factorization runs on the host, by `_host_default`. cuDSS found but whose library
    does not load (`_cudss.probe`): one WARNING per process (``backend="cudss"`` given still raises, at its first
    factorization)."""
    from dyna_jax.linalg import _devices

    if platform != "gpu":
        return _host_default(n)
    backend = _BACKENDS.get(_devices.DEFAULTS["linalg.backend"][platform])
    if backend is None:
        return _host_default(n)
    if backend.name == "cudss":
        failure = _cudss.probe()
        if failure is not None:
            if not _UNLOADABLE:
                _UNLOADABLE.append(failure)
                _log.warning("cuDSS was found but does not load (%s): the factorizations of the GPU with "
                             "backend=None run on the host (%s); reinstall it (pip install --no-deps "
                             "'nvidia-cudss-cu12==1.*') or set DYNA_JAX_CUDSS", failure, _host_default(n).name)
            return _host_default(n)
    return backend


def _host(name: str | None, n: int | None = None):
    """The backend ``name`` (`get_backend`), or for None the default of the host for a matrix of ``n`` rows
    (`_host_default`)."""
    return _host_default(n) if name is None else get_backend(name)


def _label(name: str, given) -> str:
    """The name of a backend in an INFO message: ``"pardiso"`` when it was given (``given``, the ``backend=`` of the
    call); for ``backend=None``, ``"pardiso, DYNA_JAX_SOLVER"`` when the variable named it, else ``"pardiso,
    default"``."""
    if given is not None:
        return name
    return f"{name}, DYNA_JAX_SOLVER" if os.environ.get("DYNA_JAX_SOLVER") == name else f"{name}, default"


_UNLOADABLE: list = []                  # the failure of `_cudss.probe` once warned (`_default`)


def _usable(name: str) -> bool:
    """Whether the backend ``name`` is registered and, for cuDSS, its library loads (`_cudss.probe`): the advice of a
    WARNING names it only then."""
    return name in _BACKENDS and (name != "cudss" or _cudss.probe() is None)


def _where(backend) -> str:
    """``"host"`` or ``"device"``: where a backend runs."""
    return getattr(backend, "where", "host")


def _dtypes(backend) -> tuple:
    """The types of the values that a backend factorizes: its ``dtypes``, else ``("float64",)``."""
    return tuple(getattr(backend, "dtypes", ("float64",)))


def _platform_refusal(backend, platform: str) -> str:
    """The refusal of a backend of the device on a computation of ``platform``, without its entry."""
    devices = "the GPU" if tuple(backend.platforms) == ("gpu",) else " or ".join(backend.platforms)
    run = "the GPU (jax.default_device(jax.devices('gpu')[0]))" if "gpu" in backend.platforms else \
        f"{backend.platforms[0]} (jax.default_device(jax.devices({backend.platforms[0]!r})[0]))"
    return (f"backend={backend.name!r} factorizes on {devices}; this computation runs on {platform}: take "
            f"{_host_advice()}, or run it on {run}")


def _host_advice() -> str:
    """How to take a backend of the host: ``backend='superlu'`` (or None, the default of the host: ``DYNA_JAX_SOLVER``
    never names a backend of the device, `_host_default`)."""
    return "backend='superlu' (or None)"


def _refuse_platform(entry: str, backend, platform: str) -> None:
    """A backend of the device on a computation of another platform: ValueError (``entry``: the public entry)."""
    if _where(backend) == "device" and platform not in backend.platforms:
        raise ValueError(f"{entry}: {_platform_refusal(backend, platform)}")
