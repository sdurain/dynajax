"""ctypes binding to the documented C interface of Intel oneMKL PARDISO (private: the backend is `backends.Pardiso`).

    pardisoinit(pt, mtype, iparm)                         Intel's defaults for a matrix type
    pardiso(pt, maxfct, mnum, mtype, phase, n, a, ia, ja, perm, nrhs, iparm, msglvl, b, x, error)
    pardiso_getdiag(pt, df, da, mnum, error)              the diagonals of the factors and of A (iparm(56) = 1)
    MKL_Set_Num_Threads_Local(nt) -> previous             MKL threads of the calling thread only (the C name:
                                                          the lower-case symbol is the Fortran one, by pointer)
    MKL_Get_Max_Threads() -> nt                           MKL's own number of threads

The library ``libmkl_rt`` is looked up without being loaded (`find`), so that ``import dyna_jax`` registers the
backend without starting MKL's OpenMP runtime in every process; it is loaded at the first factorization
(`library`), with the LP64 interface (32-bit ``MKL_INT``: the index arrays are int32).

The solves are sequential (`SUBSTITUTIONS`): two factorizations and solves of the same matrix on the same number of
threads give the same bits. MKL's OpenMP threads wait passively between two calls (`BLOCKTIME`). Decision
``docs/decisions/2026-12-02-pardiso-default.md``.

One `Handle` is one factorization (``maxfct = mnum = 1``, its own ``pt``): MKL is safe across distinct handles, so
several host callbacks may factorize at the same time; the solves of one handle are serialized by its lock.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import glob
import os
import sys
import threading

import numpy as np

#: LP64 interface of mkl_rt (``MKL_INTERFACE_LP64``).
_LP64 = 0
#: The phases of PARDISO used here.
ANALYZE_FACTORIZE, SOLVE, RELEASE = 12, 33, -1
#: ``iparm(2)``, the fill-in reducing ordering: 3 the parallel nested dissection of METIS (Intel's default), kept:
#: its serial version (2) was 10 to 17 % slower on 8 threads and did not make the results reproducible (task E0).
ORDERING = 3
#: The MKL threads of a factorization by default (`default_threads`): the most that the measures of task E0 found
#: useful (8 threads: 2.5 to 4.6 times one thread from 10 000 dofs on; the 20 CPUs of a socket (10 cores) at most 8 %
#: faster, on single factorizations of 55 000 dofs and more), so that factorizations do not take every core of a
#: shared machine.
THREADS = 8
#: ``iparm(25)``, the forward and backward substitutions: 1 sequential. Intel's default (0) runs them in parallel,
#: 2.5 to 3.5 times faster on 8 threads but with other bits at each solve, even of the same factors (measured by task
#: E0: up to 5 different solutions out of 5 solves); the factorization itself gives the same bits on the same number
#: of threads. MKL's CNR mode (``MKL_CBWR=AUTO``, not taken) made them reproducible too, its solves as slow as the
#: sequential ones and its factorizations 2 to 7 % slower.
SUBSTITUTIONS = 1
#: ``KMP_BLOCKTIME`` of Intel's OpenMP runtime while MKL starts it (`library`; the variable then removed), unless
#: ``KMP_BLOCKTIME`` or ``OMP_WAIT_POLICY`` is set: its threads sleep at once after a call. No effect when that
#: runtime was started before in the process (by another library), nor on MKL's GNU threading layer (libgomp).
#: With Intel's default (200 ms of spinning) the 7 other threads of a factorization on 8 kept 7 cores busy after it
#: (1.25 s of CPU in 1 s of sleep), which slowed XLA's work between two calls and the calls of other threads (task
#: E0: 50 implicit steps 2.14 s against 1.59 to 1.71 s, four static analyses at once 0.70 s against 0.37 s, at 14 520
#: dofs; a factorization alone unchanged).
BLOCKTIME = "0"

#: The error codes of PARDISO (oneMKL Developer Reference, "pardiso", parameter ``error``), in our words.
ERRORS = {
    -1: "input inconsistent",
    -2: "not enough memory",
    -3: "reordering problem",
    -4: "zero pivot, numerical factorization or iterative refinement problem",
    -5: "unclassified internal error",
    -6: "reordering failed",
    -7: "diagonal matrix is singular",
    -8: "32-bit integer overflow",
    -9: "not enough memory for the out-of-core mode",
    -10: "error opening the out-of-core files",
    -11: "read or write error with the out-of-core files",
    -12: "pardiso_64 called from the 32-bit library",
    -13: "interrupted by mkl_progress",
    -15: "internal error (weighted matching with two-level factorization)",
}

_lock = threading.Lock()
_library = None
_live = 0                      # handles not yet released (for the tests of the release)


def find() -> str | None:
    """Path of ``libmkl_rt`` without loading it, or None.

    ``DYNA_JAX_MKL_RT`` when set (that file only), else ``<sys.prefix>/lib/libmkl_rt.so*`` (``pip install mkl``
    puts it there, where ``ctypes.util.find_library`` does not look; the shortest name first), else
    ``ctypes.util.find_library("mkl_rt")`` (a system install).
    """
    explicit = os.environ.get("DYNA_JAX_MKL_RT")
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    found = sorted(glob.glob(os.path.join(sys.prefix, "lib", "libmkl_rt.so*")), key=len)
    return found[0] if found else ctypes.util.find_library("mkl_rt")


def library() -> ctypes.CDLL:
    """``libmkl_rt``, loaded at the first call and kept (LP64 interface)."""
    global _library
    with _lock:
        if _library is None:
            path = find()
            if path is None:
                raise RuntimeError("Intel MKL (libmkl_rt) not found: pip install mkl, or set DYNA_JAX_MKL_RT")
            # Intel's OpenMP reads KMP_BLOCKTIME once, when it starts: set for that moment only (MKL_Get_Max_Threads
            # below starts it), then the environment of the process (its children, other OpenMP libraries) is restored
            ours = "KMP_BLOCKTIME" not in os.environ and "OMP_WAIT_POLICY" not in os.environ
            if ours:
                os.environ["KMP_BLOCKTIME"] = BLOCKTIME
            try:
                lib = ctypes.CDLL(path)
                layer = lib.MKL_Set_Interface_Layer(_LP64)
                if layer != _LP64:
                    raise RuntimeError(f"MKL ({path}) runs its interface layer {layer}, not LP64 (32-bit integers), "
                                       "set before dyna_jax loaded it (MKL_INTERFACE_LAYER?)")
                lib.MKL_Get_Max_Threads.argtypes = []
                lib.MKL_Get_Max_Threads.restype = ctypes.c_int
                lib.MKL_Get_Max_Threads()                      # loads MKL's threading layer and starts its OpenMP
            finally:
                if ours:
                    os.environ.pop("KMP_BLOCKTIME", None)
            pointer = ctypes.c_void_p
            lib.pardisoinit.argtypes = [pointer] * 3
            lib.pardisoinit.restype = None
            lib.pardiso.argtypes = [pointer] * 16
            lib.pardiso.restype = None
            lib.pardiso_getdiag.argtypes = [pointer] * 5
            lib.pardiso_getdiag.restype = None
            lib.MKL_Set_Num_Threads_Local.argtypes = [ctypes.c_int]
            lib.MKL_Set_Num_Threads_Local.restype = ctypes.c_int
            _library = lib
    return _library


def default_threads() -> int | None:
    """The MKL threads of a factorization whose threads are not given (`backends.Pardiso` with ``threads=None``):
    None (MKL's own setting) when ``MKL_NUM_THREADS`` is set, else MKL's number (its cores in the affinity of the
    process, or ``OMP_NUM_THREADS``) up to `THREADS`."""
    if os.environ.get("MKL_NUM_THREADS"):
        return None
    return max(1, min(int(library().MKL_Get_Max_Threads()), THREADS))


def live() -> int:
    """Number of handles holding MKL memory (factorized and not released)."""
    return _live


def _p(array: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(array.ctypes.data)


def _int(value: int) -> np.ndarray:
    return np.array([value], dtype=np.int32)


class Handle:
    """One PARDISO factorization: ``pt``, ``iparm``, the matrix arrays it reads again in the solves.

    ``a``, ``ia``, ``ja`` are the CSR arrays PARDISO receives (float64, int32, int32, zero-based), kept alive with
    the handle: the iterative refinement of the solve phase reads ``a`` again. ``threads=None`` leaves MKL's own
    setting (``MKL_NUM_THREADS``, else every core). ``used`` is the number of threads of its calls.
    """

    def __init__(self, mtype: int, a: np.ndarray, ia: np.ndarray, ja: np.ndarray, threads: int | None = None):
        global _live
        self._lib = library()
        self.mtype, self.n, self.threads = int(mtype), int(ia.shape[0] - 1), threads
        self.used = int(self._lib.MKL_Get_Max_Threads()) if threads is None else int(threads)
        self.a, self.ia, self.ja = a, ia, ja
        self._pt = np.zeros(64, dtype=np.int64)               # 64 pointers, owned by PARDISO
        self.iparm = np.zeros(64, dtype=np.int32)
        self._solve_lock = threading.Lock()
        mtype_ = _int(self.mtype)
        self._lib.pardisoinit(_p(self._pt), _p(mtype_), _p(self.iparm))
        self.iparm[34] = 1                                     # iparm(35): zero-based indices, no +1 copy
        self.iparm[17] = -1                                    # iparm(18): report the nonzeros of the factors
        self.iparm[26] = 0                                     # iparm(27): no matrix checker
        self.iparm[27] = 0                                     # iparm(28): double precision
        self.iparm[7] = 0                                      # iparm(8): refine only after perturbed pivots
        self.iparm[55] = 1                                     # iparm(56): the diagonals for `pivot_ratio`
        self.iparm[1] = ORDERING                               # iparm(2): the nested dissection of METIS
        self.iparm[24] = SUBSTITUTIONS                         # iparm(25): sequential solves, the same bits
        self._released = True                                  # nothing to release until phase 12 has run
        error = self._call(ANALYZE_FACTORIZE, np.zeros(1), np.zeros(1), 1)
        with _lock:
            _live += 1                                         # phase 12 may hold memory even on an error
        self._released = False
        if error:
            self.release()
            raise PardisoError(error)

    def _call(self, phase: int, b: np.ndarray, x: np.ndarray, nrhs: int) -> int:
        # every array is a local until the call returns: `_p` keeps an address, not a reference
        one, mtype, phase_, n, perm, nrhs_, msglvl, error = (_int(1), _int(self.mtype), _int(phase), _int(self.n),
                                                             _int(0), _int(nrhs), _int(0), _int(0))
        previous = None if self.threads is None else self._lib.MKL_Set_Num_Threads_Local(self.threads)
        try:
            self._lib.pardiso(_p(self._pt), _p(one), _p(one), _p(mtype), _p(phase_), _p(n), _p(self.a), _p(self.ia),
                              _p(self.ja), _p(perm), _p(nrhs_), _p(self.iparm), _p(msglvl), _p(b), _p(x), _p(error))
        finally:
            if previous is not None:
                self._lib.MKL_Set_Num_Threads_Local(previous)
        return int(error[0])

    def pivot_ratio(self) -> float:
        """``min |d_i| / max |d_i|`` over the diagonal of the factors (``pardiso_getdiag``: U of LU, D of LDL^T; a
        2 x 2 pivot of Bunch-Kaufman shows its diagonal, which may be small for a regular block)."""
        diagonal, of_a, one, error = np.zeros(self.n), np.zeros(self.n), _int(1), _int(0)
        self._lib.pardiso_getdiag(_p(self._pt), _p(diagonal), _p(of_a), _p(one), _p(error))
        if error[0]:
            raise PardisoError(int(error[0]))
        pivots = np.abs(diagonal)
        return float(pivots.min() / pivots.max()) if pivots.max() > 0 else 0.0

    def solve(self, b: np.ndarray, transposed_arrays: bool) -> np.ndarray:
        """x of ``M x = b`` for b [n] or [n, k], where M is the matrix of the CSR arrays (``transposed_arrays``
        False) or its transpose (True: ``iparm(12) = 2``)."""
        rhs = np.array(b, dtype=np.float64, order="F", copy=True)
        x = np.zeros_like(rhs, order="F")
        nrhs = 1 if rhs.ndim == 1 else rhs.shape[1]
        with self._solve_lock:
            self.iparm[11] = 2 if transposed_arrays else 0
            error = self._call(SOLVE, rhs, x, nrhs)
        if error:
            raise PardisoError(error)
        return x

    def release(self) -> None:
        """Phase -1: free the memory of this handle (once; nothing if MKL is already unloaded)."""
        global _live
        if self._released:
            return
        self._released = True
        try:
            self._call(RELEASE, np.zeros(1), np.zeros(1), 1)
        except Exception:                                      # interpreter shutdown: the library may be gone
            return
        with _lock:
            _live -= 1

    def __del__(self):
        if hasattr(self, "_released"):
            self.release()


class PardisoError(RuntimeError):
    """An error code of PARDISO (`ERRORS`)."""

    def __init__(self, code: int):
        self.code = code
        super().__init__(f"PARDISO error {code}: {ERRORS.get(code, 'unknown error code')}")
