"""cuDSS, NVIDIA's sparse direct solver, on the GPU, through ctypes (private): the work of the backend
``backends.CuDSS`` (decision ``docs/decisions/2026-11-29-gpu-direct-solver.md``).

JAX calls it by `jax.experimental.buffer_callback`, whose Python callback receives the arrays **on the device**
(``__cuda_array_interface__``: their pointers) and the CUDA stream of XLA (``ctx.stream``): the values of a matrix,
its right-hand sides and its solutions never go to the host. Every call of cuDSS runs on that stream.

* `find_library` looks for the file only (``DYNA_JAX_CUDSS``, else the wheel ``nvidia-cudss-cu12`` 1.x of the
  environment): nothing is loaded and CUDA is not started at import; `_library` loads it at the first factorization.
* `factorize_callback` makes one factorization per case of a batch: the values copied into an allocation of its own
  (cuDSS reads the matrix again at the solves; an input buffer lives only during its callback), the analysis
  (reordering and symbolic factorization), the memory check, the numerical factorization, the checks of singularity
  (the probes of `backends._probe` on the equilibrated matrix, as `backends.Pardiso`), then `STORE.put`; its handle
  is written on the device.
* `solve_callback` solves ``A x = b`` or ``A^T x = b`` for right-hand sides [..., n]: the handles read on the host
  (8 bytes each), the columns of one factorization solved together.

The matrix handed to cuDSS is the compressed-row form of A^T, that is the compressed-column arrays of A as they are
(`sparse._CSCStructure`, no permutation of the values): a symmetric A is factorized as such (its upper triangle read,
``CUDSS_MTYPE_SPD`` with a fallback to ``CUDSS_MTYPE_SYMMETRIC``), a general one as A^T, solved in transposed mode
for ``A x = b`` (``CUDSS_SOLVE_MODE_TRANSPOSE``, new in cuDSS 1.0) and in normal mode for ``A^T x = b``.

The constants are those of the headers ``cudss.h`` and ``cudss_data_types.h`` of nvidia-cudss-cu12 1.0.0.35, copied
with their names (their values changed between 0.7 and 1.0: the library loaded is checked to be 1.x).
"""
from __future__ import annotations

import ctypes
import glob
import logging
import os
import sys
import sysconfig
import threading
import time
import weakref

import numpy as np

_log = logging.getLogger(__name__)

# ------------------------------------------------------------------------------- constants of cuDSS 1.0 (headers)
CUDSS_STATUS = ("CUDSS_STATUS_SUCCESS", "CUDSS_STATUS_NOT_INITIALIZED", "CUDSS_STATUS_ALLOC_FAILED",
                "CUDSS_STATUS_INVALID_VALUE", "CUDSS_STATUS_NOT_SUPPORTED", "CUDSS_STATUS_EXECUTION_FAILED",
                "CUDSS_STATUS_INTERNAL_ERROR", "CUDSS_STATUS_IR_FAILED")
CUDSS_CONFIG_SOLVE_MODE, CUDSS_CONFIG_IR_N_STEPS = 4, 5          # cudssConfigParam_t
CUDSS_SOLVE_MODE_NORMAL, CUDSS_SOLVE_MODE_TRANSPOSE = 0, 1
CUDSS_DATA_INFO, CUDSS_DATA_LU_NNZ, CUDSS_DATA_NPIVOTS = 0, 1, 2          # cudssDataParam_t
CUDSS_DATA_PERM_REORDER_ROW, CUDSS_DATA_DIAG, CUDSS_DATA_USER_PERM, CUDSS_DATA_MEMORY_ESTIMATES = 4, 8, 9, 13
CUDSS_PHASE_ANALYSIS = (1 << 0) | (1 << 1)       # REORDERING | SYMBOLIC_FACTORIZATION
CUDSS_PHASE_FACTORIZATION = 1 << 2
CUDSS_PHASE_SOLVE = sum(1 << k for k in range(4, 10))   # FWD_PERM | FWD | DIAG | BWD | BWD_PERM | REFINEMENT
CUDSS_MTYPE_GENERAL, CUDSS_MTYPE_SYMMETRIC, CUDSS_MTYPE_SPD = 0, 1, 3
CUDSS_MVIEW_FULL, CUDSS_MVIEW_UPPER = 0, 2
CUDSS_BASE_ZERO = 0
CUDSS_LAYOUT_COL_MAJOR = 0
CUDA_R_64F, CUDA_R_32I = 1, 10                   # cudaDataType_t (library_types.h)
_MAJOR = 1                                       #: the major version these constants are those of
_H2D, _D2H, _D2D = 1, 2, 3                       # cudaMemcpyKind
_MTYPES = {CUDSS_MTYPE_GENERAL: "general", CUDSS_MTYPE_SYMMETRIC: "symmetric", CUDSS_MTYPE_SPD: "spd"}

#: The share of the free memory of the GPU that a factorization may take at its peak (the card is shared).
FREE_SHARE = 0.9
#: The steps of iterative refinement of the solves of a factorization whose small pivots cuDSS perturbed.
REFINEMENT_STEPS = 2


# ------------------------------------------------------------------------------------------------- the library
def find_library() -> str | None:
    """The path of ``libcudss.so.1``, or None: ``DYNA_JAX_CUDSS`` if given (a file), else the wheel
    ``nvidia-cudss-cu12`` (``site-packages/nvidia/cu12/lib/libcudss.so.1``: CUDA 12, that of JAX's runtime, which
    `_runtime` loads; a wheel of another CUDA is not taken) of this environment. Looks at files only."""
    given = os.environ.get("DYNA_JAX_CUDSS")
    if given:
        return given if os.path.isfile(given) else None
    roots = {sysconfig.get_paths()[key] for key in ("purelib", "platlib")}
    roots |= set(glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages")))
    for root in sorted(roots):
        found = os.path.join(root, "nvidia", "cu12", "lib", f"libcudss.so.{_MAJOR}")
        if os.path.isfile(found):
            return found
    return None


class CuDSSError(RuntimeError):
    """A call of cuDSS or of the CUDA runtime failed."""


class _PointerAttributes(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("device", ctypes.c_int), ("devicePointer", ctypes.c_void_p),
                ("hostPointer", ctypes.c_void_p)]


class _Library:
    """libcudss and the CUDA runtime of JAX, their functions declared, one cuDSS handle (the device of the first
    factorization), and the lock that serializes the calls."""

    def __init__(self, path: str):
        p, i64, size, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t, ctypes.c_int
        pp = ctypes.POINTER(ctypes.c_void_p)
        self.rt = _runtime(path)
        self.cudss = ctypes.CDLL(path)
        for name, args in (
                ("cudssCreate", [pp]), ("cudssDestroy", [p]), ("cudssSetStream", [p, p]),
                ("cudssGetProperty", [i32, ctypes.POINTER(i32)]),
                ("cudssConfigCreate", [pp]), ("cudssConfigDestroy", [p]), ("cudssConfigSet", [p, i32, p, size]),
                ("cudssDataCreate", [p, pp]), ("cudssDataDestroy", [p, p]),
                ("cudssDataGet", [p, p, i32, p, size, ctypes.POINTER(size)]), ("cudssDataSet", [p, p, i32, p, size]),
                ("cudssExecute", [p, i32, p, p, p, p, p]),
                ("cudssMatrixCreateCsr", [pp, i64, i64, i64, p, p, p, p, i32, i32, i32, i32, i32, i32]),
                ("cudssMatrixCreateDn", [pp, i64, i64, i64, p, i32, i32]),
                ("cudssMatrixSetValues", [p, p]), ("cudssMatrixDestroy", [p])):
            function = getattr(self.cudss, name)
            function.argtypes, function.restype = args, ctypes.c_int
        for name, args in (
                ("cudaMalloc", [pp, size]), ("cudaFree", [p]), ("cudaMemcpy", [p, p, size, i32]),
                ("cudaMemcpyAsync", [p, p, size, i32, p]), ("cudaStreamSynchronize", [p]),
                ("cudaDeviceSynchronize", []),
                ("cudaMemGetInfo", [ctypes.POINTER(size), ctypes.POINTER(size)]),
                ("cudaGetDevice", [ctypes.POINTER(i32)]),
                ("cudaPointerGetAttributes", [ctypes.POINTER(_PointerAttributes), p])):
            function = getattr(self.rt, name)
            function.argtypes, function.restype = args, ctypes.c_int
        self.rt.cudaGetErrorString.argtypes, self.rt.cudaGetErrorString.restype = [i32], ctypes.c_char_p
        self.version = tuple(self._property(k) for k in range(3))
        if self.version[0] != _MAJOR:
            raise CuDSSError(f"cuDSS {'.'.join(map(str, self.version))} found at {path}; dyna_jax binds cuDSS "
                             f"{_MAJOR}.x (pip install 'nvidia-cudss-cu12=={_MAJOR}.*', or DYNA_JAX_CUDSS)")
        device = i32()
        self.check_cuda(self.rt.cudaGetDevice(ctypes.byref(device)), "cudaGetDevice")
        self.device = device.value
        handle = p()
        self.check(self.cudss.cudssCreate(ctypes.byref(handle)), "cudssCreate")
        self.handle = handle
        self.lock = threading.RLock()
        self.last_stream = None                         # the stream of the last calls of cuDSS (`on`)
        _log.info("cuDSS %s loaded from %s (device %d)", ".".join(map(str, self.version)), path, self.device)

    def _property(self, kind: int) -> int:
        value = ctypes.c_int()
        self.check(self.cudss.cudssGetProperty(kind, ctypes.byref(value)), "cudssGetProperty")
        return value.value

    @staticmethod
    def check(status: int, what: str) -> None:
        if status != 0:
            name = CUDSS_STATUS[status] if 0 <= status < len(CUDSS_STATUS) else str(status)
            raise CuDSSError(f"cuDSS: {what} failed ({name})")

    def check_cuda(self, status: int, what: str) -> None:
        if status != 0:
            raise CuDSSError(f"CUDA: {what} failed ({self.rt.cudaGetErrorString(status).decode()})")

    # -- memory
    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        pointer = ctypes.c_void_p()
        self.check_cuda(self.rt.cudaMalloc(ctypes.byref(pointer), max(int(nbytes), 8)), f"cudaMalloc({nbytes})")
        return pointer

    def free(self, pointer) -> None:
        if pointer:
            self.rt.cudaFree(pointer)

    def copy(self, dst, src, nbytes: int, kind: int, stream=None) -> None:
        if stream is None:
            self.check_cuda(self.rt.cudaMemcpy(dst, src, int(nbytes), kind), "cudaMemcpy")
        else:
            self.check_cuda(self.rt.cudaMemcpyAsync(dst, src, int(nbytes), kind, stream), "cudaMemcpyAsync")

    def synchronize(self, stream) -> None:
        self.check_cuda(self.rt.cudaStreamSynchronize(stream), "cudaStreamSynchronize")

    def on(self, stream) -> None:
        """Make ``stream`` that of the next calls of cuDSS (under `lock`). When it is not that of the last calls, the
        work enqueued on the device is waited for first: the handle, and the data object and the dense descriptors of
        a factorization (its workspace), serve every call, and a stream orders the calls only within itself (XLA
        enqueues the calls of a device on one stream: a change was never seen; `CuDSSFactorization.release` says why
        the wait cannot block)."""
        key = getattr(stream, "value", stream) or 0
        if self.last_stream is not None and key != self.last_stream:
            self.check_cuda(self.rt.cudaDeviceSynchronize(), "cudaDeviceSynchronize (a change of stream)")
        self.check(self.cudss.cudssSetStream(self.handle, stream), "cudssSetStream")
        self.last_stream = key

    def to_host(self, pointer, shape, dtype, stream) -> np.ndarray:
        """A copy on the host of ``shape`` values at ``pointer`` (device), ordered on ``stream`` (synchronized)."""
        out = np.empty(shape, dtype)
        if out.nbytes:
            self.copy(out.ctypes.data, pointer, out.nbytes, _D2H, stream)
            self.synchronize(stream)
        return out

    def free_memory(self) -> int:
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.check_cuda(self.rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)), "cudaMemGetInfo")
        return int(free.value)

    def device_of(self, pointer: int) -> int | None:
        """The device of a pointer (None: not a pointer of a GPU)."""
        attributes = _PointerAttributes()
        if self.rt.cudaPointerGetAttributes(ctypes.byref(attributes), ctypes.c_void_p(pointer)) != 0:
            return None
        return attributes.device if attributes.type == 2 else None          # cudaMemoryTypeDevice

    # -- cuDSS
    def execute(self, phase: int, config, data, matrix, solution, rhs, what: str) -> None:
        self.check(self.cudss.cudssExecute(self.handle, phase, config, data, matrix, solution, rhs), what)

    def data_get(self, data, param: int, value, nbytes: int, what: str) -> None:
        written = ctypes.c_size_t()
        self.check(self.cudss.cudssDataGet(self.handle, data, param, value, nbytes, ctypes.byref(written)), what)


def _runtime(path: str):
    """The CUDA runtime that JAX loaded (by its soname, the same library: one context), else that of the CUDA wheels:
    beside ``path`` in the layout of the wheel of cuDSS, or in the namespace ``nvidia`` (JAX's
    ``nvidia-cuda-runtime-cu12``, also for a ``DYNA_JAX_CUDSS`` elsewhere); else OSError naming it."""
    try:
        return ctypes.CDLL("libcudart.so.12")
    except OSError:
        pass
    places = [os.path.dirname(os.path.dirname(os.path.dirname(path)))]      # site-packages/nvidia of the wheel
    try:
        import nvidia                                                       # the namespace of the CUDA wheels
        places += [place for place in nvidia.__path__ if place not in places]
    except ImportError:
        pass
    for place in places:
        found = os.path.join(place, "cuda_runtime", "lib", "libcudart.so.12")
        if os.path.isfile(found):
            return ctypes.CDLL(found)
    raise OSError(f"libcudart.so.12 (the CUDA 12 runtime) is neither loaded nor found in {places}: install "
                  "jax[cuda12] (or nvidia-cuda-runtime-cu12)")


_LIBRARY: list = []
_LOADING = threading.Lock()


def _library() -> _Library:
    """The library, loaded at the first use (never at import: CUDA would start in every process)."""
    with _LOADING:
        if not _LIBRARY:
            path = find_library()
            if path is None:
                raise CuDSSError("cuDSS not found: pip install 'nvidia-cudss-cu12==1.*' (or set DYNA_JAX_CUDSS)")
            _LIBRARY.append(_Library(path))
        return _LIBRARY[0]


_PROBED: list = []


def probe() -> str | None:
    """None when the library found loads (libcudss and the CUDA runtime, its major version that of the binding),
    else why it does not; once per process. The files only: no CUDA context, no handle of cuDSS (`_library` makes
    them at the first factorization, on its device). `backends._default` reads it before taking cuDSS for
    ``backend=None`` on the GPU."""
    with _LOADING:
        if not _PROBED:
            _PROBED.append(None if _LIBRARY else _probe())
        return _PROBED[0]


def _probe() -> str | None:
    path = find_library()
    if path is None:
        return f"libcudss.so.{_MAJOR} not found"
    try:
        _runtime(path)
        cudss = ctypes.CDLL(path)
    except OSError as error:
        return str(error)
    cudss.cudssGetProperty.argtypes, cudss.cudssGetProperty.restype = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)], \
        ctypes.c_int
    major = ctypes.c_int()
    if cudss.cudssGetProperty(0, ctypes.byref(major)) != 0:
        return f"cudssGetProperty failed in {path}"
    if major.value != _MAJOR:
        return f"cuDSS {major.value}.x found at {path}; dyna_jax binds cuDSS {_MAJOR}.x"
    return None


def loaded() -> bool:
    """True once the library is loaded (the tests check that importing dyna_jax does not load it)."""
    return bool(_LIBRARY)


# ------------------------------------------------------------------------------------------- patterns on the GPU
class _DevicePattern:
    """The compressed-column index arrays of a pattern (int32), copied once to the GPU, shared by the factorizations
    of that pattern; freed when the last of them and the pattern are gone."""

    def __init__(self, csc):
        lib = _library()
        if csc.nnz >= 2**31:
            raise CuDSSError(f"cuDSS: {csc.nnz} entries do not fit the 32-bit indices of the backend")
        self.n, self.nnz = csc.n, csc.nnz
        indptr, indices = csc.indptr.astype(np.int32), csc.indices.astype(np.int32)
        self.indptr, self.indices = lib.malloc(indptr.nbytes), lib.malloc(indices.nbytes)
        lib.copy(self.indptr, indptr.ctypes.data, indptr.nbytes, _H2D)
        lib.copy(self.indices, indices.ctypes.data, indices.nbytes, _H2D)
        self.nbytes = indptr.nbytes + indices.nbytes
        #: the fill-reducing ordering of the first analysis of the pattern, by matrix type (`CuDSSFactorization.factor`)
        self.orderings: dict = {}
        #: True once a Cholesky of symmetric values of the pattern failed or had pivots perturbed and the symmetric
        #: indefinite factorization then succeeded on a regular matrix (K - sigma M, the bordered systems of the
        #: Lagrange multipliers; not a singular one): its next symmetric factorizations start with the symmetric
        #: indefinite one, not twice each (`_factorize_one`)
        self.indefinite = False
        finalizer = weakref.finalize(self, _free_all, lib, (self.indptr, self.indices))
        finalizer.atexit = False                          # the CUDA context may be gone at exit


def _free_all(lib: _Library, pointers) -> None:
    for pointer in pointers:
        lib.free(pointer)


def _free_after_error(factorization) -> None:
    """`CuDSSFactorization.release` on the path of an error: a failure of its own (a broken CUDA context) logged, so
    that the first error is the one raised (an allocation that failed is then retried, `_made`)."""
    try:
        factorization.release()
    except Exception as error:
        _log.warning("cuDSS: the factors could not be freed after an error (%s)", error)


def _device_pattern(csc) -> _DevicePattern:
    return csc.derived("cudss pattern", _DevicePattern)


# ----------------------------------------------------------------------------------------------- factorizations
class CuDSSFactorization:
    """The factors of one matrix on the GPU (a cuDSS data object, its matrix and the copy of its values).

    ``device_nbytes``: the permanent memory of cuDSS on the GPU (its estimate after the analysis) plus the values;
    ``nbytes``: its memory on the host. `release` frees all (the store calls it when it evicts the factorization).
    ``solve(b, trans)`` on host arrays (a copy to the GPU and back) serves the checks of singularity."""

    def __init__(self, pattern: _DevicePattern, mtype: int, stream):
        self.lib = lib = _library()
        self.pattern, self.mtype, self.n = pattern, mtype, pattern.n
        self.values = lib.malloc(8 * pattern.nnz)
        self.config, self.data, self.matrix = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        self._dense: dict = {}                          # k -> (b, x) dense descriptors, their pointers reset per solve
        self._mode = CUDSS_SOLVE_MODE_NORMAL
        self.stream = stream
        self.nbytes, self.device_nbytes, self.factor_nnz = 0, 8 * pattern.nnz, 0
        self._released = False
        try:
            lib.check(lib.cudss.cudssConfigCreate(ctypes.byref(self.config)), "cudssConfigCreate")
            lib.check(lib.cudss.cudssDataCreate(lib.handle, ctypes.byref(self.data)), "cudssDataCreate")
            view = CUDSS_MVIEW_FULL if mtype == CUDSS_MTYPE_GENERAL else CUDSS_MVIEW_UPPER
            lib.check(lib.cudss.cudssMatrixCreateCsr(
                ctypes.byref(self.matrix), self.n, self.n, pattern.nnz, pattern.indptr, None, pattern.indices,
                self.values, CUDA_R_32I, CUDA_R_32I, CUDA_R_64F, mtype, view, CUDSS_BASE_ZERO),
                "cudssMatrixCreateCsr")
        except BaseException:
            _free_after_error(self)                     # what was made, and the values, freed
            raise

    def _descriptors(self, k: int):
        if k not in self._dense:
            lib, pair = self.lib, (ctypes.c_void_p(), ctypes.c_void_p())
            for descriptor in pair:          # placeholders: the pointers are set at each solve
                lib.check(lib.cudss.cudssMatrixCreateDn(ctypes.byref(descriptor), self.n, k, self.n, self.values,
                                                        CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn")
            self._dense[k] = pair
        return self._dense[k]

    def _execute(self, phase: int, what: str, b=None, x=None, k: int = 1) -> None:
        bd, xd = self._descriptors(k)
        if b is not None:
            self.lib.check(self.lib.cudss.cudssMatrixSetValues(bd, b), "cudssMatrixSetValues")
            self.lib.check(self.lib.cudss.cudssMatrixSetValues(xd, x), "cudssMatrixSetValues")
        self.lib.execute(phase, self.config, self.data, self.matrix, xd, bd, what)

    def factor(self, source: int, stream) -> np.ndarray:
        """Copy the values at ``source`` (device) and analyse the matrix, on ``stream``; return the memory estimates.

        The analysis reorders the matrix (nested dissection, on the host) and factorizes it symbolically. For a
        symmetric positive definite matrix the ordering depends on the pattern alone: the first analysis of a
        pattern keeps it, and the next ones start from it (``CUDSS_DATA_USER_PERM``; measured on 28/11: the analysis
        in 0.25 s instead of 0.60 s at 105,840 dofs, the same factors)."""
        lib = self.lib
        lib.copy(self.values, source, 8 * self.pattern.nnz, _D2D, stream)
        ordering = self.pattern.orderings.get(self.mtype) if self.mtype == CUDSS_MTYPE_SPD else None
        if ordering is not None:
            lib.check(lib.cudss.cudssDataSet(lib.handle, self.data, CUDSS_DATA_USER_PERM, ordering.ctypes.data,
                                             ordering.nbytes), "cudssDataSet(USER_PERM)")
        self._execute(CUDSS_PHASE_ANALYSIS, "the analysis (cudssExecute ANALYSIS)")
        if ordering is None and self.mtype == CUDSS_MTYPE_SPD:
            ordering = np.empty(self.n, np.int32)
            lib.data_get(self.data, CUDSS_DATA_PERM_REORDER_ROW, ordering.ctypes.data, ordering.nbytes,
                         "cudssDataGet(PERM_REORDER_ROW)")
            self.pattern.orderings[self.mtype] = ordering
        estimates = (ctypes.c_int64 * 16)()
        lib.data_get(self.data, CUDSS_DATA_MEMORY_ESTIMATES, estimates, ctypes.sizeof(estimates),
                     "cudssDataGet(MEMORY_ESTIMATES)")
        return np.asarray(estimates[:4], dtype=np.int64)

    def numeric(self, stream) -> int:
        """The numerical factorization (after `factor`); return CUDSS_DATA_INFO (0: success)."""
        lib = self.lib
        self._execute(CUDSS_PHASE_FACTORIZATION, "the factorization (cudssExecute FACTORIZATION)")
        info, nnz = ctypes.c_int(), ctypes.c_int64()
        lib.data_get(self.data, CUDSS_DATA_INFO, ctypes.byref(info), 4, "cudssDataGet(INFO)")
        lib.data_get(self.data, CUDSS_DATA_LU_NNZ, ctypes.byref(nnz), 8, "cudssDataGet(LU_NNZ)")
        self.factor_nnz = int(nnz.value)
        return int(info.value)

    def pivot_ratio(self, stream) -> float:
        """``min |d_i| / max |d_i|`` of the pivots d of the factors. ``CUDSS_DATA_DIAG`` holds the diagonal of L for
        Cholesky (the square roots of the pivots: 2 and 1.414 for [[4, 2], [2, 3]], measured on 29/11), its ratio is
        squared; for the other types the pivots of the matrix as cuDSS scaled it (1 and 0.667 there)."""
        lib = self.lib
        diagonal = lib.malloc(8 * self.n)
        try:
            lib.data_get(self.data, CUDSS_DATA_DIAG, diagonal, 8 * self.n, "cudssDataGet(DIAG)")
            d = np.abs(lib.to_host(diagonal, self.n, np.float64, stream))
        finally:
            lib.synchronize(stream)
            lib.free(diagonal)
        top = d.max()
        ratio = float(d.min() / top) if top > 0 else 0.0
        return ratio * ratio if self.mtype == CUDSS_MTYPE_SPD else ratio

    def perturbed(self) -> int:
        """The number of pivots that cuDSS perturbed (``CUDSS_DATA_NPIVOTS``)."""
        count = ctypes.c_int()
        self.lib.data_get(self.data, CUDSS_DATA_NPIVOTS, ctypes.byref(count), 4, "cudssDataGet(NPIVOTS)")
        return int(count.value)

    def solve_device(self, b: int, x: int, k: int, trans: str, stream) -> None:
        """x = A^-1 b (``trans="N"``) or A^-T b (``"T"``) for k columns at the device pointers ``b`` and ``x``
        (column-major [n, k], i.e. C-contiguous [k, n]), enqueued on ``stream``."""
        if self._released:
            raise CuDSSError("cuDSS: a solve with a released factorization")
        lib = self.lib
        # the factors are those of A^T (the compressed columns of A): A x = b is their transposed solve
        mode = CUDSS_SOLVE_MODE_NORMAL if self.mtype != CUDSS_MTYPE_GENERAL or trans == "T" else \
            CUDSS_SOLVE_MODE_TRANSPOSE
        if mode != self._mode:
            value = ctypes.c_int(mode)
            lib.check(lib.cudss.cudssConfigSet(self.config, CUDSS_CONFIG_SOLVE_MODE, ctypes.byref(value), 4),
                      "cudssConfigSet(SOLVE_MODE)")
            self._mode = mode
        self.stream = stream
        self._execute(CUDSS_PHASE_SOLVE, "the solve (cudssExecute SOLVE)", b, x, k)

    def solve(self, b: np.ndarray, trans: str = "N") -> np.ndarray:
        """The same on host arrays b [n] or [n, k] (a copy to the GPU and back, on the last stream)."""
        lib, stream = self.lib, self.stream
        b = np.asarray(b, np.float64)
        columns = np.ascontiguousarray(b.reshape(self.n, -1).T)              # [k, n]: column-major [n, k]
        k = columns.shape[0]
        bd, xd = lib.malloc(columns.nbytes), lib.malloc(columns.nbytes)
        try:
            lib.copy(bd, columns.ctypes.data, columns.nbytes, _H2D, stream)
            with lib.lock:
                lib.on(stream)
                self.solve_device(bd, xd, k, trans, stream)
            x = lib.to_host(xd, (k, self.n), np.float64, stream)
        finally:
            lib.synchronize(stream)
            lib.free(bd)
            lib.free(xd)
        return x.T.reshape(b.shape)

    def refine(self, steps: int) -> None:
        """Iterative refinement at every solve (``steps`` corrections on the residual of the stored matrix)."""
        value = ctypes.c_int(steps)
        self.lib.check(self.lib.cudss.cudssConfigSet(self.config, CUDSS_CONFIG_IR_N_STEPS, ctypes.byref(value), 4),
                       "cudssConfigSet(IR_N_STEPS)")

    def release(self) -> None:
        """Free the factors on the GPU, after the work enqueued on the device (a solve of them may be in flight). The
        whole device, not one stream: the solves run on the streams of XLA's calls, which outlive no callback here;
        the work enqueued there waits on no lock of the host (XLA calls its buffer callbacks from its host threads,
        before it enqueues what follows them), and an eviction is rare (beyond a budget, `STORE.clear`). A failed
        synchronization raises before anything is freed (the memory may still be read: a broken CUDA context), the
        factorization not released (a later call tries again)."""
        if self._released:
            return
        lib = self.lib
        with lib.lock:
            lib.check_cuda(lib.rt.cudaDeviceSynchronize(), "cudaDeviceSynchronize (before freeing factors)")
            self._released = True
            for pair in self._dense.values():
                for descriptor in pair:
                    lib.cudss.cudssMatrixDestroy(descriptor)
            self._dense.clear()
            if self.matrix:
                lib.cudss.cudssMatrixDestroy(self.matrix)
            if self.data:
                lib.cudss.cudssDataDestroy(lib.handle, self.data)
            if self.config:
                lib.cudss.cudssConfigDestroy(self.config)
            lib.free(self.values)
            self.matrix = self.data = self.config = self.values = None
            self.pattern = None


# ------------------------------------------------------------------------------------------------ the callbacks
def _pointer(buffer) -> int:
    """The device pointer of a `buffer_callback` buffer; on the CPU (no CUDA interface) the refusal of the backend."""
    try:
        interface = buffer.__cuda_array_interface__
    except (AttributeError, RuntimeError):    # a buffer of the CPU: JAX raises UNIMPLEMENTED (a JaxRuntimeError)
        interface = None
    if interface is None:                     # compiled for the CPU (linalg.factorize refuses it when it can see it)
        raise ValueError("cuDSS: this program runs on the CPU, but its factorization was traced for the GPU "
                         "(backend='cudss', or backend=None under jax.jit while the default device is the GPU: arrays "
                         "committed to the CPU do not decide under a trace); give backend='superlu', or trace it "
                         "under jax.default_device(jax.devices('cpu')[0])")
    return int(interface["data"][0])


#: The kinds of values of `factorize_callback` (an int8 per case, decided in JAX: `backends.CuDSS.factorize_device`).
GENERAL, SYMMETRIC, NONFINITE = 0, 1, 2


def factorize_callback(csc, check_singular: bool, ctx, out, values, kinds) -> None:
    """``buffer_callback`` of `backends.CuDSS.factorize_device`: values [..., nnz], kinds [...] (int8: `GENERAL`,
    `SYMMETRIC`, `NONFINITE`) on the GPU, out [...] (int64): one factorization per case (values and kinds broadcast to
    out), stored in `STORE`; non-finite values are refused as by SuperLU (ValueError). A batch (``jax.vmap``) never
    evicts its own factorizations: one that does not fit beside them is refused (MemoryError), the batch released; a
    batch of more factorizations than ``STORE.max_count`` is refused before any (MemoryError), as the store would
    evict its first ones (the rule of the host: `doe.run`'s ``batch_size``); neither do the other budgets of the store
    within the batch (`FactorizationStore.put`'s ``keep``)."""
    from dyna_jax.linalg.factor_cache import STORE

    source = _pointer(values)       # first: on the CPU the refusal of the backend (no CUDA started, ctx has no stream)
    lib = _library()
    stream, nnz = ctypes.c_void_p(ctx.stream), csc.nnz
    if lib.device_of(source) not in (None, lib.device):
        raise CuDSSError(f"cuDSS: the values are on GPU {lib.device_of(source)}, the backend runs on GPU "
                         f"{lib.device} (one GPU only: multi-GPU is not supported)")
    cases = int(np.prod(out.shape, dtype=np.int64))
    flags = np.broadcast_to(lib.to_host(_pointer(kinds), kinds.shape, np.int8, stream),
                            tuple(out.shape)).reshape(-1)
    if np.any(flags == NONFINITE):
        raise ValueError("the matrix has non-finite values")
    count = int(np.prod(values.shape[:-1], dtype=np.int64))       # the cases of the values: all, or one shared
    if count not in (1, cases):
        raise CuDSSError(f"cuDSS: {count} matrices for {cases} factorizations")
    if cases > STORE.max_count:
        raise MemoryError(f"cuDSS: a batch (jax.vmap) of {cases} factorizations, beyond STORE.max_count = "
                          f"{STORE.max_count} (the store would evict its first ones): raise it "
                          "(dyna_jax.linalg.STORE.configure(max_count=...)), or smaller batches")
    pattern = _device_pattern(csc)
    handles = np.empty(cases, np.int64)
    made = 0                                            # the cases stored
    with lib.lock:
        lib.on(stream)
        try:
            for case in range(cases):
                offset = 8 * nnz * (case if count > 1 else 0)
                factors = _factorize_one(lib, csc, pattern, source + offset, flags[case] == SYMMETRIC, check_singular,
                                         stream, handles[:case])
                handles[case] = STORE.put(factors, keep=handles[:case])
                made = case + 1
            lib.copy(_pointer(out), handles.ctypes.data, handles.nbytes, _H2D, stream)
            lib.synchronize(stream)                     # the host array of the handles may then go
        except BaseException:
            STORE._discard(handles[:made])              # the cases made: their factors freed
            raise


def _factorize_one(lib: _Library, csc, pattern: _DevicePattern, source: int, symmetric: bool, check_singular: bool,
                   stream, batch=()) -> CuDSSFactorization:
    """One factorization: SPD first for a symmetric matrix (Cholesky), the symmetric indefinite factorization if
    it fails or if cuDSS perturbed some of its pivots (an indefinite matrix; once that one succeeds on a regular
    matrix, the pattern starts with it: `_DevicePattern.indefinite`), LU of A^T for a general one; the memory refusal
    (`_made`; ``batch``: the handles of the factorizations of the same call, never evicted for it); the checks of
    singularity: a suspect factorization (pivots perturbed by cuDSS, or a ratio of its pivots below `PIVOT_RATIO`)
    gets the probes of the equilibrated matrix (`backends._probe`, as `backends.Pardiso`: their error does not depend on
    the scaling of the unknowns, the bordered systems of Lagrange). On any error its memory is freed."""
    from dyna_jax.linalg.backends import SingularMatrixError, _probe, PIVOT_RATIO

    began = time.perf_counter()
    mtypes = (CUDSS_MTYPE_GENERAL,) if not symmetric else (CUDSS_MTYPE_SYMMETRIC,) if pattern.indefinite else \
        (CUDSS_MTYPE_SPD, CUDSS_MTYPE_SYMMETRIC)
    for attempt, mtype in enumerate(mtypes):
        factorization, info = _made(lib, csc, pattern, source, mtype, stream, batch)
        try:
            # a Cholesky whose pivots cuDSS perturbed is that of an indefinite matrix: the next type
            retry = attempt + 1 < len(mtypes) and (info != 0 or factorization.perturbed() > 0)
        except BaseException:
            _free_after_error(factorization)
            raise
        if info == 0 and not retry:
            break
        factorization.release()
        if not retry:
            raise SingularMatrixError(f"matrix singular (cuDSS {_MTYPES[mtype]} factorization: zero pivot, info "
                                      f"{info}): is the structure held by its boundary conditions?")
    try:
        perturbed = factorization.perturbed()
        if perturbed:                               # small pivots replaced by cuDSS: refine the solves on A
            factorization.refine(REFINEMENT_STEPS)
        ratio = factorization.pivot_ratio(stream) if check_singular or _log.isEnabledFor(logging.DEBUG) else 1.0
        if check_singular and (not ratio > PIVOT_RATIO or perturbed):      # (a NaN ratio probes too)
            values = lib.to_host(source, csc.nnz, np.float64, stream)
            _probe(factorization.solve, csc.matrix(values), f"{perturbed} pivots perturbed by cuDSS, pivot ratio "
                   f"{ratio:.1e}", equilibrated=True)
    except BaseException:
        _free_after_error(factorization)
        raise
    if symmetric and mtype == CUDSS_MTYPE_SYMMETRIC and (check_singular or not perturbed):
        pattern.indefinite = True  # regular (checked, or no pivot perturbed), indefinite: the next ones start there
    if _log.isEnabledFor(logging.DEBUG):
        lib.synchronize(stream)
        _log.debug("cudss: n = %d, nnz %d, %s, factors %d (fill %.1f), %.1f MB on the GPU, pivot ratio %.1e, %d "
                   "perturbed, in %.3g s", csc.n, csc.nnz, _MTYPES[factorization.mtype], factorization.factor_nnz,
                   factorization.factor_nnz / max(csc.nnz, 1), factorization.device_nbytes / 1e6, ratio, perturbed,
                   time.perf_counter() - began)
    return factorization


def _made(lib: _Library, csc, pattern: _DevicePattern, source: int, mtype: int, stream, batch=()) -> tuple:
    """The analysis and the numerical factorization of one type, within the memory (`_check_memory`, the free memory
    of the card read before the analysis, which allocates): ``(factorization, info)``. An allocation of cuDSS or of
    CUDA that fails (its workspace or its factors beyond what the card has free, `_out_of_memory`) evicts older
    factorizations of the card, but those of ``batch``, and tries once more: the least recently used first, until the
    peak of the estimate of cuDSS fits the free memory (at least one), all of them when the analysis itself failed
    (its need unknown); failing again, or with nothing to evict, MemoryError with what to take. On any error its
    memory is freed."""
    from dyna_jax.linalg.factor_cache import STORE

    peak = None                                         # the estimate of cuDSS, once an analysis is made
    for trial in range(2):
        factorization = None
        try:
            free = lib.free_memory()                    # before the analysis: its workspace is in the peak
            factorization = CuDSSFactorization(pattern, mtype, stream)
            estimates = factorization.factor(source, stream)
            permanent, peak = int(estimates[0]) + 8 * csc.nnz, int(estimates[1]) + 8 * csc.nnz
            factorization.device_nbytes, factorization.nbytes = permanent, int(estimates[2])
            _check_memory(lib, STORE, permanent, peak, batch, free)
            return factorization, factorization.numeric(stream)
        except BaseException as error:
            if factorization is not None:
                _free_after_error(factorization)
            if not _out_of_memory(error):
                raise
            held = STORE.device_nbytes()
            if trial == 0:
                short = held if peak is None else max(int(peak / FREE_SHARE) - lib.free_memory(), 1)
                STORE.reserve_device(STORE.max_device_bytes - held + short, keep=batch)     # down to held - short
                if STORE.device_nbytes() < held:
                    continue
            raise MemoryError(f"cuDSS: the GPU has no memory left for the {_MTYPES[mtype]} factorization of {csc.n} "
                              f"unknowns ({error}; {_gib(lib.free_memory())} free"
                              f"{', after the eviction of the older factors' if trial else ''}; JAX takes 75 % of the "
                              f"card unless XLA_PYTHON_CLIENT_PREALLOCATE=false): {_ADVICE}") from error


def _out_of_memory(error: BaseException) -> bool:
    """Whether a `CuDSSError` is an allocation that failed (``CUDSS_STATUS_ALLOC_FAILED``, CUDA's out of memory)."""
    return isinstance(error, CuDSSError) and ("CUDSS_STATUS_ALLOC_FAILED" in str(error) or
                                              "out of memory" in str(error))


def _gib(nbytes: int) -> str:
    """A size in GiB (in MiB below 1 GiB)."""
    return f"{nbytes / 2**30:.2f} GiB" if nbytes >= 2**30 else f"{nbytes / 2**20:.1f} MiB"


#: What to take when the factors do not fit on the card.
_ADVICE = "take preconditioner='jacobi', a host backend (backend='superlu'), or a smaller model"


def _check_memory(lib: _Library, store, permanent: int, peak: int, batch=(), free: int | None = None) -> None:
    """Refuse a factorization beyond the budget of the store or the free memory of the GPU (older factorizations
    on the device evicted first, within the budget, but those of ``batch``: the handles of the same call); ``free``:
    the free memory of the card before the analysis (None: now), plus what the eviction frees."""
    advice = _ADVICE
    raise_it = "raise it (dyna_jax.linalg.STORE.configure(max_device_bytes=...))"
    if permanent > store.max_device_bytes:
        raise MemoryError(f"cuDSS: the factors need {_gib(permanent)} on the GPU, beyond the budget "
                          f"STORE.max_device_bytes = {_gib(store.max_device_bytes)}: {raise_it}, or {advice}")
    held = None if free is None else lib.free_memory()     # the analysis's workspace allocated, before the eviction
    if not store.reserve_device(permanent, keep=batch):
        together = permanent + sum(getattr(store.get(int(h)), "device_nbytes", 0) for h in batch)
        raise MemoryError(f"cuDSS: the {len(batch) + 1} factorizations of one batch (jax.vmap) need {_gib(together)} "
                          f"on the GPU together, beyond the budget STORE.max_device_bytes = "
                          f"{_gib(store.max_device_bytes)}: {raise_it}, smaller batches, or {advice}")
    free = lib.free_memory() if free is None else free + max(0, lib.free_memory() - held)   # + the evicted factors
    if peak > FREE_SHARE * free:
        raise MemoryError(f"cuDSS: the factors need {_gib(peak)} on the GPU, {_gib(free)} are free (JAX takes 75 % of "
                          f"the card unless XLA_PYTHON_CLIENT_PREALLOCATE=false): {advice}")


def solve_callback(trans: str, ctx, out, handles, b) -> None:
    """``buffer_callback`` of `backends.CuDSS.solve_device`: handles [...] (int64, broadcast to b[..., 0]) and
    b [..., n] on the GPU, out like b: the consecutive right-hand sides of one factorization solved together (one
    call of cuDSS per run of one handle, in the order of the rows: the batches of the library vary their
    factorizations slowest, ``jax.vmap`` of an analysis or of Woodbury's columns; a layout whose handles vary
    fastest would make one call per row, where the host groups every row of a handle)."""
    from dyna_jax.linalg.factor_cache import STORE

    source, target = _pointer(b), _pointer(out)     # first: on the CPU the refusal (no CUDA started, no stream)
    lib = _library()
    stream = ctypes.c_void_p(ctx.stream)
    shape = tuple(b.shape)
    if tuple(out.shape) != shape:           # b unbatched under jax.vmap of the handles: [1, n] for out [B, n]
        raise CuDSSError(f"cuDSS: right-hand sides {shape} for solutions {tuple(out.shape)}: give b batched like its "
                         "factorizations (the solves of linalg.factorize do: custom_linear_solve broadcasts it)")
    n = shape[-1]
    rows = int(np.prod(shape[:-1], dtype=np.int64))
    if rows == 0:
        return
    keys = lib.to_host(_pointer(handles), tuple(handles.shape), np.int64, stream)
    keys = np.broadcast_to(keys.reshape(keys.shape + (1,) * (len(shape) - 1 - keys.ndim)), shape[:-1]).reshape(-1)
    with lib.lock:
        lib.on(stream)
        start = 0
        while start < rows:                              # runs of consecutive rows on one factorization
            stop = start + 1
            while stop < rows and keys[stop] == keys[start]:
                stop += 1
            factorization = STORE.get(int(keys[start]))
            if not isinstance(factorization, CuDSSFactorization):
                raise CuDSSError(f"cuDSS: handle {keys[start]} is not a factorization of the GPU")
            factorization.solve_device(source + 8 * n * start, target + 8 * n * start, stop - start, trans, stream)
            start = stop
