"""The device of a computation, CPU or GPU, and where each choice of each operation runs (private).

The rule (decision ``docs/decisions/2026-11-28-device-choice.md``, the README's section "CPU or GPU"):

1. The device of a computation is JAX's: `platform` of its inputs (the platform of the first committed concrete
   array, else ``jax.default_device``, else the default backend). There is no ``device=`` keyword.
2. ``"auto"`` takes the best path of that device (`DEFAULTS`). Where the device has no path of its own (on the GPU, a
   computation that only a host callback does: SuperLU, the search of large sliding), it takes the path of the
   host, and the caller writes one WARNING on its own logger (`fallback_message`): what crosses between the GPU and the
   host, and what to take instead.
3. A choice given explicitly is honoured, without WARNING; the INFO message of the settings says where it runs
   (`suffix`).
4. The INFO messages of the settings end with the device (`suffix`), so that their beginnings stay as they were.
5. The refusals keep their sense, in the format ``"<entry>: <what is refused> <why>; <what to do>"``.

`PATHS` says where each choice of each operation runs, ``"device"`` (JAX, on the device of the computation) or
``"host"`` (a host callback, on the CPU: on the GPU the data cross at every call); `DEFAULTS` what ``"auto"`` takes on
each platform. A task that adds a path on the GPU changes the line of its operation here, nothing else of the
mechanism (and the line of the table of the README). This module writes no message itself.

The host callbacks of the library (``jax.pure_callback``: SuperLU and PARDISO, ARPACK, the report of the dense modes,
the values of the multigrid, the search of large sliding) need the CPU platform of JAX, on the GPU too: its arrays
receive their inputs. With ``JAX_PLATFORMS=cuda`` alone JAX raises inside the callback, when the program runs, an
``INTERNAL: CpuCallback error`` whose cause is at the end of the traceback of the callback (and again at the exit of
the process). Every ``jax.pure_callback`` of the library goes through `callback`; its other host callbacks call
`host` first (``jax.debug.callback``, and the ``io_callback`` that opens a run of the lines of ``dj.log(every=)``,
`analysis._monitor.opened`): `host` raises at the trace, in the thread of the caller, a RuntimeError that names
``JAX_PLATFORMS=cuda,cpu`` (task E8, decision ``docs/decisions/2026-12-03-gpu-run.md``).
"""
from __future__ import annotations

import functools
from typing import NamedTuple

import jax

#: The platforms of the library. JAX names the devices of CUDA and ROCm ``"gpu"``; their plugin names are aliases.
PLATFORMS = ("cpu", "gpu")
_ALIASES = {"cuda": "gpu", "rocm": "gpu"}

#: Where each choice of each operation runs: ``"device"`` (JAX, on the device of the computation) or ``"host"`` (a
#: host callback: on the GPU, its inputs go to the host and its results come back at every call).
PATHS = {
    # "multigrid": its patterns and values built on the host (once per structure, once per analysis or step size),
    # its V-cycles on the device of the computation
    "static_analysis.preconditioner": {"factorization": "host", "jacobi": "device", "multigrid": "device"},
    "transient_analysis.preconditioner": {"factorization": "host", "jacobi": "device", "multigrid": "device"},
    # dense matrices: "dense" alone; "lobpcg" in JAX (T01.4), its messages from a few numbers sent to the host
    "modal_analysis.method": {"lanczos": "host", "dense": "device", "lobpcg": "device"},
    # the complex modes (C given, or symmetric=False): ARPACK on the state form, or its dense eigensolver up to
    # linalg.eigen_complex.COMPLEX_DENSE_LIMIT free dofs ("auto" on the GPU above it: the host, with a WARNING); the
    # homotopy (only when asked) on the device: its real modes and its factorization by the paths of the device
    # (LOBPCG and cuDSS on the GPU), its reduced pencil dense in JAX (linalg._homotopy)
    "modal_analysis.complex_method": {"arnoldi": "host", "dense": "device", "homotopy": "device"},
    # the basis of the homotopy built once (reduction.homotopy_basis, task T02.12): the code of the method "homotopy"
    # above, on the device; its columns set aside dropped on the host
    "reduction.homotopy_basis": {"homotopy": "device"},
    "contact.lagrange": {"factorization": "host"},                          # the bordered system, at every step
    "contact.search": {"kdtree": "host"},                                   # sliding="large": SciPy's k-d tree
    # Z(omega) = K - omega^2 M + i omega C, complex: factorized by SuperLU on the host (PARDISO and cuDSS take real
    # matrices only), or dense LU in JAX up to linalg.eigen.DENSE_LIMIT free dofs ("auto" on the GPU above it: the
    # host, with a WARNING)
    "harmonic_analysis.solver": {"factorization": "host", "dense": "device"},
    # the static correction of the transient on the modes (transient_settings(modes=n, residual=True), task T02.7): K
    # factorized once per analysis, where its backend runs; the modes are modal_analysis's, the steps on the modes
    # dense in JAX on the device of the computation
    "transient_analysis.residual": {"factorization": "host"},
    # the sparse direct solvers (linalg.backends): a "factorization" above runs where its backend runs (`resolved`,
    # ``places``); "pardiso" when MKL is found, "cudss" when its library is (otherwise the GPU factorizes on the
    # host, by the default of the CPU)
    "linalg.backend": {"superlu": "host", "pardiso": "host", "cudss": "device"},
}
#: What ``"auto"`` (``method=None`` for `modal_analysis`) takes on each platform. On the GPU the statics and the step of
#: generalized-alpha keep Jacobi also with cuDSS installed: the factorization by cuDSS is faster on the ill-conditioned
#: models where Jacobi struggles and on the transient steps of the harness, but 1.2 to 1.5 times slower on its static
#: beams and 17 to 18 times on its batches, and the batches of the transients are not measured
#: (``docs/decisions/2026-11-29-gpu-direct-solver.md``); ``preconditioner="factorization"`` takes it.
DEFAULTS = {
    "static_analysis.preconditioner": {"cpu": "factorization", "gpu": "jacobi"},
    "transient_analysis.preconditioner": {"cpu": "factorization", "gpu": "jacobi"},
    # the CPU keeps ARPACK, 2 to 9 times faster there than LOBPCG with Jacobi; on the GPU LOBPCG keeps the arrays on
    # the card and differentiates its modes twice as fast (docs/decisions/2026-12-11-lobpcg.md)
    "modal_analysis.method": {"cpu": "lanczos", "gpu": "lobpcg"},
    "modal_analysis.complex_method": {"cpu": "arnoldi", "gpu": "dense"},
    "reduction.homotopy_basis": {"cpu": "homotopy", "gpu": "homotopy"},
    "contact.lagrange": {"cpu": "factorization", "gpu": "factorization"},
    "contact.search": {"cpu": "kdtree", "gpu": "kdtree"},
    "harmonic_analysis.solver": {"cpu": "factorization", "gpu": "dense"},
    "transient_analysis.residual": {"cpu": "factorization", "gpu": "factorization"},
    # the CPU: PARDISO when Intel MKL is installed and loads, else SuperLU, and SuperLU below `backends.SMALL` rows
    # (`backends._host_default`; decision docs/decisions/2026-12-02-pardiso-default.md)
    "linalg.backend": {"cpu": "pardiso", "gpu": "cudss"},
}


class Resolved(NamedTuple):
    """A choice of an operation resolved on a platform (`resolved`)."""

    choice: str          #: the choice taken
    where: str           #: "device" or "host"
    fallback: bool       #: True: "auto" on the GPU took a path of the host, the device having none


def _named(name: str) -> str:
    """``name`` as one of `PLATFORMS` (``"cuda"`` and ``"rocm"`` are ``"gpu"``), else ValueError."""
    name = _ALIASES.get(name, name)
    if name not in PLATFORMS:
        raise ValueError(f"dyna_jax computes on 'cpu' or 'gpu', got {name!r}: put the arrays on a CPU or a GPU, or "
                         "compute under jax.default_device(jax.devices('cpu')[0])")
    return name


def platform(trees) -> str:
    """``"cpu"`` or ``"gpu"``: the platform of the computation of ``trees`` (any pytree: a structure, values, a path,
    matrices). That of the first committed concrete array of ``trees`` (``jax.device_put`` to a device), else that of
    ``jax.default_device`` (a ``Device``, or a string: ``"cuda"`` and ``"rocm"`` are ``"gpu"``), else
    ``jax.default_backend()``. Tracers (under ``jit``, ``vmap`` or ``grad``) carry no device: the default one decides.
    Arrays committed to two devices in one computation raise JAX's error where they meet, not here. Another platform
    (a TPU) raises ValueError."""
    for leaf in jax.tree_util.tree_leaves(trees):
        if isinstance(leaf, jax.Array) and not isinstance(leaf, jax.core.Tracer) and leaf.committed:
            return _named(next(iter(leaf.devices())).platform)
    device = jax.config.jax_default_device
    if device is None:
        return _named(jax.default_backend())
    return _named(device if isinstance(device, str) else device.platform)


def resolved(operation: str, choice: str | None, platform: str, *, entry: str, places: dict | None = None) -> Resolved:
    """The choice ``choice`` of ``operation`` (a key of `PATHS`) on ``platform`` (`platform`): ``"auto"`` or None
    takes `DEFAULTS`, a given choice is kept. ``fallback`` is True only when the choice came from ``"auto"``, the
    platform is the GPU and the path taken is the host's: the caller then writes `fallback_message` as a WARNING. A
    choice that is not a key of ``PATHS[operation]`` raises ValueError, its message starting with ``entry`` (the
    public entry: ``"static_analysis"``, ``"modal_analysis"``...). ``places`` overrides where some paths run for
    this call (``{"factorization": "device"}`` when the backend of the factorization is one of the device: line
    ``"linalg.backend"``)."""
    paths = PATHS[operation] if not places else {**PATHS[operation], **places}
    if choice is None or choice == "auto":
        taken = DEFAULTS[operation][platform]
        return Resolved(taken, paths[taken], platform == "gpu" and paths[taken] == "host")
    if choice not in paths:
        what = operation.rsplit(".", 1)[-1]
        raise ValueError(f"{entry}: {what}={choice!r} is not a path of {operation}; choose among "
                         f"{('auto', *paths)}")
    return Resolved(choice, paths[choice], False)


def fallback_message(entry: str, what: str, crosses: str, instead: str) -> str:
    """The WARNING of a fallback to the host: ``"<entry>: <what> has no path on the GPU yet: <crosses>; <instead>"``
    (what runs on the host, what crosses between the GPU and the host, what to take instead)."""
    return f"{entry}: {what} has no path on the GPU yet: {crosses}; {instead}"


def suffix(platform: str, *paths: Resolved | None) -> str:
    """The end of an INFO message of settings: ``", on cpu"``, ``", on gpu"``, and on the GPU the choices of
    ``paths`` that run on the host (``", on gpu, the factorization on the host"``); None in ``paths`` is skipped."""
    host = [p.choice for p in paths if p is not None and p.where == "host"]
    if platform == "gpu" and host:
        return f", on gpu, the {' and the '.join(host)} on the host"
    return f", on {platform}"


#: The message of a host callback without the CPU platform of JAX (`host`): what runs on the host, the platforms.
NO_CPU = ("{what} runs on the host, by a host callback of dyna_jax (jax.pure_callback), which needs the CPU platform "
          "of JAX, absent here (JAX_PLATFORMS={platforms!r}): set JAX_PLATFORMS=cuda,cpu before importing jax (the "
          "computations stay on the GPU, the first platform; the CPU serves the callbacks), in the shell or by "
          "os.environ at the top of the script or notebook")


@functools.cache
def _cpu() -> bool:
    """Whether JAX has its CPU platform (``jax.devices("cpu")``), read once: the platforms of a process are those of
    its first use of JAX. False only where ``jax_platforms`` (``JAX_PLATFORMS``) lists platforms without ``cpu``;
    another failure of JAX's backends (a GPU that does not start under ``cuda,cpu``) raises JAX's own error."""
    try:
        jax.devices("cpu")
    except RuntimeError:                # "Unknown backend cpu. Available backends are ['cuda']"
        listed = [name.strip() for name in (jax.config.jax_platforms or "").split(",") if name.strip()]
        if listed and "cpu" not in listed:
            return False
        raise
    return True


def host(what: str) -> None:
    """Raise RuntimeError (`NO_CPU`) when JAX has no CPU platform: ``what`` (``"the factorization by superlu"``) runs
    by a host callback, which needs it. Called where the callback is traced, in the thread of the caller, before JAX
    lowers it (JAX's own error comes when the program runs, from the thread of the callback)."""
    if not _cpu():
        raise RuntimeError(NO_CPU.format(what=what, platforms=jax.config.jax_platforms))


def cpu():
    """The CPU device of JAX, or None without the CPU platform (``jax.default_device(None)``: the default one)."""
    return jax.devices("cpu")[0] if _cpu() else None


def callback(what: str, function, result_shape, *args, **kwargs):
    """``jax.pure_callback(function, result_shape, *args, **kwargs)`` after `host` (``what``): every host callback of
    the library (``tests/test_gpu_run.py`` checks that no other module calls ``jax.pure_callback``)."""
    host(what)
    return jax.pure_callback(function, result_shape, *args, **kwargs)
