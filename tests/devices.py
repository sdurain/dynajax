"""The pattern "GPU equals CPU" of the tests (decision ``docs/decisions/2026-11-28-device-choice.md``): run a function
on each platform, check that the results of the GPU stay on the GPU, compare them leaf by leaf with those of the CPU.

    @pytest.mark.gpu
    def test_static_on_the_gpu_equals_the_cpu(beam):
        times = gpu_equals_cpu(lambda E: dj.analysis.static_analysis(structure, {"steel.E": E}).displacement,
                               STEEL["E"], rtol=1e-8)
        # times["cpu"].first_s, times["gpu"].warm_s...: in the docstring of the test

A helper of the tests (``tests/`` is on ``sys.path``: ``conftest.py``), without tests itself. It calls ``jax.devices``
only inside its functions, which raises under ``JAX_PLATFORMS=cpu``: call them from the tests marked ``gpu``
(``DYNA_JAX_GPU=1``, ``tools/check.sh --gpu``); `on_the_gpu` may be called anywhere.
"""
from __future__ import annotations

import time
from typing import Any, NamedTuple

import jax
import numpy as np

from dyna_jax.linalg import _devices


def on_the_gpu() -> bool:
    """Whether a test computes on the GPU: the platform of JAX's default device (`_devices.platform`, the rule of the
    library), True under ``DYNA_JAX_GPU=1`` but in the modules and tests that run on the CPU (``on_the_cpu``). For a
    tolerance of the GPU (task T01.8): the CPU's never changes."""
    return _devices.platform(()) == "gpu"


class Timed(NamedTuple):
    """The result of `run_on` and its times."""

    result: Any
    first_s: float          #: the first call, its compilation included
    warm_s: float           #: the second call, compiled


def run_on(platform: str, fn, *args, **kwargs) -> Timed:
    """``fn(*args, **kwargs)`` twice under ``jax.default_device(jax.devices(platform)[0])``, each time until
    ``jax.block_until_ready``; the JAX arrays of the arguments put on that device first (``jax.device_put``: committed,
    so that the platform of the computation is that of its inputs; NumPy arrays and other leaves as given). Returns
    the result of the second call and both times."""
    device = jax.devices(platform)[0]
    args, kwargs = jax.tree.map(lambda x: jax.device_put(x, device) if isinstance(x, jax.Array) else x, (args, kwargs))
    with jax.default_device(device):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args, **kwargs))
        first = time.perf_counter()
        result = jax.block_until_ready(fn(*args, **kwargs))
        warm = time.perf_counter()
    return Timed(result, first - start, warm - first)


def gpu_equals_cpu(fn, *args, rtol: float, atol: float = 0.0, **kwargs) -> dict:
    """`run_on` ``"cpu"``, then ``"gpu"``; checks that the results have the same structure, that every array of the
    result of the GPU is a JAX array on the GPU (a NumPy array is a result left on the host: AssertionError), and
    compares them leaf by leaf (``np.testing.assert_allclose`` at ``rtol``, ``atol``; the leaves that are not arrays
    by ``==``). Returns ``{"cpu": Timed, "gpu": Timed}``, for the docstring of the test."""
    cpu = run_on("cpu", fn, *args, **kwargs)
    gpu = run_on("gpu", fn, *args, **kwargs)
    leaves, tree = jax.tree_util.tree_flatten_with_path(gpu.result)
    expected, expected_tree = jax.tree_util.tree_flatten(cpu.result)
    assert tree == expected_tree, f"the results differ in structure: {tree} on the GPU, {expected_tree} on the CPU"
    for (path, got), want in zip(leaves, expected):
        where = jax.tree_util.keystr(path) or "the result"
        if isinstance(got, (jax.Array, np.ndarray)) or isinstance(want, (jax.Array, np.ndarray)):
            assert isinstance(got, jax.Array), f"{where} of the GPU is a {type(got).__name__}, not a JAX array: " \
                                               "a result left on the host"
            platforms = {d.platform for d in got.devices()}
            assert platforms == {"gpu"}, f"{where} of the GPU is on {sorted(platforms)}"
            np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=rtol, atol=atol, err_msg=where)
        else:
            assert got == want, f"{where}: {got!r} on the GPU, {want!r} on the CPU"
    return {"cpu": cpu, "gpu": gpu}
