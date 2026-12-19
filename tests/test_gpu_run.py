"""Running a model on the GPU without hidden plumbing (task E8 of ``to_do/15_exemples``, decision
``docs/decisions/2026-12-03-gpu-run.md``; the README's section "Run a model on the GPU"):

* the device of every analysis said by its INFO message, a reduced model included (`linalg._devices.suffix`: the
  platform of the first committed input, else the default device; the rule of T01.1, unchanged), checked against the
  device of the arrays of the result on the GPU;
* a clear error where a host callback of the library needs the CPU platform of JAX and JAX has none
  (``JAX_PLATFORMS=cuda`` alone): `linalg._devices.host`, raised at the trace in the thread of the caller, naming
  ``JAX_PLATFORMS=cuda,cpu``. On the CPU the absence of the CPU platform is simulated (`_devices._cpu` replaced); on
  the GPU (``tools/check.sh --gpu``) a subprocess under ``JAX_PLATFORMS=cuda`` meets it for real;
* ``ok`` and ``message`` of `StaticResult` and `TransientResult`, read without importing Diffrax: a success, a failure
  forced by ``throw=False`` and ``max_steps=1``, one boolean per case under ``jax.vmap``.
"""
import logging
import os
import subprocess
import sys
from pathlib import Path

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import static as _static
from dyna_jax.analysis import transient as _transient
from dyna_jax.linalg import _devices
from helpers import clamped_beam, reduction, stack

pytestmark = pytest.mark.usefixtures("on_the_cpu")
ROOT = Path(__file__).resolve().parents[1]


def column():
    """``(structure, reduced)``: a column of 2 x 2 x 4 hex8 clamped at its bottom, a force on its top, reduced to 2
    modes and its static responses (6 dofs)."""
    setup = dj.model.Setup(box(2, 2, 4, 0.2, 0.2, 0.8))
    setup.material("steel", E=1000.0, nu=0.3, rho=1.0)
    setup.displacement("clamp", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.force("top", nodes="z1", x=0.1, total=True)
    structure = setup.build()
    return structure, reduction(structure, 2)


def pressed():
    """A block of 4 x 2 quad4 (plane strain) on a rigid ground under its weight "weight", friction 0.3: the Newton of
    each time step needs 2 or 3 steps once its pairs close."""
    setup = dj.model.Setup(rectangle(4, 2, 0.04, 0.02))
    setup.material("polymer", E=1e6, nu=0.3, rho=1000.0)
    setup.elements("block", formulation="plane_strain")
    setup.gravity("weight", x=0.0, y=-9.81)
    setup.rigid("ground", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="ground", friction=0.3)
    return setup.build()


def two_bodies() -> dj.model.Setup:
    """The setup of two blocks of 2 x 2 x 1 hex8, the upper one on the lower one, the contact "touch" of its bottom on
    the top of the lower one (a deformable master: its pairing projects the slave nodes on the master facets)."""
    mesh = stack(box(2, 2, 1, 1.0, 1.0, 0.5, origin=(0.0, 0.0, -0.5)), box(2, 2, 1, 1.0, 1.0, 0.5))
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3)
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.contact("touch", slave="upper_z0", master="lower_z1")
    return setup


def said(caplog) -> list[str]:
    """The full texts of the static and the transient analyses caught so far (their DEBUG records: the INFO line is
    short since task MD7), in their order; cleared after."""
    loggers = ("dyna_jax.analysis.static", "dyna_jax.analysis.transient")
    messages = [r.getMessage() for r in caplog.records if r.name in loggers and r.levelno == logging.DEBUG and
                r.getMessage().startswith(("static analysis", "transient analysis"))]
    caplog.clear()
    return messages


# -------------------------------------------------------------------------------------------- the device said
def test_the_analyses_of_a_reduced_model_say_their_device(caplog, monkeypatch):
    """The static and the transient analyses of a reduced model end their message with the device, as those of
    a structure (T01.1): ``", on cpu"`` here; on a simulated GPU (`_devices.platform` replaced: the arithmetic stays
    on the CPU) ``", on gpu"``. The real GPU: `test_the_device_said_on_the_gpu_is_that_of_the_arrays`."""
    _, reduced = column()
    time = {"time": jnp.linspace(0.0, 1.0, 5)}
    caplog.set_level(logging.DEBUG, logger="dyna_jax.analysis")
    dj.analysis.static_analysis(reduced)
    dj.analysis.transient_analysis(reduced, None, time)
    static, transient = said(caplog)
    assert static.startswith("static analysis of a reduced model: 6 dofs") and static.endswith(", on cpu")
    assert transient.startswith("transient analysis of a reduced model: 6 dofs") and transient.endswith(", on cpu")
    monkeypatch.setattr(_devices, "platform", lambda trees: "gpu")
    dj.analysis.static_analysis(reduced)
    dj.analysis.transient_analysis(reduced, None, time)
    assert [m.rsplit(", on ", 1)[1] for m in said(caplog)] == ["gpu", "gpu"]


@pytest.mark.gpu
def test_the_device_said_on_the_gpu_is_that_of_the_arrays(caplog):
    """The recipe of the README on the GPU (``tools/check.sh --gpu``): the reduced model built on the CPU (the default
    device), its operators put on the GPU (``jax.device_put``), the analyses there. Their messages say ``gpu`` and
    their results are on the GPU: called as they are (the committed arrays decide), and inside a ``jax.jit`` of the
    user under ``jax.default_device`` of the GPU (tracers carry no device: the default one decides). Without the
    ``device_put`` they say ``cpu`` and stay there. Under a ``jax.jit`` without ``jax.default_device``, JAX runs the
    program where its committed arguments are (the GPU) while the message and the paths of dyna_jax follow the default
    device (the CPU): the limit of the rule of T01.1 that the recipe avoids (both lines), checked here so that a change
    of JAX is seen."""
    cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
    with jax.default_device(cpu):
        _, reduced = column()
    time = {"time": jnp.linspace(0.0, 1.0, 5)}
    caplog.set_level(logging.DEBUG, logger="dyna_jax.analysis")

    def run(model):
        pressed = dj.analysis.static_analysis(model)
        return pressed, dj.analysis.transient_analysis(model, None, time, pressed)

    def where(results):
        return {d.platform for r in results for d in r.displacement.devices()}

    def messages():
        return [m.rsplit(", on ", 1)[1] for m in said(caplog)]

    with jax.default_device(cpu):
        on_gpu = jax.device_put(reduced, gpu)
        assert where(run(on_gpu)) == {"gpu"} and messages() == ["gpu", "gpu"]
        assert where(run(reduced)) == {"cpu"} and messages() == ["cpu", "cpu"]
        assert where(jax.jit(run)(on_gpu)) == {"gpu"} and messages() == ["cpu", "cpu"]    # the limit of T01.1
    with jax.default_device(gpu):
        assert where(jax.jit(run)(on_gpu)) == {"gpu"} and messages() == ["gpu", "gpu"]
        results = run(on_gpu)
    assert all(bool(r.ok) for r in results)


# ------------------------------------------------------------------------------- without the CPU platform
def test_a_host_callback_without_the_cpu_platform(monkeypatch):
    """Simulated (`_devices._cpu` replaced: this process has the CPU platform; the real case on the GPU:
    `test_jax_platforms_cuda_alone_says_what_to_do`): every host callback raises at its trace a RuntimeError that
    names what runs on the host and ``JAX_PLATFORMS=cuda,cpu``, the factorization of SuperLU (alone, and in a static
    analysis of a structure not traced before: a trace already compiled runs its callbacks without tracing them
    again, which a process without the CPU platform never has), ARPACK and the report of the dense modes; the paths
    of the device run (Jacobi). The pairing of a contact at the build computes on the default device instead of the
    CPU (`_devices.cpu` None). Every ``jax.pure_callback`` of the library goes through `_devices.callback`."""
    _, structure = clamped_beam(nx=3, ny=1, nz=1)
    K, M = structure.stiffness(), structure.mass()
    monkeypatch.setattr(_devices, "_cpu", lambda: False)

    def refused(what, call):
        with pytest.raises(RuntimeError, match=f"^{what} runs on the host, by a host callback of dyna_jax .* "
                                               "set JAX_PLATFORMS=cuda,cpu before importing jax"):
            np.asarray(jax.tree.leaves(call())[0])

    refused("the factorization by superlu", lambda: dj.linalg.factorize(K, backend="superlu").handle)
    refused("the factorization by superlu",
            lambda: dj.analysis.static_analysis(structure, preconditioner="factorization", backend="superlu"))
    refused(r"ARPACK \(the method 'lanczos' of modal_analysis\)", lambda: dj.analysis.modal_analysis(K, M, 2))
    refused(r"the report of the dense modes \(their checks and messages\)",
            lambda: dj.analysis.modal_analysis(K, M, 2, settings=dj.analysis.modal_settings(method="dense")))
    jacobi = dj.analysis.static_analysis(structure, preconditioner="jacobi")
    assert bool(jacobi.ok)
    assert _devices.cpu() is None
    assert len(two_bodies().build().topology.contacts) == 1      # the projections of the pairing, on the default device
    calls = [str(path.relative_to(ROOT)) for path in sorted((ROOT / "dyna_jax").rglob("*.py"))
             if "jax.pure_callback(" in path.read_text()]
    assert calls == ["dyna_jax/linalg/_devices.py"], calls


@pytest.mark.gpu
def test_jax_platforms_cuda_alone_says_what_to_do():
    """A process under ``JAX_PLATFORMS=cuda`` (``tools/check.sh --gpu``; ``XLA_PYTHON_CLIENT_PREALLOCATE=false``): a
    static analysis by the factorization of SuperLU raises the RuntimeError of `_devices.host` at the call, not JAX's
    ``INTERNAL: CpuCallback error`` when the program runs; Jacobi (the path of the device) runs, and so does the build
    of a contact with a deformable master (its pairing on the GPU)."""
    script = """
import dyna_jax as dj
from helpers import clamped_beam
from test_gpu_run import two_bodies
_, structure = clamped_beam()
print("jacobi ok", bool(dj.analysis.static_analysis(structure, preconditioner="jacobi").ok))
print("contacts", len(two_bodies().build().topology.contacts))
try:
    dj.analysis.static_analysis(structure, preconditioner="factorization", backend="superlu")
except RuntimeError as error:
    print("raised:", error)
"""
    env = {**os.environ, "JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests"), str(ROOT / "meshes")])}
    done = subprocess.run([sys.executable, "-c", script], env=env, cwd=ROOT, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    lines = done.stdout.splitlines()
    assert "jacobi ok True" in lines and "contacts 1" in lines, done.stdout
    raised = [line for line in lines if line.startswith("raised:")]
    assert raised == ["raised: " + _devices.NO_CPU.format(what="the factorization by superlu",
                                                          platforms="cuda")], done.stdout
    assert "CpuCallback" not in done.stderr, done.stderr[-3000:]


# ------------------------------------------------------------------------------------------- ok and message
def test_ok_and_message_of_a_transient():
    """`TransientResult.ok` and ``message`` without Diffrax: a block on the ground with friction (its pairs close
    under its weight, the Newton of a step then needs 2 to 3 steps) under ``throw=False``; ``jax.vmap`` over its
    weight 0, -9.81 and -100: with ``max_steps=1`` the case without weight succeeds and the two others stop at
    ``nonlinear_max_steps_reached`` (Diffrax's status, `_STATUSES` its text), one boolean per case, their fields NaN
    at the end; one case of them (its leaves sliced) a scalar boolean and a ``str``. ``ok`` is traceable, ``message``
    is read on a returned result (TypeError at a trace). A status that the library never sets keeps the message of
    Diffrax. 10 s (one compilation)."""
    structure = pressed()
    time = {"time": jnp.linspace(0.0, 1e-2, 11)}

    settings = dj.analysis.transient_settings(max_steps=1, throw=False)

    def run(weight):
        return dj.analysis.transient_analysis(structure, {"weight.y": weight}, time, settings=settings)

    failed = jax.vmap(run)(jnp.array([0.0, -9.81, -100.0]))
    assert failed.ok.dtype == jnp.bool_ and failed.ok.tolist() == [True, False, False]
    assert (failed.status == dfx.RESULTS.nonlinear_max_steps_reached).tolist() == [False, True, True]
    newton = _transient._STATUSES["nonlinear_max_steps_reached"]
    assert newton.startswith("transient_analysis: the equilibrium of a time step was not found within max_steps")
    assert failed.message.shape == (3,) and failed.message.tolist() == ["successful", newton, newton]
    assert np.all(np.isnan(np.asarray(failed.displacement[1:, -1])))
    assert np.all(np.isfinite(np.asarray(failed.displacement[0])))
    one, other = (jax.tree.map(lambda a, i=i: a[i], failed) for i in (0, 2))
    assert one.ok.shape == () and bool(one.ok) and one.message == "successful"
    assert not bool(other.ok) and other.message == newton
    assert jax.eval_shape(lambda w: run(w).ok, 0.0) == jax.ShapeDtypeStruct((), jnp.bool_)
    with pytest.raises(TypeError, match="TransientResult.message reads the status of a returned result, outside "
                                        "any JAX transformation"):
        jax.eval_shape(lambda w: run(w).message, 0.0)
    event = jax.tree.leaves(dfx.RESULTS.event_occurred)[0]
    assert _transient._status_text(int(event)) == dfx.RESULTS[dfx.RESULTS.event_occurred]
    for name in _transient._STATUSES:            # every text names a status of Diffrax
        assert isinstance(getattr(dfx.RESULTS, name), type(dfx.RESULTS.successful)), name


def test_ok_and_message_of_a_static():
    """`StaticResult.ok` and ``message``: `static_analysis` raises its failures, so that a result is finite: True and
    ``"successful"`` for one case, one per case under ``jax.vmap``, one per increment of a load path (the shape of
    ``iterations``; an increment sliced from it a scalar), a reduced model alike; a displacement made NaN (a failure
    under ``EQX_ON_ERROR=nan``, simulated by hand) is not ok, its message `static._NOT_FINITE_RESULT`."""
    _, structure = clamped_beam()
    one = dj.analysis.static_analysis(structure)
    assert one.ok.shape == () and bool(one.ok) and one.message == "successful"
    batch = jax.vmap(lambda E: dj.analysis.static_analysis(structure, {"steel.E": E}))(jnp.array([1e11, 2e11]))
    assert batch.ok.tolist() == [True, True] and batch.message.tolist() == ["successful"] * 2
    path = dj.analysis.static_analysis(structure, None, {"tip.z": jnp.linspace(0.0, -1000.0, 3)})
    assert path.ok.shape == path.iterations.shape == (3,) and path.ok.tolist() == [True] * 3
    second = jax.tree.map(lambda a: a[1], path)
    assert second.ok.shape == () and second.message == "successful"
    broken = batch._replace(displacement=batch.displacement.at[1, 5, 0].set(jnp.nan))
    assert broken.ok.tolist() == [True, False]
    assert broken.message.tolist() == ["successful", _static._NOT_FINITE_RESULT]
    _, reduced = column()
    assert dj.analysis.static_analysis(reduced).message == "successful"


def test_the_probe_of_the_cpu_platform(monkeypatch):
    """`_devices._cpu`: True with the CPU platform; False where ``jax_platforms`` lists platforms without ``cpu``
    (``jax.devices("cpu")`` raising ``Unknown backend cpu``); JAX's own error where a backend fails otherwise (a GPU
    that does not start under ``cuda,cpu``): `_devices.NO_CPU` never asks for the variable already set.
    ``jax.devices`` replaced, ``jax_platforms`` set and put back (JAX reads it at its start only), the cache of the
    probe cleared before and after."""
    platforms = jax.config.jax_platforms

    def failing(message):
        def devices(*args, **kwargs):
            raise RuntimeError(message)
        return devices

    _devices._cpu.cache_clear()
    try:
        assert _devices._cpu() is True
        _devices._cpu.cache_clear()
        monkeypatch.setattr(jax, "devices", failing("Unknown backend cpu. Available backends are ['cuda']"))
        jax.config.update("jax_platforms", "cuda")
        assert _devices._cpu() is False and _devices.cpu() is None
        _devices._cpu.cache_clear()
        monkeypatch.setattr(jax, "devices", failing("Unable to initialize backend 'cuda'"))
        jax.config.update("jax_platforms", "cuda,cpu")
        with pytest.raises(RuntimeError, match="Unable to initialize backend 'cuda'"):
            _devices._cpu()
    finally:
        jax.config.update("jax_platforms", platforms)
        monkeypatch.undo()
        _devices._cpu.cache_clear()
    assert _devices._cpu() is True
