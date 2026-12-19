"""The batches and the gradients of the transient analysis (step G of the plan
``docs/plans/2026-11-26-time-integration.md``, decision ``docs/decisions/2026-11-27-transient-batches.md``): the
designs of experiments in time by `doe.run` (``observe`` with `doe.Select`, a `Select` of planar fields, the forward
mode for ``gradients=True`` and the message of the reverse one, the statuses of the failed points), the windows under
``jax.vmap``, the gradients through the contact and the friction on both schemes, the memory of the reverse mode
bounded by its checkpoints, a short training with optax (the extra ``ml``).

The references are independent of the batches:

* the loop: the model of one point compiled alone (``jax.jit``) and called point by point, against the
  ``jit(vmap(...))`` of `doe.run`; the run of a whole path against its windows (a restart is exact: steps I1, I2);
* central differences of the analysis itself (the gradients of `doe.run`; of a loss in E, mu and the weights of an
  equinox MLP, at the tolerances measured at step 0: prototype G0, decision ``2026-11-26-time-integration.md``);
* the gradient of the oracle ``oracle/transient_contact_2d.py`` (the central differences of the prototype of 26/11, a
  ``lax.scan`` written by hand, its contact a law per node), by ``jax.grad`` at the step of the library (slow);
* XLA's memory analysis of the compiled gradient, against what the states of every step would hold;
* a force left out of a model (an elastic foundation), which a short training finds again.

The model of the designs and of the windows (`cantilever`): a steel cantilever in plane stress, 10 x 2 quad4 cells
(100 x 10 mm, 10 mm thick), damped (Rayleigh, beta K), the bottom face of its last 30 % on a rigid ground with
Coulomb's friction, its tip pushed along x by F sin(w t) and down by F (1 - cos(w t)): every point of the designs sticks
and slides. The module runs on the CPU, also in the GPU mode of the tests, but for its test marked ``gpu``.
"""
import json
import re
import time
from functools import partial

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.tree_util import Partial

import dyna_jax as dj
import transient_contact_2d as tc
from box import rectangle
from dyna_jax.analysis import _explicit
from dyna_jax.analysis import transient as transient_module
from dyna_jax.doe import Select, evaluate
from helpers import lane_gap, stack

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: The space of the designs: the modulus (MPa), the beta of the damping (s), the friction, the push F (N).
SPACE = {"E": (190e3, 230e3), "beta": (5e-8, 2e-7), "mu": (0.1, 0.4), "F": (1000.0, 3000.0)}
#: The duration and the instants of the designs: generalized-alpha 40 steps over 1 ms; central differences 0.5 ms
#: saved at 21 instants (60 to 83 stable steps between two of them, the number of each point).
PATHS = {"generalized-alpha": (1e-3, 41), "central-difference": (5e-4, 21)}
SCHEMES = tuple(PATHS)
#: The outputs kept by `doe.run`: the tip [n_t, 1, 2], its peak, the largest number of sliding pairs (a float: an
#: observation, NaN where a failed point did not reach), the status (an integer).
OUTPUTS = {"tip": "tip", "peak": lambda o: jnp.max(jnp.abs(o["tip"][..., 1])),
           "sliding": lambda o: jnp.max(o["sliding"]), "status": "status"}
#: The point of a design whose push is NaN (it fails at once, with throw=False).
FAILED = 5
#: The code of ``diffrax.RESULTS.nonfinite``, as `doe.run` keeps it.
NONFINITE = 9


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


@pytest.fixture(scope="module")
def cantilever():
    """The steel cantilever of the designs (module docstring): its values ``"steel.E"``, ``"damping.stiffness"``,
    ``"touch.friction"``, the path values ``"push.x"`` and ``"push.y"``; the node sets ``"SOLE"`` (the slave nodes)
    and ``"TIP"`` (the upper corner of the tip)."""
    mesh = rectangle(10, 2, 100.0, 10.0)
    sole = np.intersect1d(mesh.node_sets["y0"], np.flatnonzero(mesh.nodes[:, 0] >= 70.0))
    tip = np.intersect1d(mesh.node_sets["x1"], mesh.node_sets["y1"])
    setup = dj.model.Setup(mesh.with_sets(node_sets={"SOLE": sole, "TIP": tip}))
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.elements("beam", formulation="plane_stress", thickness=10.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.damping(stiffness=1e-7)
    setup.force("push", nodes="x1", x=0.0, y=0.0, total=True)
    setup.rigid("ground", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="SOLE", master="ground", friction=0.3)
    return setup.build()


def settings_of(scheme, **kwargs):
    """The settings of the designs: ``throw=False``; generalized-alpha with its Newton to 1e-11 (a batch differs from
    its loop by that tolerance: 1.6e-12 of the tip at 1e-10, 1.9e-13 at 1e-11, measured) and 100 Newton steps (a
    stick-slip transition of a point of the design took 55)."""
    implicit = {"tol": 1e-11, "max_steps": 100} if scheme == "generalized-alpha" else {}
    return dj.analysis.transient_settings(scheme=scheme, throw=False, **{**implicit, **kwargs})


def push(t, F, duration):
    """The path values of the push at the instants t."""
    w = 2.0 * np.pi / duration
    return {"push.x": F * jnp.sin(w * t), "push.y": -F * (1.0 - jnp.cos(w * t))}


def model_of(structure, scheme, *, n_t=None, traces=None, derivatives="forward", substeps=1):
    """The model of a point of the designs: ``{"tip": [n_t, 1, 2], "sliding": [n_t] the sliding pairs, "status",
    "steps": [n_t]}``, its tip by a `Select` evaluated inside Diffrax (``observe``); ``traces`` counts its traces."""
    duration, n = PATHS[scheme]
    t = jnp.linspace(0.0, duration, n if n_t is None else n_t)
    settings = settings_of(scheme, derivatives=derivatives, substeps=substeps)
    observe = {"tip": Select("displacement", nodes="TIP", components="xy", structure=structure),
               "sliding": lambda r: jnp.sum(r.contact.status == 2)}

    def model(sample):
        if traces is not None:
            traces.append(1)
        values = {"steel.E": sample["E"], "damping.stiffness": sample["beta"], "touch.friction": sample["mu"]}
        run = dj.analysis.transient_analysis(structure, values, {"time": t, **push(t, sample["F"], duration)},
                                             settings=settings, observe=observe)
        return {"tip": run.observed["tip"], "sliding": run.observed["sliding"], "status": run.status,
                "steps": run.steps}
    return model


def point(design, i):
    return {name: float(values[i]) for name, values in design.items()}


# ------------------------------------------------------------------------------------- Select and the statuses
def test_select_reads_planar_fields_and_run_keeps_the_statuses(tmp_path):
    """A `Select` of a planar nodal field [..., n_nodes, 2] (x, y; r, z in axisymmetry): its nodes, components among
    "xy" (None: both), its reductions; "z" refused on a planar field at the call; 3D fields as before. `doe.run`
    keeps a status of Diffrax as its integer code (int32, the messages of the codes in ``info["statuses"]``) and an
    integer output without derivatives; the derivative of an output that is NaN is NaN."""
    field = jnp.arange(24.0).reshape(2, 6, 2) - 7.0                         # [n_modes, n_nodes, 2]
    raw = {"u": field}
    np.testing.assert_array_equal(Select("u")(raw), field)
    np.testing.assert_array_equal(Select("u", nodes=[4, 1], components="y")(raw), field[:, [4, 1], 1])
    np.testing.assert_array_equal(Select("u", components="yx")(raw), field[..., [1, 0]])
    np.testing.assert_array_equal(Select("u", components="xy")(raw), field)
    np.testing.assert_allclose(Select("u", reduce="norm_max")(raw), np.linalg.norm(field, axis=-1).max(-1), rtol=1e-15)
    np.testing.assert_allclose(Select("u", components="x", reduce="max_abs")(raw), np.abs(field[..., 0]).max(-1))
    with raises(ValueError, "components='xz', but 'u' is a planar nodal field [..., n_nodes, 2]"):
        Select("u", components="xz")(raw)
    planar = dj.model.Setup(rectangle(3, 1))
    planar.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    planar.elements("cells", formulation="plane_stress", thickness=1.0)
    side = Select("displacement", nodes="x1", components="z", structure=planar.build())
    with raises(ValueError, "components='z', but 'displacement' is a planar nodal field"):
        side({"displacement": jnp.zeros((8, 2))})
    solid = {"u": jnp.arange(18.0).reshape(6, 3)}
    np.testing.assert_array_equal(Select("u")(solid), solid["u"])
    np.testing.assert_array_equal(Select("u", components="xyz")(solid), solid["u"])
    np.testing.assert_array_equal(Select("u", components="z")(solid), solid["u"][:, 2])
    with raises(ValueError, "needs a nodal field [..., n_nodes, 3] (planar: [..., n_nodes, 2]; "
                            "with rotations [..., n_nodes, 6])"):
        Select("u")({"u": jnp.zeros((6, 4))})
    back = Select.from_mapping(json.loads(json.dumps(Select("u", nodes=[2]).to_mapping())))
    assert back.components is None and back.nodes.tolist() == [2]

    def model(p):
        status = dfx.RESULTS.where(p["x"] > 0.5, dfx.RESULTS.nonfinite, dfx.RESULTS.successful)
        return {"y": p["x"] ** 2, "count": jnp.int32(3), "status": status,
                "z": jnp.where(p["x"] > 0.5, jnp.nan, 3.0 * p["x"])}

    out = dj.doe.run(model, {"x": [0.2, 0.7, 0.4]}, gradients=True)
    assert out["status"].dtype == np.int32 and out["status"].tolist() == [0, NONFINITE, 0]
    assert out["count"].tolist() == [3, 3, 3] and list(out.gradients) == ["y", "z"]
    np.testing.assert_allclose(out.gradients["y"]["x"], [0.4, 1.4, 0.8], rtol=1e-15)
    np.testing.assert_array_equal(out.gradients["z"]["x"], [3.0, np.nan, 3.0])
    messages = out.info["statuses"]["status"]
    assert messages[0] == "" and messages[NONFINITE] == dfx.RESULTS[dfx.RESULTS.nonfinite]
    assert len(messages) == len(dfx.RESULTS)


@pytest.mark.slow
def test_a_select_observes_a_planar_transient(cantilever):
    """``observe`` with a `Select` of the planar cantilever (its tip, x and y) equals the displacements of a run that
    keeps every field, bit for bit."""
    t = jnp.linspace(0.0, 2e-4, 9)
    path = {"time": t, **push(t, 2000.0, 1e-3)}
    tip = Select("displacement", nodes="TIP", components="xy", structure=cantilever)
    seen = dj.analysis.transient_analysis(cantilever, None, path, observe={"tip": tip})
    full = dj.analysis.transient_analysis(cantilever, None, path)
    np.testing.assert_array_equal(seen.observed["tip"], full.displacement[:, tip.nodes])


def test_the_reverse_mode_under_doe_gradients_is_refused_with_a_message(cantilever):
    """`doe.run` with ``gradients=True`` differentiates by ``jax.jacfwd``: a transient analysis in its default reverse
    mode (``derivatives="reverse"``, the adjoint of ``jax.grad``) is refused before any computation, with a message
    that gives the setting (JAX's error, a custom_vjp under jvp, otherwise)."""
    model = model_of(cantilever, "generalized-alpha", n_t=3, derivatives="reverse")
    with raises(TypeError, "doe.run(gradients=True) differentiates the model in forward mode (jax.jacfwd)"):
        dj.doe.run(model, {k: [v[0]] for k, v in SPACE.items()}, outputs=OUTPUTS, gradients=True)
    with raises(TypeError, "settings=dj.analysis.transient_settings(derivatives='forward')"):
        dj.doe.run(model, {k: [v[0]] for k, v in SPACE.items()}, outputs=OUTPUTS, gradients=True)


# ------------------------------------------------------------------------------------- the designs in time
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.slow
def test_a_design_in_time_equals_its_loop_resumes_and_keeps_its_observations(cantilever, scheme, tmp_path,
                                                                             monkeypatch):
    """64 points (Latin hypercube in E, beta, mu, F) by batches of 16, written to a folder (``store=``), interrupted
    after two batches (the statuses of the points not computed -1) and resumed: one compilation for the batches of a
    run (two traces of the model: ``eval_shape`` and ``jit(vmap)``), the 64 points equal to the loop of the model
    compiled alone (the tip to 1e-12 of its largest value; measured generalized-alpha 1.9e-13 at the Newton's tol 1e-11,
    central differences 3.6e-15), every point successful and sliding. The memory of a point is its observations: the
    results take 64 times the tip, the peak, the sliding pairs and the status; the compiled batch returns 16 times them,
    and an instant more adds to its temporary memory less than 3 times what is saved at an instant (the observations,
    the energies, the counts: measured 208 bytes per point, about twice the 96 saved, in both schemes) and less than a
    fifth of its u, v and a (1584 bytes here; they grow with the model, the observations do not)."""
    traces = []
    model = model_of(cantilever, scheme, traces=traces)
    design = dj.doe.lhs(SPACE, 64, key=0)
    folder = tmp_path / "study"
    real, calls = evaluate._call, []

    def interrupted(batched, batch):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(batched, batch)

    monkeypatch.setattr(evaluate, "_call", interrupted)
    with pytest.raises(KeyboardInterrupt):
        dj.doe.run(model, design, outputs=OUTPUTS, batch_size=16, store=folder)
    assert len(traces) == 2                                   # eval_shape, then one compilation for every batch
    partial_results = dj.doe.load(folder)
    assert int(partial_results.done.sum()) == 32
    np.testing.assert_array_equal(partial_results["status"][~partial_results.done], -1)     # no success
    monkeypatch.setattr(evaluate, "_call", real)
    results = dj.doe.run(model, design, outputs=OUTPUTS, batch_size=16, store=folder)
    assert results.complete and len(traces) == 4

    one = jax.jit(model)
    loop = [jax.device_get(one(point(design.samples, i))) for i in range(64)]
    tip = np.stack([o["tip"] for o in loop])
    gap = np.abs(np.asarray(results["tip"]) - tip).max() / np.abs(tip).max()
    print(f"{scheme}: the batches against the loop {gap:.1e}")
    assert gap < 1e-12
    assert all(bool(o["status"] == dfx.RESULTS.successful) for o in loop)
    np.testing.assert_array_equal(results["status"], 0)
    np.testing.assert_array_equal(results["sliding"], [o["sliding"].max() for o in loop])
    assert np.all(np.asarray(results["sliding"]) > 0)

    n_t = PATHS[scheme][1]
    observations = n_t * 2 * 8 + 8 + 8 + 4                   # tip [n_t, 1, 2], peak, sliding, status (int32)
    assert results.info["bytes"] == 64 * observations and results.nbytes == 64 * observations
    batch = {name: jnp.asarray(values[:16]) for name, values in design.samples.items()}

    def memory(n):
        kept = model_of(cantilever, scheme, n_t=n)
        program = jax.jit(jax.vmap(lambda s: {k: kept(s)[k] for k in ("tip", "status")})).lower(batch).compile()
        return program.memory_analysis()
    few, many = memory(n_t), memory(4 * n_t)
    assert abs(few.output_size_in_bytes - 16 * (n_t * 2 * 8 + 4)) <= 64
    energies = 7                                 # kinetic, strain, contact, external, damping, friction, numerical
    saved = 2 * 8 + 8 + energies * 8 + 2 * 8               # per instant: the observations, the energies, the counts
    added = (many.temp_size_in_bytes - few.temp_size_in_bytes) / (16 * 3 * n_t)
    fields = 3 * cantilever.dofmap.n_dofs * 8                # u, v and a of an instant
    print(f"{scheme}: an instant more adds {added:.0f} bytes of temporary memory per point; it saves {saved}, its "
          f"u, v and a would take {fields}")
    assert added < 3 * saved and added < fields / 5


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.slow
def test_the_gradients_of_a_design_in_time_and_a_failed_point(cantilever, scheme):
    """``doe.run(gradients=True)`` (``jax.jacfwd``, ``derivatives="forward"``) on the 64 points, one of them pushed by
    NaN: that point fails alone (its status ``nonfinite``, its outputs and their derivatives NaN), the run goes on, the
    other points equal their runs alone (1e-12) and their derivatives in E, beta, mu and F equal central differences of
    the model (generalized-alpha 1e-5, measured 3.2e-8 to 4.2e-6, beta the largest: the Newton's tolerance over the
    step; central differences 1e-7, measured 1.0e-9 to 2.7e-8, where E +- h keep the number of stable steps of E). The
    status, an integer, has no derivatives."""
    model = model_of(cantilever, scheme)
    samples = {name: np.array(values) for name, values in dj.doe.lhs(SPACE, 64, key=0).samples.items()}
    samples["F"][FAILED] = np.nan
    results = dj.doe.run(model, samples, outputs=OUTPUTS, gradients=True, batch_size=16)
    assert list(results.gradients) == ["tip", "peak", "sliding"]               # not the status
    status = np.asarray(results["status"])
    assert status[FAILED] == NONFINITE and np.all(np.delete(status, FAILED) == 0)
    assert np.isnan(results["tip"][FAILED][1:]).all() and np.isnan(results["peak"][FAILED])
    for name in SPACE:
        assert np.isnan(results.gradients["tip"][name][FAILED][1:]).all()
        assert np.all(np.isfinite(np.delete(results.gradients["tip"][name], FAILED, axis=0)))

    one = jax.jit(model)
    tolerance = 1e-5 if scheme == "generalized-alpha" else 1e-7
    compared, worst = 0, {}
    for i in (0, 1, 2, 3, FAILED + 1):
        x = point(samples, i)
        alone = one(x)
        np.testing.assert_allclose(results["tip"][i], alone["tip"], rtol=0, atol=1e-12 * np.abs(alone["tip"]).max())
        for name, relative in (("E", 1e-6), ("beta", 1e-5), ("mu", 1e-6), ("F", 1e-6)):
            h = relative * abs(x[name])
            plus, minus = one({**x, name: x[name] + h}), one({**x, name: x[name] - h})
            if not (np.array_equal(plus["steps"], alone["steps"]) and np.array_equal(minus["steps"], alone["steps"])):
                continue                          # E +- h changed the number of stable steps: not differentiable
            difference = (np.asarray(plus["tip"]) - np.asarray(minus["tip"])) / (2 * h)
            derivative = np.asarray(results.gradients["tip"][name][i])
            error = np.abs(difference - derivative).max() / np.abs(derivative).max()
            worst[name] = max(worst.get(name, 0.0), error)
            compared += 1
            assert error < tolerance, (i, name, error)
    print(f"{scheme}: doe.run's derivatives against central differences {worst}")
    assert compared >= 18


@pytest.mark.slow
def test_a_design_in_explicit_with_a_floor_of_steps(cantilever):
    """``substeps=k`` (task P6), k the steps per interval of the stiffest corner of the space (E 230 GPa, beta 2e-7
    s: the smallest stable step; k = 86), given to every point of the design in central differences: 64 points by
    batches of 16 equal to the loop of the model compiled alone (the tip to 1e-12 of its largest value; measured
    1.7e-15), every point k steps per interval (by default 60 to 83, each its own) and successful."""
    duration, n = PATHS["central-difference"]
    t = jnp.linspace(0.0, duration, n)
    corner = {"steel.E": SPACE["E"][1], "damping.stiffness": SPACE["beta"][1]}
    k = int(dj.analysis.transient_analysis(cantilever, corner, {"time": t[:2]},
                                           settings=settings_of("central-difference")).steps[1])
    model = model_of(cantilever, "central-difference", substeps=k)
    design = dj.doe.lhs(SPACE, 64, key=0)
    results = dj.doe.run(model, design, outputs={**OUTPUTS, "steps": "steps"}, batch_size=16)
    one = jax.jit(model)
    loop = [jax.device_get(one(point(design.samples, i))) for i in range(64)]
    tip = np.stack([o["tip"] for o in loop])
    gap = np.abs(np.asarray(results["tip"]) - tip).max() / np.abs(tip).max()
    print(f"the floor of {k} steps: the batches against the loop {gap:.1e}")
    assert gap < 1e-12
    np.testing.assert_array_equal(np.asarray(results["steps"])[:, 1:], k)
    np.testing.assert_array_equal(np.stack([o["steps"] for o in loop])[:, 1:], k)
    np.testing.assert_array_equal(results["status"], 0)


# -------------------------------------------------------------------------------------------- the windows
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.slow
def test_sixteen_windows_under_vmap_and_a_nan_window(cantilever, scheme):
    """16 windows of 5 instants, each its path in time relative to its start and its start a state of a run of the
    whole path, under ``jax.vmap(transient_analysis, in_axes=(None, None, 0, 0))``: each equal to that run there
    (1e-12 of the displacements; measured generalized-alpha 9.4e-14, central differences 7.6e-16, the cantilever
    sticking and sliding); 16 other windows (another push, another run) compile nothing again, one of them started with
    a NaN velocity: that window stops at once with ``nonfinite`` (``throw=False``), its fields NaN, the others equal
    to their run."""
    settings = settings_of(scheme)
    run = jax.vmap(partial(dj.analysis.transient_analysis, settings=settings), in_axes=(None, None, 0, 0))
    t = jnp.asarray(np.arange(81) * 2.5e-5)
    k = np.arange(16) * 5
    at = k[:, None] + np.arange(6)
    sizes = []
    for F in (2000.0, 1500.0):
        path = {"time": t, **push(t, F, 1e-3)}
        whole = dj.analysis.transient_analysis(cantilever, None, path, settings=settings)
        assert whole.status == dfx.RESULTS.successful
        assert {0, 1, 2} <= set(np.unique(np.asarray(whole.contact.status)).tolist())
        windows = {key: value[at] for key, value in path.items()}
        windows["time"] = windows["time"] - windows["time"][:, :1]
        starts = jax.tree.map(lambda a: a[k], whole.state)
        if F == 1500.0:
            starts = starts._replace(velocity=starts.velocity.at[7].set(jnp.nan))
        out = run(cantilever, None, windows, starts)
        sizes.append(transient_module._transient._cached._cache_size())
        ok = np.ones(16, dtype=bool) if F == 2000.0 else np.arange(16) != 7
        u, reference = np.asarray(out.displacement), np.asarray(whole.displacement)[at]
        gap = np.abs(u[ok] - reference[ok]).max() / np.abs(reference).max()
        print(f"{scheme}, push {F:g}: the windows against the whole run {gap:.1e}")
        assert gap < 1e-12
        assert np.all(np.asarray(out.status == dfx.RESULTS.successful) == ok)
        if F == 1500.0:
            assert bool(np.asarray(out.status == dfx.RESULTS.nonfinite)[7]) and np.isnan(u[7, 1:]).all()
    assert sizes[1] == sizes[0]


# ---------------------------------------------------------------------- the gradients through contact and friction
def oracle_block():
    """The block of the oracle in the library (`tc.block`, the ground y = 0, the penalty and the friction of the
    oracle, the damping C = `tc.BETA` K), its lumped masses per node and the start of its throw (lifted by 1 mm,
    thrown at (300, -150) mm/s) as data."""
    setup = dj.model.Setup(rectangle(20, 10, tc.L, tc.H))
    setup.material("polymer", E=tc.E, nu=tc.NU, rho=tc.RHO)
    setup.elements("block", formulation="plane_strain")
    setup.gravity("weight", x=0.0, y=-tc.G)
    setup.damping(stiffness=tc.BETA)
    setup.rigid("ground", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="ground", penalty=tc.PENALTY, friction=0.3)
    structure = setup.build()
    masses = np.asarray(structure.mass(lumped=True).diagonal())[0::2]
    u0, v0 = tc.thrown(tc.block())
    return structure, masses, {"displacement": u0.reshape(-1, 2), "velocity": v0.reshape(-1, 2)}


class Learned(eqx.Module):
    """A learned force (prototype G0): an MLP 4 -> 16 -> 16 -> 2 (tanh) shared by the nodes, from the displacement
    (mm) and the velocity (in units of 300 mm/s) of each node to a force of 5 % of the weight of a node per unit of
    its output."""

    mlp: eqx.nn.MLP
    scale: float = eqx.field(static=True)

    def __call__(self, t, u, v):
        return self.scale * jax.vmap(self.mlp)(jnp.concatenate([u, v / 300.0], axis=1))


def network(masses, key=0):
    return Learned(eqx.nn.MLP(4, 2, 16, 2, activation=jnp.tanh, key=jax.random.PRNGKey(key)),
                   0.05 * float(masses.mean()) * tc.G)


def centre_of(masses):
    """The observation of the centre of mass of the block, [2]."""
    weights = jnp.asarray(masses / masses.sum())
    return lambda r: weights @ r.displacement


def loss_of(structure, masses, settings, t, start, every=1):
    """The loss of G0 as a function of theta = {"E", "mu", "net"}: the mean squared gap of the centre of mass to the
    run at mu = 0.25 without correction, at the instants ``every``, ``2 every``... of ``t``; and that target."""
    observe = {"c": centre_of(masses)}
    target = dj.analysis.transient_analysis(structure, {"touch.friction": 0.25}, {"time": t}, start,
                                            settings=settings, observe=observe).observed["c"][every::every]

    def loss(theta):
        run = dj.analysis.transient_analysis(structure, {"polymer.E": theta["E"], "touch.friction": theta["mu"]},
                                             {"time": t}, start, settings=settings, correction=theta["net"],
                                             observe=observe)
        return jnp.mean((run.observed["c"][every::every] - target) ** 2)
    return loss, target


#: The parameters of the finite differences: the leaf, how to set it, the relative step (the best of 1e-2 to 1e-8 in
#: the scans of step G: the first layer's weight [3, 1] and the last layer's [0, 3] of the MLP).
LEAVES = {"E": (lambda q: q["E"], lambda q, x: {**q, "E": jnp.asarray(x)}),          # traced: compiled once
          "mu": (lambda q: q["mu"], lambda q, x: {**q, "mu": jnp.asarray(x)}),
          "first": (lambda q: q["net"].mlp.layers[0].weight[3, 1],
                    lambda q, x: {**q, "net": eqx.tree_at(lambda m: m.mlp.layers[0].weight, q["net"],
                                                          q["net"].mlp.layers[0].weight.at[3, 1].set(x))}),
          "last": (lambda q: q["net"].mlp.layers[-1].weight[0, 3],
                   lambda q, x: {**q, "net": eqx.tree_at(lambda m: m.mlp.layers[-1].weight, q["net"],
                                                         q["net"].mlp.layers[-1].weight.at[0, 3].set(x))})}


def against_differences(loss, theta, grads, steps, tolerances):
    """The gradient of each leaf against central differences of ``loss`` at its relative step; returns the errors."""
    errors = {}
    for name, (get, put) in LEAVES.items():
        x = float(get(theta))
        h = steps[name] * abs(x)
        difference = (float(loss(put(theta, x + h))) - float(loss(put(theta, x - h)))) / (2 * h)
        errors[name] = abs(float(get(grads)) - difference) / abs(difference)
    print("gradients against central differences:", {k: f"{v:.1e}" for k, v in errors.items()})
    for name, error in errors.items():
        assert error < tolerances[name], (name, error)
    return errors


@pytest.mark.slow
def test_the_gradients_through_impacts_and_friction_in_explicit():
    """The block of the oracle thrown, 1e4 steps of central differences (7.4 ms: the flight, the landing at 5.63 ms,
    the first impact and the bounce, with friction), the loss of G0 at 10 instants, its gradient by
    ``eqx.filter_grad`` (``derivatives="reverse"``, the default checkpoints) in E, mu and the weights of an equinox MLP:
    against central differences of the analysis at the tolerances of step 0 (E 9e-5, mu 5e-9, the MLP 2e-6: here 1e-4,
    1e-8, 1e-5; measured 4.4e-6, 1.7e-10, 1.4e-9 and 1.5e-10), and against the gradient of the oracle's central
    differences (its ``lax.scan``, ``jax.grad``) at the step of the library: mu and the whole MLP to 1e-7 (measured
    2.0e-9 and 3.3e-9), E to 1e-4 (1.5e-5: |E dL/dE| / L is 4e-3, a sum of terms that cancel). The oracle's gradient
    keeps the residuals of every step (2.6 GB); 120 s."""
    structure, masses, start = oracle_block()
    settings = dj.analysis.transient_settings(scheme="central-difference")
    stable = float(_explicit._stable_step(structure, structure._params(None, "test"), lumped=True))
    interval = 999.5 * stable                                  # 1000 steps of the library between two instants
    t = jnp.asarray(np.arange(11) * interval)
    loss, target = loss_of(structure, masses, settings, t, start)
    theta = {"E": jnp.asarray(tc.E), "mu": jnp.asarray(0.3), "net": network(masses)}
    value, grads = eqx.filter_jit(eqx.filter_value_and_grad(loss))(theta)
    assert float(value) > 0.0
    against_differences(eqx.filter_jit(loss), theta, grads, {"E": 1e-5, "mu": 1e-5, "first": 1e-3, "last": 1e-2},
                        {"E": 1e-4, "mu": 1e-8, "first": 1e-5, "last": 1e-5})

    blk = tc.block()
    gravity = blk.structure.load()
    u0, v0 = tc.thrown(blk)

    def flat(net, t, u, v):
        return net(t, u.reshape(-1, 2), v.reshape(-1, 2)).reshape(-1)

    def oracle(theta):
        K, m = tc.matrices(blk, {"polymer.E": theta["E"]})
        k = tc.stiffness(blk, young=theta["E"])
        correction = Partial(flat, theta["net"])
        s0 = tc.start(blk, K, m, k, u0, v0, gravity, theta["mu"], tc.BETA, correction=correction)
        states, _ = tc.central_difference(blk, K, m, k, s0, gravity, theta["mu"], tc.BETA, interval / 1000,
                                          n_out=10, every=1000, correction=correction)
        c = jnp.stack([states.u[:, 0::2] @ m[0::2], states.u[:, 1::2] @ m[1::2]], axis=1) / jnp.sum(m[0::2])
        return jnp.mean((c - target) ** 2)

    reference_value, reference = eqx.filter_jit(eqx.filter_value_and_grad(oracle))(theta)
    np.testing.assert_allclose(float(value), float(reference_value), rtol=1e-8)
    mlp, oracle_mlp = (jax.tree.leaves(eqx.filter(g["net"], eqx.is_inexact_array)) for g in (grads, reference))
    gaps = {"E": abs(float(grads["E"] - reference["E"])) / abs(float(reference["E"])),
            "mu": abs(float(grads["mu"] - reference["mu"])) / abs(float(reference["mu"])),
            "MLP": max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(mlp, oracle_mlp))
            / max(float(jnp.max(jnp.abs(b))) for b in oracle_mlp)}
    print("gradients against the oracle's:", {k: f"{v:.1e}" for k, v in gaps.items()})
    assert gaps["E"] < 1e-4 and gaps["mu"] < 1e-7 and gaps["MLP"] < 1e-7


@pytest.mark.slow
def test_the_gradients_through_impacts_and_friction_in_implicit():
    """The block of the oracle thrown, by generalized-alpha (2e-5 s, 27 times the explicit step), from its state at
    5.5 ms (just before the landing) over 100 steps (2 ms: the first impact, with friction), the loss of G0 at 10
    instants: its gradient in E, mu and the weights of an equinox MLP against central differences of the analysis at
    the tolerances of step 0 (E 9e-6, mu 1e-8, the MLP 2e-5: here 1e-5, 1e-8, 5e-5; measured 3.1e-6, 5.8e-9, 2.3e-6
    and 5.1e-8, the Newton at 1e-10 bounding the differences); 51 s."""
    structure, masses, start = oracle_block()
    settings = dj.analysis.transient_settings()
    before = dj.analysis.transient_analysis(structure, None, {"time": jnp.asarray(np.arange(276) * 2e-5)}, start,
                                            settings=settings, observe={"c": centre_of(masses)})
    assert before.status == dfx.RESULTS.successful
    t = jnp.asarray(np.arange(101) * 2e-5)
    loss, _ = loss_of(structure, masses, settings, t, before.state, every=10)
    theta = {"E": jnp.asarray(tc.E), "mu": jnp.asarray(0.3), "net": network(masses)}
    value, grads = eqx.filter_jit(eqx.filter_value_and_grad(loss))(theta)
    assert float(value) > 0.0
    against_differences(eqx.filter_jit(loss), theta, grads, {"E": 1e-4, "mu": 1e-4, "first": 1e-2, "last": 1e-2},
                        {"E": 1e-5, "mu": 1e-8, "first": 5e-5, "last": 5e-5})


# ----------------------------------------------------------------------------------------------- the memory
@pytest.mark.slow
def test_the_memory_of_the_gradient_is_bounded_by_the_checkpoints():
    """The gradient of the loss of G0 on the thrown block, compiled (XLA's memory analysis, nothing run): in central
    differences, whose number of steps is not known before the solve, the default checkpoints (447) take the same
    temporary memory over 1e3 and 1e4 steps (measured 11.7 MiB: bounded whatever the window), 10 of them less (1.3
    MiB), and less than a tenth of the states of the 1e4 steps (183 MiB); in generalized-alpha over 1e4 steps,
    floor(sqrt(2 n)) = 141 by default (28.6 MiB) and 10 (4.3 MiB). The analysis alone takes 0.4 and 1.3 MiB."""
    structure, masses, start = oracle_block()
    theta = {"E": jnp.asarray(tc.E), "mu": jnp.asarray(0.3), "net": network(masses)}
    stable = float(_explicit._stable_step(structure, structure._params(None, "test"), lumped=True))
    observe = {"c": centre_of(masses)}

    def temporary(settings, t):
        def loss(theta):
            run = dj.analysis.transient_analysis(structure, {"polymer.E": theta["E"], "touch.friction": theta["mu"]},
                                                 {"time": t}, start, settings=settings, correction=theta["net"],
                                                 observe=observe)
            return jnp.sum(run.observed["c"] ** 2)
        compiled = eqx.filter_jit(eqx.filter_grad(loss)).lower(theta).compile()
        return compiled.compiled.memory_analysis().temp_size_in_bytes

    explicit = partial(dj.analysis.transient_settings, scheme="central-difference")
    short, long = (jnp.asarray(np.arange(11) * (n - 0.5) * stable) for n in (100, 1000))
    one, ten = temporary(explicit(), short), temporary(explicit(), long)
    fewer = temporary(explicit(checkpoints=10), long)
    end = dj.analysis.transient_analysis(structure, None, {"time": short}, start, settings=explicit(),
                                         observe=observe).state
    states = 1e4 * sum(leaf.nbytes for leaf in jax.tree.leaves(end))
    print(f"central differences: {one / 2**20:.1f} MiB over 1e3 steps, {ten / 2**20:.1f} over 1e4, "
          f"{fewer / 2**20:.1f} with 10 checkpoints; the states of 1e4 steps {states / 2**20:.0f} MiB")
    assert ten == one and fewer < ten / 4 and ten < states / 10
    implicit = jnp.asarray(np.arange(101) * 2e-4)                       # 1e4 steps of 2e-5 s
    default = temporary(dj.analysis.transient_settings(substeps=100), implicit)
    some = temporary(dj.analysis.transient_settings(substeps=100, checkpoints=10), implicit)
    print(f"generalized-alpha over 1e4 steps: {default / 2**20:.1f} MiB, {some / 2**20:.1f} with 10 checkpoints")
    assert some < default / 4


# ---------------------------------------------------------------------------------------------- the training
@pytest.mark.slow
def test_a_short_training_finds_a_missing_force():
    """A hybrid twin: the measured motion of a cantilever (10 x 2 quad4, pushed at its tip) holds an elastic
    foundation, -k u_y at every node, that its model lacks; an equinox MLP of the nodal u and v (its last layer at
    zero: no force at the start) is the correction of the model, trained by optax (Adam, 3e-2) on 16 windows of 20
    steps started from the measured states, under ``jax.vmap``: 60 steps divide the loss by more than 100 (measured
    800 to 2341 from 60 to 200 steps), and the learned force follows the missing one (within 15 % of its largest
    value at the measured displacements)."""
    optax = pytest.importorskip("optax")
    mesh = rectangle(10, 2, 100.0, 10.0)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.elements("beam", formulation="plane_stress", thickness=10.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.force("push", nodes="x1", y=0.0, total=True)
    structure = setup.build()
    stiffness = 5.0                                                     # N/mm per node

    def foundation(k, t, u, v):
        return jnp.stack([jnp.zeros_like(u[:, 1]), -k * u[:, 1]], axis=1)

    dt, n, length, count = 5e-6, 400, 20, 16
    t = jnp.asarray(np.arange(n + 1) * dt)
    path = {"time": t, "push.y": -1000.0 * jnp.sin(2.0 * np.pi * t / 8e-4)}
    measured = dj.analysis.transient_analysis(structure, None, path, correction=Partial(foundation, stiffness))
    scale = float(jnp.abs(measured.displacement[..., 1]).max())
    first = np.arange(count) * ((n - length) // (count - 1))
    at = first[:, None] + np.arange(length + 1)
    starts = jax.tree.map(lambda a: a[first], measured.state)
    windows = {"time": jnp.tile(jnp.asarray(np.arange(length + 1) * dt), (count, 1)), "push.y": path["push.y"][at]}
    target = measured.displacement[at][..., 1] / scale

    class Force(eqx.Module):
        mlp: eqx.nn.MLP

        def __call__(self, t, u, v):
            inputs = jnp.concatenate([u / scale, v / (scale * 2.0 * np.pi / 8e-4)], axis=1)
            return 1e3 / mesh.n_nodes * jax.vmap(self.mlp)(inputs)

    net = Force(eqx.nn.MLP(4, 2, 16, 2, activation=jnp.tanh, key=jax.random.PRNGKey(0)))
    for leaf in (lambda m: m.mlp.layers[-1].weight, lambda m: m.mlp.layers[-1].bias):
        net = eqx.tree_at(leaf, net, jnp.zeros_like(leaf(net)))
    params, static = eqx.partition(net, eqx.is_inexact_array)
    observe = {"u": lambda r: r.displacement[:, 1]}

    def window(path, start, net):
        return dj.analysis.transient_analysis(structure, None, path, start, correction=net, observe=observe)

    run = jax.vmap(window, in_axes=(0, 0, None))

    def loss(params):
        windows_run = run(windows, starts, eqx.combine(params, static))
        return jnp.mean((windows_run.observed["u"] / scale - target) ** 2)

    optimizer = optax.adam(3e-2)
    state = optimizer.init(params)

    @eqx.filter_jit
    def step(params, state):
        value, grads = jax.value_and_grad(loss)(params)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, value

    start = time.perf_counter()
    values = []
    for _ in range(60):
        params, state, value = step(params, state)
        values.append(float(value))
    final = float(loss(params))
    print(f"training: the loss {values[0]:.2e} -> {final:.2e}, divided by {values[0] / final:.0f} in 60 steps, "
          f"{time.perf_counter() - start:.1f} s")
    assert values[0] / final > 100.0
    learned = eqx.combine(params, static)
    u = jnp.stack([jnp.zeros(5), jnp.linspace(-1.0, 1.0, 5) * scale], axis=1)
    force = learned(0.0, u, jnp.zeros((5, 2)))[:, 1]
    np.testing.assert_allclose(force, -stiffness * u[:, 1], rtol=0, atol=0.15 * stiffness * scale)


# ------------------------------------------------------------------------------ a mixed batch in large sliding
def block_on_a_base(method="penalty", sliding="large"):
    """A block 1 x 0.5 (8 x 2 quad4, "upper") on a base 2 x 0.2 from x = 0 (20 x 2 quad4, "lower": master facets of
    0.1), plane strain, E 1000, nu 0.3, rho 1e-3; the base held at its bottom
    ("base"), the top of the block driven by "press" (x, y); the contact "touch" of the bottom of the block on the top
    of the base in ``sliding`` (large by default), friction 0.3, of ``method``. Its slave node at x = 0.125 lies within
    the size of the facet [0, 0.1] from its edge x = 0.1: a state whose candidates are all that facet strands it
    there."""
    setup = dj.model.Setup(stack(rectangle(20, 2, 2.0, 0.2, origin=(0.0, -0.2)), rectangle(8, 2, 1.0, 0.5)))
    setup.material("polymer", E=1000.0, nu=0.3, rho=1e-3)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=0.0)
    setup.contact("touch", slave="upper_y0", master="lower_y1", friction=0.3, sliding=sliding, method=method)
    return setup.build()


def pressed_and_dragged(press, drag):
    """The path of `block_on_a_base`: its top pressed by ``press`` (half of it at t = 1, all at 2), then dragged
    along x by ``drag`` at t = 3."""
    return {"time": jnp.arange(4.0), "press.x": drag * jnp.array([0.0, 0.0, 0.0, 1.0]),
            "press.y": press * jnp.array([0.0, 0.5, 1.0, 1.0])}


@pytest.mark.slow
@pytest.mark.parametrize("method", ["penalty", "augmented"])
def test_a_mixed_batch_in_large_sliding_gives_a_status_per_case(method):
    """Two cases of `block_on_a_base` by ``jax.vmap``, generalized-alpha, ``throw=False``: the first pressed by NaN
    (it fails at its first step, ``nonfinite``), the second pressed down by 1e-3 (press -1e-3), then dragged by 0.02
    (a fifth of a facet). The steps of the failed case solve the rest on a zeroed state, every candidate the facet 0:
    the checks of the edges of large sliding look at the cases alone (`_StructureSystem._check`; with ``"augmented"``
    that of the updates of the multipliers, `static._live_check`), where they raised `_STRANDED` for the batch before
    (task T09.6: penalty and augmented). Two statuses, ``ok`` [False, True],
    the fields of the failed case NaN from its first step. Every array of the result of the other case equal to the
    bit (a tolerance of 0, measured 0) to that case in a batch of the same program whose two cases succeed (both
    pressed by -1e-3): the failed case changes nothing in the other; and, as that batch, equal to its run alone to the
    round-off of ``jax.vmap`` (trap ``vmap-pas-bit-a-bit``): the displacements, velocities, accelerations and contact
    forces to 1e-10 of their largest values, measured under ``jax.vmap`` and ``jax.jit(jax.vmap)`` 4.8e-12 and 1.2e-12
    (penalty), 7.1e-12 and 4.7e-12 (augmented); 1 to 4 min on a loaded CPU (three compilations)."""
    structure = block_on_a_base(method)
    settings = dj.analysis.transient_settings(throw=False)

    def run(press):
        return dj.analysis.transient_analysis(structure, None, pressed_and_dragged(press, 0.02), settings=settings)

    alone = run(jnp.asarray(-1e-3))
    assert bool(alone.ok) and np.any(np.asarray(alone.contact.status[-1]) == dj.model.SLIDING)
    for batched in (jax.vmap(run), jax.jit(jax.vmap(run))):           # one program each for both batches
        mixed, sound = batched(jnp.array([jnp.nan, -1e-3])), batched(jnp.array([-1e-3, -1e-3]))
        np.testing.assert_array_equal(np.asarray(mixed.ok), [False, True])
        assert bool(np.asarray(mixed.status == dfx.RESULTS.nonfinite)[0]) and bool(np.all(np.asarray(sound.ok)))
        assert np.isnan(np.asarray(mixed.displacement[0, 1:])).all()
        gap = lane_gap(mixed, sound, alone)
        print(f"{method}: the case of the mixed batch against its run alone {gap:.1e}")
        assert gap < 1e-10


@pytest.mark.slow
@pytest.mark.parametrize("method", ["penalty", "augmented"])
def test_a_slave_stranded_in_a_time_step_raises(method):
    """`block_on_a_base` (``method``) pressed down by 1e-3 (press -1e-3), then dragged by three facets
    (0.3) in one step of generalized-alpha: its slaves slide beyond the facets that the search found around them at
    the start of the step, and the analysis raises `_STRANDED` (``throw=True``) alone, with the penalty in small
    strains also in a batch by ``jax.vmap`` beside a case dragged by 0.02; and with ``throw=False`` in a batch beside
    a case pressed by NaN (dragged by 0.02: it fails at its first step, its lane a rest whose checks are masked): the
    masks of the cases (tasks T09.6, T09.7) hide no real strand. With ``"augmented"`` the check inside the updates of
    the multipliers raises that of the time step (more substeps), not that of the statics (more increments: task
    T09.7). 198 s and 274 s on a loaded CPU (the penalty, ``"augmented"``)."""
    structure = block_on_a_base(method)

    def run(press, drag, throw=True):
        settings = dj.analysis.transient_settings(throw=throw)
        return dj.analysis.transient_analysis(structure, None, pressed_and_dragged(press, drag), settings=settings)

    runs = [lambda: run(-1e-3, 0.3),
            lambda: jax.vmap(partial(run, throw=False))(jnp.array([jnp.nan, -1e-3]), jnp.array([0.02, 0.3]))]
    if method == "penalty":
        runs.append(lambda: jax.vmap(partial(run, -1e-3))(jnp.array([0.3, 0.02])))
    for made in runs:
        with pytest.raises(Exception, match=re.escape("take more substeps (transient_settings(substeps=...))")):
            jax.block_until_ready(made().displacement)


# ------------------------------------------------------------------------------- the gradient of a mixed batch
def pressed_late(early, late, drag):
    """The path of `pressed_and_dragged` whose press is ``early`` up to t = 1 and ``late`` from t = 2: a case whose
    ``late`` press is NaN fails at its second step, after a sound one."""
    return {"time": jnp.arange(4.0), "press.x": drag * jnp.array([0.0, 0.0, 0.0, 1.0]),
            "press.y": jnp.stack([0.0 * early, 0.5 * early, late, late])}


#: The presses (early, late) of the three cases of a mixed batch: the first fails at its first step (NaN from t = 0),
#: the second at its second step (NaN from t = 2, after a sound step), the third is sound; and those of a sound batch.
MIXED = (jnp.array([jnp.nan, -1e-3, -1e-3]), jnp.array([jnp.nan, jnp.nan, -1e-3]))
SOUND = (jnp.full(3, -1e-3), jnp.full(3, -1e-3))


def last_of(displacement, force):
    """The loss of a case of its ``displacement`` and contact ``force`` [n_t, n_nodes, 2]: the squares of the last
    displacements and the sum of the last contact forces."""
    return jnp.sum(displacement[-1] ** 2) + jnp.sum(force[-1])


def gradients_of_the_batch(structure, derivatives, jitted=True):
    """The derivatives (by ``jax.grad`` with ``derivatives="reverse"``, under ``jax.jit`` or not, or by ``jax.jacfwd``
    with ``"forward"``) in the presses (early, late) of every case of `MIXED` and of `SOUND` (one program for both) of
    the loss of the third case alone (`last_of`), ``throw=False``; and those of that case run alone."""
    settings = dj.analysis.transient_settings(throw=False, derivatives=derivatives)

    def run(early, late):
        return dj.analysis.transient_analysis(structure, None, pressed_late(early, late, 0.02), settings=settings)

    def batch(early, late):
        r = jax.vmap(run)(early, late)
        return last_of(r.displacement[2], r.contact.force[2])

    def alone(early, late):
        r = run(early, late)
        return last_of(r.displacement, r.contact.force)

    d = partial(jax.grad if derivatives == "reverse" else jax.jacfwd, argnums=(0, 1))
    of_the_batch = jax.jit(d(batch)) if jitted else d(batch)
    mixed, sound = (np.stack([np.asarray(g) for g in of_the_batch(*presses)]) for presses in (MIXED, SOUND))
    jax.clear_caches()          # the programs of the batch freed before that of the run alone (trap xla-projections)
    of_alone = jax.jit(d(alone))
    return mixed, sound, np.asarray(of_alone(-1e-3, -1e-3)), of_alone


@pytest.mark.slow
@pytest.mark.parametrize("sliding, method", [("small", "penalty"), ("small", "augmented"), ("large", "penalty")])
def test_the_gradient_of_a_mixed_batch_is_that_of_its_sound_case(sliding, method):
    """The derivatives of `gradients_of_the_batch` on `block_on_a_base` (``sliding``, ``method``),
    ``jax.jit(jax.grad)``: in a batch by ``jax.vmap`` whose first case fails at its first step and second at its
    second one (``throw=False``), the adjoint of a step raised for the whole batch before (task T09.7: "Woodbury's
    exact solve ... not finite", the derivative of a function of the NaN state of the failed cases, the energy balance
    of their steps and their saves, times its zero cotangent). Now the derivatives of the sound case in its two presses
    are finite, equal to the bit (a tolerance of 0, measured 0) to those of that case in a batch of the same program
    whose cases all succeed, and equal to those of its run alone to the round-off of ``jax.vmap`` (trap
    ``vmap-pas-bit-a-bit``): 1e-10 of their largest, measured 5.7e-14 (small sliding, penalty), 2.1e-13
    (``"augmented"``), 1.4e-13 (large sliding); those of the failed cases are NaN or zero.
    With the penalty in small sliding, also ``jax.grad`` without ``jax.jit`` (to its run alone 2.0e-14, to
    ``jax.jit(jax.grad)`` 4.7e-14: not to the bit, trap ``jit-pas-bit-a-bit``), ``jax.jacfwd`` with
    ``derivatives="forward"`` (unchanged: the sound case to the bit of the sound batch, to its run alone 4.9e-13 and
    to the reverse mode 5.7e-13, tolerance 1e-10), and the gradient of each failed case alone (without ``jax.vmap``),
    NaN or zero where it raised too. 74 s (small sliding, three modes), 72 s (``"augmented"``), 515 s (large
    sliding) on a loaded CPU."""
    structure = block_on_a_base(method, sliding)
    modes = [("reverse", True)]
    if (sliding, method) == ("small", "penalty"):
        modes += [("reverse", False), ("forward", True)]
    found, of_alone = {}, None
    for derivatives, jitted in modes:
        mixed, sound, alone, of_this = gradients_of_the_batch(structure, derivatives, jitted)
        of_alone = of_alone or of_this                  # that of jax.jit(jax.grad), the first
        np.testing.assert_array_equal(mixed[:, 2], sound[:, 2])
        assert np.all(np.isfinite(mixed[:, 2])) and np.all(np.isnan(mixed[:, :2]) | (mixed[:, :2] == 0.0))
        gap = float(np.abs(mixed[:, 2] - alone).max() / np.abs(alone).max())
        print(f"{sliding}, {method}, {derivatives}, jit {jitted}: the sound case of the mixed batch "
              f"{mixed[:, 2]} against its run alone {alone}: {gap:.1e}")
        assert gap < 1e-10
        found[derivatives, jitted] = mixed[:, 2]
    if len(modes) > 1:
        reverse = found["reverse", True]
        for mode in (("reverse", False), ("forward", True)):
            gap = float(np.abs(found[mode] - reverse).max() / np.abs(reverse).max())
            print(f"{mode} against jax.jit(jax.grad) {gap:.1e}")
            assert gap < 1e-10
        for early, late in ((jnp.nan, jnp.nan), (-1e-3, jnp.nan)):           # the failed cases alone
            g = np.asarray(of_alone(early, late))
            assert np.all(np.isnan(g) | (g == 0.0)), g


@pytest.mark.slow
def test_the_gradient_of_a_batch_whose_newton_stopped():
    """`block_on_a_base` in small sliding with the penalty, ``max_steps=2``, ``throw=False``, by ``jax.vmap`` over
    (press, drag): the case dragged by 0.02 fails at its last step on finite values (its Newton stops at 2 steps:
    ``nonlinear_max_steps_reached``), the case pressed by -1e-3 and not dragged succeeds. ``jax.jit(jax.grad)`` of a
    loss of the sound case (`last_of`) raised before ("Woodbury's exact solve ... not finite", main e50906c); now the
    derivatives of the sound case are those of a batch of two such cases to the bit (a tolerance of 0, measured 0),
    finite, and those of the failed case zero (task T09.7). Measured: -0.0301 and -0.0012 in the press and the drag;
    51 s on a loaded CPU."""
    structure = block_on_a_base("penalty", "small")
    settings = dj.analysis.transient_settings(throw=False, max_steps=2)

    def run(press, drag):
        return dj.analysis.transient_analysis(structure, None, pressed_and_dragged(press, drag), settings=settings)

    def loss(press, drag):
        r = jax.vmap(run)(press, drag)
        return last_of(r.displacement[1], r.contact.force[1])

    mixed, sound = (jnp.full(2, -1e-3), jnp.array([0.02, 0.0])), (jnp.full(2, -1e-3), jnp.zeros(2))
    np.testing.assert_array_equal(np.asarray(jax.jit(jax.vmap(run))(*mixed).ok), [False, True])
    gradient = jax.jit(jax.grad(loss, argnums=(0, 1)))
    found, expected = (np.stack([np.asarray(g) for g in gradient(*x)]) for x in (mixed, sound))
    print(f"the sound case of a batch whose other case stopped its Newton: {found[:, 1]}")
    np.testing.assert_array_equal(found[:, 1], expected[:, 1])
    assert np.all(np.isfinite(found[:, 1])) and np.all(found[:, 1] != 0.0) and np.all(found[:, 0] == 0.0)


@pytest.mark.slow
def test_a_loss_of_each_case_that_reads_the_state_of_its_failed_step():
    """The batch of `test_the_gradient_of_a_batch_whose_newton_stopped` (``max_steps=2``, ``throw=False``): the case
    dragged by 0.02 fails at its last step, whose NaN state Diffrax saves at its end (t = 3: ``keep_step`` of
    `PathSteps`), the other succeeds. ``jax.jit(jax.vmap(jax.grad))`` of a loss of each case that reads that state: the
    squares of its displacements at every instant, and those of its last ones behind ``jnp.where(r.ok, ..., 0)``.
    Before (6d64231, the independent review of T09.7), both raised ("Woodbury's exact solve ... not finite"): the
    cotangent of a NaN displacement (2 u times 1, or times 0 behind the ``jnp.where``) reached through the saved state
    the adjoint of the sound step before it. Now the derivatives of the sound case are those of a batch of two sound
    cases to the bit (a tolerance of 0, measured 0) and those of its run alone to 1e-10 of their largest (measured
    2.0e-16); those of the failed case are, behind ``jnp.where``, zero, and of every instant, finite (-0.0376 in the
    press, 0 in the drag, which acts at t = 3 only) and those of its instants before its failure (the loss on t < 3)
    to 1e-10 (measured 0). 51 s on a loaded CPU."""
    structure = block_on_a_base("penalty", "small")
    settings = dj.analysis.transient_settings(throw=False, max_steps=2)

    def run(press, drag):
        return dj.analysis.transient_analysis(structure, None, pressed_and_dragged(press, drag), settings=settings)

    losses = {"every instant": lambda r: jnp.sum(r.displacement ** 2),
              "before the failure": lambda r: jnp.sum(r.displacement[:3] ** 2),
              "if ok": lambda r: jnp.where(r.ok, jnp.sum(r.displacement[-1] ** 2), 0.0)}

    def gradient(loss):
        return jax.grad(lambda press, drag: loss(run(press, drag)), argnums=(0, 1))

    mixed, sound = (jnp.full(2, -1e-3), jnp.array([0.02, 0.0])), (jnp.full(2, -1e-3), jnp.zeros(2))
    np.testing.assert_array_equal(np.asarray(jax.jit(jax.vmap(run))(*mixed).ok), [False, True])
    found, expected = {}, {}
    for name, loss in losses.items():
        batched = jax.jit(jax.vmap(gradient(loss)))
        found[name], expected[name] = (np.stack([np.asarray(g) for g in batched(*x)]) for x in (mixed, sound))
        np.testing.assert_array_equal(found[name][:, 1], expected[name][:, 1])
        assert np.all(np.isfinite(found[name][:, 1])) and found[name][0, 1] != 0.0, name    # the drag: 0 before t = 3
    alone = np.stack([np.asarray(g) for g in jax.jit(gradient(losses["every instant"]))(-1e-3, 0.0)])
    gap = np.max(np.abs(found["every instant"][:, 1] - alone)) / np.max(np.abs(alone))
    failed = found["every instant"][:, 0]
    before = np.max(np.abs(failed - found["before the failure"][:, 0])) / np.max(np.abs(failed))
    print(f"a loss of each case that reads the state of its failed step: the sound case against its run alone "
          f"{gap:.1e}; the failed case, every instant {failed}, against its instants before its failure {before:.1e}")
    assert gap < 1e-10 and np.all(np.isfinite(failed)) and before < 1e-10
    np.testing.assert_array_equal(found["if ok"][:, 0], 0.0)


# ---------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_a_design_of_1024_points_in_explicit_on_the_gpu(cantilever):
    """1024 points (Latin hypercube) of the design in central differences on the GPU by ``doe.run`` (batches of 1024,
    one ``jit(vmap(...))``): every point successful, its tip equal to its run on the CPU (1e-9 of the largest value;
    a few points), and the time per point and step printed. Measured on the V100S under the load of another program
    (100 %): 19.7 s, 13.6 us per point and step (1411 steps per point; XLA's deterministic scatter-adds of the GPU
    mode of the tests); in a script without them 11.0 us, and 4.6 us for 4096 points in one batch, against 76 us
    per point and step on the CPU by batches of 16 (127 us for one point alone)."""
    model = model_of(cantilever, "central-difference")
    design = dj.doe.lhs(SPACE, 1024, key=1)
    with jax.default_device(jax.devices("gpu")[0]):
        results = dj.doe.run(model, design, outputs={**OUTPUTS, "steps": lambda o: jnp.sum(o["steps"])},
                             batch_size=1024)
    np.testing.assert_array_equal(results["status"], 0)
    steps = int(np.asarray(results["steps"]).sum())
    seconds = results.info["seconds"]
    print(f"1024 points on the GPU: {seconds:.2f} s ({results.info['compile_seconds']:.1f} s to compile), "
          f"{1e6 * seconds / steps:.3f} us per point and step, {steps / 1024:.0f} steps per point")
    with jax.default_device(jax.devices("cpu")[0]):
        one = jax.jit(model)
        for i in (0, 511, 1023):
            alone = one(point(design.samples, i))
            np.testing.assert_allclose(results["tip"][i], alone["tip"], rtol=0,
                                       atol=1e-9 * np.abs(alone["tip"]).max())
