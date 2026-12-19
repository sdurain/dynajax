"""The scene of a transient analysis and its film (step V of the plan ``docs/plans/2026-11-26-time-integration.md``;
decision ``docs/decisions/2026-11-27-scene-of-a-transient.md``): the kind ``"time"`` of the schema
``dyna_jax-scene/2``, a step per instant of the path.

Without rendering: the scene of a block thrown onto a rigid ground with friction (central differences): its instants,
the data of each (Newton iterations, steps, energies), its fields equal to those of the result (displacements,
velocities, accelerations, reactions), its stresses those of `model.Structure.stress_state` at each instant, its
contact fields read from the pressures and the statuses of the pairs as the schema says (an independent reading of
``result.contact``), written and read back; the loads and the rigid ground that a path moves (the gravity turned and a
ground that rises: the total load against rho g(t) times the area, the plane of each instant in ``master["steps"]``
and drawn there); a run stopped by a failure (``throw=False``) drawn up to the failure, its status in the meta, and
every field drawn finite (a reaction, a contact force, an energy that is not); the refusals (a result with
``observe``, several cases, ``steps=``). Marked ``render``, under the probe of ``conftest.py``: the film of the
throw, one image per instant or per chosen instant, and an image of an instant; no plotter left open.
"""
import logging
import re

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.tree_util import Partial

import dyna_jax as dj
from box import rectangle
from dyna_jax.exchange import read_scene, write_scene
from dyna_jax.view._look import _look
from dyna_jax.view._staging import _View

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: The polymer of the block (MPa, t/mm^3) and the gravity (mm/s^2): the block of the prototype of 26/11.
POLYMER = {"E": 50.0, "nu": 0.3, "rho": 1.2e-9}
G = 9810.0
STATUS = ("open", "closed", "stuck", "sliding")


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def view_of(scene, **options):
    return _View(scene, _look(scene, options))


def block(nx, ny, *, friction=0.3, lift=0.0, velocity=None):
    """A polymer block of ``nx`` x ``ny`` quad4 cells (20 x 10 mm, plane strain) under the gravity "weight", damped
    (C = 2e-6 K), thrown at ``velocity`` ("throw", its node set "BLOCK"), over the rigid ground y = -``lift``
    ("ground"), the contact "touch" of its bottom face (``friction`` None: frictionless)."""
    mesh = rectangle(nx, ny, 20.0, 10.0)
    setup = dj.model.Setup(mesh.with_sets(node_sets={"BLOCK": np.arange(mesh.n_nodes)}))
    setup.material("polymer", **POLYMER)
    setup.elements("block", formulation="plane_strain")
    setup.gravity("weight", x=0.0, y=-G)
    setup.damping(stiffness=2e-6)
    if velocity is not None:
        setup.initial_velocity("throw", nodes="BLOCK", x=velocity[0], y=velocity[1])
    setup.rigid("ground", point=(0.0, -lift), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="ground", friction=friction)
    return setup.build()


@pytest.fixture(scope="module")
def throw():
    """``(structure, result)``: the block of 20 x 10 cells thrown from 0.1 mm at (300, -150) mm/s, mu 0.3, by central
    differences for 2 ms, 21 instants (it lands at 0.62 ms: flight, impact, bounce; its pairs open, or sliding at the
    instants of the impact)."""
    structure = block(20, 10, lift=0.1, velocity=(300.0, -150.0))
    t = jnp.linspace(0.0, 2e-3, 21)
    settings = dj.analysis.transient_settings(scheme="central-difference")
    return structure, dj.analysis.transient_analysis(structure, None, {"time": t}, settings=settings)


def test_the_scene_of_a_transient_result(throw, tmp_path):
    """A step per instant (kind ``"time"``, the instants of the path), the Newton iterations, the steps and the
    energies of each in its data; the displacements, velocities, accelerations and reactions of the result as they
    are; the stresses of each instant those of `Structure.stress_state` (1e-12 of the largest); the contact fields of
    each instant read from ``result.contact``: on the slave nodes its gaps, pressures, tractions and slips, the
    status open where the pressure is zero and else the status of the pair (stuck, sliding), the contact forces;
    the loads static; the title of an instant; written and read back in float64 exactly."""
    structure, result = throw
    assert bool(result.status == dfx.RESULTS.successful)
    scene = dj.view.scene(structure, result)
    n = result.time.size
    np.testing.assert_array_equal(scene.steps, np.asarray(result.time))
    steps = scene.meta["steps"]
    assert (steps["kind"], steps["label"], steps["unit"]) == ("time", "time", "") and "status" not in steps
    assert len(steps["data"]) == n
    for k, entry in enumerate(steps["data"]):
        assert entry["iterations"] == int(result.iterations[k]) == 0
        assert entry["steps"] == int(result.steps[k])
        assert entry["energy"] == {name: float(values[k]) for name, values in result.energy.items()}
    assert sorted(steps["data"][1]["energy"]) == ["contact", "damping", "external", "friction", "kinetic",
                                                  "numerical", "strain"]
    for name in ("displacement", "velocity", "acceleration", "reactions"):
        assert not scene.fields[name].static
        np.testing.assert_array_equal(scene.fields[name].values, np.asarray(getattr(result, name)))
    for k in (0, 7, n - 1):
        stress = np.asarray(structure.stress_state(result.displacement[k]).stress)
        np.testing.assert_allclose(scene.fields["stress"].values[k], stress, rtol=0,
                                   atol=1e-12 * np.abs(stress).max())
    contact = result.contact
    slaves = structure.contact_nodes
    pressure = np.asarray(contact.pressure)
    code = np.where(pressure > 0.0, np.asarray(contact.status) + 1, 0)
    fields = {name: scene.fields[name].values for name in scene.fields}
    np.testing.assert_array_equal(fields["contact_gap"][:, slaves], np.asarray(contact.gap))
    np.testing.assert_array_equal(fields["contact_pressure"][:, slaves], pressure)
    np.testing.assert_array_equal(fields["contact_status"][:, slaves], code)
    np.testing.assert_array_equal(fields["contact_traction"][:, slaves], np.asarray(contact.traction))
    np.testing.assert_array_equal(fields["contact_slip"][:, slaves], np.asarray(contact.slip))
    np.testing.assert_array_equal(fields["contact_force"], np.asarray(contact.force))
    others = np.setdiff1d(np.arange(structure.mesh.n_nodes), slaves)
    assert np.all(fields["contact_status"][:, others] == -1) and np.all(np.isnan(fields["contact_gap"][:, others]))
    assert set(np.unique(code).tolist()) == {0, 3}                    # open pairs, and sliding ones at the impact
    assert scene.fields["contact_status"].categories == STATUS
    assert scene.fields["loads"].static and "imposed" not in scene.fields
    assert view_of(scene, warp=1.0).title(7) == "time = 0.0007 (8/21)"
    back = read_scene(write_scene(scene, tmp_path / "throw.vtkhdf", precision="float64"))
    assert back.meta == scene.meta and back.steps.tolist() == scene.steps.tolist()
    for name, field in scene.fields.items():
        np.testing.assert_array_equal(back.fields[name].values, field.values)
        assert back.fields[name].categories == field.categories


def test_the_loads_and_the_rigid_ground_that_a_path_moves():
    """A block on a frictionless ground that rises (``ground.point`` on the path) under a gravity that turns
    (``weight.x``, ``weight.y`` on the path), by generalized-alpha: the loads of each instant (their sum the weight
    rho A g(t) of the instant, 1e-12) and the stresses with the values of the instant; the ground of each instant
    in ``master["steps"]`` (the declared one in the master) and drawn where the instant puts it."""
    structure = block(4, 2, friction=None)
    t = np.linspace(0.0, 2e-3, 5)
    turned = np.deg2rad(30.0) * t / t[-1]
    path = {"time": jnp.asarray(t), "weight.x": jnp.asarray(G * np.sin(turned)),
            "weight.y": jnp.asarray(-G * np.cos(turned)),
            "ground.point": jnp.asarray(np.stack([np.zeros(5), 1e-3 * t / t[-1]], axis=1))}
    result = dj.analysis.transient_analysis(structure, None, path)
    scene = dj.view.scene(structure, result)
    loads = scene.fields["loads"]
    assert not loads.static and loads.values.shape == (5, structure.mesh.n_nodes, 2)
    weight = POLYMER["rho"] * 20.0 * 10.0
    np.testing.assert_allclose(loads.values.sum(axis=1), weight * np.stack([path["weight.x"], path["weight.y"]], 1),
                               rtol=1e-12)
    ground = scene.meta["contacts"][0]["master"]
    assert ground["point"] == [0.0, 0.0] and ground["normal"] == [0.0, 1.0]
    assert [step["point"] for step in ground["steps"]] == np.asarray(path["ground.point"]).tolist()
    view = view_of(scene, warp=1.0, annotate="contacts")
    for k in (0, 4):
        line, = [item for item in view.primitives(k) if item.name == "contact 0 master"]
        np.testing.assert_allclose(np.asarray(line.points)[:, 1], 1e-3 * k / 4, rtol=0, atol=1e-15)
    values = {"weight.x": path["weight.x"][3], "weight.y": path["weight.y"][3]}
    stress = np.asarray(structure.stress_state(result.displacement[3], values).stress)
    np.testing.assert_allclose(scene.fields["stress"].values[3], stress, rtol=0, atol=1e-12 * np.abs(stress).max())


@pytest.mark.slow
def test_a_run_stopped_by_a_failure_is_drawn_up_to_it(caplog):
    """A correction that turns NaN after 1 ms stops the run (``throw=False``: its status ``nonfinite``, its fields NaN
    from the instant of the step that failed): the scene holds the instants before the failure, its status in
    ``meta["steps"]["status"]``, and a WARNING says so; a run started from a NaN velocity has nothing to draw."""
    structure = block(4, 2, friction=None, velocity=(10.0, 0.0))
    t = jnp.linspace(0.0, 2e-3, 9)

    def broken(after, t, u, v):
        return jnp.where(t > after, jnp.nan, 0.0) * jnp.ones_like(u)

    settings = dj.analysis.transient_settings(throw=False)
    result = dj.analysis.transient_analysis(structure, None, {"time": t}, settings=settings,
                                            correction=Partial(broken, 1e-3))
    assert dfx.RESULTS[result.status] == dfx.RESULTS[dfx.RESULTS.nonfinite]
    reached = int(np.sum(np.all(np.isfinite(np.asarray(result.displacement)), axis=(1, 2))))
    assert 0 < reached < t.size
    with caplog.at_level(logging.WARNING, logger="dyna_jax.view._scene"):
        scene = dj.view.scene(structure, result)
    assert scene.n_steps == reached and scene.steps.tolist() == np.asarray(t[:reached]).tolist()
    assert scene.meta["steps"]["status"] == dfx.RESULTS[dfx.RESULTS.nonfinite]
    assert f"the scene keeps the {reached} of its 9 instants before it" in caplog.text
    assert all(np.all(np.isfinite(scene.fields[name].values)) for name in ("displacement", "velocity",
                                                                           "acceleration"))
    nodes = structure.mesh.n_nodes
    start = {"displacement": jnp.zeros((nodes, 2)), "velocity": jnp.full((nodes, 2), jnp.nan)}
    early = dj.analysis.transient_analysis(structure, None, {"time": t}, start, settings=settings)
    with raises(ValueError, "this TransientResult reached no instant ('Nonfinite (inf or nan) values detected "
                            "during solve.'; its state is not finite from the start): nothing to draw"):
        dj.view.scene(structure, early)


def test_every_field_drawn_is_finite(throw, caplog):
    """A successful run whose reactions (or contact forces, or energies) are not finite at an instant (made here by
    hand: the analysis gives NaN fields with a failed status) is drawn up to that instant: its meta says that its
    fields are not finite, and ``point_data`` over every instant of the run is refused with what the scene kept."""
    structure, result = throw
    for name, broken in (("reactions", result.reactions.at[15, 3, 1].set(jnp.nan)),
                         ("contact", result.contact._replace(force=result.contact.force.at[15].set(jnp.inf))),
                         ("energy", {**result.energy, "friction": result.energy["friction"].at[15].set(jnp.nan)})):
        with caplog.at_level(logging.WARNING, logger="dyna_jax.view._scene"):
            scene = dj.view.scene(structure, result._replace(**{name: broken}))
        assert scene.n_steps == 15 and scene.meta["steps"]["status"] == "its fields are not finite", name
        assert "the transient run stopped (its fields are not finite) after the instant 0.0014" in caplog.text
    speed = np.linalg.norm(np.asarray(result.velocity), axis=-1)                 # [21, n_nodes]
    cut = result._replace(reactions=result.reactions.at[15].set(jnp.nan))
    with raises(ValueError, "got shape [21, 231] (the scene of this transient run keeps its 15 instants before it "
                            "stopped: give their values)"):
        dj.view.scene(structure, cut, point_data={"speed": speed})
    assert dj.view.scene(structure, cut, point_data={"speed": speed[:15]}).fields["speed"].values.shape == (15, 231)


def test_the_refusals_of_the_scene_of_a_transient_result(throw):
    """A result run with ``observe`` (no field), several cases grouped by ``jax.vmap``, and ``steps=`` (the steps of a
    transient result are its instants) are refused with what to do."""
    structure, result = throw
    observed = dj.analysis.transient_analysis(
        structure, None, {"time": result.time[:3]},
        settings=dj.analysis.transient_settings(scheme="central-difference"),
        observe={"tip": dj.doe.Select("displacement", nodes="y1", components="y", structure=structure)})
    with raises(ValueError, "this TransientResult was run with observe=: it keeps the observations of its instants "
                            "(result.observed) and the state of the last one, no field to draw; run the analysis "
                            "again without observe= to draw its instants"):
        dj.view.scene(structure, observed)
    two = jax.tree.map(lambda a: jnp.stack([a, a]), result)
    with raises(ValueError, "this TransientResult holds 2 cases (jax.vmap; displacements [2, 21, 231, 2]): draw one "
                            "case, a step per instant: scene(structure, jax.tree.map(lambda a: a[i], result))"):
        dj.view.scene(structure, two)
    one = dj.view.scene(structure, jax.tree.map(lambda a: a[1], two))
    assert one.n_steps == 21
    with raises(ValueError, "the steps of a TransientResult are its instants; steps= numbers the cases"):
        dj.view.scene(structure, result, steps=np.arange(21.0))
    other = block(4, 2)
    with raises(ValueError, "the TransientResult has displacements [21, 231, 2] at [21] instants; those of this "
                            "structure are [n_t, 15, 2] at [n_t] instants"):
        dj.view.scene(other, result)


@pytest.mark.render
def test_the_film_of_a_throw_and_an_image_of_an_instant(throw, tmp_path, plotters):
    """The film of the throw: one image per instant (21), or per instant chosen; an image of an instant with the
    contact forces as arrows; no plotter left open."""
    from PIL import Image

    structure, result = throw
    scene = dj.view.scene(structure, result)
    whole = dj.view.film(scene, tmp_path / "throw.gif", size=(320, 160), field="contact_status", warp=1.0,
                         annotate="contacts")
    some = dj.view.film(scene, tmp_path / "some.gif", steps=range(0, 21, 5), size=(320, 160), field="von_mises",
                        warp=1.0)
    for path, count in ((whole, 21), (some, 5)):
        with Image.open(path) as gif:
            assert (gif.format, gif.n_frames, gif.size) == ("GIF", count, (320, 160))
    with Image.open(whole) as gif:
        first = np.asarray(gif.convert("RGB"))
        gif.seek(20)
        last = np.asarray(gif.convert("RGB"))
    assert not np.array_equal(first, last)
    shot = dj.view.shot(scene, tmp_path / "landed.png", step=8, size=(320, 160), field="von_mises", warp=1.0,
                        arrows="contact_force")
    with Image.open(shot) as image:
        assert image.size == (320, 160)
