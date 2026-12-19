"""A master that turns, the gap per slave node, the summary of a contact (task E6, plan ``to_do/15_exemples``; decision
``docs/decisions/2026-12-02-contact-rotation-drive.md``).

``Setup.contact(..., drive="rotation", omega=, axis=, centre=)`` drives the slave by the matter of a master that turns
about an axis, V = omega a x (x - c) at the slave node x of each pair; ``gap=`` takes one value per slave node or a
function of their coordinates; the build says what each contact took (INFO, ``print(structure)``); the legend of the
view names the contacts.

The references are independent of the library:

* the drive written by hand in NumPy, ``omega np.cross(a, x - c)`` on every node (in plane omega (-(y - c_y), x - c_x)),
  given as the field ``drive=`` of step S (decision ``2026-11-27-pin-disc.md``, its own tests in
  ``test_contact_drive.py``): the same static and transient analyses;
* a mass on a spring under a disc whose matter passes at the speed of the belt of ``test_contact_drive.py``: the same
  transient (V = -omega (y - c_y) along the belt, c_y = -1);
* central finite differences for the derivatives, the loop for ``jax.vmap``;
* the gap per node of the mesh, written by hand, for the gap per slave node and by a function;
* the pairs, the facets, the gap of the geometry and the stiffness of a pair of a summary by hand (c E / h times the
  integral of N, the meshes by construction);
* the pin-disc of notebook 13 (``HYTWIN_PINDISC``): its drive and its gap written in NumPy as in its cell 11.
"""
import logging
import os
import re
from pathlib import Path

import diffrax as dfx
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis._reduced import _light
from dyna_jax.model import contact as model_contact
from dyna_jax.view._look import ANNOTATION_COLORS
from helpers import reduction, stack

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU, MU = 1000.0, 0.3, 0.3
STATUS = {name: k for k, name in enumerate(model_contact.STATUSES)}
#: the rotation of the 3D cases: an oblique axis through a point beside the pad
OMEGA, AXIS, CENTRE = -2.0, np.array([0.1, -0.2, 1.0]), np.array([-1.0, 0.3, 0.2])


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def by_hand(nodes, omega, axis, centre):
    """The velocity of the matter of a master that turns, at ``nodes`` [n, d], written in NumPy: omega a x (x - c) in
    3D, omega (-(y - c_y), x - c_x) in plane."""
    arm = nodes - centre
    if nodes.shape[1] == 2:
        return omega * np.stack([-arm[:, 1], arm[:, 0]], axis=1)
    return omega * np.cross(axis / np.linalg.norm(axis), arm)


def planar(*, nx=8, ny=4, rho=1e-6, **contact):
    """``(mesh, setup)``: a block 1 x 0.5 of nx x ny quad4 (plane strain, E, nu, ``rho``) pressed by 1e-3 by its top
    ("press", x held) onto the rigid line y = 0 ("belt"), its bottom the slave of "rub" (mu, ``contact``)."""
    mesh = rectangle(nx, ny, 1.0, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=rho)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("rub", slave="y0", master="belt", friction=MU, **contact)
    return mesh, setup


def pad_on_disc(**contact):
    """``(mesh, setup)``: a pad, a box 0.8 x 0.7 x 0.5 of 4 x 5 x 2 hex8 at (0.1, 0.15, 0.5), pressed by 1e-3 by its top
    ("press", x and y held) on a disc, a box 1 x 1 x 0.5 of 3 x 3 x 2 hex8 clamped at its bottom ("clamp"): the bottom
    of the pad the slave of "rub" against the top of the disc (their meshes not coincident), mu, ``contact``."""
    mesh = stack(box(3, 3, 2, 1.0, 1.0, 0.5), box(4, 5, 2, 0.8, 0.7, 0.5, origin=(0.1, 0.15, 0.5)))
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=1e-6)
    setup.displacement("clamp", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
    setup.contact("rub", slave="upper_z0", master="lower_z1", friction=MU, **contact)
    return mesh, setup


def turning(**extra):
    """The keywords of the rotation of the 3D cases, ``extra`` in place."""
    return {**dict(drive="rotation", omega=OMEGA, axis=AXIS, centre=CENTRE), **extra}


def worst(a, b):
    """max |a - b| / max |b|."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


# ------------------------------------------------------------------------------------------ the declaration
def test_the_declaration_of_a_rotation():
    """``drive="rotation"``: the named values ``"rub.omega"`` (a number), ``"rub.axis"`` (a vector [3], ``"z"`` its unit
    vector) and ``"rub.centre"`` (a point [d], the origin by default); in plane no axis (about z). Refused: a drive
    named otherwise, omega, axis or centre without the rotation, the rotation without omega, without an axis in 3D,
    another axis in plane, an unknown or zero axis (declared, or given to an analysis), without friction, in large
    sliding, in axisymmetry (by the build). ``to_mapping`` writes ``drive="rotation"`` and the three values, which
    ``from_mapping`` reads back."""
    mesh, setup = pad_on_disc(drive="rotation", omega=3.0, axis="z")
    structure = setup.build()
    values = structure.values
    assert float(values["rub.omega"]) == 3.0 and "rub.drive" not in values
    np.testing.assert_array_equal(np.asarray(values["rub.axis"]), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(np.asarray(values["rub.centre"]), np.zeros(3))
    owner = "contact 'rub': "
    with raises(ValueError, owner + "drive= is a velocity (a vector [3] or one vector per node [138, 3]) or one of "
                                    "['rotation'], got 'spin'"):
        setup.contact("rub", "upper_z0", "lower_z1", friction=MU, drive="spin")
    with raises(ValueError, owner + "omega=, centre= describe the rotation of the master, drive='rotation'"):
        setup.contact("rub", "upper_z0", "lower_z1", friction=MU, drive=(1.0, 0.0, 0.0), omega=1.0, centre=(0, 0, 0))
    with raises(TypeError, owner + "drive='rotation' needs omega="):
        setup.contact("rub", "upper_z0", "lower_z1", friction=MU, drive="rotation", axis="z")
    with raises(TypeError, owner + "drive='rotation' in 3D needs axis="):
        setup.contact("rub", "upper_z0", "lower_z1", friction=MU, drive="rotation", omega=1.0)
    with raises(ValueError, owner + "axis= is one of ['x', 'y', 'z'] or a vector [3], got 'w'"):
        setup.contact("rub", "upper_z0", "lower_z1", friction=MU, drive="rotation", omega=1.0, axis="w")
    with raises(ValueError, owner + "axis= is a nonzero vector, got [0.0, 0.0, 0.0]"):
        setup.contact("rub", "upper_z0", "lower_z1", friction=MU, drive="rotation", omega=1.0, axis=(0, 0, 0))
    with raises(ValueError, owner + "drive= needs friction="):
        setup.contact("rub", "upper_z0", "lower_z1", drive="rotation", omega=1.0, axis="z")
    with raises(ValueError, owner + "drive= in large sliding is not in dyna_jax"):
        setup.contact("rub", "upper_z0", "lower_z1", friction=MU, sliding="large", drive="rotation", omega=1.0,
                      axis="z")
    with raises(ValueError, "static_analysis: the value 'rub.axis' is a nonzero vector, got [0.0, 0.0, 0.0]"):
        dj.analysis.static_analysis(structure, {"rub.axis": jnp.zeros(3)})
    with raises(ValueError, "static_analysis: the value 'rub.omega' is a number, got shape [2]"):
        dj.analysis.static_analysis(structure, {"rub.omega": jnp.ones(2)})
    mapping = setup.to_mapping()
    written = mapping["declarations"][-1]
    assert written["drive"] == "rotation" and written["values"]["omega"] == 3.0
    assert written["values"]["axis"] == [0.0, 0.0, 1.0] and written["values"]["centre"] == [0.0, 0.0, 0.0]
    again = dj.model.Setup.from_mapping(mapping, mesh).build()
    for key in ("rub.omega", "rub.axis", "rub.centre"):
        np.testing.assert_array_equal(np.asarray(again.values[key]), np.asarray(values[key]))

    flat, setup = planar(drive="rotation", omega=2.0)
    structure = setup.build()
    assert "rub.axis" not in structure.values and structure.values["rub.centre"].shape == (2,)
    setup.contact("rub", slave="y0", master="belt", friction=MU, drive="rotation", omega=2.0, axis="z",
                  centre=(0.5, -1.0))
    np.testing.assert_array_equal(np.asarray(setup.build().values["rub.centre"]), [0.5, -1.0])
    with raises(ValueError, owner + "in a planar model the master turns about z, the normal of the plane: leave axis= "
                                    "out (or 'z'), got (0.0, 0.0, 1.0)"):
        setup.contact("rub", slave="y0", master="belt", friction=MU, drive="rotation", omega=2.0, axis=(0.0, 0.0, 1.0))
    with raises(ValueError, owner + "centre= is a vector [2], got shape [3]"):
        setup.contact("rub", slave="y0", master="belt", friction=MU, drive="rotation", omega=2.0, centre=(0, 0, 0))
    disc = dj.model.Setup(flat)
    disc.material("polymer", E=E, nu=NU)
    disc.elements("bodies", formulation="axisymmetric")
    disc.displacement("press", nodes="y1", y=-1e-3)
    disc.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    disc.contact("rub", slave="y0", master="belt", friction=MU, drive="rotation", omega=2.0)
    with raises(ValueError, owner + "drive='rotation' in an axisymmetric model"):
        disc.build()


# ----------------------------------------------------------------------------------- the drive by hand
@pytest.mark.parametrize("dim", (2, 3))
def test_the_rotation_is_the_drive_written_by_hand(dim):
    """The velocity of the matter at the slave node of each pair (`model.contact._velocity`) is the field written by
    hand, omega a x (x - c) (an oblique axis through a point beside the pad in 3D, the disc of a meshed master; in plane
    the rigid line, about a point below it), to 1e-15 of its largest value (measured 0 in plane, 1.2e-16 in 3D); and so
    after `Structure.with_nodes` at the moved slave nodes. The static analysis (every pair sliding steadily) equals
    that of ``drive=`` the field by hand: the displacements and the tangential forces of the pairs to 1e-12 of their
    largest (measured 0 and 0 in plane, 3.8e-15 and 2.4e-13 in 3D)."""
    mesh, setup = planar(**turning(axis=None, centre=CENTRE[:2])) if dim == 2 else pad_on_disc(**turning())
    structure = setup.build()
    p, g = structure.topology.contacts[0], structure.contact_geometry[0]
    field = by_hand(mesh.nodes[:, :dim], OMEGA, AXIS, CENTRE[:dim])
    velocity = np.asarray(model_contact._velocity(p, g, structure.values))
    error = worst(velocity, field[structure.contact_nodes])
    print(f"{dim}D velocity: {error:.1e}")
    assert error < 1e-15
    moved = mesh.nodes[:, :dim] + 0.01 * np.sin(np.arange(mesh.n_nodes))[:, None]
    shaped = structure.with_nodes(moved)
    velocity = np.asarray(model_contact._velocity(p, shaped.contact_geometry[0], structure.values))
    assert worst(velocity, by_hand(moved, OMEGA, AXIS, CENTRE[:dim])[structure.contact_nodes]) < 1e-15
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    setup.contact("rub", slave="y0" if dim == 2 else "upper_z0", master="belt" if dim == 2 else "lower_z1",
                  friction=MU, drive=field)
    written = dj.analysis.static_analysis(setup.build(), tol=1e-12)
    np.testing.assert_array_equal(np.asarray(result.contact.status), STATUS["sliding"])
    errors = [worst(result.displacement, written.displacement),
              worst(result.contact.tangential, written.contact.tangential)]
    print(f"{dim}D static: {errors[0]:.1e} {errors[1]:.1e}")
    assert max(errors) < 1e-12


def test_a_short_transient_equals_that_of_the_field():
    """The block on its turning line (in plane, about (0.5, -1)), its static the start of a transient analysis of 10
    steps (generalized-alpha): the same as with the field by hand (1e-12 of the largest displacement and of the
    energies of the friction and of the drive; measured 0); a disc that speeds up along the path (omega from -1 to -3,
    linear in time) as the fields of each instant by hand (1e-12, measured 0), its work about twice as large."""
    centre = np.array([0.5, -1.0])
    mesh, setup = planar(drive="rotation", omega=-1.0, centre=centre)
    structure = setup.build()
    field = by_hand(mesh.nodes[:, :2], -1.0, None, centre)
    setup.contact("rub", slave="y0", master="belt", friction=MU, drive=field)
    written = setup.build()
    static = dj.analysis.static_analysis(structure, tol=1e-12)
    t = jnp.linspace(0.0, 1e-4, 11)
    settings = dj.analysis.transient_settings(mass="lumped", tol=1e-12)
    omegas = -1.0 - 2.0 * t / t[-1]
    runs = [dj.analysis.transient_analysis(structure, None, {"time": t}, static, settings=settings),
            dj.analysis.transient_analysis(written, None, {"time": t}, static, settings=settings),
            dj.analysis.transient_analysis(structure, None, {"time": t, "rub.omega": omegas}, static,
                                           settings=settings),
            dj.analysis.transient_analysis(written, None, {"time": t, "rub.drive": -omegas[:, None, None] * field},
                                           static, settings=settings)]
    for turned, given in (runs[:2], runs[2:]):
        assert turned.status == dfx.RESULTS.successful
        errors = [worst(turned.displacement, given.displacement)] + [
            worst(turned.energy[key], given.energy[key]) for key in ("friction", "drive")]
        print(f"transient: {errors}")
        assert max(errors) < 1e-12
    np.testing.assert_array_equal(np.asarray(runs[2].contact.status[1:]), STATUS["sliding"])
    assert float(runs[2].energy["drive"][-1]) > 1.9 * float(runs[0].energy["drive"][-1])


# ---------------------------------------------------------------------------------------- the derivatives
def test_the_static_derivatives_and_batches_of_a_rotation():
    """The force of the disc on the pad (the reaction of its top along x) in the centre and the axis of the rotation:
    ``jax.grad`` against central differences (1e-7; measured 9.6e-12 and 1.6e-10), ``jax.jvp`` equal to the gradient
    (1e-10); in omega, zero (the steady sliding takes the direction of the drive alone: 1e-12 of the force, measured
    2.7e-17); ``jax.vmap`` over three omegas (two senses: the force changes sign) equal to the loop (1e-12, measured
    1.3e-15)."""
    mesh, setup = pad_on_disc(**turning())
    structure = setup.build()
    top = mesh.node_sets["upper_z1"]

    def pull(centre_y, tilt, omega=OMEGA):
        values = {"rub.centre": jnp.stack([CENTRE[0], centre_y, CENTRE[2]]),
                  "rub.axis": jnp.stack([tilt, AXIS[1], AXIS[2]]), "rub.omega": omega}
        result = dj.analysis.static_analysis(structure, values, tol=1e-12)
        return -result.reactions[top, 0].sum()

    point = (CENTRE[1], AXIS[0])
    gradient = jax.grad(pull, argnums=(0, 1, 2))(*point, OMEGA)
    for k in range(2):
        eps = 1e-5
        plus = pull(*(v + eps if i == k else v for i, v in enumerate(point)))
        minus = pull(*(v - eps if i == k else v for i, v in enumerate(point)))
        differences = (plus - minus) / (2 * eps)
        print(f"grad {k}: {abs(float(gradient[k] / differences) - 1.0):.1e}")
        assert abs(float(gradient[k] / differences) - 1.0) < 1e-7
        tangent = jax.jvp(lambda a: pull(*(a if i == k else v for i, v in enumerate(point))),
                          (jnp.asarray(point[k]),), (jnp.asarray(1.0),))[1]
        assert abs(float(tangent / gradient[k]) - 1.0) < 1e-10
    print(f"grad omega: {float(gradient[2]):.1e} of {float(pull(*point)):.1e}")
    assert abs(float(gradient[2])) < 1e-12 * abs(float(pull(*point)))
    omegas = jnp.array([-2.0, 1.0, 3.0])
    batch = jax.vmap(lambda w: pull(*point, w))(omegas)
    loop = [float(pull(*point, w)) for w in omegas]
    print(f"vmap: {np.abs(np.asarray(batch) / loop - 1.0).max():.1e}")
    np.testing.assert_allclose(np.asarray(batch), loop, rtol=1e-12)
    assert float(batch[0]) * float(batch[1]) < 0.0                    # the sense of the rotation


SPEED, DEPTH, STIFF = 2.0, 1e-6, 1e5


def spring_under_a_disc(drive):
    """``(mesh, structure)``: the strip of 4 quad4 of ``test_contact_drive.spring_on_a_belt`` (top held, bottom held
    along y, the penalty ``STIFF``, the penetration ``DEPTH``, its bottom starting at ``SPEED``), under a matter that
    turns about (0.3, -1) at ``"touch.omega"`` = -SPEED (V = SPEED along the line y = 0), or ``drive`` a velocity."""
    mesh = rectangle(4, 1, 4.0, 1.0)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=1.0)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("wall", nodes="y1", x=0.0, y=0.0)
    setup.displacement("seat", nodes="y0", y=0.0)
    setup.initial_velocity("start", nodes="y0", x=SPEED)
    setup.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    spin = dict(drive="rotation", omega=-SPEED, centre=(0.3, -1.0)) if drive is None else dict(drive=drive)
    setup.contact("touch", slave="y0", master="belt", friction=MU, penalty=STIFF, gap=-DEPTH, **spin)
    return mesh, setup.build()


@pytest.mark.slow
def test_a_spring_under_a_turning_disc():
    """The mass on its spring of ``test_contact_drive`` (25 steps of generalized-alpha over a period, stuck then
    sliding), under a disc whose matter passes at the speed of the belt: the same motion as on the belt (1e-12, its
    drive along the normal projected out; measured 0); the displacement at the end in omega against central
    differences (1e-6, measured 1.4e-7), ``"forward"`` equal to the gradient (1e-8, measured 8.5e-12), ``jax.vmap`` over
    two omegas equal to the loop (1e-11, measured 2.0e-12). 68 s on one core, the compilations included."""
    mesh, structure = spring_under_a_disc(None)
    _, belt = spring_under_a_disc((SPEED, 0.0))
    node = mesh.node_sets["y0"][0]
    M = np.asarray(structure.mass().todense())
    period = 2 * np.pi / np.sqrt(np.asarray(structure.stiffness().todense()).sum() / M.sum())
    t = jnp.arange(26) * period / 25

    def run(model, values=None, derivatives="reverse"):
        settings = dj.analysis.transient_settings(tol=1e-12, derivatives=derivatives)
        return dj.analysis.transient_analysis(model, values, {"time": t}, None, settings=settings)

    disc, plain = run(structure), run(belt)
    error = worst(disc.displacement, plain.displacement)
    print(f"disc - belt: {error:.1e}")
    assert error < 1e-12

    def travel(omega, derivatives="reverse"):
        return run(structure, {"touch.omega": omega, "start.x": -omega}, derivatives).displacement[-1, node, 0]

    gradient = jax.grad(travel)(-SPEED)
    eps = 1e-5 * SPEED
    differences = (travel(-SPEED + eps) - travel(-SPEED - eps)) / (2 * eps)
    print(f"grad: {abs(float(gradient / differences) - 1.0):.1e}")
    assert abs(float(gradient / differences) - 1.0) < 1e-6
    forward = jax.jvp(lambda w: travel(w, "forward"), (jnp.asarray(-SPEED),), (jnp.asarray(1.0),))[1]
    print(f"forward: {abs(float(forward / gradient) - 1.0):.1e}")
    assert abs(float(forward / gradient) - 1.0) < 1e-8
    omegas = jnp.array([-1.5, -2.5])
    batch = jax.vmap(travel)(omegas)
    loop = [float(travel(w)) for w in omegas]
    print(f"vmap: {np.abs(np.asarray(batch) / loop - 1.0).max():.1e}")
    np.testing.assert_allclose(np.asarray(batch), loop, rtol=1e-11)


# ------------------------------------------------------------------------------------------------ the gap
def test_the_gap_per_slave_node_and_by_a_function():
    """``gap=`` one value per slave node [n_slave] (the nodes of the slave facets sorted, those of
    ``structure.contact_nodes`` when every one has a pair) and a function of their coordinates (x [n_slave, 3]) give
    the named value ``"rub.gap"`` of the field per node of the mesh written by hand (0 elsewhere), exactly; the same
    static analysis. A number from the function is that number on every slave node. Refused: another size, a function
    of another shape or that raises (its error kept, with a note that says where it came from)."""
    mesh, setup = pad_on_disc()
    slave = mesh.node_sets["upper_z0"]
    x = mesh.nodes[slave]
    clearance = 2e-4 * x[:, 0] - 1e-4 * x[:, 1] ** 2 - 1e-3                  # an interference, a tilt and a bend
    field = np.zeros(mesh.n_nodes)
    field[slave] = clearance
    setup.contact("rub", slave="upper_z0", master="lower_z1", friction=MU, gap=field)
    written = setup.build()
    setup.contact("rub", slave="upper_z0", master="lower_z1", friction=MU, gap=clearance)
    per_slave = setup.build()
    np.testing.assert_array_equal(per_slave.contact_nodes[per_slave.contact_pairs("rub")], slave)
    setup.contact("rub", slave="upper_z0", master="lower_z1", friction=MU,
                  gap=lambda x: 2e-4 * x[:, 0] - 1e-4 * x[:, 1] ** 2 - 1e-3)
    by_function = setup.build()
    for structure in (per_slave, by_function):
        np.testing.assert_array_equal(np.asarray(structure.values["rub.gap"]), field)
    reference = dj.analysis.static_analysis(written, tol=1e-12)
    for structure in (per_slave, by_function):
        np.testing.assert_array_equal(np.asarray(dj.analysis.static_analysis(structure, tol=1e-12).displacement),
                                      np.asarray(reference.displacement))
    setup.contact("rub", slave="upper_z0", master="lower_z1", friction=MU, gap=lambda x: -1e-3)
    flat = np.zeros(mesh.n_nodes)
    flat[slave] = -1e-3
    np.testing.assert_array_equal(np.asarray(setup.build().values["rub.gap"]), flat)
    owner = "contact 'rub': "
    with raises(ValueError, owner + "gap= is a number or one value per node [138], got shape [29]"):
        setup.contact("rub", slave="upper_z0", master="lower_z1", gap=np.zeros(slave.size - 1))
    with raises(ValueError, owner + "the function of gap= gives one value per slave node [30] (or a number) for x "
                                    "[30, 3], got shape [30, 3]"):
        setup.contact("rub", slave="upper_z0", master="lower_z1", gap=lambda x: x)
    with raises(ZeroDivisionError, "division by zero\n" + owner + "gap= is a function of the coordinates of the "
                                           "slave nodes, x [30, 3] -> [30]; calling it raised the error above"):
        setup.contact("rub", slave="upper_z0", master="lower_z1", gap=lambda x: 1 / 0)


# --------------------------------------------------------------------------------------------- the summary
def test_the_summary_of_a_contact(caplog):
    """Two planar bodies 0.01 apart (a rectangle 0.8 wide of 5 quad4, its bottom the slave, above the top of a
    rectangle 1 wide of 4 quad4, the master): 6 pairs on 5 line2 slave facets, the 4 master facets all under a pair,
    the largest distance to the closest point and the gap of the geometry 0.01; the stiffness of a pair c E / h w, h =
    0.16 the size of the slave facets, w = h / 2 at the ends and h inside: 5000 and 10000 (by hand); the method, the
    friction and the rotation. Said by the build at INFO level after its line of the journal (its pairs, method,
    penalty, friction, gap and drive in one line: task MD7), and by ``print(structure)``. A rigid master, its given
    gap, a field of friction and a drive given as a field. The slave beyond the master by 2 nodes: in small sliding
    without pair, in large sliding paired, the largest distance that of the nodes facing the master. The counts alone
    for a structure that the summary cannot read (traced, abstract, batched, the light one of a reduced model). Values
    by hand, the texts exact."""

    def bodies(left, **contact):
        mesh = stack(rectangle(4, 2, 1.0, 0.5), rectangle(5, 2, 0.8, 0.5, origin=(left, 0.51)))
        setup = dj.model.Setup(mesh)
        setup.material("polymer", E=E, nu=NU)
        setup.elements("bodies", formulation="plane_strain")
        setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
        setup.displacement("press", nodes="upper_y1", x=0.0, y=-0.02)
        setup.contact("rub", slave="upper_y0", master="lower_y1", **contact)
        return mesh, setup

    mesh, setup = bodies(0.1, friction=MU, method="augmented", drive="rotation", omega=-20.94, centre=(0.5, -2.0))
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.structure"):
        structure = setup.build()
    summary = ("contact 'rub': method 'augmented', penalty 10, friction 0.3, small sliding, drive: rotation at omega "
               "-20.94 rad/s about z through (0.5, -2)\n"
               "  6 pairs on 5 line2 slave facets\n"
               "  master: 4 line2 facets, 4 of them under a pair; the largest distance from a slave node to its "
               "closest point 0.01\n"
               "  gap of the geometry 0.01\n"
               "  stiffness of a pair 5e+03 to 1e+04 (force per length)")
    headline = ("contact 'rub': 6 pairs, method 'augmented', penalty 10, friction 0.3, gap 0.01, drive -20.9 rad/s "
                "about z")                                  # the line of the journal, the summary its details (MD7)
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("contact ")] == [
        headline + "\n" + summary]
    assert repr(structure) == ("Structure of 33 nodes and 18 cells (18 quad4): 66 dofs, 44 free; 11 named values; "
                               "1 contact\n" + summary)
    k = np.asarray(model_contact._stiffnesses(structure, structure.values)[0])
    np.testing.assert_allclose(np.sort(k), [5000.0] * 2 + [10000.0] * 4, rtol=1e-14)

    block, setup = planar(drive=(2.0, 0.0), gap=-1e-3)
    setup.contact("rub", slave="y0", master="belt", friction=0.2 + 0.2 * block.nodes[:, 0], drive=np.ones((45, 2)),
                  gap=lambda x: 1e-3 * x[:, 0])
    setup.contact("touch", slave="y0", master="belt")
    setup.rigid("belt", point=(0.0, -0.002), normal=(0.0, 1.0))
    built = setup.build()
    text = repr(built).split("\n")
    assert text[0].endswith("; 2 contacts")
    assert model_contact._summary(built, short=True) == [
        "contact 'rub': 9 pairs, penalty 10, friction 0.2 to 0.4, given gap 0 to 0.001 (geometry 0.002), drive: a "
        "field, on the rigid plane 'belt'",
        "contact 'touch': 9 pairs, penalty 10, gap 0.002, on the rigid plane 'belt'"]
    assert text[1:] == [
        "contact 'rub': method 'penalty', penalty 10, friction 0.2 to 0.4, small sliding, drive: a field, |V| 1.41 at "
        "the slave nodes",
        "  9 pairs on 8 line2 slave facets",
        "  master: the rigid plane 'belt', the largest distance to it 0.002",
        "  gap of the geometry 0.002, replaced by the given gap 0 to 0.001",
        "  stiffness of a pair 5e+03 to 1e+04 (force per length)",
        "contact 'touch': method 'penalty', penalty 10, no friction, small sliding",
        "  9 pairs on 8 line2 slave facets",
        "  master: the rigid plane 'belt', the largest distance to it 0.002",
        "  gap of the geometry 0.002",
        "  stiffness of a pair 5e+03 to 1e+04 (force per length)"]

    def inside(traced):
        assert repr(traced).endswith("; 1 contact")                     # a traced structure: the counts alone
        assert repr(structure).endswith(summary)                        # a structure inside a trace: whole
        return traced.values["rub.omega"]

    jax.jit(inside)(structure)
    counts = repr(structure).split("\n")[0]
    batch = jax.vmap(structure.with_nodes)(np.stack([mesh.nodes, 1.01 * mesh.nodes]))
    for other in (jax.eval_shape(lambda s: s, structure), batch, _light(structure.topology,
                                                                          structure.contact_geometry)):
        assert repr(other) == counts

    for sliding, pairs in [("small", "4 pairs on 5 line2 slave facets, 2 slave nodes without pair (beyond the master)"),
                           ("large", "6 pairs on 5 line2 slave facets, 2 of them beyond the master (paired: large "
                                     "sliding)")]:
        assert repr(bodies(0.5, sliding=sliding)[1].build()).split("\n")[1:] == [
            f"contact 'rub': method 'penalty', penalty 10, no friction, {sliding} sliding",
            "  " + pairs,
            "  master: 4 line2 facets, 3 of them under a pair; the largest distance from a slave node to its closest "
            "point 0.01",
            "  gap of the geometry 0.01",
            "  stiffness of a pair 5e+03 to 1e+04 (force per length)"]


# ------------------------------------------------------------------------------------------------ the view
def test_the_legend_names_the_contacts_and_the_supports_are_out_of_the_palettes():
    """The legend of ``annotate="contacts"`` names each contact by its declaration (two contacts here); a scene without
    names (written by hand) keeps their numbers. The colour of the supports is none of the categorical palettes tab10
    and tab20 (the parts, the materials), nor of the sets and of the other annotations."""
    _, setup = planar(drive="rotation", omega=1.0)
    setup.contact("touch", slave="y1", master="belt", gap=1.0)
    view = dj.view.scene(setup.build())
    assert [entry["name"] for entry in view.meta["contacts"]] == ["rub", "touch"]
    from dyna_jax.view._look import _look
    from dyna_jax.view._staging import _View
    texts = [text for text, _, _ in _View(view, _look(view, {"annotate": "contacts"})).legend(0)]
    assert texts == ["rub: slave nodes (9)", "rub: rigid plane", "touch: slave nodes (9)", "touch: rigid plane"]
    palettes = {matplotlib.colors.to_hex(c) for name in ("tab10", "tab20") for c in matplotlib.colormaps[name].colors}
    others = {c for k, c in ANNOTATION_COLORS.items() if k != "fixed"} | set(dj.view._look.SET_COLORS)
    assert ANNOTATION_COLORS["fixed"] not in palettes | others


# ----------------------------------------------------------------------------------------------- the pin-disc
def topography(x, y, theta, phi, form):
    """The topography Topo of the pad face of the thesis at its nodes (x, y) (min 0), as in cell 11 of notebook 13."""
    from scipy.interpolate import RBFInterpolator

    plane = -50.0 * theta * x - 50.0 * phi * y
    yn = y - y.min()
    shape = (-10.37291 * x**3 + 4.20395 * yn**3 - 0.88392 * x**2 * yn + 0.63538 * yn**3 + 0.47046 * x**2
             - 0.00447 * yn**2 - 0.02221 * x * yn - 0.00566 * x - 0.00128 * yn + 0.00002)
    edge = 1.5e-3
    inside = (np.abs(x) <= 0.01025 - edge) & (y >= 0.09 + edge) & (y <= 0.11 - edge)
    points = np.column_stack([x, y])
    shape[~inside] = RBFInterpolator(points[inside], shape[inside])(points[~inside])
    shape = (shape.max() - shape) / (shape.max() - shape.min())
    topo = plane + form * shape
    return topo - topo.min()


@pytest.mark.slow
def test_the_pin_disc_of_notebook_13(caplog):
    """The pin-disc of notebook 13 (``HYTWIN_PINDISC``: its deck, its materials, supports and contact; case 736),
    declared with ``drive="rotation"`` at 200 rpm clockwise seen from +z (omega < 0 about z) and ``gap=`` a function
    of the coordinates of the pad face: the drive at the slave node of each pair equal to the notebook's field omega
    (y, -x, 0) to 1e-15 of its largest value (measured 0: the same numbers), and ``"rub.gap"`` to its field per node
    (the clearance max(Topo) - Topo of case 736) to 1e-15 m (measured 0). The summary: 441 pairs on 400 quad4 slave
    facets; 800 quad4 master facets (the skin facets of TARGETNODE, the track and the face under it), 400 of them under
    a pair, 4.2 um from the pad; the gap of the geometry 4.2 um, the given one 0 to 38.4 um; the stiffness of a pair
    3.3e8 to 1.3e9 N/m. 16 s on one core (the materials simplified: the disc's E sets the stiffness of the pairs)."""
    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    deck = dj.exchange.read_deck(Path(root) / "ansys" / "model.cdb", units="m")
    mesh = dj.model.Mesh.from_deck(deck)
    setup = dj.model.Setup(mesh, dj.model.ProductTree.from_deck(deck))
    setup.material("disc", E=130e9, nu=0.21, rho=7110.0)
    setup.assign("disc", cells="model/DISC")
    setup.material("rest", E=77e9, nu=0.32, rho=2760.0)
    setup.assign("rest", cells=["model/LAME", "model/MASS", "model/PATIN"])
    setup.displacement("clamp", "CL_DISC", x=0.0, y=0.0, z=0.0)
    setup.displacement("ends", ["BC_ENTRE", "BC_SORTI"], x=0.0, y=0.0, z=-1.4e-4)
    theta, phi, form, rpm = -38.292836e-6, -6.6683656e-6, -64.010271e-6, 200.0     # case 736
    x = mesh.nodes
    pad = mesh.node_sets["CONTACTNODE"]
    topo = topography(x[pad, 0], x[pad, 1], theta, phi, form)
    gap = np.zeros(mesh.n_nodes)                                  # notebook 13, cell 11
    gap[pad] = topo.max() - topo
    omega = 2.0 * np.pi * rpm / 60.0
    drive = omega * np.stack([x[:, 1], -x[:, 0], np.zeros(mesh.n_nodes)], axis=1)

    def clearance(at):
        topo = topography(at[:, 0], at[:, 1], theta, phi, form)
        return topo.max() - topo

    setup.contact("rub", slave="CONTACTNODE", master="TARGETNODE", friction=0.46576008, gap=clearance,
                  drive="rotation", omega=-omega, axis="z")
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.structure"):
        structure = setup.build()
    p, g = structure.topology.contacts[0], structure.contact_geometry[0]
    velocity = np.asarray(model_contact._velocity(p, g, structure.values))
    error = worst(velocity, drive[structure.contact_nodes])
    difference = float(np.abs(np.asarray(structure.values["rub.gap"]) - gap).max())
    print(f"drive {error:.1e}, gap {difference:.1e} m")
    assert error < 1e-15 and difference < 1e-15
    [summary] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("contact 'rub'")]
    print(summary)
    lines = summary.split("\n")
    # task MD7: the line of the journal first (its pairs, its gap, its drive), then the summary of MD3, unchanged
    assert re.fullmatch(r"contact 'rub': 441 pairs, penalty 10, friction 0\.466, given gap 0 to 3\.84e-05 \(geometry "
                        r"4\.2e-06\), drive -20\.9 rad/s about z", lines[0]), lines[0]
    assert lines[1].startswith("contact 'rub': method 'penalty', penalty 10, friction 0.466, small sliding"), lines[1]
    assert lines[2] == "  441 pairs on 400 quad4 slave facets"
    assert re.fullmatch(r"  master: 800 quad4 facets, 400 of them under a pair; the largest distance from a slave "
                        r"node to its closest point 4.2e-06", lines[3]), lines[3]
    assert lines[4].startswith("  gap of the geometry 4.2e-06, replaced by the given gap 0 to 3.84e-05"), lines[4]
    assert lines[5] == "  stiffness of a pair 3.29e+08 to 1.32e+09 (force per length)"


# ------------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """The pad on its turning disc reduced (6 modes, dense: the path of notebook 13), its transient of 10 steps from
    its static on the GPU and on the CPU: the displacements within 1e-9 of the largest (measured 4.8e-14), the statuses
    equal and sliding after the start (at the start, the static, every pair is on the rim of Coulomb's disc, its
    status there decided by the round-off: 12 of 30 differ). 14 to 38 s on the V100S (free), the compilations
    included."""
    _, setup = pad_on_disc(**turning())
    structure = setup.build()
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    t = jnp.linspace(0.0, 1e-4, 11)
    settings = dj.analysis.transient_settings(tol=1e-12)
    with jax.default_device(cpu):
        reduced = reduction(structure, 6)
        static = dj.analysis.static_analysis(reduced, tol=1e-12)
        on_cpu = dj.analysis.transient_analysis(reduced, None, {"time": t}, static, settings=settings)
    with jax.default_device(gpu):
        on_gpu = dj.analysis.transient_analysis(jax.device_put(reduced, gpu), None, {"time": jax.device_put(t, gpu)},
                                                jax.device_put(static, gpu), settings=settings)
    difference = worst(on_gpu.displacement, on_cpu.displacement)
    print(f"GPU - CPU: {difference:.1e}")
    assert difference < 1e-9
    statuses = [np.asarray(run.contact.status[1:]) for run in (on_gpu, on_cpu)]
    np.testing.assert_array_equal(*statuses)
    np.testing.assert_array_equal(statuses[1], STATUS["sliding"])
