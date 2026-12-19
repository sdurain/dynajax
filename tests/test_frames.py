"""The local frames of the nodes (task T05.4, decision ``docs/decisions/2026-12-13-local-frames.md``): ``Setup.frame``,
``frame=`` of the displacements, the forces and the initial velocities, the reactions.

The references are independent of the relations that the frames become: **the model turned as a block** (`pair`: the
same declarations along the global axes of the model before the turn, the path without any frame, and its results
turned), the exact solutions of a tube, of a shaft and of a beam, the equilibrium of the forces and of the moments with
the reactions, the multipliers written by hand (`multipliers`). Each docstring says its tolerance and the figure
measured on the CPU."""
from __future__ import annotations

import dataclasses
import functools
import json
import logging
import pickle
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import dyna_jax as dj
from box import box, rectangle, ring, tube
from devices import gpu_equals_cpu
from disc import combine
from dyna_jax.model import Mesh, Setup
from dyna_jax.view._look import _look
from dyna_jax.view._staging import _View
from helpers import STEEL, reduction
from test_shells import patch

#: The centre of a planar model, away from the origin.
CENTRE = np.array([5.0, -1.0])
#: An oblique turn, its axis along none of the global ones.
TURN = Rotation.from_rotvec([0.4, -0.7, 0.3]).as_matrix()
static = dj.analysis.static_analysis


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def relative(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def turned(mesh: Mesh, R) -> Mesh:
    """``mesh`` turned as a block: each node x at R x."""
    return dataclasses.replace(mesh, nodes=mesh.nodes[:, :len(R)] @ np.asarray(R).T)


def pair(mesh: Mesh, declare, R=TURN) -> tuple:
    """The same model twice: ``declare(setup, turn, **framed)`` on ``mesh``, without any frame, then on the mesh turned
    by R, its displacements, forces and velocities in the frame "f" of axes R e_i; ``turn`` the matrix of the vectors
    given in global components (a gravity, the normal of a plane)."""
    plain = Setup(mesh)
    declare(plain, np.eye(len(R)))
    framed = Setup(turned(mesh, R))
    framed.frame("f", axes=np.asarray(R).T)
    declare(framed, np.asarray(R), frame="f")
    return plain.build(), framed.build()


def back(field, R=TURN):
    """A field of the turned model [..., d] or [..., 6] (the rotations, the moments) in the axes of the first one."""
    field, d = np.asarray(field), len(R)
    return np.concatenate([field[..., k:k + d] @ np.asarray(R) for k in range(0, field.shape[-1], d)], axis=-1)


MESH = box(5, 3, 2, 1.0, 0.3, 0.2)


def block(setup, turn, mesh=MESH, **framed):
    """A steel block: one component held on x0, the two others given there (one of them not zero), a component imposed
    on an edge, an oblique force."""
    setup.material("steel", **STEEL)
    setup.displacement("slide", "x0", x=0.0, **framed)
    setup.displacement("hold", "x0", y=0.0, z=1e-4, **framed)
    setup.displacement("push", np.intersect1d(mesh.node_sets["x1"], mesh.node_sets["z1"]), y=2e-4, **framed)
    setup.force("load", "x1", x=1e5, z=-3e5, total=True, **framed)


# ------------------------------------------------------------------------------------- the model turned as a block
def test_the_statics_and_the_modes_of_a_block_turned_with_its_frame():
    """Supports along one, two and three directions of an oblique frame, two values not zero, an oblique force: the
    displacements and the reactions of the model without frame, turned. Tolerance 1e-11 relative (measured 1.4e-13 on u
    and on the reactions); the 6 first frequencies 1e-11 (3.2e-14) and the modes, up to their sign, 1e-9 (3.7e-14)."""
    plain, framed = pair(MESH, block)
    a, b = static(plain), static(framed)
    assert relative(back(b.displacement), a.displacement) < 1e-11
    assert relative(back(b.reactions), a.reactions) < 1e-11
    modes = [dj.analysis.modal_analysis(s.stiffness(), s.mass(), 6) for s in (plain, framed)]
    assert relative(modes[1].frequencies, modes[0].frequencies) < 1e-11
    shapes = [np.stack([s.dofmap.expand(m.modes[:, k]) for k in range(6)]) for s, m in zip((plain, framed), modes)]
    turned_back = back(shapes[1])
    signs = np.sign(np.einsum("kni,kni->k", turned_back, shapes[0]))
    assert relative(turned_back * signs[:, None, None], shapes[0]) < 1e-9


TIMES = jnp.linspace(0.0, 2e-3, 21)


def moving(setup, turn, mesh=MESH, **framed):
    """`block` damped, a force out of phase, and the velocity of the face x1 at the start."""
    block(setup, turn, mesh, **framed)
    setup.damping(mass=20.0, stiffness=2e-6)
    setup.force("turning", "x1", y=1e5, total=True, phase=0.7, **framed)
    setup.initial_velocity("start", "x1", x=1.0, y=2.0, z=0.3, **framed)


def test_the_harmonic_response_of_a_block_turned_with_its_frame():
    """The complex displacements and reactions at 3 frequencies (between the modes), a damping, a force out of phase and
    an imposed component: 1e-10 relative (3.3e-13); by the superposition of 12 modes too (2.1e-12)."""
    plain, framed = pair(MESH, moving)
    path = {"frequency": [100.0, 700.0, 1500.0]}
    for settings in (None, dj.analysis.harmonic_settings(method="modal", modes=12)):
        a, b = (dj.analysis.harmonic_analysis(s, None, path, settings=settings) for s in (plain, framed))
        assert relative(back(b.displacement), a.displacement) < 1e-10
        assert relative(back(b.reactions), a.reactions) < 1e-10


@pytest.mark.parametrize("scheme", [{}, {"rho_inf": 1.0}, {"scheme": "central-difference"},
                                    {"scheme": "Tsit5", "rtol": 1e-9, "atol": 1e-12}, {"modes": 12}])
def test_the_motion_of_a_block_turned_with_its_frame(scheme):
    """From rest, with the initial velocities of the face x1, partly held: displacements, velocities, reactions at every
    instant, generalized-alpha, central differences (the stable step of the two models is one), a solver of Diffrax and
    the superposition of 12 modes. Tolerance 1e-9 relative (7.6e-11 with generalized-alpha, 2.0e-14 with central
    differences, 8.0e-11 with Tsit5 and 3.2e-13 with the modes, the largest of the four fields). The reactions do not
    depend on the dof of each node that the frame eliminates."""
    plain, framed = pair(MESH, moving)
    settings = dj.analysis.transient_settings(**scheme)
    a, b = (dj.analysis.transient_analysis(s, None, {"time": TIMES}, settings=settings) for s in (plain, framed))
    for name in ("displacement", "velocity", "acceleration", "reactions"):
        assert relative(back(getattr(b, name)), getattr(a, name)) < 1e-9, name


def plate(setup, turn, **framed):
    """A cantilever plate of shells with a stiffener of beams (its nodes 0..4 on the edge y = 0): the edge x0 held but
    its rotation about the edge, which is imposed; on x1, a moment about the edge, one about the normal and a force."""
    setup.material("steel", **STEEL)
    setup.elements("skin", "SKIN", formulation="shell", thickness=0.02)
    setup.elements("rib", "RIB", formulation="beam", area=4e-4, inertia_y=2e-8, inertia_z=3e-8, torsion=1e-8,
                   orientation=tuple(turn @ np.array([0.0, 0.0, 1.0])))
    setup.displacement("edge", "x0", x=0.0, y=0.0, z=0.0, rx=0.0, rz=0.0, **framed)
    setup.displacement("hinge", "x0", ry=1e-3, **framed)
    setup.displacement("corner", [4], z=2e-4, rx=3e-4, **framed)
    setup.force("end", "x1", z=-50.0, ry=20.0, rz=3.0, total=True, **framed)


def plate_mesh() -> Mesh:
    flat = rectangle(4, 3, 1.0, 0.5)
    beams = np.stack([np.arange(4), np.arange(1, 5)], axis=1)
    return Mesh(flat.nodes, {"quad4": flat.cells["quad4"], "beam2": beams}, flat.node_sets,
                {"SKIN": np.arange(12), "RIB": np.arange(12, 16)})


def test_the_rotations_and_the_moments_of_shells_and_beams_turn_as_vectors():
    """A plate of shells and its rib of beams on an oblique edge: translations, rotations (one imposed, two given at one
    corner), forces and moments along the axes of the frame. Displacements, rotations, reactions and their moments
    against the model without frame, turned: 1e-9 relative, each of the four (3.1e-13, 1.6e-13, 8.3e-13, 1.7e-13); 5
    frequencies 1e-10 (1.2e-14); the motion under these loads from an angular velocity 1e-9 (3.3e-11)."""
    def spinning(setup, turn, **framed):
        plate(setup, turn, **framed)
        setup.initial_velocity("spin", "x1", rx=0.5, ry=-2.0, z=0.1, **framed)

    plain, framed = pair(plate_mesh(), spinning)
    a, b = static(plain), static(framed)
    for part in (slice(0, 3), slice(3, 6)):
        assert relative(back(b.displacement)[:, part], a.displacement[:, part]) < 1e-9
        assert relative(back(b.reactions)[:, part], a.reactions[:, part]) < 1e-9
    f = [dj.analysis.modal_analysis(s.stiffness(), s.mass(), 5).frequencies for s in (plain, framed)]
    assert relative(f[1], f[0]) < 1e-10
    a, b = (dj.analysis.transient_analysis(s, None, {"time": TIMES}) for s in (plain, framed))
    for name in ("displacement", "velocity", "reactions"):
        assert relative(back(getattr(b, name)), getattr(a, name)) < 1e-9, name


def test_a_beam_held_by_an_inclined_roller_and_a_moment_about_an_oblique_axis():
    """The exact beam of Euler and Bernoulli (no shear factor), L = 2 along an oblique axis: clamped at A, a roller at B
    normal to it, a force P at the middle: the roller gives 5 P / 16 (tolerance 1e-9 relative, 6.6e-14) along its normal
    and nothing else. Clamped at A, a moment M about an oblique axis of the section (equal inertias) at B: it turns by M
    L / (E I) about that axis and the clamp gives back -M, in global components (1e-9: 3.9e-12 and 7.3e-12)."""
    L, P, M, I = 2.0, 1000.0, 50.0, 3e-8
    e, normal, across = TURN[:, 0], TURN[:, 1], TURN[:, 2]
    mesh = Mesh(np.outer(np.linspace(0.0, L, 5), e), {"beam2": [[0, 1], [1, 2], [2, 3], [3, 4]]})

    def beam():
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.elements("beam", formulation="beam", area=1e-3, inertia_y=I, inertia_z=I, torsion=2 * I,
                       orientation=tuple(normal))
        setup.frame("f", axes=TURN.T)                                              # x' along the beam, y' its normal
        setup.displacement("clamp", [0], x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0, frame="f")
        return setup

    setup = beam()
    setup.displacement("roller", [4], y=0.0, frame="f")
    setup.force("middle", [2], y=-P, frame="f")
    reaction = np.asarray(static(setup.build()).reactions)[4]
    assert relative(reaction, np.append(5 / 16 * P * normal, np.zeros(3))) < 1e-9
    setup = beam()
    axis = 0.6 * normal + 0.8 * across
    setup.force("moment", [4], ry=0.6 * M, rz=0.8 * M, frame="f")
    result = static(setup.build())
    assert relative(result.displacement[4, 3:], M * L / (STEEL["E"] * I) * axis) < 1e-9
    assert relative(result.reactions[0], np.append(np.zeros(3), -M * axis)) < 1e-9


# ------------------------------------------------------------------------------------- beside the other relations
WIDTH = 0.4


def layer(kind: str, nx: int, ny: int, low: float) -> Mesh:
    """A plate 1 x `WIDTH`, its cells unequal (no two choices of the bond are alike): shells (``kind`` "quad4") at the
    height ``low``, or one layer of hex8 or hex20 of height 0.2 above it."""
    def graded(x, y):
        return x + 0.13 * x * (1.0 - x), y + 0.4 * y * (WIDTH - y)

    if kind == "quad4":
        return patch(nx, ny, lambda s, t: (*graded(s, WIDTH * t), 0.0 * s + low))
    mesh = box(nx, ny, 1, 1.0, WIDTH, 0.2, origin=(0.0, 0.0, low))
    x, y = graded(*mesh.nodes[:, :2].T)
    mesh = dataclasses.replace(mesh, nodes=np.stack([x, y, mesh.nodes[:, 2]], axis=1))
    return mesh.with_degree(2 if kind == "hex20" else 1)


def bonded(low: str, high: str, gap: float, *, imposed=(1e-5, 1e-5)) -> tuple:
    """``(mesh, declare)`` (`pair`): two `layer`s of different meshes, the second bonded on the first ``gap`` above it,
    the symmetry plane y = 0 of both (``imposed`` their normal displacement) and their ends x = 0 held."""
    mesh = combine({"low": layer(low, 4, 2, -0.2 if low != "quad4" else 0.0), "high": layer(high, 6, 3, gap)})
    faces = [part if kind == "quad4" else f"{part}.{side}"
             for part, kind, side in (("low", low, "z1"), ("high", high, "z0"))]
    x, y, _ = mesh.nodes.T

    def on(nodes, part):
        return np.intersect1d(np.flatnonzero(np.abs(nodes) < 1e-9), mesh.node_sets[part])

    def declare(setup, turn, **framed):
        setup.material("steel", **STEEL)
        for part, kind in (("low", low), ("high", high)):
            if kind == "quad4":
                setup.elements(part, cells=part, formulation="shell", thickness=0.02)
        setup.bond("glue", slave=faces[1], master=faces[0])
        for part, kind, v in (("low", low, imposed[0]), ("high", high, imposed[1])):
            shell = kind == "quad4"
            setup.displacement(f"plane {part}", on(y, part), y=v, **(dict(rx=0.0, rz=0.0) if shell else {}), **framed)
            setup.displacement(f"end {part}", on(x, part), x=0.0, z=0.0, **(dict(ry=0.0) if shell else {}), **framed)
        setup.force("pull", np.flatnonzero(np.abs(x - 1.0) < 1e-9), x=2e3, y=1e3, z=-5e2, total=True, **framed)

    return mesh, declare


def assert_the_same(framed, plain, tolerance: float) -> None:
    """The displacements and the reactions of the turned model, its rotations and moments too, against the others."""
    a, b = static(plain), static(framed)
    for part in (slice(0, 3), slice(3, 6))[:a.displacement.shape[1] // 3]:
        assert relative(back(b.displacement)[:, part], a.displacement[:, part]) < tolerance
        assert relative(back(b.reactions)[:, part], a.reactions[:, part]) < tolerance


@pytest.mark.parametrize("low, high, gap", [("hex8", "hex8", 0.0), ("hex8", "hex8", 0.02), ("hex20", "hex20", 0.02),
                                            ("hex8", "quad4", 0.02), ("quad4", "quad4", 0.0), ("quad4", "quad4", 0.02)])
def test_a_symmetry_plane_across_a_bond(low, high, gap):
    """Two plates of solids or of shells bonded on meshes that do not match, in contact or ``gap`` apart (the rotation
    of the arm is then in the relations), their symmetry plane and their ends held, so nodes of the slave face and of
    its master too, with a normal displacement imposed: against the model without frame, turned. Displacements,
    rotations, reactions and their moments 1e-9 relative (1.1e-11), 5 frequencies 1e-10 (9.0e-14). With the equations of
    the bond written along x, y and z at the nodes of the supports, the moments were 15 % off, two blocks apart were
    refused and the reactions 4 % off in contact."""
    plain, framed = pair(*bonded(low, high, gap))
    assert_the_same(framed, plain, 1e-9)
    f = [dj.analysis.modal_analysis(s.stiffness(), s.mass(), 5).frequencies for s in (plain, framed)]
    assert relative(f[1], f[0]) < 1e-10


@pytest.mark.parametrize("gap", [0.0, 0.02])
def test_a_plate_of_shells_that_follows_two_held_plates(gap):
    """A plate of shells, held nowhere, bonded to a plate of solids on each of its faces: its nodes are the slaves of
    both, the equations of the second bond fall on the two masters, whose symmetry planes alone are held, in a frame.
    Against the model without frame, turned: displacements, rotations and reactions 1e-9 relative (2.9e-12 in
    contact, 1.1e-10 0.02 apart). With the equations of the free slave nodes written along x, y and z, the reactions
    were 3 % off in contact; apart, where what the rotation of the arms leaves in the equation left out moved the
    others, the rotations 26 % and the displacements 7e-4."""
    mesh = combine({"low": layer("hex8", 4, 2, -0.2), "skin": layer("quad4", 6, 3, gap),
                    "high": layer("hex8", 4, 2, 2.0 * gap)})
    x, y, _ = mesh.nodes.T
    solid = np.union1d(mesh.node_sets["low"], mesh.node_sets["high"])

    def declare(setup, turn, **framed):
        setup.material("steel", **STEEL)
        setup.elements("skin", cells="skin", formulation="shell", thickness=0.02)
        setup.bond("under", slave="skin", master="low.z1")
        setup.bond("over", slave="skin", master="high.z0")
        setup.displacement("plane", np.intersect1d(np.flatnonzero(np.abs(y) < 1e-9), solid), y=1e-5, **framed)
        setup.displacement("end", np.intersect1d(np.flatnonzero(np.abs(x) < 1e-9), solid), x=0.0, z=0.0, **framed)
        setup.force("pull", np.flatnonzero(np.abs(x - 1.0) < 1e-9), x=2e3, y=1e3, z=-5e2, total=True, **framed)

    plain, framed = pair(mesh, declare)
    a, b = static(plain), static(framed)
    assert relative(back(b.displacement)[:, :3], a.displacement[:, :3]) < 1e-9
    assert relative(back(b.displacement)[:, 3:], a.displacement[:, 3:]) < 1e-9
    assert relative(back(b.reactions), a.reactions) < 1e-9


@pytest.mark.parametrize("cells", [(4, 4, 4), (5, 4, 6)])
def test_a_ring_of_shells_between_two_guided_tubes(cells):
    """A quarter of a ring of shells bonded between two quarters of tubes, its masters, 0.02 and 0.03 apart, guided
    along the radius at their outer edges; meshes that match or not. The model turned about the axis, where the
    cylindrical frame stays what it is, gives the same displacements, rotations and reactions, turned: 1e-9 relative
    (2.3e-15; with the equations of the ring along x, y and z, the displacements 15 % and 1 % off)."""
    def quarter(mesh):                                                              # the angle, then the radius inwards
        angle, radius = mesh.nodes[:, 0] * np.pi / 2.0, 1.0 - 0.4 * mesh.nodes[:, 1]
        return dataclasses.replace(mesh, nodes=np.stack([radius * np.cos(angle), radius * np.sin(angle),
                                                         mesh.nodes[:, 2]], axis=1))

    low, ring_, high = cells
    mesh = combine({"low": quarter(box(low, 2, 1, 1.0, 1.0, 0.2)),
                    "ring": quarter(patch(ring_, 2, lambda s, t: (s, t, 0.0 * s + 0.22))),
                    "high": quarter(box(high, 2, 1, 1.0, 1.0, 0.2, origin=(0.0, 0.0, 0.25)))})
    rim = np.flatnonzero(np.hypot(*mesh.nodes[:, :2].T) > 1.0 - 1e-9)
    guided = {"low": np.intersect1d(rim, mesh.node_sets["low.z1"]), "high": np.intersect1d(rim, mesh.node_sets["high"])}

    def solved(R):
        setup = Setup(turned(mesh, R))
        setup.frame("axis", shape="cylindrical", axis="z")
        setup.material("steel", **STEEL)
        setup.elements("ring", cells="ring", formulation="shell", thickness=0.02)
        setup.bond("under", slave="ring", master="low.z1")
        setup.bond("over", slave="ring", master="high.z0")
        setup.displacement("foot", "low.z0", x=0.0, y=0.0, z=0.0)
        for part, nodes in guided.items():
            setup.displacement(f"guide {part}", nodes, x=0.0, frame="axis")
        setup.force("load", "high.z1", **dict(zip("xyz", R @ np.array([1e4, 2e4, -1e4]))), total=True)
        return static(setup.build())

    expected = solved(np.eye(3))
    for angle in (0.1, 0.9):
        R = Rotation.from_rotvec([0.0, 0.0, angle]).as_matrix()
        result = solved(R)
        for part in (slice(0, 3), slice(3, 6)):
            assert relative(back(result.displacement, R)[:, part], expected.displacement[:, part]) < 1e-9
        assert relative(back(result.reactions, R)[:, :3], expected.reactions[:, :3]) < 1e-9


def test_two_faces_of_a_bond_held_apart_are_refused():
    """The two bonded faces held along one oblique direction at values that the bond cannot join: refused at the build,
    the declarations named, as along a global axis."""
    with raises(ValueError, "bond 'glue': the values ['plane low.y', 'plane high.y'] impose on its slave and on its"):
        pair(*bonded("hex8", "hex8", 0.0, imposed=(1e-5, 3e-5)))


@pytest.mark.parametrize("gap", [0.02, 0.1])
def test_a_jump_between_two_ends_held_whole_is_refused(gap):
    """The ends x = 0 of two blocks bonded ``gap`` apart, held along the three axes of an oblique frame: one
    translation is accepted, and the blocks, under no load, follow it (1e-9 of it, measured 5.7e-15); a jump of 1 % of
    it along x', y' or z' is refused, as in the model along x, y and z. So it is beside a support along x of the global
    axes, which the equations then follow, and where the ends are given along x, y and z, without any frame. The jump
    is read as a vector (`model._bond._parted`): equation by equation, what each weighs on the free dofs hid a jump
    of 1 % along x' at both gaps, and 0.1 apart without frame those along y' and z' too."""
    mesh = combine({"a": box(3, 2, 1), "b": box(4, 3, 1, origin=(0.0, 0.0, 1.0 + gap))})
    edge = np.union1d(mesh.node_sets["a.y0"], mesh.node_sets["b.y0"])
    edge = np.setdiff1d(edge, np.union1d(mesh.node_sets["a.x0"], mesh.node_sets["b.x0"]))
    shift = np.array([1e-4, 1e-4, 1e-4])

    def ends(jump, *, framed=True, plane=False):
        setup = Setup(turned(mesh, TURN))
        setup.material("steel", **STEEL)
        setup.bond("glue", slave="b.z0", master="a.z1")
        setup.frame("f", axes=TURN.T)
        for part, value in (("a", shift), ("b", shift + jump)):
            value = value if framed else TURN @ value
            setup.displacement(part, nodes=f"{part}.x0", **dict(zip("xyz", map(float, value))),
                               **({"frame": "f"} if framed else {}))
        if plane:
            setup.displacement("plane", nodes=edge, x=float((TURN @ shift)[0]))
        return setup.build()

    for options in ({}, {"plane": True}, {"framed": False}):
        moved = np.broadcast_to(TURN @ shift, mesh.nodes.shape)
        assert relative(static(ends(0.0, **options)).displacement, moved) < 1e-9
        for jump in 1e-6 * np.eye(3):
            with pytest.raises(ValueError, match="Setup: bond 'glue': .*cannot join"):
                ends(jump, **options)


@pytest.mark.parametrize("gap", [0.0, 0.02])
@pytest.mark.parametrize("sides", [(12, 18), (24, 36)])
def test_one_interference_on_two_lengths_of_a_tube(sides, gap):
    """Two bonded lengths of one tube, of ``sides`` sides, their outer faces moved along the radius. One interference on
    both is accepted, whichever is the slave, though the chords of the two meshes are not the same: the bond stays open
    by 3 % of it at most (12 and 18 sides), 0.8 % (24 and 36). 2 % more on one of them is refused, in contact as 0.02
    apart, where 20 % more was accepted and the bond left open by as much."""
    low, high = (ring(1, nt, 1, 0.6, 1.0, 0.5) for nt in sides)
    mesh = combine({"a": low, "b": dataclasses.replace(high, nodes=high.nodes + [0.0, 0.0, 0.5 + gap])})

    def fitted(slave, master, more):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.bond("glue", slave=slave, master=master)
        cylinder(setup)
        setup.displacement("low", "a.outer", x=1e-3, frame="axis")
        setup.displacement("high", "b.outer", x=1e-3 * (1.0 + more), frame="axis")
        setup.displacement("foot", "a.z0", z=0.0)
        setup.displacement("turn", "a.inner", y=0.0, frame="axis")
        return setup.build()

    for faces in (("a.z1", "b.z0"), ("b.z0", "a.z1")):
        structure = fitted(*faces, 0.0)
        u = np.asarray(static(structure).displacement)
        (bond,) = structure.topology.bonds
        left = u[bond.slave] - np.einsum("scad,sad->sc", bond.blocks, u[bond.master])
        assert np.abs(left).max() < (0.04 if sides[0] == 12 else 0.01) * 1e-3
        with pytest.raises(ValueError, match="bond 'glue': the values .*'low.x', 'high.x'.*cannot join"):
            fitted(*faces, 0.02)


def test_a_shaft_of_two_lengths_guided_in_a_bore(caplog):
    """A hollow shaft in two bonded lengths, its foot clamped, twisted by tangential forces at its top, its outer face
    held along the radius or free: torsion gives no radial displacement, so the guide changes nothing to the twist. With
    24 sides on both lengths, to the round-off (1e-11, 1.8e-15). With 24 and 36, the radius of a slave node is at up to
    0.058 from those of its masters: the equations of the bond along the radius are left out, and said at WARNING level
    with this figure; the twist is the same to 1e-5 (8.6e-7), where holding them would lock the next dofs of the
    master (3.7e-5)."""
    def twist(sides, guided):
        low, high = (ring(2, nt, 3, 0.5, 1.0, 1.0) for nt in sides)
        mesh = combine({"low": low, "high": dataclasses.replace(high, nodes=high.nodes + [0.0, 0.0, 1.0])})
        x, y, z = mesh.nodes.T
        r = np.hypot(x, y)
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        cylinder(setup)
        setup.bond("glue", slave="high.z0", master="low.z1")
        setup.displacement("foot", "low.z0", x=0.0, y=0.0, z=0.0)
        if guided:
            setup.displacement("guide", np.flatnonzero((r > 1.0 - 1e-9) & (z > 1e-9)), x=0.0, frame="axis")
        top = np.flatnonzero((r > 1.0 - 1e-9) & (z > 2.0 - 1e-9))
        setup.force("torque", top, y=1e5, total=True, frame="axis")
        u = np.asarray(static(setup.build()).displacement)
        return ((u[:, 1] * x - u[:, 0] * y) / r**2)[top].mean()

    for sides, tolerance, said in (((24, 24), 1e-11, False), ((24, 36), 1e-5, True)):
        caplog.clear()
        with caplog.at_level(logging.WARNING, "dyna_jax.model"):
            free = twist(sides, False)
            assert not caplog.records
            assert relative(twist(sides, True), free) < tolerance
        assert ("can move apart by up to 0.058 of their displacement" in caplog.text) == said


@pytest.mark.parametrize("components, held", [(None, "x"), (None, "xy"), (None, "xyz"), ("z", "x"), ("xy", "xy")])
def test_a_bond_between_nodes_that_have_each_their_frame(components, held):
    """Supports along one, two and three directions of a random frame per node, on the slave and the master nodes of a
    bond (of some components too), their values those of one translation: the displacements against the least squares of
    the dense system of the multipliers (the equations of the bond and of the supports, redundant ones included), 1e-10
    relative (4.4e-14); the reactions balance the loads in force and in moment, 1e-12 (6.8e-15)."""
    mesh = combine({"a": box(2, 2, 2, 1.0, 1.0, 1.0), "b": box(3, 3, 3, 1.0, 1.0, 1.0, origin=(1.0, 0.0, 0.0))})
    x = np.array(mesh.nodes)
    x[:, 1:] += [0.1, 0.07] * x[:, 1:] * (1.0 - x[:, 1:])
    mesh = dataclasses.replace(mesh, nodes=x)
    axes, w = random_axes(mesh.n_nodes), np.array([1e-4, -2e-4, 5e-5])
    values, side = axes @ w, np.flatnonzero(np.abs(x[:, 1]) < 1e-9)
    clamped = mesh.node_sets["a.x0"] if components is None else np.union1d(mesh.node_sets["a.x0"],
                                                                           mesh.node_sets["b.x1"])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.frame("own", axes=axes)
    setup.bond("glue", slave="b.x0", master="a.x1", components=components)
    setup.displacement("ends", clamped, x=w[0], y=w[1], z=w[2])
    setup.displacement("side", side, **{c: values[:, "xyz".index(c)] for c in held}, frame="own")
    setup.force("load", "b.z1", x=1e6, z=2e6, total=True)
    structure = setup.build()
    result = static(structure)
    force = np.zeros((mesh.n_nodes, 3))
    force[mesh.node_sets["b.z1"]] = np.array([1e6, 0.0, 2e6]) / mesh.node_sets["b.z1"].size
    supports = [(n, e, e @ w) for n in clamped for e in np.eye(3)]
    supports += [(n, axes[n, "xyz".index(c)], values[n, "xyz".index(c)]) for n in side for c in held]
    glue, = structure.topology.bonds
    ties = [{(s, c): 1.0, **{(m, c): -N for m, N in zip(masters, weights)}}
            for s, masters, weights in zip(glue.slave, glue.master, glue.N) for c in map("xyz".index, glue.components)]
    u, _ = multipliers(mesh, force, supports, ties)
    assert relative(result.displacement, u) < 1e-10
    assert unbalance(mesh, result.reactions, force) < 1e-12


@pytest.mark.parametrize("high", ["hex8", "quad4"])
def test_a_rigid_connection_on_both_faces_of_a_bond(high):
    """The ends x = 1 of two bonded plates 0.02 apart tied to one reference node, which a frame holds along one axis and
    about two others (the rest of the bond there reads its rotation alone and is left out); the sides y = 0 slide on an
    oblique plane. Against the model without frame, turned: displacements, rotations, reactions and moments 1e-9
    relative (2.3e-13)."""
    low, upper = layer("hex8", 4, 2, -0.2), layer(high, 5, 3, 0.02)
    mesh = combine({"low": low, "high": upper}).with_points("RP", [[1.1, 0.1, 0.05]])
    x, y, _ = mesh.nodes.T
    tied, foot = (np.flatnonzero(np.abs(x - v) < 1e-9) for v in (1.0, 0.0))
    side = np.setdiff1d(np.flatnonzero(np.abs(y) < 1e-9), np.union1d(tied, foot))

    def declare(setup, turn, **framed):
        setup.material("steel", **STEEL)
        if high == "quad4":
            setup.elements("high", cells="high", formulation="shell", thickness=0.02)
        setup.bond("glue", slave="high" if high == "quad4" else "high.z0", master="low.z1")
        setup.displacement("foot", np.intersect1d(foot, mesh.node_sets["low"]), x=0.0, y=0.0, z=0.0, **framed)
        setup.displacement("side", side, y=0.0, **framed)
        setup.connection("end", nodes=tied, reference="RP")
        setup.displacement("point", "RP", y=1e-4, rx=0.0, rz=1e-3, **framed)
        setup.force("load", "RP", x=200.0, ry=30.0, **framed)

    plain, framed = pair(mesh, declare)
    assert_the_same(framed, plain, 1e-9)


def test_a_face_that_a_rigid_connection_carries_bonded_to_a_held_one():
    """The face of a block tied to a reference node held along two axes and about two, bonded 0.05 above the face of
    another block, its master, held along one of them: the equations of the tied nodes, which follow the reference node
    whole, are written along the axes of the frame with those of the connection. Against the model without frame,
    turned: displacements and reactions 1e-9 relative (1.2e-15; the reactions 48 % off along x, y and z)."""
    mesh = combine({"a": box(3, 2, 1, 1.0, 0.4, 0.2), "b": box(2, 3, 1, 1.0, 0.4, 0.2, origin=(0.0, 0.0, 0.25))})
    mesh = mesh.with_points("RP", [[0.5, 0.2, 0.65]])

    def declare(setup, turn, **framed):
        setup.material("steel", **STEEL)
        setup.bond("glue", slave="b.z0", master="a.z1")
        setup.connection("tie", nodes="b.z0", reference="RP")
        setup.displacement("point", "RP", y=0.0, z=0.0, rx=0.0, ry=0.0, **framed)
        setup.displacement("top", "a.z1", z=0.0, **framed)
        setup.displacement("foot", "a.z0", x=0.0, y=0.0, z=0.0)
        setup.force("load", "b.z1", x=1e4, y=2e4, z=-1e4, total=True, **framed)

    plain, framed = pair(mesh, declare)
    a, b = static(plain), static(framed)
    assert relative(back(b.displacement)[:, :3], a.displacement[:, :3]) < 1e-9
    assert relative(back(b.reactions), a.reactions) < 1e-9


@pytest.mark.parametrize("kind", ["rigid", "mean"])
def test_the_reference_node_of_a_connection_held_in_a_frame(kind):
    """The face x1 tied to a reference node that a frame holds along two of its axes, a translation imposed and one
    rotation; a force and a moment on it along the others. The side y0 slides on an oblique plane, the tied nodes left
    out for the rigid connection (they follow the reference node: refused, `test_the_refusals...`), all of it for the
    mean one. Against the model without frame, turned: displacements and reactions, moments included, 1e-9 relative
    (1.1e-14)."""
    mesh = box(4, 2, 2, 1.0, 0.3, 0.3).with_points("RP", [[1.2, 0.1, 0.2]])
    side = mesh.node_sets["y0"]
    if kind == "rigid":
        side = np.setdiff1d(side, mesh.node_sets["x1"])

    def tied(setup, turn, **framed):
        setup.material("steel", **STEEL)
        setup.displacement("clamp", "x0", x=0.0, z=0.0, **framed)
        setup.displacement("side", side, y=0.0, **framed)
        setup.connection("end", nodes="x1", reference="RP", kind=kind)
        setup.displacement("point", "RP", x=1e-4, z=-2e-4, rz=1e-3, **framed)
        setup.force("load", "RP", rx=300.0, ry=-500.0, **framed)

    plain, framed = pair(mesh, tied)
    assert_the_same(framed, plain, 1e-9)


def test_the_rotations_in_a_frame_of_a_reference_node_that_has_no_translation():
    """A face whose mean rotation alone is tied to a reference node in no cell: the rotation imposed there along the
    axes of a frame turns it, as a moment does. Against the model without frame, turned: 1e-9 relative (9.6e-15). A
    translation there, or a support on a node without any dof, is refused."""
    mesh = box(3, 2, 2, 1.0, 0.6, 0.6).with_points("RP", [[1.2, 0.3, 0.3]]).with_points("LOST", [[2.0, 0.0, 0.0]])

    def tied(setup, turn, extra=None, **framed):
        setup.material("steel", **STEEL)
        setup.displacement("clamp", "x0", x=0.0, y=0.0, z=0.0, **framed)
        setup.connection("grip", nodes="x1", reference="RP", kind="mean", components="rxryrz")
        setup.displacement("turn", "RP", rx=1e-3, ry=2e-3, **framed)
        setup.force("moment", "RP", rz=1e3, **framed)
        if extra and framed:
            setup.displacement("more", extra, x=0.0, **framed)

    plain, framed = pair(mesh, tied)
    assert_the_same(framed, plain, 1e-9)
    assert np.abs(np.asarray(static(framed).displacement)[:, :3]).max() > 1e-4
    with raises(ValueError, "displacement 'more': x= in the frame 'f' is also along x at the node"):
        pair(mesh, functools.partial(tied, extra="RP"))
    with raises(ValueError, "displacement 'more': none of its nodes has a dof"):
        pair(mesh, functools.partial(tied, extra="LOST"))


def test_a_block_pressed_on_a_rigid_plane_between_oblique_guides():
    """A contact beside supports in a frame, on nodes of its slave face too: a block pushed on a rigid plane (friction
    0.3, the plane turned with the block), one side sliding on an oblique plane, its top imposed; then the plane turns
    about its normal by 0.15 rad under the block, in three increments. Against the model without frame, turned:
    displacement, reactions and contact pressures 1e-8 relative (1.1e-14, 9.4e-15)."""
    mesh = box(3, 3, 3, 1.0, 1.0, 1.0)

    def pressed(setup, turn, **framed):
        setup.material("soft", E=1000.0, nu=0.3)
        up = tuple(turn @ np.array([0.0, 0.0, 1.0]))
        setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=up, angle=0.0, rotation_axis=up)
        setup.contact("touch", slave="z0", master="floor", friction=0.3)
        setup.displacement("side", "x0", x=0.0, **framed)
        setup.displacement("top", np.setdiff1d(mesh.node_sets["z1"], mesh.node_sets["x0"]), x=0.01, y=0.005, z=-0.02,
                           **framed)

    plain, framed = pair(mesh, pressed)
    still = static(plain)
    for path in ({}, {"path": {"floor.angle": np.array([0.0, 0.05, 0.1, 0.15])}}):
        a, b = static(plain, **path), static(framed, **path)
        assert relative(back(b.displacement), a.displacement) < 1e-8
        assert relative(back(b.reactions), a.reactions) < 1e-8
        assert relative(b.contact.pressure, a.contact.pressure) < 1e-8
    assert relative(a.displacement[-1], still.displacement) > 1e-3                      # the plane drags the block


def test_the_reduced_model_takes_the_supports_in_a_frame():
    """A column on an oblique axis, an end guided along an oblique direction. Its reduced model on a complete basis: the
    motion under its loads, 1e-8 relative of that of the model without frame, turned (5.3e-13)."""
    mesh = box(5, 1, 1, 1.0, 0.05, 0.08)

    def column(setup, turn, **framed):
        setup.material("steel", **STEEL)
        setup.displacement("foot", "x0", x=0.0, y=0.0, z=1e-5, **framed)
        setup.displacement("guide", "x1", y=0.0, **framed)
        setup.force("axial", "x1", x=-1e4, total=True, **framed)
        setup.force("side", "z1", z=20.0, total=True, **framed)
        setup.initial_velocity("start", "x1", x=0.1, y=0.2, z=-0.3, **framed)

    plain, framed = pair(mesh, column)
    a = dj.analysis.transient_analysis(plain, None, {"time": TIMES}).displacement
    model = reduction(framed, keep="all", complete=True)
    assert relative(back(dj.analysis.transient_analysis(model, None, {"time": TIMES}).displacement), a) < 1e-8


def test_the_start_of_a_reduced_model_whose_guide_is_not_at_zero():
    """A block whose end is held along one oblique direction at a value that is not zero, kept, ramped or a function of
    time (a parabola, which the scheme follows exactly), with an initial velocity: at rest its nodes start moved along
    that direction, not across it. The motion of the reduced model on a complete basis against the model without frame,
    turned (the full analysis): displacements and velocities, 1e-8 relative (2.2e-14 and 6.1e-14; started at zero,
    0.58 and 0.72)."""
    mesh = box(3, 2, 2, 1.0, 0.6, 0.6)

    def guided(setup, turn, **framed):
        setup.material("steel", **STEEL)
        setup.displacement("foot", "x0", x=0.0, y=0.0, z=0.0, **framed)
        setup.displacement("guide", "x1", x=1e-4, **framed)
        setup.force("side", "z1", z=-1e4, total=True, **framed)
        setup.initial_velocity("start", np.setdiff1d(np.arange(mesh.n_nodes), mesh.node_sets["x0"]), x=0.2, y=0.5,
                               **framed)

    plain, framed = pair(mesh, guided)
    model, times = reduction(framed, keep="all", complete=True), np.linspace(0.0, 2e-4, 11)
    for path in ({}, {"guide.x": 1e-4 * (1.0 + times / times[-1])},
                 {"guide.x": lambda t: 1e-4 * (1.0 + (t / 2e-4)**2)}):
        a, b = (dj.analysis.transient_analysis(m, None, {"time": times, **path}) for m in (plain, model))
        assert relative(back(b.displacement), a.displacement) < 1e-8
        assert relative(back(b.velocity), a.velocity) < 1e-8


# ------------------------------------------------------------------------------------- the exact solutions
def stacked(setup, turn, *, velocity=True, pulled=False, **framed):
    """The block "b" bonded on "a" (the same mesh, in contact), the slave face of "b" alone held along z, and along y
    when ``pulled``: these supports fall on the nodes of "a"."""
    setup.material("steel", **STEEL)
    setup.bond("glue", slave="b.z0", master="a.z1")
    setup.displacement("foot", "a.z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("held", "b.z0", **({"y": 1e-4, "z": 0.0} if pulled else {"z": 0.0}), **framed)
    if velocity:
        setup.initial_velocity("start", np.setdiff1d(np.arange(STACK.n_nodes), STACK.node_sets["a.z0"]), x=0.3, y=-0.2,
                               z=0.5, **framed)


STACK = combine({"a": box(3, 2, 1, 1.0, 0.4, 0.2), "b": box(3, 2, 1, 1.0, 0.4, 0.2, origin=(0.0, 0.0, 0.2))})


@pytest.mark.parametrize("solver, motion", [
    *((solver, motion) for solver in ("implicit", "reduced") for motion in ("velocity", "rest", "samples", "function")),
    ("explicit", "velocity"), ("explicit", "rest")])                # (a moving support in a frame is refused there)
def test_the_start_where_a_bond_carries_the_supports_onto_its_master(solver, motion):
    """Two bonded blocks whose slave face alone is held in a frame, so that its equations fall on the nodes of the
    master: an initial velocity given everywhere; at rest, the face held at 1e-4; pulled at 1 m/s from rest, per instant
    and as a function of time. Generalized-alpha (rho_inf = 1), central differences, and the reduced model on a complete
    basis, against the model without frame, turned: displacements and velocities at every instant 1e-8 relative
    (6.2e-15), the reactions of the first two 1e-8 (1.3e-13). Projected at the nodes of the supports alone, the
    nodes of the master started across them: an interface at (-0.18, -0.38, 0) for (0.3, -0.2, 0), the displacements
    34 % off from rest and 37 % when it is pulled."""
    plain, framed = pair(STACK, functools.partial(stacked, velocity=motion == "velocity", pulled=motion != "velocity"))
    times = np.linspace(0.0, 1e-4, 11)
    path = {"time": times}
    if motion == "samples":
        path["held.y"] = times
    elif motion == "function":
        path["held.y"] = lambda t: t
    settings = dj.analysis.transient_settings(**({"scheme": "central-difference"} if solver == "explicit" else
                                                 {"rho_inf": 1.0}))
    model = reduction(framed, keep="all", complete=True) if solver == "reduced" else framed
    a, b = (dj.analysis.transient_analysis(m, None, path, settings=settings) for m in (plain, model))
    assert relative(back(b.velocity)[0], a.velocity[0]) < 1e-8 if motion != "rest" else not np.any(b.velocity[0])
    for name in ("displacement", "velocity") + (("reactions",) if solver != "reduced" else ()):
        assert relative(back(getattr(b, name)), getattr(a, name)) < 1e-8, name


def test_the_start_does_not_depend_on_the_axes():
    """The motion at the start where the supports in a frame meet bonds, a rigid connection and shells whose meshes do
    not match: the one given goes to the closest that all the relations admit, whatever the axes of the model. Two turns
    of an assembly, for a velocity of random values: 1e-10 relative (3.0e-14), compiled too. For a sum of
    the squares of that start: the derivative against central differences 1e-7 relative (3.4e-12), a batch against its
    members 1e-12 (1.7e-16)."""
    mesh = combine({"low": layer("hex8", 4, 2, -0.2), "skin": layer("quad4", 6, 3, 0.02),
                    "high": layer("hex8", 4, 2, 0.04)}).with_points("RP", [[0.5, 0.2, 0.5]])
    given = np.random.default_rng(0).normal(size=(3, mesh.n_nodes))
    skin = mesh.node_sets["skin"]
    loose = np.setdiff1d(np.arange(mesh.n_nodes - 1), mesh.node_sets["low.z0"])

    def declare(setup, turn, **framed):
        setup.material("steel", **STEEL)
        setup.elements("skin", cells="skin", formulation="shell", thickness=0.02)
        setup.bond("under", slave="skin", master="low.z1")
        setup.bond("over", slave="skin", master="high.z0")
        setup.connection("cap", nodes="high.z1", reference="RP")
        setup.displacement("point", "RP", y=0.0, rx=0.0, **framed)
        setup.displacement("side", skin[np.abs(mesh.nodes[skin, 1]) < 1e-9], y=0.0, rx=0.0, **framed)
        setup.displacement("foot", "low.z0", x=0.0, y=0.0, z=0.0)
        for c, values in zip("xyz", given):
            setup.initial_velocity(f"start {c}", loose, **{c: values}, **framed)

    starts = []
    for R in (TURN, Rotation.from_rotvec([-1.1, 0.2, 0.9]).as_matrix()):
        framed = pair(mesh, declare, R)[1]
        starts.append(back(framed._velocity(framed.values), R))
        assert relative(back(jax.jit(framed._velocity)(framed.values), R), starts[-1]) < 1e-10
    assert relative(starts[1], starts[0]) < 1e-10

    weights = np.random.default_rng(2).uniform(size=(mesh.n_nodes, 6))

    def energy(v):
        return jnp.sum(weights * framed._velocity({**framed.values, "start x.x": v})**2)

    v, d = jnp.asarray(given[0]), np.random.default_rng(1).normal(size=mesh.n_nodes)
    h = 1e-4
    assert relative(jax.grad(energy)(v) @ d, (energy(v + h * d) - energy(v - h * d)) / (2.0 * h)) < 1e-7
    assert relative(jax.vmap(energy)(jnp.stack([v, 2.0 * v])), [energy(v), energy(2.0 * v)]) < 1e-12


def test_the_start_beside_a_mean_connection_does_not_depend_on_the_axes():
    """The mean of a bonded face tied to a reference node that the frame holds along y' and about x': pulled along y'
    at 1 m/s from rest, then given an initial velocity that it does not admit. The equations of the connection
    eliminate the other dofs of the reference node, which are not the same in two orientations: displacements and
    velocities of three of them, the first along x, y and z, 1e-9 relative (1.4e-13). With a weight per dof, the
    displacements were 11 % apart."""
    mesh = combine({"a": box(3, 2, 2), "b": box(2, 2, 2, origin=(1.0, 0.0, 0.0))})
    mesh = mesh.with_points("RP", [[2.3, 0.3, 0.7]])
    times = np.linspace(0.0, 1e-4, 11)

    def tied(setup, turn, velocity, **framed):
        setup.material("steel", **STEEL)
        setup.bond("glue", slave="b.x0", master="a.x1")
        setup.connection("grip", nodes="b.x1", reference="RP", kind="mean")
        setup.displacement("foot", "a.x0", x=0.0, y=0.0, z=0.0, **framed)
        setup.displacement("pull", "RP", y=0.0, rx=0.0, **framed)
        if velocity:
            setup.initial_velocity("start", np.setdiff1d(np.arange(mesh.n_nodes - 1), mesh.node_sets["a.x0"]), x=0.3,
                                   y=-0.2, z=0.5, **framed)

    for velocity in (False, True):
        results = []
        for R in (np.eye(3), TURN, Rotation.from_rotvec([0.1, -0.7, 2.0]).as_matrix()):
            framed = pair(mesh, functools.partial(tied, velocity=velocity), R)[1]
            result = dj.analysis.transient_analysis(framed, None, {"time": times} | ({} if velocity else {
                "pull.y": times}))
            results.append([back(x[..., :3], R) for x in (result.displacement, result.velocity)])
        for other in results[1:]:
            for a, b in zip(other, results[0]):
                assert relative(a, b) < 1e-9


def test_a_start_that_cannot_be_projected_is_an_error(monkeypatch):
    """The conjugate gradients that project the start stopped after one iteration, or a velocity that is not finite: an
    error when the analysis runs, compiled too, never a start that is silently wrong."""
    _, framed = pair(STACK, stacked)
    path = {"time": np.linspace(0.0, 1e-4, 3)}
    with raises(Exception, "could not be projected on the motions that the relations of the model"):
        jax.block_until_ready(jax.jit(framed._velocity)({**framed.values, "start.x": jnp.nan}))
    monkeypatch.setattr(dj.model.structure, "cg", functools.partial(dj.model.structure.cg, maxiter=1))
    monkeypatch.setattr(dj.model.structure, "_SETTLING", 1, raising=False)
    with raises(Exception, "could not be projected on the motions that the relations of the model"):
        dj.analysis.transient_analysis(framed, None, path)



def cylinder(setup, axis="z"):
    setup.frame("axis", shape="cylindrical", **({} if axis is None else {"axis": axis}))


@pytest.mark.parametrize("angle, nt", [(np.pi / 2, 6), (np.deg2rad(50.0), 4)])
def test_the_interference_of_a_tube_is_lames(angle, nt):
    """A tube (radii 1 and 2, length 0.2, plane strain by its ends) whose bore is pushed out by delta = 1e-3 along the
    radius, the outer face free, its two sides symmetry planes (tangential displacement zero: one of them oblique for
    the sector of 50 degrees). Lame: u_r = A r + B / r, with u_r(a) = delta and sigma_rr(b) = 0. Quadratic hex20, 6
    cells through the thickness: u_r within 1.8e-5 (tolerance 5e-5), the pressure on the bore from the radial reactions
    within 8.3e-6 (1e-4), and no tangential displacement (1e-12 of delta, 1.5e-14)."""
    a, b, length, delta = 1.0, 2.0, 0.2, 1e-3
    E, nu = STEEL["E"], STEEL["nu"]
    mesh = tube(6, nt, 1, a, b, length, angle, degree=2)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    cylinder(setup)
    setup.displacement("ends", ["z0", "z1"], z=0.0)
    setup.displacement("sides", ["start", "end"], y=0.0, frame="axis")
    setup.displacement("fit", "inner", x=delta, frame="axis")
    result = static(setup.build())
    lame, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    A, B = np.linalg.solve([[a, 1 / a], [2 * (lame + mu), -2 * mu / b**2]], [delta, 0.0])
    pressure = -(2 * (lame + mu) * A - 2 * mu * B / a**2)
    x, u = mesh.nodes, np.asarray(result.displacement)
    r = np.hypot(x[:, 0], x[:, 1])
    radial = x[:, :2] / r[:, None]
    assert relative(np.sum(u[:, :2] * radial, axis=1), A * r + B / r) < 5e-5
    assert relative(u[:, 1] * radial[:, 0] - u[:, 0] * radial[:, 1] + delta, np.full(len(u), delta)) < 1e-12
    bore = mesh.node_sets["inner"]
    total = np.sum(np.asarray(result.reactions)[bore, :2] * radial[bore])
    assert relative(total, pressure * a * angle * length) < 1e-4


def test_a_shaft_twisted_by_tangential_forces_is_saint_venants():
    """A hollow shaft (radii 0.5 and 1, length 2) about an oblique axis that does not go through the origin, its foot
    clamped, twisted by tangential forces on the outer edge of its top (``total=True``: the couple is F R), then turned
    by an angle at its top (tangential displacement omega r, the radial one free). The couple of the reactions about the
    axis is F R (1e-10, 4.8e-14); the twist per length measured away from the ends is M / (G J) within 5.7e-3 (tolerance
    1e-2; the 48 flat sides around lack (2 pi / 48)^2 / 3 = 5.7e-3 of J) and the couple of the imposed angle G J theta /
    L within 5.7e-3 (1e-2)."""
    a, b, L, force = 0.5, 1.0, 2.0, 1e5
    mesh = ring(1, 48, 8, a, b, L).with_degree(2)
    r = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    centre, axis = np.array([0.3, -2.0, 1.0]), TURN[:, 2]
    moved = dataclasses.replace(turned(mesh, TURN), nodes=mesh.nodes @ TURN.T + centre)
    rim = np.intersect1d(mesh.node_sets["z1"], np.flatnonzero(np.abs(r - r.max()) < 1e-9))
    G, J = STEEL["E"] / (2 * (1 + STEEL["nu"])), np.pi / 2 * (b**4 - a**4)

    def shaft():
        setup = Setup(moved)
        setup.material("steel", **STEEL)
        setup.frame("shaft", shape="cylindrical", origin=centre + 0.7 * axis, axis=3.0 * axis)
        setup.displacement("foot", "z0", x=0.0, y=0.0, z=0.0)
        return setup

    def couple(result, nodes):
        return axis @ np.cross(moved.nodes[nodes] - centre, np.asarray(result.reactions)[nodes, :3]).sum(axis=0)

    setup = shaft()
    setup.force("torque", rim, y=force, total=True, frame="shaft")
    result = static(setup.build())
    moment = force * r[rim].mean()
    assert relative(couple(result, mesh.node_sets["z0"]), -moment) < 1e-10
    u = back(result.displacement)
    z = mesh.nodes[:, 2]
    angle = (u[:, 1] * mesh.nodes[:, 0] - u[:, 0] * mesh.nodes[:, 1]) / r**2
    low, high = (angle[np.abs(z - h) < 1e-9].mean() for h in (0.25 * L, 0.5 * L))
    assert relative((high - low) / (0.25 * L), moment / (G * J)) < 1e-2
    setup, theta = shaft(), 1e-3
    setup.displacement("turn", "z1", y=theta * r, frame="shaft")
    result = static(setup.build())
    assert relative(couple(result, mesh.node_sets["z1"]), G * J * theta / L) < 1e-2
    assert relative(couple(result, mesh.node_sets["z0"]), -couple(result, mesh.node_sets["z1"])) < 1e-10


# ------------------------------------------------------------------------------------- several directions at a node
def random_axes(n: int, seed: int = 0) -> np.ndarray:
    """[n, 3, 3]: one oblique right-handed frame per node."""
    return Rotation.random(n, random_state=np.random.default_rng(seed)).as_matrix()


def multipliers(mesh: Mesh, force: np.ndarray, supports: list, ties=(), **elements) -> tuple:
    """``(u, reactions)`` [n_nodes, d] of the free body ``mesh`` (its ``elements``) under ``force`` [n_nodes, d] by the
    dense system of the multipliers: ``supports`` (node, e [d], v), each e . u = v, whose forces are the reactions, and
    ``ties`` ({(node, component): coefficient}), each a relation of second member zero. Written by hand, without any
    elimination; by least squares, so that an equation may repeat others (its forces are then one split of several)."""
    free = Setup(mesh)
    free.material("steel", **STEEL)
    if elements:
        free.elements("all", **elements)
    K = np.asarray(free.build().stiffness().todense())
    n, d = K.shape[0], force.shape[1]
    C, g = np.zeros((len(supports) + len(ties), n)), np.zeros(len(supports) + len(ties))
    for k, (node, e, v) in enumerate(supports):
        C[k, d * node:d * node + d], g[k] = e, v
    for k, tie in enumerate(ties):
        for (node, c), coefficient in tie.items():
            C[len(supports) + k, d * node + c] = coefficient
    scale = np.abs(K).max()
    system = np.block([[K, scale * C.T], [scale * C, np.zeros((len(C), len(C)))]])
    solution = np.linalg.lstsq(system, np.append(np.ravel(force), scale * g), rcond=1e-12)[0]
    on = len(supports)
    return solution[:n].reshape(-1, d), -scale * (C[:on].T @ solution[n:n + on]).reshape(-1, d)


def unbalance(mesh: Mesh, reactions, force: np.ndarray) -> float:
    """The largest component of the resultant and of the moment about the origin of ``reactions`` and ``force``
    [n_nodes, 3], over the sum of the absolute values of the reactions (the size of the mesh is about 1)."""
    total = np.asarray(reactions) + force
    out = max(np.abs(total.sum(axis=0)).max(), np.abs(np.cross(mesh.nodes, total).sum(axis=0)).max())
    return float(out / np.abs(np.asarray(reactions)).sum())


def test_one_frame_per_node_and_one_two_or_three_components():
    """A frame of its own at every node (``axes=`` [n_nodes, 3, 3], random), supports along one, two and three of its
    directions with fields of values (one per node), and forces along them, against the multipliers written by hand:
    displacements and reactions 1e-9 relative (1.3e-14). The reactions balance the loads, in force and in moment about
    the origin, 1e-12 of their size (2.1e-16)."""
    mesh = box(3, 2, 2, 1.0, 0.4, 0.5)
    axes, rng = random_axes(mesh.n_nodes), np.random.default_rng(1)
    values = 1e-4 * rng.standard_normal((4, mesh.n_nodes))
    middle = np.setdiff1d(np.flatnonzero(np.abs(mesh.nodes[:, 0] - 1 / 3) < 1e-9)[:4], mesh.node_sets["x0"])
    edge = np.intersect1d(mesh.node_sets["x1"], mesh.node_sets["y0"])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.frame("own", axes=axes)
    setup.displacement("one", "x0", x=values[0], frame="own")
    setup.displacement("two", middle, y=values[1], z=values[2], frame="own")
    setup.displacement("three", edge, x=0.0, y=values[3], z=1e-4, frame="own")
    setup.force("load", "z1", x=1e4, z=-3e4, frame="own")
    result = static(setup.build())
    supports = [(n, axes[n, 0], values[0, n]) for n in mesh.node_sets["x0"]]
    supports += [(n, axes[n, c], values[c, n]) for n in middle for c in (1, 2)]
    supports += [(n, axes[n, c], v) for n in edge for c, v in ((0, 0.0), (1, values[3, n]), (2, 1e-4))]
    force = np.zeros((mesh.n_nodes, 3))
    top = mesh.node_sets["z1"]
    force[top] = 1e4 * axes[top, 0] - 3e4 * axes[top, 2]
    u, reactions = multipliers(mesh, force, supports)
    assert relative(result.displacement, u) < 1e-9
    assert relative(result.reactions, reactions) < 1e-9
    assert unbalance(mesh, result.reactions, force) < 1e-12


def test_two_frames_on_one_node(caplog):
    """Supports in two frames on the same nodes. Their directions, oblique to one another, that give one vector w:
    three of them impose u = w, two of them its part in their plane, a fourth, given by the others, is left out at INFO
    level; the same with a global displacement first. Against the multipliers of the independent ones, 1e-9 relative
    on u (1.1e-14) and on the reactions (2.1e-12)."""
    mesh = box(3, 2, 2, 1.0, 0.4, 0.5)
    A, B = random_axes(2, 3)
    w = np.array([1e-4, -2e-4, 5e-5])
    face, edge = mesh.node_sets["x0"], np.intersect1d(mesh.node_sets["x1"], mesh.node_sets["y0"])
    corner = [int(np.intersect1d(edge, mesh.node_sets["z1"])[0])]
    rest = np.setdiff1d(edge, corner)
    force = np.zeros((mesh.n_nodes, 3))
    force[mesh.node_sets["z1"], 2] = -2e4
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.frame("a", axes=A)
    setup.frame("b", axes=B)
    setup.force("load", "z1", z=-2e4)
    setup.displacement("a two", "x0", x=A[0] @ w, y=A[1] @ w, frame="a")
    setup.displacement("b two", "x0", x=B[0] @ w, y=B[1] @ w, frame="b")      # the fourth direction is the others'
    setup.displacement("a edge", edge, y=A[1] @ w, frame="a")
    setup.displacement("b edge", edge, z=B[2] @ w, frame="b")
    setup.displacement("global", corner, x=w[0])
    with caplog.at_level(logging.INFO, "dyna_jax.model._frames"):
        structure = setup.build()
    told = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.model._frames"]
    assert len(told) == 1 and "'b two' (y= in the frame 'b'): 9 of its 9 nodes are held along this direction" in told[0]
    result = static(structure)
    supports = [(n, c, c @ w) for n in face for c in np.eye(3)]
    supports += [(n, e, e @ w) for n in rest for e in (A[1], B[2])]
    supports += [(corner[0], c, c @ w) for c in np.eye(3)]
    u, reactions = multipliers(mesh, force, supports)
    assert relative(result.displacement, u) < 1e-9
    assert relative(result.reactions, reactions) < 1e-9


def test_a_thousand_coupled_equations():
    """The outer face of a ring (540 nodes) held along its radius and its tangent, 1 080 equations coupled two by two
    (solved together, `assembly.dofs._apart`), at the values of one translation: the model held along x and y.
    Displacements 1e-10 relative (1.2e-15), reactions 1e-9 (3.3e-11)."""
    mesh, w = ring(1, 60, 8, 0.5, 1.0, 1.0), np.array([1e-4, -2e-4])
    e = mesh.nodes[:, :2] / np.linalg.norm(mesh.nodes[:, :2], axis=1)[:, None]

    def held(**given):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        cylinder(setup)
        setup.displacement("hoop", "outer", **given)
        setup.displacement("foot", "z0", z=0.0)
        setup.force("load", "z1", x=1e4, z=-2e4, total=True)
        return static(setup.build())

    a, b = held(x=w[0], y=w[1]), held(x=e @ w, y=e @ [w[1], -w[0]], frame="axis")
    assert relative(b.displacement, a.displacement) < 1e-10
    assert relative(b.reactions, a.reactions) < 1e-9


def test_supports_that_contradict_each_other_are_refused():
    """Two supports that give one direction of a node different values: refused at the build, with the values of a
    computation, on a load path and in a harmonic analysis (equal in amplitude, not in phase); the values that agree are
    taken. (Two global displacements on one dof keep their rule: the first one holds it.)"""
    mesh = box(2, 1, 1)
    A = random_axes(1, 5)[0]

    def wall(v=1e-4, phase=None, w=1e-4):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.frame("a", axes=A)
        setup.frame("back", axes=np.diag([-1.0, -1.0, 1.0]) @ A)                         # x' and y' the other way
        setup.displacement("foot", "x0", x=0.0, y=0.0, z=0.0)
        setup.displacement("first", "x1", x=v, frame="a", phase=phase)
        setup.displacement("second", "x1", x=-w, frame="back")
        return setup

    with raises(ValueError, "the values ['second.x', 'first.x'] do not agree at node 2 (a gap of 0.0001)"):
        wall(v=2e-4).build()
    structure = wall().build()
    static(structure)
    with raises(ValueError, "do not agree at node 2"):
        static(structure, {"first.x": 3e-4})
    both = static(structure, {"first.x": 3e-4, "second.x": -3e-4})
    assert relative(both.displacement[2] @ A[0], 3e-4) < 1e-12
    path = jnp.linspace(0.5, 1.0, 2)
    with raises(ValueError, "do not agree at node 2"):
        static(structure, None, {"first.x": 1e-4 * path})
    static(structure, None, {"first.x": 1e-4 * path, "second.x": -1e-4 * path})
    turned_ = wall(phase=0.5).build()
    static(turned_)
    with raises(ValueError, "do not agree at node 2"):
        dj.analysis.harmonic_analysis(turned_, None, {"frequency": [10.0]})


def test_a_constraint_beside_a_support_in_a_frame():
    """A relation of `Setup.constraint` on one dof of nodes that a frame holds along an oblique direction: the support
    takes another dof of the node, and the two hold. Against the multipliers written by hand: displacements and
    reactions (without the forces of the relation) 1e-9 relative (3.1e-14)."""
    mesh = box(3, 2, 2, 1.0, 0.4, 0.5)
    A = random_axes(1, 7)[0]
    foot, pair_ = mesh.node_sets["x0"], np.intersect1d(mesh.node_sets["x1"], mesh.node_sets["y0"])
    largest = "xyz"[int(np.argmax(np.abs(A[0])))]                          # the dof that the support would eliminate
    other = int(np.intersect1d(mesh.node_sets["x1"], np.intersect1d(mesh.node_sets["y1"], mesh.node_sets["z1"]))[0])
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.frame("a", axes=A)
    setup.displacement("foot", foot, x=0.0, y=0.0, z=0.0)
    setup.displacement("slide", pair_, x=1e-4, frame="a")
    setup.constraint("tie", [(pair_, largest, 1.0), ([other], "y", -0.5)])
    setup.force("load", "x1", z=-1e4)
    result = static(setup.build())
    force = np.zeros((mesh.n_nodes, 3))
    force[mesh.node_sets["x1"], 2] = -1e4
    supports = [(n, c, 0.0) for n in foot for c in np.eye(3)] + [(n, A[0], 1e-4) for n in pair_]
    ties = [{(n, "xyz".index(largest)): 1.0, (other, 1): -0.5} for n in pair_]
    u, reactions = multipliers(mesh, force, supports, ties)
    assert relative(result.displacement, u) < 1e-9
    assert relative(result.reactions, reactions) < 1e-9


# ------------------------------------------------------------------------------------- the velocities
def test_the_velocity_of_a_rotor_at_the_start():
    """A ring that turns at omega = 50 rad/s: ``y=omega r`` along the tangential direction is omega x r to 1e-14
    relative (1.8e-16); with the radial direction held at its bore (the same speed), its free motion over 10 steps is
    that of the velocities given along x and y (a field per node) and of the same supports, 1e-9 relative (8.5e-16)."""
    mesh, omega = ring(2, 12, 1, 0.5, 1.0, 0.2), 50.0
    x, y, _ = mesh.nodes.T
    r = np.hypot(x, y)

    def rotor(**velocity):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        cylinder(setup)
        setup.displacement("bore", "inner", x=0.0, z=0.0, frame="axis")
        setup.initial_velocity("spin", np.arange(mesh.n_nodes), **velocity)
        return setup.build()

    framed, plain = rotor(y=omega * r, frame="axis"), rotor(x=-omega * y, y=omega * x)
    start = np.asarray(framed._velocity(framed.values))
    assert relative(start, omega * np.stack([-y, x, 0 * x], axis=1)) < 1e-14
    path = {"time": jnp.linspace(0.0, 2e-5, 11)}
    a, b = (dj.analysis.transient_analysis(s, None, path) for s in (plain, framed))
    assert relative(b.displacement, a.displacement) < 1e-9
    assert relative(b.velocity, a.velocity) < 1e-9


def test_the_velocities_given_twice_at_a_node(caplog):
    """Two initial velocities at one node: at right angles they add up; along one direction the first holds it (said at
    INFO level); oblique to one another, refused. The part along a direction held in a frame is left out, and a velocity
    along held directions alone is refused. Exact values by hand, 1e-15 (2.8e-16)."""
    mesh = box(2, 1, 1)
    A = random_axes(1, 9)[0]
    tip = mesh.node_sets["x1"]

    def moving_(*velocities, support=None):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.frame("a", axes=A)
        setup.frame("b", axes=random_axes(1, 10)[0])
        setup.displacement("foot", "x0", x=0.0, y=0.0, z=0.0)
        if support:
            setup.displacement("roller", "x1", frame="a", **support)
        for k, velocity in enumerate(velocities):
            setup.initial_velocity(f"v{k}", "x1", **velocity)
        return setup.build()

    def start(structure):
        return np.asarray(structure._velocity(structure.values))[tip[0]]

    assert relative(start(moving_(dict(x=1.0, frame="a"), dict(y=2.0, z=3.0, frame="a"))),
                    A[0] + 2 * A[1] + 3 * A[2]) < 1e-15
    with caplog.at_level(logging.INFO, "dyna_jax.model"):
        assert relative(start(moving_(dict(x=1.0, frame="a"), dict(x=5.0, y=2.0, frame="a"))), A[0] + 2 * A[1]) < 1e-15
    assert "4 nodes have the velocity of 'v1.x' already given" in caplog.text
    with raises(ValueError, "the direction of 'v1.x' is neither one that an earlier initial velocity gives nor at"):
        moving_(dict(x=1.0, frame="a"), dict(x=1.0, frame="b"))
    held = moving_(dict(x=1.0, y=2.0, frame="a"), support=dict(x=0.0))
    assert relative(start(held), 2 * A[1]) < 1e-15
    foot = Setup(mesh)                                # a prescribed dof takes nothing of it, whatever the axes
    foot.material("steel", **STEEL)
    foot.frame("a", axes=A)
    foot.displacement("wall", "x0", x=0.0)
    foot.initial_velocity("v", np.arange(mesh.n_nodes), x=1.0, frame="a")
    v = np.asarray((foot := foot.build())._velocity(foot.values))
    assert relative(v[tip[0]], A[0]) < 1e-15 and relative(v[mesh.node_sets["x0"][0]], [0.0, *A[0, 1:]]) < 1e-15
    assert relative(start(moving_(dict(x=1.0), support=dict(x=0.0))), np.eye(3)[0] - A[0, 0] * A[0]) < 1e-15
    with raises(ValueError, "initial_velocity 'v0': every dof it gives is prescribed"):
        moving_(dict(x=1.0, frame="a"), support=dict(x=0.0))


# ------------------------------------------------------------------------------------- the axis and the coordinates
def test_the_nodes_on_the_axis_and_near_it():
    """A cylinder without bore: its nodes on the axis have no radial nor tangential direction (refused where one is
    given, the nodes listed), their axial one is taken; so do those within 1e-6 of the size of the mesh. A node at 1e-5
    of it has the direction of its coordinates: exact to 1e-10 (1.4e-16)."""
    mesh = box(4, 4, 1, 2.0, 2.0, 0.5, origin=(-1.0, -1.0, 0.0))
    centre = np.flatnonzero(np.hypot(*mesh.nodes[:, :2].T) < 1e-9)
    others = np.setdiff1d(np.arange(mesh.n_nodes), centre)

    def build(mesh, nodes, **values):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        cylinder(setup)
        setup.displacement("all", nodes, frame="axis", **values)
        setup.displacement("stop", "x0", x=0.0, y=0.0, z=0.0)
        return setup.build()

    for c in ("x", "y"):
        with raises(ValueError, f"{c}= in the cylindrical frame 'axis', and 2 of its nodes are on its axis, where the "
                                f"radial and tangential directions do not exist: nodes {centre.tolist()}"):
            build(mesh, np.arange(mesh.n_nodes), **{c: 0.0})
    build(mesh, np.arange(mesh.n_nodes), z=0.0)
    build(mesh, others, x=0.0)
    for shift, taken in ((1e-6, False), (2e-5, True)):
        nodes = np.array(mesh.nodes)
        nodes[centre, :2] += shift * np.array([0.6, 0.8])
        near = dataclasses.replace(mesh, nodes=nodes)
        if not taken:
            with raises(ValueError, "2 of its nodes are on its axis"):
                build(near, centre, x=1e-4)
            continue
        u = np.asarray(static(build(near, centre, x=1e-4)).displacement)[centre, :2]
        assert relative(u @ [0.6, 0.8], 1e-4) < 1e-10


def test_the_coordinates_that_turn_the_directions_are_refused(caplog):
    """`Structure.with_nodes`: the directions of a cylindrical frame are those of the build. A move of its nodes along
    the radius and the axis is taken, and gives the model built on the moved mesh (1e-11 relative, 0.0); a turn about
    the axis is refused, for a support, a force and an initial velocity; traced coordinates are said at WARNING level. A
    move of the other nodes, and the rectangular frames, are free."""
    mesh = tube(2, 4, 2, 1.0, 2.0, 1.0)

    def model(mesh, frame="axis", kind="displacement"):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        cylinder(setup)
        setup.frame("ramp", axes=TURN)
        setup.displacement("foot", "z0", x=0.0, y=0.0, z=0.0)
        rim = np.setdiff1d(mesh.node_sets["outer"], mesh.node_sets["z0"])
        if kind == "displacement":
            setup.displacement("given", rim, x=1e-3, y=0.0, frame=frame)
        else:
            getattr(setup, kind)("given", rim, y=1.0, frame=frame)
        setup.force("push", "z1", z=-1e6)
        return setup.build()

    x, y, z = mesh.nodes.T
    grown = np.stack([1.1 * x, 1.1 * y, 1.2 * z], axis=1)
    moved = static(model(mesh).with_nodes(jnp.asarray(grown)))
    built = static(model(dataclasses.replace(mesh, nodes=grown)))
    assert relative(moved.displacement, built.displacement) < 1e-11
    spin = Rotation.from_rotvec([0.0, 0.0, 0.01]).as_matrix()
    for kind in ("displacement", "force", "initial_velocity"):
        with raises(ValueError, f"with_nodes: the nodes of [\"{kind} 'given'\"] turn about the axis"):
            model(mesh, kind=kind).with_nodes(jnp.asarray(mesh.nodes @ spin.T))
    model(mesh, frame="ramp").with_nodes(jnp.asarray(mesh.nodes @ spin.T))
    inside = np.array(mesh.nodes)
    inside[np.setdiff1d(np.arange(mesh.n_nodes), mesh.node_sets["outer"])] += [0.01, 0.02, 0.0]
    model(mesh).with_nodes(jnp.asarray(inside))
    structure = model(mesh)
    with caplog.at_level(logging.WARNING, "dyna_jax.model"):
        jax.eval_shape(lambda x: static(structure.with_nodes(x)).displacement, jnp.asarray(mesh.nodes))
    assert "the directions of the cylindrical frames of [\"displacement 'given'\"] stay those of the build" in \
        caplog.text


def test_the_derivative_with_respect_to_the_shape():
    """The energy of a block on an oblique roller (a rectangular frame: its axes do not depend on the nodes) and of a
    tube pushed along its radius (its nodes moved along the radius), differentiated with respect to a change of shape:
    the gradient against central differences of models built on each mesh, 1e-6 relative (5.2e-11 and 1.4e-9)."""
    def ramp(mesh):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.frame("ramp", axes=TURN.T)
        setup.displacement("foot", "x0", x=0.0, y=0.0, z=0.0)
        setup.displacement("roller", "x1", z=1e-3, frame="ramp")
        return setup.build()

    def tube_(mesh):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        cylinder(setup)
        setup.displacement("foot", "z0", z=0.0)
        setup.displacement("sides", ["start", "end"], y=0.0, frame="axis")
        setup.displacement("fit", "inner", x=1e-3, frame="axis")
        return setup.build()

    one, two = box(3, 1, 1, 1.0, 0.2, 0.2), tube(2, 3, 1, 1.0, 2.0, 0.5)
    for mesh, build, change in ((one, ramp, np.sin(5 * one.nodes) * [0.1, 0.2, 0.3]),
                                (two, tube_, two.nodes * [1.0, 1.0, 0.0] * (two.nodes[:, 2:] + 0.3))):
        def energy(structure):
            u = static(structure).displacement
            return structure.strain_energy(u)

        structure = build(mesh)
        gradient = jax.grad(lambda t: energy(structure.with_nodes(mesh.nodes + t * change)))(0.0)
        h = 1e-5
        ends = [float(energy(build(dataclasses.replace(mesh, nodes=mesh.nodes + s * h * change)))) for s in (1, -1)]
        assert relative(gradient, (ends[0] - ends[1]) / (2 * h)) < 1e-6


# ------------------------------------------------------------------------------------- the transformations, the formats
def sector() -> Setup:
    """A tube pushed along its radius and turned at its outer face, on a rectangular and a cylindrical frames."""
    mesh = tube(2, 3, 1, 1.0, 2.0, 0.5)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    cylinder(setup)
    setup.frame("global", axes=np.eye(3))
    setup.displacement("foot", "z0", z=0.0, frame="global")
    setup.displacement("bore", "inner", x=1e-3, y=0.0, frame="axis")
    setup.force("torque", "outer", y=1e6, total=True, frame="axis")
    setup.initial_velocity("spin", "outer", y=2.0, frame="axis")
    return setup


def test_the_values_are_differentiated_batched_and_compiled():
    """The named values of a support and of a force in a frame: ``jax.grad`` of the energy with respect to a radial
    displacement (central differences 1e-8, 1.1e-13) and the reaction with respect to it (``jvp``, the problem is
    linear: 1e-9, 1.7e-15), ``jax.vmap`` equal to the loop (1e-12, 1.5e-15), ``jax.jit`` and ``jax.eval_shape``, the
    repr of the structure and of the results."""
    structure = sector().build()

    def energy(v):
        values = {"bore.x": v, "torque.y": 1e9 * v}
        return structure.strain_energy(static(structure, values).displacement, values)

    v, h = 1e-3, 1e-6
    assert relative(jax.grad(energy)(v), (energy(v + h) - energy(v - h)) / (2 * h)) < 1e-8
    reaction = lambda v: static(structure, {"bore.x": v}).reactions                                      # noqa: E731
    zero, slope = jax.jvp(reaction, (0.0,), (1.0,))
    assert relative(slope, (reaction(1e-3) - zero) / 1e-3) < 1e-9
    several = jnp.array([1e-3, 2e-3, -1e-3])
    batch = jax.vmap(reaction)(several)
    assert relative(batch, np.stack([reaction(v) for v in several])) < 1e-12
    assert relative(jax.jit(reaction)(v), reaction(v)) < 1e-12
    shape = jax.eval_shape(reaction, v)
    assert shape.shape == (structure.mesh.n_nodes, 3)
    motion = dj.analysis.transient_analysis(structure, None, {"time": TIMES[:3]})
    for shown in (structure, static(structure), motion, sector()):
        assert "\n" not in repr(shown)[:20] and len(repr(shown)) > 20


def test_the_setup_is_written_and_read_again(tmp_path):
    """`Setup.to_mapping` and `Setup.from_mapping` through JSON, and a pickle of the structure: the same displacement to
    the bit. One set of axes per node too."""
    setup = sector()
    plain = np.asarray(static(setup.build()).displacement)
    mapping = json.loads(json.dumps(setup.to_mapping()))
    assert mapping["schema"] == dj.model.setup.SCHEMA
    frames = [d for d in mapping["declarations"] if d["kind"] == "frame"]
    assert frames == [{"kind": "frame", "name": "axis", "shape": "cylindrical", "origin": [0.0, 0.0, 0.0], "axis": "z",
                       "values": {}},
                      {"kind": "frame", "name": "global", "shape": "rectangular", "axes": np.eye(3).tolist(),
                       "values": {}}]
    again = Setup.from_mapping(mapping, tube(2, 3, 1, 1.0, 2.0, 0.5))
    assert np.array_equal(static(again.build()).displacement, plain)
    assert again.to_mapping() == setup.to_mapping()
    kept = pickle.loads(pickle.dumps(setup.build()))
    assert np.array_equal(static(kept).displacement, plain)
    mesh = box(2, 1, 1)
    own = Setup(mesh)
    own.frame("own", axes=random_axes(mesh.n_nodes))
    read = Setup.from_mapping(json.loads(json.dumps(own.to_mapping())), mesh)
    assert read.to_mapping() == own.to_mapping()


def test_the_planar_and_the_axisymmetric_models():
    """In plane: a model turned by 25 degrees, two axes per frame, and a cylindrical frame about a point. In
    axisymmetry: a cone held along its normal in a rectangular frame, against the multipliers of the same equations on
    the dense stiffness: 1e-9 relative each (5.6e-15, 9.8e-16, 7.3e-14); a cylindrical frame is refused there."""
    c, s = np.cos(np.deg2rad(25.0)), np.sin(np.deg2rad(25.0))
    R = np.array([[c, -s], [s, c]])
    mesh = rectangle(6, 3, 1.0, 0.4)

    def plate_(setup, turn, **framed):
        setup.material("steel", **STEEL)
        setup.elements("all", formulation="plane_stress", thickness=0.01)
        setup.displacement("left", "x0", x=0.0, **framed)
        setup.displacement("stop", [0], y=1e-5, **framed)
        setup.force("pull", "x1", x=1e4, y=-2e3, total=True, **framed)

    plain, framed = pair(mesh, plate_, R)
    a, b = static(plain), static(framed)
    assert relative(back(b.displacement, R), a.displacement) < 1e-9
    assert relative(back(b.reactions, R), a.reactions) < 1e-9

    solid = tube(3, 6, 1, 1.0, 2.0, 1.0)                                              # its face z = 0, in plane
    n = solid.n_nodes // 2
    flat = Mesh(solid.nodes[:n, :2] + CENTRE, {"quad4": solid.cells["hex8"][:, :4]},
                {k: v[v < n] for k, v in solid.node_sets.items() if not k.startswith("z")})

    def pushed(mesh, **frame):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.frame("axis", shape="cylindrical", **frame)
        setup.displacement("sides", ["start", "end"], y=0.0, frame="axis")
        setup.displacement("fit", "inner", x=1e-3, frame="axis")
        return setup

    two, three = pushed(flat, origin=CENTRE), pushed(solid, axis="z")
    two.elements("all", formulation="plane_strain")
    three.displacement("ends", ["z0", "z1"], z=0.0)
    u = static(three.build()).displacement
    assert relative(static(two.build()).displacement, u[:n, :2]) < 1e-9

    box_ = rectangle(4, 3, 1.0, 0.6)
    cone = Mesh(box_.nodes[:, :2] @ [[1.0, 0.0], [0.4, 1.0]] + [2.0, 0.0], box_.cells, box_.node_sets)
    normal = np.array([1.0, -0.4]) / np.hypot(1.0, 0.4)                                # of the face x1, r = 3 + 0.4 z
    setup = Setup(cone)
    setup.material("steel", **STEEL)
    setup.elements("all", formulation="axisymmetric")
    setup.frame("cone", axes=[normal, [-normal[1], normal[0]]])
    setup.displacement("seat", "x1", x=-1e-4, frame="cone")
    setup.force("push", "y1", y=-1e5, frame="cone")
    setup.displacement("stop", [0], y=0.0)
    force = np.zeros((cone.n_nodes, 2))
    force[cone.node_sets["y1"]] = -1e5 * np.array([-normal[1], normal[0]])
    supports = [(k, normal, -1e-4) for k in cone.node_sets["x1"]] + [(0, np.array([0.0, 1.0]), 0.0)]
    u, reactions = multipliers(cone, force, supports, formulation="axisymmetric")
    result = static(setup.build())
    assert relative(result.displacement, u) < 1e-9 and relative(result.reactions, reactions) < 1e-9
    setup.frame("wrong", shape="cylindrical")
    setup.displacement("bad", [1], x=0.0, frame="wrong")
    with raises(ValueError, "the cylindrical frame 'wrong' in an axisymmetric model, whose x and y are the radius"):
        setup.build()


# ------------------------------------------------------------------------------------- the refusals and the messages
def test_the_declarations_refused():
    """What a frame cannot be, at its line; what a declaration cannot do of it, at its line or at the build."""
    mesh = box(2, 1, 1)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    skewed = np.eye(3) + 1e-6 * np.eye(3)[[1, 2, 0]]
    for given, error, text in (
            (dict(axes=skewed), ValueError, "not orthonormal, |A A^T - I| = 1e-06"),
            (dict(axes=np.diag([1.0, 1.0, -1.0])), ValueError, "left-handed"),
            (dict(axes=np.eye(2)), ValueError, "got shape [2, 2]"),
            (dict(axes=np.eye(3) * np.nan), ValueError, "not finite"),
            (dict(axes="xyz"), TypeError, "axes= is an array of numbers"),
            (dict(), TypeError, "a rectangular frame needs axes="),
            (dict(axes=np.eye(3), axis="z"), TypeError, "axis= is that of a cylindrical frame"),
            (dict(shape="spherical"), ValueError, "shape= is one of ['rectangular', 'cylindrical']"),
            (dict(shape="cylindrical"), TypeError, "a cylindrical frame in 3D needs axis="),
            (dict(shape="cylindrical", axis="z", axes=np.eye(3)), TypeError, "axes= is that of a rectangular frame"),
            (dict(shape="cylindrical", axis=(0.0, 0.0, 0.0)), ValueError, "axis"),
            (dict(shape="cylindrical", axis="z", origin=(0.0, 0.0)), ValueError, "origin")):
        with raises(error, text):
            setup.frame("f", **given)
    with raises(ValueError, "a region of the mesh has this name"):
        setup.frame("x0", axes=np.eye(3))
    planar = Setup(rectangle(2, 2))
    with raises(TypeError, "axis= in a planar model"):
        planar.frame("f", shape="cylindrical", axis="z")
    setup.frame("f", axes=TURN)
    with raises(ValueError, "z_force= with frame='f'"):
        setup.displacement("a", "x0", z_force=1.0, frame="f")
    with raises(TypeError, "frame= is the name of a frame"):
        setup.force("a", "x0", x=1.0, frame=TURN)

    def built(declare):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.frame("f", axes=TURN)
        declare(setup)
        return setup.build()

    with raises(ValueError, "displacement 'a': frame='g' is not declared as a frame"):
        built(lambda s: s.displacement("a", "x0", x=0.0, frame="g"))
    with raises(ValueError, "force 'a': frame='steel' is the material 'steel', not a frame"):
        built(lambda s: s.force("a", "x0", x=0.0, frame="steel"))

    def fully_held(s):
        s.displacement("a", "x1", x=0.0, z=0.0, frame="f")
        s.displacement("b", "x1", y=1e-3, frame="f")
        s.force("c", "x1", x=1.0, y=2.0, frame="f")
    with raises(ValueError, "force 'c'"):                                      # its nodes held along the 3 directions
        built(fully_held)

    def along_held(s):
        s.displacement("a", "x1", x=0.0, frame="f")
        s.force("b", "x1", x=1.0, frame="f")
    with raises(ValueError, "force 'b'"):                                     # along the one direction held
        built(along_held)
    with raises(ValueError, "not orthonormal"):                                # of a node used; the others are not read
        own = np.tile(np.eye(3), (mesh.n_nodes, 1, 1))
        own[mesh.node_sets["x0"][1], 0, 1] = 0.1
        s = Setup(mesh)
        s.material("steel", **STEEL)
        s.frame("own", axes=own)
        s.displacement("a", "x1", x=0.0, frame="own")
        s.build()
        s.displacement("b", "x0", x=0.0, frame="own")
        s.build()


def test_the_nodes_that_follow_other_dofs_are_refused():
    """A node of a rigid connection, or the slave of a constraint on its three dofs, has no dof left for a support in a
    frame: refused, the two declarations named. A slave of one equation has two left, taken. The rotations in a frame
    on nodes of solids are refused as the global ones."""
    mesh = box(2, 2, 2).with_points("RP", [[1.5, 0.5, 0.5]])
    tip, a, b = mesh.node_sets["x1"], *(int(n) for n in mesh.node_sets["x1"][:2])

    def model(*ties, **support):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.frame("f", axes=TURN)
        setup.displacement("foot", "x0", x=0.0, y=0.0, z=0.0)
        for tie in ties:
            if tie == "rigid":
                setup.connection("end", nodes=tip, reference="RP")
            else:
                setup.constraint(f"tie {tie}", [([a], tie, 1.0), ([b], tie, -1.0)])
        setup.displacement("slide", [a], frame="f", **(support or dict(x=0.0)))
        return setup.build()

    with raises(ValueError, f"displacement 'slide' (x= in the frame 'f'): its node {a} follows other dofs by the "
                            "connection 'end'"):
        model("rigid")
    with raises(ValueError, f"its node {a} follows other dofs by the constraint 'tie x'"):
        model("x", "y", "z")
    model("x", "y")
    with raises(ValueError, "displacement 'slide'"):
        model(rx=0.0)


def test_the_messages_of_the_directions_that_stay(caplog):
    """WARNING: two directions almost parallel at a node (0.6 degree: the second holds what is left, across the
    first)."""
    with caplog.at_level(logging.WARNING):
        setup = Setup(box(1, 1, 1))
        setup.material("soft", E=100.0, nu=0.3)
        setup.frame("a", axes=np.eye(3))
        tilt = Rotation.from_rotvec([0.0, 0.0, 0.01]).as_matrix()
        setup.frame("b", axes=tilt.T)
        setup.displacement("first", "x0", x=0.0, frame="a")
        setup.displacement("second", "x0", x=0.0, frame="b")
        setup.build()
    assert "its direction is at 0.01 rad from those that other displacements hold there" in caplog.text


def test_the_viewer_draws_the_supports_along_their_directions():
    """The scene of a model: ``meta["supports"]`` has the direction of each support in a frame, its cones are along it
    (beside those of the global ones), and the imposed displacements are v e (1e-12 relative, 3.7e-16), not the value
    of the dof eliminated."""
    mesh = box(2, 1, 1)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.frame("f", axes=TURN)
    setup.displacement("foot", "x0", x=0.0, y=0.0, z=0.0)
    setup.displacement("push", "x1", y=2e-3, frame="f")
    structure = setup.build()
    scene = dj.view.scene(structure)
    tip = mesh.node_sets["x1"]
    assert scene.meta["supports"]["nodes"] == tip.tolist()
    assert relative(scene.meta["supports"]["directions"], np.tile(TURN[1], (tip.size, 1))) < 1e-15
    assert relative(np.asarray(scene.fields["imposed"].values)[tip], np.tile(2e-3 * TURN[1], (tip.size, 1))) < 1e-12
    cones, = (item for item in _View(scene, _look(scene, {"annotate": "fixed"})).primitives(0) if item.name == "fixed")
    along = np.concatenate([np.tile(np.eye(3), (4, 1)), np.tile(TURN[1], (4, 1))])        # the foot, then the push
    assert relative(cones.directions, along) < 1e-15
    assert np.array_equal(cones.points[12:], mesh.nodes[tip])


def test_the_frames_of_a_deck_are_declared_as_its_docstring_says(tmp_path):
    """From a file to a model (the docstring of ``DeckData``): an Ansys deck whose bore nodes are turned by their angle
    THXY, so that their x' is radial, one frame per angle, put in one frame with a set of axes per node; and the same
    tube with a cylindrical frame: the same displacements under a radial interference, 1e-9 relative (6.6e-15: the
    angles are written with 14 digits)."""
    from exchange.test_ansys_additions import eblock, nblock, write_cdb
    mesh = tube(2, 3, 1, 1.0, 2.0, 0.5)
    bore = mesh.node_sets["inner"]
    angle = {int(n) + 1: (float(np.rad2deg(np.arctan2(*mesh.nodes[n, 1::-1]))), 0.0, 0.0) for n in bore}
    cells = [(k + 1, 1, 1, 1, 1, [int(n) + 1 for n in cell]) for k, cell in enumerate(mesh.cells["hex8"])]
    path = write_cdb(tmp_path, "bore.cdb", "ET,1,185", nblock({k + 1: x for k, x in enumerate(mesh.nodes)}, angle),
                     eblock(cells))
    deck = dj.exchange.read_deck(path, units="m")
    read = Mesh.from_deck(deck)
    assert len(deck.frames) == 3                                                    # 0 (no frame), 30, 60, 90 degrees
    axes = np.tile(np.eye(3), (read.n_nodes, 1, 1))
    for name, ids in deck.node_frames.items():
        axes[np.isin(read.node_ids, ids)] = deck.frames[name]["axes"]

    def fitted(mesh, **frame):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.frame("nodal", **frame)
        setup.displacement("ends", np.flatnonzero(mesh.nodes[:, 2] == 0.0), z=0.0)
        setup.displacement("fit", bore, x=1e-3, y=0.0, frame="nodal")
        return static(setup.build()).displacement

    assert relative(fitted(read, axes=axes), fitted(mesh, shape="cylindrical", axis="z")) < 1e-9


@pytest.mark.gpu
def test_the_supports_in_a_frame_on_the_gpu():
    """A block on an oblique frame, 1 755 dofs, on the GPU and on the CPU: the statics with their reactions, and 20
    steps of generalized-alpha from an initial velocity in the frame, the displacements and reactions of each step: 1e-8
    of the largest value of each field (3.1e-12, 1.3e-11, 8.7e-11, 6.1e-11). First call, its compilation included, and
    second: 8.6 s and 0.38 s on the CPU, 31.6 s and 0.36 s on the GPU (V100S, the machine shared)."""
    mesh = box(12, 8, 4, 1.0, 0.5, 0.2)
    structure = pair(mesh, functools.partial(moving, mesh=mesh))[1]

    def solve(load):
        values = {"load.z": load}
        still = dj.analysis.static_analysis(structure, values)
        motion = dj.analysis.transient_analysis(structure, values, {"time": TIMES},
                                                settings=dj.analysis.transient_settings(tol=1e-12))
        return [x / jnp.abs(x).max() for x in (still.displacement, still.reactions, motion.displacement,
                                               motion.reactions)]

    gpu_equals_cpu(solve, jnp.asarray(-3e5), rtol=0.0, atol=1e-8)
