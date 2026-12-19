"""Bonds with shells and bonds across an offset (`model.Setup.bond`, decision
``docs/decisions/2026-12-13-bond-shells.md``): the rotation of the arm between two surfaces apart and the deflection of
a linear facet between its nodes (`model._bond._arms`).

The oracles do not know the bond: two multipliers or two relations that impose the same equations agree when both lock
the interface. They are one shell of the whole thickness, on the same mesh or a finer one, the beam of Timoshenko of the
whole section, one mesh of hex20, a rigid motion, finite differences."""
import logging
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from disc import combine
from dyna_jax.model import Mesh, Setup
from test_bond import BOND, frequencies, relative
from test_shells import CLAMP, patch, raises

E, RHO, WIDTH, T = 2e11, 7800.0, 0.2, 0.02


def strip(nx, ny, z=0.0, kind="quad4", radius=None):
    """A strip 1 x `WIDTH` of nx x ny cells at the height ``z(x)`` (a number: flat), or on a cylinder of ``radius``
    (one radian along it, from its top)."""
    if radius is not None:
        return patch(nx, ny, lambda s, t: (radius * np.sin(s), WIDTH * t, radius * np.cos(s)), kind)
    return patch(nx, ny, lambda s, t: (s, WIDTH * t, z(s) if callable(z) else 0.0 * s + z), kind)


def slab(nx, ny, nz, z, height, degree=1):
    """A block 1 x `WIDTH` x ``height`` of hex8 or hex20 whose lower face is at ``z``."""
    return box(nx, ny, nz, 1.0, WIDTH, height, origin=(0.0, 0.0, z)).with_degree(degree)


def end(mesh, line) -> np.ndarray:
    """A unit load over the nodes ``line`` along y (the weights of the trapezium), [n_nodes]."""
    y = mesh.nodes[line, 1]
    order, w = np.argsort(y), np.zeros(mesh.n_nodes)
    half = np.diff(y[order]) / 2.0
    np.add.at(w, line[order[:-1]], half)
    np.add.at(w, line[order[1:]], half)
    return w / w.sum()


def bonded(low, high, thickness=(T, T), *, nu=0.0, clamp="both", exchanged=False, drilling=1e-2):
    """``(setup, mesh)``: the bodies "low" and "high" bonded on their facing surfaces, "high" the slave (``exchanged``:
    the master), clamped on x = 0; a body of surface cells is a shell of its ``thickness``."""
    mesh = combine({"low": low, "high": high})
    setup = Setup(mesh)
    setup.material("m", E=E, nu=nu, rho=RHO)
    faces = []
    for name, body, t, side in zip(("low", "high"), (low, high), thickness, ("z1", "z0")):
        if t is not None:
            setup.elements(name, cells=name, formulation="shell", thickness=t, drilling=drilling)
        faces.append(name if t is not None else f"{name}.{side}")
    setup.bond("glue", slave=faces[0 if exchanged else 1], master=faces[1 if exchanged else 0])
    for name, t in zip(("low", "high"), thickness):
        if clamp in ("both", name):
            held = CLAMP if t is not None else dict(x=0.0, y=0.0, z=0.0)
            setup.displacement(f"clamp {name}", f"{name}.s0" if t is not None else f"{name}.x0", **held)
    return setup, mesh


def solved(setup, values=None):
    return np.asarray(dj.analysis.static_analysis(setup.build(), values, tol=1e-6).displacement)


def deflection(setup, mesh, line="low.s1") -> float:
    """The mean deflection of the nodes ``line`` under a unit force over them."""
    w = end(mesh, mesh.node_sets[line])
    setup.force("end", np.arange(mesh.n_nodes), z=w)
    return float(w @ solved(setup)[:, 2])


def beam(low, high, gap=None) -> float:
    """The deflection of the end of a cantilever (length 1, width `WIDTH`, nu = 0) of two layers of thickness ``low``
    and ``high`` whose middles are ``gap`` apart (default: in contact), held together by rigid arms, under a unit force:
    L^3 / (3 EI) + L / (k G A)."""
    gap = (low + high) / 2.0 if gap is None else gap
    inertia = (low**3 + high**3) / 12.0 + low * high / (low + high) * gap**2
    return 1.0 / (3.0 * E * WIDTH * inertia) + 1.0 / (5.0 / 6.0 * E / 2.0 * WIDTH * (low + high))


# --------------------------------------------------------------------------------------------- two shells
@pytest.mark.parametrize("low, high, t, kinds, exchanged", [
    ((16, 2), (26, 3), T, ("quad4", "quad4"), False), ((16, 2), (26, 3), T, ("quad4", "quad4"), True),
    ((16, 2), (80, 3), T, ("quad4", "quad4"), False), ((16, 2), (26, 3), T / 4.0, ("quad4", "quad4"), False),
    ((16, 2), (16, 2), T, ("quad4", "quad4"), False), ((16, 2), (26, 3), T, ("tri3", "quad4"), False),
    ((16, 2), (26, 3), T, ("quad4", "tri3"), False), ((8, 2), (13, 3), T, ("quad4", "quad8"), False)])
def test_two_skins_bend_as_one(low, high, t, kinds, exchanged):
    """Two shells of thickness t, their middle surfaces t apart, bonded over their area and clamped: the deflection
    against the beam of thickness 2 t, to 3e-3: measured 0.9994, 0.9998, 0.9995, 0.9993, 0.9990, 1.0015, 1.0002 and
    0.9975. With the gradient of the facets of the master as the rotation of the arm: 0.606, 0.981, 0.148, 0.568, 1.048,
    0.702, 0.624 and 0.217; with the rotations of the nodes but without the deflection of the facets between them:
    0.96, 0.76 (80 cells) and 0.91 (t = 0.005)."""
    setup, mesh = bonded(strip(*low, -t / 2, kinds[0]), strip(*high, t / 2, kinds[1]), (t, t), exchanged=exchanged)
    assert abs(deflection(setup, mesh) / beam(t, t) - 1.0) < 3e-3


def arch(nx, ny, nz):
    """The deflection of the arch of `test_two_curved_skins_bend_as_one` in one mesh of hex20, loaded on the middle line
    of its lower half."""
    block = box(nx, ny, nz, 1.0, 1.0, 2.0 * T, origin=(0.0, 0.0, 1.0 - T)).with_degree(2)
    angle, y, r = block.nodes.T
    mesh = Mesh(np.stack([r * np.sin(angle), WIDTH * y, r * np.cos(angle)], axis=1), block.cells, block.node_sets)
    setup = Setup(mesh)
    setup.material("m", E=E, nu=0.0)
    setup.displacement("clamp", "x0", x=0.0, y=0.0, z=0.0)
    w = end(mesh, np.flatnonzero((angle > 1.0 - 1e-9) & (np.abs(r - 1.0 + T / 2.0) < 1e-9)))
    setup.force("end", np.arange(mesh.n_nodes), z=w)
    return float(w @ solved(setup)[:, 2])


@pytest.mark.parametrize("low, high, error", [((16, 2), (26, 3), 2e-2), ((32, 2), (51, 3), 5e-3),
                                              ((16, 2), (16, 2), 2e-3)])
def test_two_curved_skins_bend_as_one(low, high, error):
    """The same on a cylinder of radius 1 (one radian; the middle surfaces at 1 - t / 2 and 1 + t / 2, the offset of
    each node its own), against one mesh of hex20: measured 0.9856, 0.9973 (the error of the facets, in h^2) and 1.0004
    on the same mesh. They were 0.622 and 0.634, and 0.822 on the same mesh, which refining does not correct: a node of
    the slave above a node of the master read the gradient of one facet or of the other."""
    setup, mesh = bonded(strip(*low, radius=1.0 - T / 2), strip(*high, radius=1.0 + T / 2))
    assert abs(deflection(setup, mesh) / arch(16, 2, 2) - 1.0) < error


def twisted(setup, mesh, ends) -> np.ndarray:
    """A force and a torque over the lines ``ends`` of the end, shared by them: pulled, bent in the plane, twisted. The
    loads [n_nodes, 3]."""
    total = np.zeros((3, mesh.n_nodes))
    for line in ends:
        w = end(mesh, mesh.node_sets[line]) / len(ends)
        total += np.stack([2.0 * w, -w, 0.5 * w + 3.0 * (mesh.nodes[:, 1] / WIDTH - 0.5) * w])
    setup.force("end", np.arange(mesh.n_nodes), **dict(zip("xyz", total)))
    return total.T


def plate(nx, ny, drilling=1e-2):
    """One shell of thickness 2 t in the place of the two skins: ``(setup, mesh)``."""
    mesh = strip(nx, ny)
    setup = Setup(mesh)
    setup.material("m", E=E, nu=0.3, rho=RHO)
    setup.elements("plate", formulation="shell", thickness=2.0 * T, drilling=drilling)
    setup.displacement("clamp", "s0", **CLAMP)
    return setup, mesh


def test_two_skins_of_one_mesh_are_one_shell():
    """Two skins of the same flat mesh (nu = 0.3), each with half of the load, pulled, bent in their plane and out of it
    and twisted, are one shell of thickness 2 t: the half-sum of the displacements and of the rotations of the two, and
    the first five frequencies, to 1e-7 (measured 3.7e-10, 7.8e-10 and 1.1e-9, with ``drilling=1e-6``: this penalty
    alone does not see the same strains in the two). Each skin turns its half of the arm: with the whole arm on the
    master, 4 % too soft in torsion."""
    skins, mesh = bonded(strip(8, 3, -T / 2), strip(8, 3, T / 2), nu=0.3, drilling=1e-6)
    one, alone = plate(8, 3, 1e-6)
    twisted(skins, mesh, ("low.s1", "high.s1"))
    twisted(one, alone, ("s1",))
    u, want = solved(skins).reshape(2, -1, 6).mean(axis=0), solved(one)
    errors = [relative(u[:, :3], want[:, :3]), relative(u[:, 3:], want[:, 3:]),
              relative(*(frequencies(s.build(), 5) for s in (skins, one)))]
    print(errors)
    assert max(errors) < 1e-7


def test_two_skins_of_two_meshes_against_one_shell():
    """The same skins in 16 x 4 and 26 x 6 cells, against one shell of 16 x 4 cells: the work of the loads (pulled, bent
    in the plane and out of it, twisted: the four together) to 1e-2 (measured 1.2e-3) and the first five frequencies to
    1.5e-2 (8.8e-3, the fifth). They were 0.645 of the work, and 1.30 times the first frequency."""
    skins, mesh = bonded(strip(16, 4, -T / 2), strip(26, 6, T / 2), nu=0.3)
    one, alone = plate(16, 4)
    work = []
    for setup, on, ends in ((skins, mesh, ("low.s1", "high.s1")), (one, alone, ("s1",))):
        load = twisted(setup, on, ends)
        work.append((float(np.sum(solved(setup)[:, :3] * load)), np.asarray(frequencies(setup.build(), 5))))
    print(work[0][0] / work[1][0], work[0][1] / work[1][1])
    assert abs(work[0][0] / work[1][0] - 1.0) < 1e-2
    assert relative(work[0][1], work[1][1]) < 1.5e-2


def test_offsets_that_are_not_those_of_the_thickness():
    """Skins 5 t apart, one of t on one of t / 4, and an offset that grows from t to 3 t along the strip: the deflection
    against the beams of rigid arms (the last by the quadrature of M^2 / EI), to 4e-3: measured 0.9997, 0.9994 and
    1.0003."""
    far, mesh = bonded(strip(16, 2, 0.0), strip(26, 3, 5 * T))
    thin, on = bonded(strip(16, 2, 0.0), strip(26, 3, 0.625 * T), (T, T / 4.0))
    wedge, along = bonded(strip(16, 2, 0.0), strip(26, 3, lambda x: T * (1.0 + 2.0 * x)))
    x = (np.arange(4000) + 0.5) / 4000
    bending = np.mean((1.0 - x)**2 / (E * WIDTH * (T**3 / 6.0 + T / 2.0 * (T * (1.0 + 2.0 * x))**2)))
    ratios = [deflection(far, mesh) / beam(T, T, 5 * T), deflection(thin, on) / beam(T, T / 4.0),
              deflection(wedge, along) / (bending + beam(T, T) - 1.0 / (2.0 * E * WIDTH * T**3))]
    print(ratios)
    assert np.abs(np.asarray(ratios) - 1.0).max() < 4e-3


def held_at_both_ends(low, high, t) -> float:
    """Two skins of thickness t, clamped at both ends, under a uniform load shared by them: its work over that of the
    beam of 2 t, 1 / (720 EI) + 1 / (12 k G A)."""
    setup, mesh = bonded(strip(*low, -t / 2), strip(*high, t / 2), (t, t))
    setup.displacement("other ends", ["low.s1", "high.s1"], **CLAMP)
    w = np.zeros(mesh.n_nodes)
    cells = mesh.cells["quad4"]
    edges = mesh.nodes[cells[:, 1:4:2]] - mesh.nodes[cells[:, :1]]
    np.add.at(w, cells, np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)[:, None] / (8.0 * WIDTH))
    setup.force("load", np.arange(mesh.n_nodes), z=w)
    exact = 1.0 / (720.0 * E * WIDTH * (2 * t)**3 / 12.0) + 1.0 / (12.0 * 5.0 / 6.0 * E / 2.0 * WIDTH * 2 * t)
    return float(w @ solved(setup)[:, 2]) / exact


@pytest.mark.parametrize("t", [T, T / 4.0, T / 20.0])
def test_two_skins_held_at_both_ends(t):
    """Clamped at both ends, one quad4 shell of 10 and 16 cells gives 0.950 and 0.981 of the work of the beam, thin or
    not. The two skins: the slave of 10 cells on 16, 0.966 to 0.968 whatever t, and 16 on 26, 0.988; the two of 16
    cells, 0.981; the slave finer, 26 on 16, 0.986, 0.981 and 0.968 (t = 0.02, 0.005 and 0.001): all within 4e-2. A
    known limit: a finer slave on few cells of the master locks as it gets thinner, 10 on 6 cells 0.864, 0.529 and 0.071
    (each cell asks no shear strain of the slave, whose deflection is given: one equation more than its rotations)."""
    ratios = [held_at_both_ends(low, high, t) for low, high in
              (((16, 2), (10, 2)), ((26, 2), (16, 2)), ((16, 2), (16, 2)), ((16, 2), (26, 2)))]
    coarse = held_at_both_ends((6, 2), (10, 2), t)
    print(ratios, coarse)
    assert np.abs(np.asarray(ratios) - 1.0).max() < 4e-2
    assert coarse < 1.0


def test_three_skins():
    """Three skins of three meshes, the middle one slave of the lowest and master of the highest, then master of both:
    the deflection against the beam of 3 t, to 3e-3 (measured 0.9996 and 1.0006)."""
    ratios = []
    for pairs in ((("b", "a"), ("c", "b")), (("a", "b"), ("c", "b"))):
        mesh = combine({name: strip(*cells, k * T) for k, (name, cells) in
                        enumerate(dict(a=(16, 2), b=(26, 3), c=(20, 3)).items())})
        setup = Setup(mesh)
        setup.material("m", E=E, nu=0.0)
        setup.elements("skins", formulation="shell", thickness=T)
        for slave, master in pairs:
            setup.bond(f"{slave} on {master}", slave=slave, master=master)
        setup.displacement("clamp", nodes=["a.s0", "b.s0", "c.s0"], **CLAMP)
        want = 1.0 / (3.0 * E * WIDTH * (3.0 * T)**3 / 12.0) + 1.0 / (5.0 / 6.0 * E / 2.0 * WIDTH * 3.0 * T)
        ratios.append(deflection(setup, mesh, "b.s1") / want)
    print(ratios)
    assert np.abs(np.asarray(ratios) - 1.0).max() < 3e-3


# --------------------------------------------------------------------------------------------- shells and solids
@pytest.mark.parametrize("shell, solid, slave", [((26, 3), (16, 2), "shell"), ((16, 2), (26, 3), "solid"),
                                                 ((16, 2), (60, 3), "solid")])
@pytest.mark.parametrize("offset", [T / 2, 0.0])
def test_a_shell_and_a_block_bend_as_one(shell, solid, slave, offset):
    """A shell of thickness t on a block of hex20 of the same thickness, its middle surface t / 2 above the face, then
    on it (the half thickness that the model forgets): the deflection against the composite beam, to 4e-3: measured
    0.9994 to 0.9999. With the gradient of the facets of the shell that is the master: 0.565 and 0.678 (26 cells), 0.424
    and 0.627 (60)."""
    setup, mesh = bonded(slab(*solid, 1, -T, T, 2), strip(*shell, offset), (None, T), exchanged=slave == "solid")
    ratio = deflection(setup, mesh, "high.s1") / beam(T, T, T / 2 + offset)
    print(ratio)
    assert abs(ratio - 1.0) < 4e-3


@pytest.mark.parametrize("offset", [T / 2, 0.0])
def test_a_shell_on_the_linear_faces_of_a_block(offset):
    """A shell of 80 cells on a block of 16 hex8 as thin as it (which bend too little alone, 0.6 and 0.4 of the beam:
    the reference is the shell on the same mesh, whose nodes follow nodes), to 2e-2: measured 0.9908 and 0.9899. With
    the gradient of the faces, along their polygon: 0.480 and 0.771."""
    fine, same = (deflection(*bonded(slab(16, 2, 1, -T, T), strip(*cells, offset), (None, T)), "high.s1")
                  for cells in ((80, 3), (16, 2)))
    print(fine / same)
    assert abs(fine / same - 1.0) < 2e-2


def test_solids_apart():
    """Two slabs of hex8 of 2 cells through their height H = 0.05, 40 cells along the master and 120 along the slave,
    0.1 H, 0.5 H and H apart: the deflection over the beam of rigid arms is that of the slabs in contact (0.9814: the
    shear of hex8 of this size), to 6e-3: measured +1.8e-3, +4.0e-3 and +1.4e-3. With the gradient of the facets:
    -1.3e-3, -4.5e-2 and -1.1e-1."""
    height, ratios = 0.05, []
    for gap in (0.0, 0.1, 0.5, 1.0):
        setup, mesh = bonded(slab(40, 1, 2, 0.0, height), slab(120, 1, 2, (1.0 + gap) * height, height), (None, None))
        ratios.append(deflection(setup, mesh, "high.x1") / beam(height, height, (1.0 + gap) * height))
    print(ratios)
    assert np.abs(np.asarray(ratios) - ratios[0]).max() < 6e-3


def test_the_bonds_that_do_not_change():
    """Between solids in contact, and between solids apart on quadratic facets, the relation is that of the decision
    ``2026-12-13-bond``: no node but those of the facet that a node projects on, the weights N, or `_bond._blocks`; the
    facets of a plane model too."""
    for degree, gap in ((1, 0.0), (2, 0.0), (2, 0.05)):
        setup, _ = bonded(slab(4, 2, 1, 0.0, 0.1, degree), slab(6, 3, 1, 0.1 + gap, 0.1, degree), (None, None))
        bond, = setup.build().topology.bonds
        assert bond.arms is None
        N = bond.N[:, None, :, None] * np.eye(3)[None, :, None]
        assert (np.abs(bond.blocks - N).max() > 1e-3) == (gap > 0.0)
        if not gap:
            assert (bond.blocks == N).all()


# --------------------------------------------------------------------------------------------- rigid motions, supports
def wavy(nx, ny, z, height, kind="quad4"):
    """A surface curved both ways and skewed, about the height ``z``."""
    return patch(nx, ny, lambda s, t: (s, 0.7 * t + 0.1 * s * t, z + height * np.sin(2.0 * s + t) + 0.05 * s * t), kind)


@pytest.mark.parametrize("case", ["quad4 quad4", "tri3 quad4", "quad4 tri3", "quad4 on hex8", "hex8 on quad4",
                                  "quad4 on tet4", "quad4 quad8", "quad8 tri6", "quad8 on hex20",
                                  "hex8 hex8", "plane"])
def test_the_bonded_surfaces_have_the_rigid_motions_alone(case):
    """Surfaces that do not match, warped, their offset not uniform: K has the six rigid motions (the rotations of the
    nodes with them; three in plane) as its only motions without energy: eigenvalues below 1e-13 of the largest entry
    of K, the one after them above 1e-8 (measured 4e-16 at most and 2.7e-7 at least)."""
    low, _, high = case.replace(" on ", " / ").partition(" / " if " on " in case else " ")
    if case == "plane":
        bodies = rectangle(3, 1, 1.0, 0.2), rectangle(5, 1, 1.0, 0.2, origin=(0.0, 0.25))
        setup = Setup(combine(dict(zip(("low", "high"), bodies))))
        setup.material("m", E=E, nu=0.3)
        setup.elements("plane", formulation="plane_strain")
        setup.bond("glue", slave="high.y0", master="low.y1")
    else:
        if " on " in case:
            low, high = high, low
        bodies, thickness = [], []
        for kind, below in ((low, True), (high, False)):
            if kind in ("quad4", "tri3", "quad8", "tri6"):
                both = " on " not in case
                bodies.append(wavy(3 if below else 5, 2 if below else 4, 0.0 if below else 0.06, 0.1, kind) if both else
                              patch(3 if below else 5, 3, lambda s, t: (s, WIDTH * t, (-1.0 if below else 1.0) * (
                                  0.04 + 0.03 * s * t)), kind))
                thickness.append(0.05)
            else:
                body = box(3 if below else 5, 2 if below else 3, 1, 1.0, WIDTH, 0.1,
                           origin=(0.0, 0.0, -0.1 if below else 0.0), cell_type="tet4" if kind == "tet4" else "hex8")
                body = body.with_degree(2 if kind == "hex20" else 1)
                if case == "hex8 hex8" and not below:
                    x, y, z = body.nodes.T
                    body = Mesh(np.stack([x, y, z + 0.05 + 0.1 * x * y], axis=1), body.cells, body.node_sets)
                bodies.append(body)
                thickness.append(None)
        setup, _ = bonded(*bodies, thickness, nu=0.3, clamp="none")
    structure = setup.build()
    K = structure.stiffness().to_scipy().toarray()
    values = np.linalg.eigvalsh(K) / np.abs(K).max()
    count = 3 if case == "plane" else 6
    print(case, np.abs(values[:count]).max(), values[count])
    assert np.abs(values[:count]).max() < 1e-13 < 1e-8 < values[count]


@pytest.mark.parametrize("moved, rotations", [("low", True), ("high", True), ("low", False), ("high", False)])
def test_a_rigid_motion_of_one_skin_moves_the_other(moved, rotations):
    """The nodes of one skin, the master then the slave, given a rigid motion (their translations, with their rotations
    or without): the other one follows it, translations and rotations, to 1e-9 (measured 1e-13 at most). The slave that
    is prescribed pulls its master by the equations that fall on it."""
    setup, mesh = bonded(strip(6, 2, -T / 2), strip(10, 3, T / 2), nu=0.3, clamp="none")
    turn, shift = np.array([1e-3, -2e-3, 3e-3]), np.array([1e-3, 2e-3, -1e-3])
    u, nodes = shift + np.cross(turn, mesh.nodes), mesh.node_sets[moved]
    given = {c: np.where(np.isin(np.arange(mesh.n_nodes), nodes), u[:, k], 0.0) for k, c in enumerate("xyz")}
    given.update({f"r{c}": turn[k] for k, c in enumerate("xyz") if rotations})
    setup.displacement("motion", nodes, **given)
    got = solved(setup)
    assert relative(got[:, :3], u) < 1e-9 and relative(got[:, 3:], np.tile(turn, (mesh.n_nodes, 1))) < 1e-9


def test_a_clamp_that_turns():
    """The edges of both skins turned about y, each displaced by the turn of its half of the arm: the strip turns as a
    rigid body, the end falls by the angle times the length (1e-10, measured 1.2e-12). The lower one turned alone, the
    upper one held at rest: refused, the two faces cannot be joined."""
    def model(x):
        setup, mesh = bonded(strip(16, 2, -T / 2), strip(26, 3, T / 2), clamp="none")
        setup.displacement("low edge", "low.s0", **{**CLAMP, "ry": 1e-3, "x": -x})
        setup.displacement("high edge", "high.s0", **{**CLAMP, "ry": 1e-3 if x else 0.0, "x": x})
        return setup, mesh

    setup, mesh = model(1e-3 * T / 2)
    u = solved(setup)[mesh.node_sets["low.s1"], 2]
    print(np.abs(u / -1e-3 - 1.0).max())
    assert np.abs(u / -1e-3 - 1.0).max() < 1e-10
    with raises(ValueError, "impose on its slave and on its master displacements that it cannot join"):
        model(0.0)[0].build()


def with_reference(setup, point):
    """The same declarations on the mesh with one node more, the node set "RP", at ``point``."""
    mesh = setup.mesh
    mesh = Mesh(np.vstack([mesh.nodes, [point]]), mesh.cells, {**mesh.node_sets, "RP": [mesh.n_nodes]},
                element_sets=mesh.element_sets, facet_sets=mesh.facet_sets)
    again = Setup(mesh)
    for d in setup._declarations.values():
        getattr(again, d.kind)(d.name, **d.given, **d.values)
    return again


@pytest.mark.parametrize("gap", [0.0, 1e-3, 0.05])
def test_a_rigid_connection_of_both_faces_of_a_bond(gap):
    """The end of two blocks bonded on each other, ``gap`` apart, all its nodes tied to a reference node by one rigid
    connection, which carries the load: the equations of the bond at the nodes of the end are those of the connection
    and are left out, whatever the gap: as many unknowns as in contact, the deflection off by less than 3 gap / height
    (measured 2.6e-3 and 0.121). Read e apart they would hold the rotation of the reference node: refused before."""
    def model(gap):
        setup, _ = bonded(slab(4, 2, 1, 0.0, 0.5), slab(6, 3, 1, 0.5 + gap, 0.5), (None, None), nu=0.3)
        again = with_reference(setup, (1.0, WIDTH / 2, 0.5))
        again.connection("end", nodes=["low.x1", "high.x1"], reference="RP", kind="rigid")
        again.force("load", "RP", z=1.0)
        structure = again.build()
        return structure.dofmap.n_free, float(solved(again)[-1, 2])

    (n, u), (m, v) = model(0.0), model(gap)
    assert n == m and abs(v / u - 1.0) <= 3.0 * gap / 0.5


@pytest.mark.parametrize("exchanged", [False, True])
@pytest.mark.parametrize("gap", [0.04, 0.1])
@pytest.mark.parametrize("kind", ["blocks", "skins"])
def test_a_face_held_across_a_bond_holds_the_other(kind, gap, exchanged):
    """A square patch of half side 0.05 whose one face is held in translation, the other on a rigid connection whose
    reference node is held in translation: the bond holds its rotation, whether the faces are nearer or farther than the
    arms of the patch, the master held or the slave, so that a moment on it goes to the reactions alone (the refusal of
    any model, which says what to do). Where the master is a skin whose nodes are held but their rotations, the
    equations of the corners, on the held nodes, hold it: combined in the least squares with those that read the
    rotations of the skin, they let it turn (4.5e-9 rad, the corners open by the whole motion of the slave). The rule
    that leaves out the equations of `test_a_rigid_connection_of_both_faces_of_a_bond` reads theta x e: a rotation times
    any arm shorter than e, as first written, lost the bond here (a mechanism for the skins)."""
    if kind == "skins":
        low, high = (Mesh(strip(n, n, z).nodes * [0.1, 0.5, 1.0] - [0.05, 0.05, 0.0], strip(n, n).cells,
                          {"all": np.arange((n + 1)**2)}) for n, z in ((3, 0.0), (4, gap)))
        faces, thickness = ("low.all", "high.all"), (0.01, 0.01)
    else:
        low = box(3, 3, 2, 0.1, 0.1, 0.1, origin=(-0.05, -0.05, -0.1))
        high = box(4, 4, 2, 0.1, 0.1, 0.1, origin=(-0.05, -0.05, gap))
        faces, thickness = ("low.z1", "high.z0"), (None, None)
    for held in (0, 1):
        setup, mesh = bonded(low, high, thickness, nu=0.3, clamp="none", exchanged=exchanged)
        setup = with_reference(setup, (0.0, 0.0, 0.0 if held else gap))
        setup.connection("rigid", nodes=faces[1 - held], reference="RP", kind="rigid")
        setup.displacement("face", nodes=faces[held], x=0.0, y=0.0, z=0.0)
        setup.displacement("pivot", nodes="RP", x=0.0, y=0.0, z=0.0)
        setup.force("moment", nodes="RP", rx=1.0, ry=0.5)
        with raises(ValueError, "the force would only go to the reactions: load a dof"):
            setup.build()


@pytest.mark.parametrize("gap", [0.0, 1e-3, 0.05])
def test_blocks_apart_under_one_rigid_connection(gap):
    """Three blocks of different meshes around a corner, ``gap`` apart, bonded two by two, the top of the three on one
    rigid connection, two bonds reading its equations: as many unknowns as in contact, the displacement of the reference
    node off by less than 3 gap (measured 1.9e-4 and 9.8e-3)."""
    def model(gap):
        mesh = combine({"a": box(2, 2, 2), "b": box(3, 1, 2, origin=(1.0 + gap, 0.0, 0.0)),
                        "c": box(1, 3, 2, origin=(0.0, 1.0 + gap, 0.0))})
        setup = Setup(mesh)
        setup.material("m", E=E, nu=0.3)
        setup.bond("ab", slave="b.x0", master="a.x1")
        setup.bond("ac", slave="a.y1", master="c.y0")
        setup = with_reference(setup, (0.5, 0.5, 1.2))
        setup.connection("top", nodes=["a.z1", "b.z1", "c.z1"], reference="RP", kind="rigid")
        setup.displacement("clamp", nodes="a.z0", x=0.0, y=0.0, z=0.0)
        setup.force("load", nodes="RP", x=1.0, y=0.5, z=-1.0)
        return setup.build().dofmap.n_free, solved(setup)[-1]

    (n, u), (m, v) = model(0.0), model(gap)
    print(n, m, relative(v, u))
    assert n == m and relative(v, u) <= 3.0 * gap


def test_the_outer_skins_of_three_under_a_rigid_connection():
    """Three skins bonded in a chain, the ends of the two outer ones on one rigid connection, that of the middle one
    free: at these nodes the two bonds leave the rotation of the connection times the sum of their offsets, 0 = 0 in
    contact. The beam of 3 t, to 3e-3 (measured 1.0018)."""
    mesh = combine({"a": strip(16, 2, 0.0), "b": strip(26, 3, T), "c": strip(20, 3, 2 * T)})
    setup = Setup(mesh)
    setup.material("m", E=E, nu=0.0)
    setup.elements("skins", formulation="shell", thickness=T)
    setup.bond("low", slave="b", master="a")
    setup.bond("high", slave="c", master="b")
    setup.displacement("clamp", nodes=["a.s0", "b.s0", "c.s0"], **CLAMP)
    setup = with_reference(setup, (1.0, WIDTH / 2, T))
    setup.connection("end", nodes=["a.s1", "c.s1"], reference="RP", kind="rigid")
    setup.force("load", "RP", z=1.0)
    ratio = solved(setup)[-1, 2] * 3.0 * E * WIDTH * (3.0 * T)**3 / 12.0
    print(ratio)
    assert abs(ratio - 1.0) < 3e-3


@pytest.mark.parametrize("ends", [["low.s1", "high.s1"], ["low.s1"], ["high.s1"]])
def test_skins_under_a_rigid_connection(ends):
    """The end of both skins, or of one of them, rigid and loaded by its reference node: the beam of 2 t, to 2e-3
    (measured 0.9993 for the three)."""
    setup, _ = bonded(strip(16, 2, -T / 2), strip(26, 3, T / 2))
    again = with_reference(setup, (1.0, WIDTH / 2, 0.0))
    again.connection("end", nodes=ends, reference="RP", kind="rigid")
    again.force("load", "RP", z=1.0)
    assert abs(solved(again)[-1, 2] / beam(T, T) - 1.0) < 2e-3


# --------------------------------------------------------------------------------------------- derivatives, messages
def test_the_derivatives_and_the_batches():
    """The deflection of the skins: ``jax.grad`` in each thickness and in E against centred finite differences (1e-6,
    measured 7e-8 at most), ``jax.vmap`` over a thickness against the loop (1e-11, measured 4e-13), ``jax.jit``. The
    relations do not depend on the values: the gap of the two surfaces is that of the mesh."""
    setup, mesh = bonded(strip(8, 2, -T / 2), strip(13, 3, T / 2))
    w = jnp.asarray(end(mesh, mesh.node_sets["low.s1"]))
    setup.force("end", np.arange(mesh.n_nodes), z=np.asarray(w))
    structure = setup.build()

    def tip(values):
        return w @ dj.analysis.static_analysis(structure, values, tol=1e-10).displacement[:, 2]

    for key, at in (("low.thickness", T), ("high.thickness", T), ("m.E", E)):
        step = 1e-4 * at
        slope = (tip({key: at + step}) - tip({key: at - step})) / (2.0 * step)
        assert abs(jax.grad(lambda x: tip({key: x}))(at) / slope - 1.0) < 1e-6
    values = jnp.array([0.015, 0.02, 0.03])
    batch = jax.vmap(lambda t: tip({"high.thickness": t}))(values)
    assert relative(batch, [tip({"high.thickness": t}) for t in values]) < 1e-11
    assert abs(jax.jit(tip)({"m.E": E}) / tip({}) - 1.0) < 1e-11


def test_the_coordinates_under_shells():
    """`Structure.with_nodes` with two skins: the same coordinates and a translation leave the arms as they are; a
    uniform scale lengthens them, and the coefficients of the rotations with them: refused, as a stretch; between solids
    apart the scale is right, as before."""
    skins = bonded(strip(4, 2, -T / 2), strip(6, 3, T / 2))[0].build()
    blocks = bonded(slab(4, 2, 1, 0.0, 0.1), slab(6, 3, 1, 0.12, 0.1), (None, None))[0].build()
    for structure in (skins, blocks):
        x = np.asarray(structure.mesh.nodes)
        structure.with_nodes(x)
        structure.with_nodes(x + np.array([1.0, -2.0, 0.5]))
        with raises(ValueError, "bonds ['glue']"):
            structure.with_nodes(x * np.array([1.2, 1.0, 1.0]))
    blocks.with_nodes(2.0 * np.asarray(blocks.mesh.nodes))
    with raises(ValueError, "bonds ['glue']"):
        skins.with_nodes(2.0 * np.asarray(skins.mesh.nodes))


def test_a_bond_goes_through_pickle_with_its_arms():
    """The structure of a bond goes through pickle with the arms of its bond (exact: the same sparse arms after
    ``with_nodes`` of the same coordinates)."""
    setup, _ = bonded(slab(4, 2, 1, 0.0, 0.1), slab(6, 3, 1, 0.12, 0.1), (None, None))
    structure = setup.build()
    bond, = structure.topology.bonds
    x = np.asarray(structure.mesh.nodes)
    again = pickle.loads(pickle.dumps(structure))
    again.with_nodes(x)
    assert (again.topology.bonds[0].arms != bond.arms).nnz == 0


def test_two_shells_held_on_a_line_each_are_asked_for_their_rotations():
    """Two shells 0.04 apart, each held on its edge y = 0 by one rigid motion (a translation, and 3e-4 about y): the
    translations of a line do not say how the ends turn about it, and the values are refused, the message saying to
    give the rotations of these nodes (it said to give values that agree, which they do); with them, accepted."""
    setup, mesh = bonded(strip(3, 2, 0.0), strip(4, 3, 0.04), nu=0.3, clamp="none")
    motion = np.array([1e-5, -2e-5, 3e-5]) + np.cross([0.0, 3e-4, 0.0], mesh.nodes - [0.0, 0.1, 0.02])
    for rotations in ({}, {"rx": 0.0, "ry": 3e-4, "rz": 0.0}):
        for part in ("low", "high"):
            setup.displacement(f"end {part}", nodes=f"{part}.s0", **dict(zip("xyz", motion.T)), **rotations)
        if not rotations:
            with raises(ValueError, "the values given to the ends do not say how they turn: give the rotations"):
                setup.build()
            setup, mesh = bonded(strip(3, 2, 0.0), strip(4, 3, 0.04), nu=0.3, clamp="none")
    setup.build()


def warnings(caplog, setup) -> list:
    caplog.clear()
    with caplog.at_level(logging.WARNING, BOND):
        setup.build()
    return [r.getMessage() for r in caplog.records]


def test_what_is_said_of_the_rotations(caplog):
    """Skins tied over an area, in any mesh: nothing at WARNING level (the offset of a shell is not a wrong pairing). A
    shell tied along one line of nodes: a hinge, said with the count. A beam that ends on a tied node of a solid: its
    rotation is not tied, said too."""
    assert not warnings(caplog, bonded(strip(4, 2, -T / 2), strip(30, 6, T / 2))[0])
    low, high = strip(4, 2, 0.0), strip(4, 2, T)
    high = Mesh(high.nodes + np.array([1.0, 0.0, 0.0]), high.cells, high.node_sets)
    setup, _ = bonded(low, high)
    said = warnings(caplog, setup)
    assert any("3 of the nodes it ties are of shells none of whose facets is tied by all its nodes" in text
               and "a hinge" in text for text in said)
    block, plate = slab(2, 2, 1, -0.1, 0.1), slab(3, 3, 1, 0.0, 0.1)
    mesh = combine({"low": block, "high": plate})
    foot = int(mesh.node_sets["low.z1"][0])
    mesh = Mesh(np.vstack([mesh.nodes, [[0.0, -0.5, 0.0]]]), {**mesh.cells, "beam2": [[foot, mesh.n_nodes]]},
                mesh.node_sets)
    setup = Setup(mesh)
    setup.material("m", E=E, nu=0.3)
    setup.elements("post", cells=[mesh.n_cells - 1], formulation="beam", area=1e-4, inertia_y=1e-9, inertia_z=1e-9,
                   torsion=2e-9, orientation=(1.0, 0.0, 0.0))
    setup.bond("glue", slave="high.z0", master="low.z1")
    said = warnings(caplog, setup)
    assert len(said) == 1 and "1 of the nodes it ties have rotations that are not those of its shells" in said[0]


@pytest.mark.parametrize("body, gap, size, far", [
    ("skin", T, 30, False), ("skin", 0.1, 10, True), ("skin", 0.5, 10, True), ("block", T / 2.0, 30, False),
    ("block", 0.5, 10, True)])
def test_skins_far_from_their_master_are_said(caplog, body, gap, size, far):
    """A skin whose faces touch those of its master, on facets as small as 1.7 t: nothing at WARNING level, its middle
    surface is off by its thickness alone. The same one farther than half its facets and than 1.5 times that arm, all
    its nodes at one distance: said (silent before, the smallest distance taken for the thickness)."""
    low = strip(10, 2) if body == "skin" else slab(10, 2, 1, -0.1, 0.1)
    said = warnings(caplog, bonded(low, strip(size, size // 5, gap), (T if body == "skin" else None, T))[0])
    assert len(said) == far and all(f"farther than half the size of their facets, up to {gap}" in text for text in said)


@pytest.mark.parametrize("master, slave, coarse", [
    ((25, "quad4"), (15, "quad4"), False), ((20, "quad4"), (10, "quad4"), True),
    ((25, "quad4"), (15, "quad8"), False), ((20, "quad4"), (10, "quad8"), True),
    ((10, "quad8"), (15, "quad4"), False), ((10, "quad8"), (10, "quad4"), True),
    ((20, "quad8"), (15, "quad8"), False), ((20, "quad8"), (10, "quad8"), True)])
def test_a_slave_much_coarser_than_its_master_is_said(caplog, master, slave, coarse):
    """Facets of the slave less than 1.75 times as long as the distance between the nodes of the master (2.8 between
    quadratic facets): nothing at WARNING level. Longer, the nodes of the master between those of the slave are tied to
    nothing (figures of `dyna_jax.model._bond._COARSE`): said, with the advice to exchange the two; blocks: never."""
    low, high = (strip(n, n // 5, z, kind) for (n, kind), z in ((master, 0.0), (slave, T)))
    said = warnings(caplog, bonded(low, high)[0])
    assert len(said) == coarse and all("exchange slave= and master=" in text for text in said)
    if master[1] == slave[1] == "quad4":
        blocks = bonded(slab(master[0], 2, 1, -0.1, 0.1), slab(slave[0], 2, 1, 0.0, 0.1), (None, None))[0]
        assert not warnings(caplog, blocks)
