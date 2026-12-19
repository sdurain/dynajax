"""The pressures and the gravities of a ``Setup`` (step B′ of the plan of the app
``docs/plans/2026-11-21-mise-en-donnees.md``): their loads in ``Structure.load`` and the equilibrium, against exact
solutions.

* A uniform pressure on the whole skin of a body held without constraint (isostatic supports) gives the uniform
  stress sigma = -p everywhere, to round-off, for the eight cell types (the four planar ones in plane strain, plane
  stress and axisymmetry), on meshes whose nodes are moved (curved facets), with zero reactions.
* Lamé: a thick tube in axisymmetry under inner and outer pressures, its ends held along the axis (plane strain):
  the radial displacement and the stresses converge to the closed form, at the rate of the elements.
* A column under its own weight: the reaction equals the weight for the eight cell types (and in axisymmetry, and
  with the thickness of a plane model); with the displacement of the exact solution on its base, the quadratic
  cells give the exact displacement and a stress exactly linear in the height.
* The values of the pressures and of the gravities (p, g, rho, the thickness, a field of p per cell): ``jax.vmap``
  equals a loop, ``jax.grad`` equals central differences, ``jax.jacfwd`` equals ``jax.jacrev``; the load is linear
  in them; new values never compile again; the loads follow ``with_nodes`` (the shape derivatives).
"""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.model import Mesh, Setup
from helpers import relative_error

E, NU = 1000.0, 0.3
PLANAR = ["quad4", "tri3", "quad8", "tri6"]
SOLID = ["hex8", "tet4", "hex20", "tet10"]
LINEAR = {"hex20": "hex8", "tet10": "tet4", "quad8": "quad4", "tri6": "tri3"}
CASES = [(t, None) for t in SOLID] + [(t, h) for t in PLANAR for h in ("plane_strain", "plane_stress", "axisymmetric")]


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def solid_mesh(cell_type, n, size, origin=None, jitter=0.0, inner=False, seed=3):
    """A box or a rectangle of ``cell_type`` cells, with an element set ``BODY`` of every cell; every node moved at
    random by ``jitter`` times a cell (curved facets), or the inner ones only with ``inner``."""
    planar = cell_type in PLANAR
    origin = origin or (0.0,) * len(n)
    linear = LINEAR.get(cell_type, cell_type)
    mesh = rectangle(*n, *size, origin=origin, cell_type=linear) if planar else \
        box(*n, *size, origin=origin, cell_type=linear)
    mesh = mesh.with_degree(2) if cell_type in LINEAR else mesh
    if jitter:
        d = len(n)
        nodes = mesh.nodes.copy()
        low, high = np.array(origin), np.array(origin) + size
        moved = np.ones(len(nodes), bool) if not inner else \
            np.all((nodes[:, :d] > low + 1e-9) & (nodes[:, :d] < high - 1e-9), axis=1)
        step = jitter * np.array(size) / np.array(n)
        nodes[moved, :d] += step * np.random.default_rng(seed).uniform(-1.0, 1.0, (moved.sum(), d))
        mesh = Mesh(nodes, mesh.cells, mesh.node_sets)
    return mesh.with_sets(element_sets={"BODY": np.arange(mesh.n_cells)})


def nearest(mesh, point):
    """The node nearest to ``point``, as a region of one node."""
    return [int(np.argmin(np.linalg.norm(mesh.nodes[:, :len(point)] - np.asarray(point), axis=1)))]


# ------------------------------------------------------------------------------------- a uniform pressure
@pytest.mark.parametrize("cell_type, hypothesis", CASES)
def test_a_uniform_pressure_gives_a_uniform_stress(cell_type, hypothesis):
    """A pressure p on every facet of the skin (``facets="BODY"``, an element set: its skin) of a body held by
    isostatic supports: sigma = -p I at every point and every node, to round-off (sigma_zz = -2 nu p in plane strain,
    0 in plane stress), on a mesh whose every node is moved (curved facets; in axisymmetry a tube, its axis away), by a
    direct solve and by ``static_analysis``; the supports take nothing. In plane, the thickness changes the load, not
    the stress."""
    p = 2.5
    planar = cell_type in PLANAR
    n, size = ((3, 2), (0.6, 0.4)) if planar else ((3, 2, 2), (0.6, 0.4, 0.4))
    origin = (0.5, 0.0) if hypothesis == "axisymmetric" else None
    mesh = solid_mesh(cell_type, n, size, origin=origin, jitter=0.1)
    setup = Setup(mesh)
    setup.material("steel", E=E, nu=NU)
    setup.elements("body", formulation=hypothesis,
                   **({"thickness": 0.3} if hypothesis in ("plane_strain", "plane_stress") else {}))
    o = np.asarray(origin or (0.0,) * len(n))
    if not planar:
        setup.displacement("origin", nodes=nearest(mesh, o), x=0.0, y=0.0, z=0.0)
        setup.displacement("along_x", nodes=nearest(mesh, o + [0.6, 0, 0]), y=0.0, z=0.0)
        setup.displacement("along_y", nodes=nearest(mesh, o + [0, 0.4, 0]), z=0.0)
    elif hypothesis == "axisymmetric":
        setup.displacement("origin", nodes=nearest(mesh, o), y=0.0)
    else:
        setup.displacement("origin", nodes=nearest(mesh, o), x=0.0, y=0.0)
        setup.displacement("along_x", nodes=nearest(mesh, o + [0.6, 0]), y=0.0)
    setup.pressure("outside", facets="BODY", p=p)
    structure = setup.build()

    expected = -p * np.eye(3)
    expected[2, 2] = {"plane_strain": -2 * NU * p, "plane_stress": 0.0}.get(hypothesis, -p)
    K, f = structure.stiffness(), structure.load()
    u = structure.dofmap.expand(dj.linalg.factorize(K).solve(f))
    state = structure.stress_state(u)
    points = np.concatenate([np.asarray(s).reshape(-1, 3, 3) for s in state.point_stress])
    assert np.abs(points - expected).max() < 1e-12 * p
    assert np.abs(np.asarray(state.stress) - expected).max() < 1e-12 * p
    result = dj.analysis.static_analysis(structure)
    assert relative_error(result.displacement, u) < 1e-9
    assert np.abs(result.reactions).max() < 1e-9 * np.abs(structure.dofmap.expand(f)).max()


@pytest.mark.parametrize("cells", ["hex8 and tet4", "quad8 and tri6"])
def test_a_pressure_on_facets_of_two_types(cells):
    """A mesh of two cell types, whose skin holds two facet types (quad4 and tri3) or one (line3, of both), under a
    uniform pressure: sigma = -p I at every point, to round-off; the load of each facet type is computed apart."""
    p = 1.5
    if cells == "hex8 and tet4":
        mesh = box(3, 2, 2, 0.6, 0.4, 0.4, tet_from_x=0.3)
    else:
        mesh = rectangle(3, 2, 0.6, 0.4, tri_from_x=0.3).with_degree(2)
    mesh = mesh.with_sets(element_sets={"BODY": np.arange(mesh.n_cells)})
    setup = Setup(mesh)
    setup.material("steel", E=E, nu=NU)
    setup.elements("body", formulation=None if "hex8" in cells else "plane_strain")
    if "hex8" in cells:
        setup.displacement("origin", nodes=nearest(mesh, [0, 0, 0]), x=0.0, y=0.0, z=0.0)
        setup.displacement("along_x", nodes=nearest(mesh, [0.6, 0, 0]), y=0.0, z=0.0)
        setup.displacement("along_y", nodes=nearest(mesh, [0, 0.4, 0]), z=0.0)
    else:
        setup.displacement("origin", nodes=nearest(mesh, [0, 0]), x=0.0, y=0.0)
        setup.displacement("along_x", nodes=nearest(mesh, [0.6, 0]), y=0.0)
    setup.pressure("outside", facets="BODY", p=p)
    structure = setup.build()
    types = [ref.name for _, ref, _, _ in structure.topology.pressures]
    assert types == (["quad4", "tri3"] if "hex8" in cells else ["line3"])
    u = structure.dofmap.expand(dj.linalg.factorize(structure.stiffness()).solve(structure.load()))
    points = np.concatenate([np.asarray(s)[..., :2, :2].reshape(-1, 2, 2) if "quad8" in cells else
                             np.asarray(s).reshape(-1, 3, 3) for s in structure.stress_state(u).point_stress])
    assert np.abs(points + p * np.eye(points.shape[-1])).max() < 1e-12 * p


def test_the_load_of_a_pressure():
    """The load of a pressure on the faces of a box: on the face x = 1 alone the total is -p A e_x, on the closed
    skin zero, and sum x_a . f_a = -3 p V (the divergence theorem); a field of p per cell takes the value of the cell
    of each facet (the others do not count), and the load is linear in it; a negative p pulls."""
    mesh = solid_mesh("hex20", (3, 2, 2), (0.6, 0.4, 0.4), jitter=0.1, inner=True)
    setup = Setup(mesh)
    setup.material("steel", E=E, nu=NU)
    setup.pressure("end", facets="x1", p=3.0)
    setup.pressure("skin", facets="BODY", p=2.0)
    structure = setup.build()
    load = lambda values: np.asarray(structure.dofmap.expand(structure.load(values)))
    end = load({"skin.p": 0.0})
    assert relative_error(end.sum(0), [-3.0 * 0.4 * 0.4, 0.0, 0.0]) < 1e-13
    assert not end[np.setdiff1d(np.arange(mesh.n_nodes), mesh.node_sets["x1"])].any()
    skin = load({"end.p": 0.0})
    assert np.abs(skin.sum(0)).max() < 1e-14
    assert np.einsum("ai,ai", mesh.nodes, skin) == pytest.approx(-3 * 2.0 * 0.6 * 0.4 * 0.4, rel=1e-13)
    assert relative_error(load(None), end + skin) < 1e-14
    cells = np.unique(structure.topology.pressures[0][3])            # the cells of the facets of "end"
    field = np.full(mesh.n_cells, 1e3)                               # elsewhere: not counted
    field[cells] = 3.0
    assert relative_error(load({"skin.p": 0.0, "end.p": field}), end) < 1e-14
    field[cells] = 1.0 + np.arange(cells.size)
    one_by_one = sum(load({"skin.p": 0.0, "end.p": np.where(np.arange(mesh.n_cells) == c, field, 0.0)})
                     for c in cells)
    assert relative_error(load({"skin.p": 0.0, "end.p": field}), one_by_one) < 1e-13
    assert relative_error(load({"skin.p": 0.0, "end.p": -3.0}), -end) < 1e-14


# ------------------------------------------------------------------------------------- Lamé
def lame(cell_type, nx, a=1.0, b=2.0, h=0.25, inner=3.0, outer=1.0):
    """A tube a <= r <= b in axisymmetry under the pressures ``inner`` and ``outer``, its ends held along the axis:
    the structure, its solution, and the closed form (r -> u_r, sigma_rr, sigma_tt, sigma_zz)."""
    mesh = solid_mesh(cell_type, (nx, max(1, nx // 4)), (b - a, h), origin=(a, 0.0))
    setup = Setup(mesh)
    setup.material("steel", E=E, nu=NU)
    setup.elements("tube", formulation="axisymmetric")
    setup.displacement("ends", nodes=["y0", "y1"], y=0.0)
    setup.pressure("inner", facets="x0", p=inner)
    setup.pressure("outer", facets="x1", p=outer)
    structure = setup.build()
    A = (inner * a ** 2 - outer * b ** 2) / (b ** 2 - a ** 2)
    B = (inner - outer) * a ** 2 * b ** 2 / (b ** 2 - a ** 2)
    exact = lambda r: ((1 + NU) / E * ((1 - 2 * NU) * A * r + B / r), A - B / r ** 2, A + B / r ** 2,
                       2 * NU * A + 0 * r)
    return mesh, structure, dj.analysis.static_analysis(structure), exact


@pytest.mark.parametrize("cell_type, rate, bound", [("quad4", 2, 1e-3), ("quad8", 3, 1e-6), ("tri6", 3, 1e-4)])
def test_lame_in_axisymmetry(cell_type, rate, bound):
    """Lamé's tube: the radial displacement at the nodes converges at the rate of the elements (h^2 linear, h^3
    quadratic at least), the stresses at the points too; the axial displacement is zero (to the error). The radial load
    of each pressure is p 2 pi r h, exactly, and the axial reactions of the two ends balance."""
    errors, stresses = [], []
    for nx in (8, 16):
        mesh, structure, result, exact = lame(cell_type, nx)
        u_r = exact(mesh.nodes[:, 0])[0]
        errors.append(relative_error(result.displacement[:, 0], u_r))
        assert np.abs(result.displacement[:, 1]).max() < bound * np.abs(u_r).max()      # 0 but by the triangles
        state = structure.stress_state(result.displacement)
        worst = 0.0
        for ref, conn, sigma in zip(structure.topology.references, structure.topology.connectivities,
                                    state.point_stress):
            _, s_rr, s_tt, s_zz = exact(np.einsum("qa,ca->cq", ref.N, mesh.nodes[conn][..., 0]))
            diagonal = np.stack([np.asarray(sigma)[..., i, i] for i in range(3)], -1)
            worst = max(worst, np.abs(diagonal - np.stack([s_rr, s_zz, s_tt], -1)).max() / 3.0)
        stresses.append(worst)
        f = np.asarray(structure.dofmap.expand(structure.load({"outer.p": 0.0})))
        assert f[:, 0].sum() == pytest.approx(3.0 * 2 * np.pi * 1.0 * 0.25, rel=1e-13)
        f = np.asarray(structure.dofmap.expand(structure.load({"inner.p": 0.0})))
        assert f[:, 0].sum() == pytest.approx(-1.0 * 2 * np.pi * 2.0 * 0.25, rel=1e-13)
        assert abs(float(result.reactions[:, 1].sum())) < 1e-9 * np.abs(result.reactions).max()
    assert errors[0] / errors[1] > 0.8 * 2 ** rate and errors[1] < bound, errors
    assert stresses[0] / stresses[1] > 0.8 * 2 ** (rate - 1) and stresses[1] < (0.06 if rate == 2 else 2e-3), \
        stresses


# ------------------------------------------------------------------------------------- a column under its weight
RHO, G = 2.0, 10.0                                   # rho g = 20


def column(cell_type, hypothesis=None, thickness=None, exact_base=False, a=0.2, L=1.0):
    """A column of height L on its base, its section a x a (a in plane, the radius a in axisymmetry), under its own
    weight along -z (-y in plane), the base held along the height, the planes x = 0 and y = 0 of symmetry. With
    ``exact_base``, the base takes the displacement of the exact solution, whose stress is -rho g (L - z) along the
    height and zero across it. Returns the mesh, the structure, its solution and the exact displacement."""
    planar = cell_type in PLANAR
    mesh = solid_mesh(cell_type, (2, 4), (a, L)) if planar else solid_mesh(cell_type, (2, 2, 4), (a, a, L))
    setup = Setup(mesh)
    setup.material("concrete", E=E, nu=NU, rho=RHO)
    setup.elements("column", formulation=hypothesis,
                   **({} if thickness is None else {"thickness": thickness}))
    height = "z" if not planar else "y"
    E_, nu_ = (E / (1 - NU ** 2), NU / (1 - NU)) if hypothesis == "plane_strain" else (E, NU)
    x = mesh.nodes
    up = x[:, 2] if not planar else x[:, 1]
    across = (x[:, 0] ** 2 + x[:, 1] ** 2) if not planar else x[:, 0] ** 2
    u = np.zeros((mesh.n_nodes, 2 if planar else 3))
    u[:, 0] = nu_ * RHO * G / E_ * (L - up) * x[:, 0]
    if not planar:
        u[:, 1] = nu_ * RHO * G / E_ * (L - up) * x[:, 1]
    u[:, -1] = -RHO * G / E_ * (L * up - up ** 2 / 2) + nu_ * RHO * G / (2 * E_) * across
    base = mesh.node_sets["z0" if not planar else "y0"]
    setup.displacement("base", nodes=base, **{height: u[:, -1] if exact_base else 0.0})
    setup.displacement("symmetry_x", nodes="x0", x=0.0)
    if not planar:
        setup.displacement("symmetry_y", nodes="y0", y=0.0)
    setup.gravity("weight", **{height: -G})
    structure = setup.build()
    return mesh, structure, dj.analysis.static_analysis(structure), u


@pytest.mark.parametrize("cell_type, hypothesis", [(t, None) for t in SOLID] +
                         [(t, h) for t in PLANAR for h in ("plane_strain", "axisymmetric")])
def test_the_reaction_of_a_column_is_its_weight(cell_type, hypothesis):
    """The reactions of the base sum to the weight rho g V, with V the volume (a^2 L; a L t in plane; pi a^2 L in
    axisymmetry, the whole revolution); the reactions across balance (but in axisymmetry, where the radial forces are
    rings); the load sums to the weight."""
    thickness = 0.5 if hypothesis == "plane_strain" else None
    mesh, structure, result, _ = column(cell_type, hypothesis, thickness)
    volume = {None: 0.2 * 0.2 * 1.0, "plane_strain": 0.2 * 1.0 * 0.5, "axisymmetric": np.pi * 0.2 ** 2}[hypothesis]
    weight = RHO * G * volume
    reactions = np.asarray(result.reactions)
    assert reactions[:, -1].sum() == pytest.approx(weight, rel=1e-10)
    if hypothesis != "axisymmetric":
        assert np.abs(reactions[:, :-1].sum(0)).max() < 1e-10 * weight
    external = np.asarray(structure._external(structure.values))           # on every dof, the base too
    assert external[:, -1].sum() == pytest.approx(-weight, rel=1e-13)
    assert not external[:, :-1].any()


@pytest.mark.parametrize("cell_type, hypothesis", [(t, None) for t in ("hex20", "tet10")] +
                         [(t, h) for t in ("quad8", "tri6") for h in ("plane_strain", "plane_stress",
                                                                     "axisymmetric")])
def test_a_column_under_its_weight_has_an_exactly_linear_stress(cell_type, hypothesis):
    """With the displacement of the exact solution on its base, the quadratic cells give it exactly: the displacement
    at every node, and the stress -rho g (L - z) along the height, zero across, at every point, to round-off."""
    mesh, structure, result, u = column(cell_type, hypothesis, exact_base=True)
    assert relative_error(result.displacement, u) < 1e-9
    K, f = structure.stiffness(), structure.load()                      # K u_f = f, the base displacement lifted
    held = structure.topology.prescribed.reshape(u.shape)
    direct = np.where(held, u, structure.dofmap.expand(dj.linalg.factorize(K).solve(f)))
    assert relative_error(direct, u) < 1e-12
    state = structure.stress_state(direct)
    planar = cell_type in PLANAR
    axis = 1 if planar else 2
    for ref, conn, (_, dV), sigma in zip(structure.topology.references, structure.topology.connectivities,
                                         structure.geometry, state.point_stress):
        heights = np.einsum("qa,ca->cq", ref.N, mesh.nodes[conn][..., axis])
        expected = np.zeros(sigma.shape)
        expected[..., axis, axis] = -RHO * G * (1.0 - heights)
        if hypothesis == "plane_strain":
            expected[..., 2, 2] = NU * expected[..., axis, axis]
        assert np.abs(np.asarray(sigma) - expected).max() < 1e-12 * RHO * G
    weight = RHO * G * {None: 0.04, "plane_strain": 0.2, "plane_stress": 0.2, "axisymmetric": np.pi * 0.04}[hypothesis]
    assert float(result.reactions[:, -1].sum()) == pytest.approx(weight, rel=1e-10)


def test_gravities_add_up_and_need_rho_on_their_cells_only():
    """Two gravities on overlapping cells add up; a material without rho is allowed outside the cells of a gravity
    (not under it: refused by the build), and the load is rho g t times the area of the cells under each."""
    mesh = solid_mesh("quad4", (4, 2), (1.0, 0.5))
    left = mesh.cells_where(lambda x, y, z: x < 0.5)
    setup = Setup(mesh)
    setup.material("steel", E=E, nu=NU, rho=3.0)
    setup.assign("steel", cells=left)
    setup.material("foam", E=E / 100, nu=0.1)
    setup.assign("foam", cells=np.setdiff1d(np.arange(mesh.n_cells), left))        # the right half
    setup.elements("plate", formulation="plane_stress", thickness=0.1)
    setup.displacement("held", nodes="x0", x=0.0, y=0.0)
    setup.gravity("weight", cells=left, y=-10.0)
    setup.gravity("spin", cells=left[:2], x=4.0, y=-1.0)
    structure = setup.build()
    load = np.asarray(structure._external(structure.values))
    area = 0.5 * 0.5 / left.size                                     # of each cell
    assert relative_error(load.sum(0), 3.0 * 0.1 * area * np.array([4.0 * 2, -10.0 * left.size - 1.0 * 2])) < 1e-14
    assert not load[np.setdiff1d(np.arange(mesh.n_nodes), mesh.nodes_of(left))].any()
    with raises(ValueError, "the materials ['foam'] have no rho"):
        structure.mass()
    setup.gravity("spin", y=-1.0)
    with raises(ValueError, "gravity 'spin': the materials ['foam'] of its cells have no rho"):
        setup.build()


def test_what_the_build_refuses():
    """In axisymmetry x is the radius: a gravity along x is refused at the build, along y it is the weight. A pressure
    or a gravity whose every dof is prescribed is refused, as a force: its load would only go to the reactions; one
    free component is enough."""
    mesh = solid_mesh("quad4", (2, 2), (1.0, 1.0))
    setup = Setup(mesh)
    setup.material("steel", E=E, nu=NU, rho=1.0)
    setup.elements("all", formulation="axisymmetric")
    setup.displacement("base", nodes="y0", y=0.0)
    setup.gravity("weight", x=1.0, y=-9.81)
    with raises(ValueError, "gravity 'weight': x= in an axisymmetric model, where x is the radius"):
        setup.build()
    setup.gravity("weight", y=-9.81)
    assert set(setup.build().values) >= {"weight.y"}
    setup.pressure("on_the_base", facets="y0", p=1.0)                 # x free on the base
    setup.build()
    setup.displacement("clamp", nodes="y0", x=0.0)
    with raises(ValueError, "pressure 'on_the_base': every dof it loads is prescribed by a displacement; its load "
                            "would only go to the reactions"):
        setup.build()
    setup.pressure("on_the_base", facets="x1", p=1.0)
    setup.build()
    corner = mesh.cells_where(lambda x, y, z: (x < 0.5) & (y < 0.5))
    setup.gravity("weight", cells=corner, y=-9.81)
    setup.build()
    setup.displacement("everything", nodes=mesh.nodes_of(corner), y=0.0)
    with raises(ValueError, "gravity 'weight': every dof it loads is prescribed by a displacement"):
        setup.build()


# ------------------------------------------------------------------------------------- the values
def plate():
    """A quad8 plate in plane stress, of thickness 0.02, held at x = 0: a pressure on its top, a field of pressure
    on its end, a gravity along x and y on its right half; the named values of every kind of the loads."""
    mesh = solid_mesh("quad8", (4, 2), (1.0, 0.25))
    right = mesh.cells_where(lambda x, y, z: x > 0.5)
    mesh = mesh.with_sets(element_sets={"BODY": np.arange(mesh.n_cells), "RIGHT": right})
    setup = Setup(mesh)
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.elements("plate", formulation="plane_stress", thickness=0.02)
    setup.displacement("held", nodes="x0", x=0.0, y=0.0)
    setup.pressure("top", facets="y1", p=0.5)
    setup.pressure("end", facets="x1", p=np.linspace(-0.2, 0.3, mesh.n_cells))
    setup.gravity("weight", cells="RIGHT", x=2e6, y=-9.81e6)
    return mesh, setup.build()


def box_model():
    """A hex8 box held at x = 0, a pressure on its top, a gravity along -z."""
    mesh = solid_mesh("hex8", (4, 1, 1), (1.0, 0.2, 0.2))
    setup = Setup(mesh)
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.displacement("held", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.pressure("top", facets="z1", p=0.5)
    setup.gravity("weight", z=-9.81e6)
    return mesh, setup.build()


MODELS = {"plate": plate, "box": box_model}


def without(structure, *names):
    """The values that remove the loads of the declarations ``names``: zero."""
    return {key: 0.0 for key in structure.values if key.rsplit(".", 1)[0] in names}


def outputs(structure, mesh, values):
    """The displacement of the far corner along the last axis, the reactions along x and the last axis."""
    result = dj.analysis.static_analysis(structure, values)
    corner = int(np.argmax(mesh.nodes[:, 0] + mesh.nodes[:, 1] + mesh.nodes[:, 2]))
    return jnp.stack([result.displacement[corner, -1], result.reactions[:, 0].sum(), result.reactions[:, -1].sum()])


@pytest.fixture(scope="module", params=list(MODELS))
def model(request):
    return MODELS[request.param]()


def test_vmap_over_the_loads_equals_a_loop(model):
    """``jax.vmap(static_analysis, in_axes=(None, 0))`` over the pressures, the gravity, rho (and the thickness)
    equals a loop of single calls, and every case differs."""
    mesh, structure = model
    k = np.arange(3.0)
    keys = [key for key in structure.values if key.split(".")[0] in ("top", "end", "weight", "plate")
            or key == "steel.rho"]
    cases = {key: np.asarray(structure.values[key]) * (1.0 + 0.3 * k).reshape((3,) + (1,) *
                                                                             np.ndim(structure.values[key]))
             for key in keys}
    cases["top.p"] = np.array([0.5, -0.2, 1.0])
    swept = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0))(structure, cases)
    for i in range(3):
        one = dj.analysis.static_analysis(structure, {key: value[i] for key, value in cases.items()})
        assert relative_error(swept.displacement[i], one.displacement) < 1e-9
        assert relative_error(swept.reactions[i], one.reactions) < 1e-9
    assert len(set(np.asarray(swept.reactions[:, :, -1].sum(1)).round(12))) == 3


def test_grad_over_the_loads_equals_central_differences(model):
    """``jax.jacrev`` equals ``jax.jacfwd`` and central differences along a direction of each value of the loads
    (p, a field of p, g, rho, the thickness), each of which moves the outputs."""
    mesh, structure = model
    values = {key: jnp.asarray(value) for key, value in structure.values.items()
              if key.split(".")[0] in ("top", "end", "weight", "plate") or key == "steel.rho"}
    function = lambda v: outputs(structure, mesh, v)
    reverse = jax.jacrev(function)(values)
    forward = jax.jacfwd(function)(values)
    rng = np.random.default_rng(0)
    for key, value in values.items():
        assert relative_error(forward[key], reverse[key]) < 1e-9, key
        direction = rng.standard_normal(value.shape)
        direction /= np.linalg.norm(direction) if direction.ndim else abs(direction)
        h = 1e-3 * float(jnp.abs(value).max())               # the outputs are linear in these values
        difference = (np.asarray(function({key: value + h * direction})) -
                      np.asarray(function({key: value - h * direction}))) / (2 * h)
        exact = np.tensordot(np.asarray(reverse[key]), direction, axes=direction.ndim)
        assert np.abs(exact).max() > 0.0, f"{key} moves nothing"
        assert np.abs(difference - exact).max() <= 1e-6 * np.abs(exact).max(), (key, difference, exact)


def test_the_load_is_linear_in_the_values_and_compiles_once(model):
    """The load is linear in p, g, rho and the thickness (its derivative times the value is the load of that
    declaration); new values of the loads reuse the compiled equilibrium."""
    from dyna_jax.analysis.static import _equilibrium

    mesh, structure = model
    pressure, gravity = structure.load(without(structure, "weight")), structure.load(without(structure, "top", "end"))
    assert relative_error(pressure + gravity, structure.load()) < 1e-14
    d_top = jax.jacfwd(lambda p: structure.load({"top.p": p}))(0.5)
    assert relative_error(d_top * 0.5, structure.load(without(structure, "weight", "end"))) < 1e-14
    d_rho = jax.jacfwd(lambda rho: structure.load({"steel.rho": rho}))(7.85e-9)
    assert relative_error(d_rho * 7.85e-9, gravity) < 1e-14
    if "plate.thickness" in structure.values:                       # the gravity of the right half, on free dofs
        weight = 7.85e-9 * 0.02 * 0.5 * 0.25 * np.array([2e6, -9.81e6])
        assert relative_error(np.asarray(gravity).reshape(-1, 2).sum(0), weight) < 1e-13
    static = dj.analysis.static_analysis
    static(structure, {"top.p": 0.4})
    size = _equilibrium._cache_size()
    for values in ({"top.p": 0.7}, {"steel.rho": 1e-9}, {"top.p": -1.0, "steel.rho": 2e-9}, None):
        static(structure, values)
    assert _equilibrium._cache_size() == size


def test_the_loads_follow_the_shape(model):
    """``with_nodes``: scaled by s, the load of a pressure scales as s^(d - 1), that of a gravity as s^d (in plane
    per unit thickness: s and s^2); ``jax.grad`` (reverse) and ``jax.jvp`` (forward) in the coordinates equal
    central differences. The structure is an argument of the jitted functions, as it should be."""
    mesh, structure = model
    d = structure.dofmap.dofs_per_node
    pressure, gravity = structure.load(without(structure, "weight")), structure.load(without(structure, "top", "end"))
    scaled = jax.jit(lambda structure, s: structure.with_nodes(s * jnp.asarray(mesh.nodes)).load())
    assert relative_error(scaled(structure, 1.5), 1.5 ** (d - 1) * pressure + 1.5 ** d * gravity) < 1e-13
    slope = jax.jit(jax.jacfwd(scaled, argnums=1))(structure, 1.0)
    assert relative_error(slope, (d - 1) * pressure + d * gravity) < 1e-12
    nodes = jnp.asarray(mesh.nodes)
    direction = jnp.asarray(np.random.default_rng(1).standard_normal(nodes.shape) * 1e-2)
    total = jax.jit(lambda structure, x: jnp.sum(structure.with_nodes(x).load() ** 2))
    h = 1e-6
    difference = (total(structure, nodes + h * direction) - total(structure, nodes - h * direction)) / (2 * h)
    exact = jnp.vdot(jax.jit(jax.grad(total, argnums=1))(structure, nodes), direction)
    assert float(exact) == pytest.approx(float(difference), rel=1e-6)
    tangent = jax.jit(lambda structure, x, t: jax.jvp(lambda y: total(structure, y), (x,), (t,))[1])
    assert float(tangent(structure, nodes, direction)) == pytest.approx(float(exact), rel=1e-10)
