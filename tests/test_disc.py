"""meshes/disc.py: the quarter disc refined toward its contact point (O-grid of three Coons patches), the
refined block and `combine`, checked with the reference elements and facets of the library: positive
Jacobians, sets equal to the boundary, middle nodes of the arc on the circle, exact areas, bounded angles,
the refined zone, homothety, the global cell order of a combination.
"""
import numpy as np
import pytest

from box import rectangle
from disc import ASPECT, CORE, block, combine, disc
from dyna_jax.elements import reference_element
from dyna_jax.model import Setup
from helpers import local_edges

R = 2.0
TYPES = ["quad4", "tri3", "quad8", "tri6"]
#: (size, fine, growth): a contact of half-width b = R / 30 (size b / 10, fine 1.5 b), a pure geometric
#: refinement, the finest of the Hertz plan (b / 20, R / 20 from the contact uniform) and a coarse disc.
CASES = {"contact": (R / 300, R / 20, 1.2), "geometric": (R / 200, 0.0, 1.3), "fine": (R / 600, 0.075 * R, 1.2),
         "coarse": (R / 8, 0.0, 1.2)}


def jacobians(mesh):
    """det J of every cell at its quadrature points and at its nodes, [n_cells, n_points + n_nodes]."""
    out = []
    for cell_type, conn in mesh.cells.items():
        ref = reference_element(cell_type)
        dN = ref.shape_gradients(np.vstack([ref.points, ref.nodes]))
        out.append(np.linalg.det(np.einsum("cai,paj->cpij", mesh.nodes[conn][:, :, :2], dN)))
    return np.concatenate(out)


def area(mesh):
    """Sum over the cells of det J times the weights (exact for these cells: degree <= that of the rules)."""
    total = 0.0
    for cell_type, conn in mesh.cells.items():
        ref = reference_element(cell_type)
        det = np.linalg.det(np.einsum("cai,qaj->cqij", mesh.nodes[conn][:, :, :2], ref.dN))
        total += (det * ref.weights).sum()
    return total


def boundary_facets(mesh):
    """Facets [n, 2 or 3] (end nodes, then the middle one) that belong to one cell only."""
    facets = np.concatenate([conn[:, local].reshape(-1, local.shape[1])
                             for cell_type, conn in mesh.cells.items()
                             for local in [local_edges(cell_type)]])
    _, inverse, counts = np.unique(np.sort(facets[:, :2], axis=1), axis=0, return_inverse=True,
                                   return_counts=True)
    assert counts.max() <= 2, "a facet shared by more than two cells"
    return facets[counts[inverse.reshape(-1)] == 1]


def corner_angles(mesh):
    """Interior angles in degrees at the corners of every cell, by type of corner polygon."""
    out = {}
    for cell_type, conn in mesh.cells.items():
        k = 4 if cell_type.startswith("quad") else 3
        p = mesh.nodes[conn[:, :k], :2]
        a, b = np.roll(p, -1, axis=1) - p, np.roll(p, 1, axis=1) - p
        cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
        out.setdefault(k, []).append(np.degrees(np.arccos(cos)))
    return {k: np.concatenate(v) for k, v in out.items()}


def aspect_ratios(mesh):
    """Longest over shortest edge between corners, per cell."""
    out = []
    for cell_type, conn in mesh.cells.items():
        k = 4 if cell_type.startswith("quad") else 3
        p = mesh.nodes[conn[:, :k], :2]
        edges = np.linalg.norm(np.roll(p, -1, axis=1) - p, axis=-1)
        out.append(edges.max(axis=1) / edges.min(axis=1))
    return np.concatenate(out)


def sides(mesh, facets, sets):
    """For each boundary facet, the set that holds all its nodes (exactly one, or the test fails)."""
    member = np.array([[np.isin(f, mesh.node_sets[name]).all() for name in sets] for f in facets])
    assert (member.sum(axis=1) == 1).all(), "a boundary facet lies in no set or in two"
    return np.array(sets)[member.argmax(axis=1)]


# ----------------------------------------------------------------------------------------------- disc
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("cell_type", TYPES)
def test_disc_cells_have_positive_jacobians(cell_type, case):
    size, fine, growth = CASES[case]
    mesh = disc(R, size, fine=fine, growth=growth, cell_type=cell_type)
    assert list(mesh.cells) == [cell_type]
    assert (jacobians(mesh) > 0.0).all()
    assert np.array_equal(mesh.used_nodes(), np.arange(mesh.n_nodes))
    assert np.unique(mesh.nodes, axis=0).shape[0] == mesh.n_nodes            # no duplicate node
    assert (mesh.nodes[:, 2] == 0.0).all()


@pytest.mark.parametrize("cell_type", TYPES)
def test_disc_sets_are_its_boundary(cell_type):
    size, fine, growth = CASES["contact"]
    mesh = disc(R, size, fine=fine, growth=growth, cell_type=cell_type)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    assert (x >= 0.0).all() and (y <= 0.0).all() and (np.hypot(x, y) <= R * (1 + 1e-15)).all()
    arc, axis, top = (mesh.node_sets[name] for name in ("ARC", "AXIS", "TOP"))
    np.testing.assert_allclose(np.hypot(x[arc], y[arc]), R, rtol=1e-14, atol=0.0)
    assert (x[axis] == 0.0).all() and (y[top] == 0.0).all()                   # exactly
    np.testing.assert_array_equal(np.intersect1d(arc, axis), mesh.nodes_where(lambda x, y, z: (x == 0) & (y == -R)))
    np.testing.assert_array_equal(np.intersect1d(arc, top), mesh.nodes_where(lambda x, y, z: (x == R) & (y == 0)))
    np.testing.assert_array_equal(np.intersect1d(axis, top), mesh.nodes_where(lambda x, y, z: (x == 0) & (y == 0)))
    facets = boundary_facets(mesh)
    on = sides(mesh, facets, ["ARC", "AXIS", "TOP"])
    for name in ("ARC", "AXIS", "TOP"):                                        # every node of a set is on it
        np.testing.assert_array_equal(np.unique(facets[on == name]), mesh.node_sets[name])
    # the boundary closes: a quarter of turn of arc, the axis and the top at their full lengths
    lengths = {name: np.linalg.norm(np.diff(mesh.nodes[facets[on == name][:, :2]], axis=1), axis=-1).sum()
               for name in ("AXIS", "TOP")}
    np.testing.assert_allclose([lengths["AXIS"], lengths["TOP"]], [R, R], rtol=1e-14)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("cell_type", ["quad8", "tri6"])
def test_middle_nodes_of_the_arc_are_on_the_circle(cell_type, case):
    """Each middle node of an arc facet is on the circle and on the bisector of its ends; the other middle
    nodes are at the middle of their straight edges."""
    size, fine, growth = CASES[case]
    mesh = disc(R, size, fine=fine, growth=growth, cell_type=cell_type)
    facets = boundary_facets(mesh)
    arc = facets[np.isin(facets, mesh.node_sets["ARC"]).all(axis=1)]
    angle = lambda ids: np.arctan2(mesh.nodes[ids, 1], mesh.nodes[ids, 0])
    np.testing.assert_allclose(np.hypot(*mesh.nodes[arc[:, 2], :2].T), R, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(angle(arc[:, 2]), (angle(arc[:, 0]) + angle(arc[:, 1])) / 2, rtol=0.0, atol=1e-14)
    linear = disc(R, size, fine=fine, growth=growth, cell_type="quad4" if cell_type == "quad8" else "tri3")
    conn = mesh.cells[cell_type]
    ends = local_edges(cell_type)                                              # (start, end, middle)
    edges = conn[:, ends].reshape(-1, 3)
    inside = ~np.isin(edges[:, 2], mesh.node_sets["ARC"])
    middle = mesh.nodes[edges[inside, 0]] + mesh.nodes[edges[inside, 1]]
    np.testing.assert_allclose(mesh.nodes[edges[inside, 2]], middle / 2, rtol=0.0, atol=1e-15 * R)
    np.testing.assert_allclose(mesh.nodes[:linear.n_nodes], linear.nodes, rtol=0.0, atol=1e-15 * R)


@pytest.mark.parametrize("cell_type", TYPES)
def test_disc_area(cell_type):
    """The area is that of the quarter disc less the segments between the arc and its facets: circular
    segments for straight facets, circular less parabolic segments for curved ones (exact to round-off);
    quadratic cells give the quarter disc to 1e-6."""
    size, fine, growth = CASES["contact"]
    mesh = disc(R, size, fine=fine, growth=growth, cell_type=cell_type)
    facets = boundary_facets(mesh)
    arc = facets[np.isin(facets, mesh.node_sets["ARC"]).all(axis=1)]
    a, b = mesh.nodes[arc[:, 0], :2], mesh.nodes[arc[:, 1], :2]
    dtheta = np.abs(np.arctan2(a[:, 1], a[:, 0]) - np.arctan2(b[:, 1], b[:, 0]))
    segments = R ** 2 / 2 * (dtheta - np.sin(dtheta))
    if cell_type in ("quad8", "tri6"):
        segments -= 2 / 3 * (2 * R * np.sin(dtheta / 2)) * R * (1 - np.cos(dtheta / 2))
    quarter = np.pi * R ** 2 / 4
    np.testing.assert_allclose(area(mesh), quarter - segments.sum(), rtol=1e-13)
    if cell_type in ("quad8", "tri6"):
        assert abs(area(mesh) - quarter) < 1e-6 * quarter
    else:
        assert 1e-6 * quarter < quarter - area(mesh) < 1e-3 * quarter


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("cell_type", ["quad4", "tri3"])
def test_disc_angles_and_aspect_are_bounded(cell_type, case):
    """Away from the refined zone the cells grow only within ASPECT times the width of their neighbours, so
    the cut triangles keep their smallest angle; the largest angle is that of the junction of the three
    patches (135 degrees) for the quads."""
    size, fine, growth = CASES[case]
    mesh = disc(R, size, fine=fine, growth=growth, cell_type=cell_type)
    angles = corner_angles(mesh)
    if cell_type == "quad4":
        assert angles[4].min() > 44.0 and angles[4].max() < 135.0 + 1e-9
    else:
        assert angles[3].min() > 10.0 and angles[3].max() < 110.0
    assert aspect_ratios(mesh).max() < 1.3 * ASPECT


def test_disc_is_refined_toward_the_contact_point():
    """In the refined patch, the cells along the arc and the axis are size over fine from (0, -R), then grow
    by at most growth (the first one up to the fitting factor of the edge); the smallest cell is the one
    in the uniform zone at the contact point."""
    size, fine, growth = CASES["contact"]
    mesh = disc(R, size, fine=fine, growth=growth)
    n_fine = round(fine / size)
    for name, distance, end in (("ARC", lambda p: R * (np.pi / 2 + np.arctan2(p[:, 1], p[:, 0])), R * np.pi / 4),
                                ("AXIS", lambda p: p[:, 1] + R, R * (1 - CORE))):
        d = np.sort(distance(mesh.nodes[mesh.node_sets[name]]))
        cells = np.diff(d[d <= end * (1 + 1e-12)])                                # the refined patch
        np.testing.assert_allclose(cells[:n_fine], size, rtol=1e-11)
        ratios = cells[1:] / cells[:-1]
        assert ratios.min() > 1 - 1e-9 and ratios.max() < 1.05 * growth and cells.max() > 8 * size
    quads = mesh.nodes[mesh.cells["quad4"], :2]
    areas = 0.5 * np.abs((quads[..., 0] * np.roll(quads[..., 1], -1, 1) - np.roll(quads[..., 0], -1, 1)
                          * quads[..., 1]).sum(axis=1))
    smallest = mesh.nodes[mesh.cells["quad4"][areas.argmin()], :2]
    assert (np.hypot(smallest[:, 0], smallest[:, 1] + R) < np.sqrt(2) * fine).all()
    np.testing.assert_allclose(areas.min(), size ** 2, rtol=0.01)


def test_disc_scales_with_its_radius():
    """disc(l R, l h, fine=l f) is l disc(R, h, f): same cells, same sets (the homothety of the identity
    R dP/dR + delta dP/ddelta = P is a change of nodes)."""
    size, fine, growth = CASES["contact"]
    for cell_type in ("quad4", "tri6"):
        one = disc(R, size, fine=fine, growth=growth, cell_type=cell_type)
        scaled = disc(1.7 * R, 1.7 * size, fine=1.7 * fine, growth=growth, cell_type=cell_type)
        np.testing.assert_array_equal(scaled.cells[cell_type], one.cells[cell_type])
        assert scaled.node_sets.keys() == one.node_sets.keys()
        for name in one.node_sets:
            np.testing.assert_array_equal(scaled.node_sets[name], one.node_sets[name])
        np.testing.assert_allclose(scaled.nodes, 1.7 * one.nodes, rtol=0.0, atol=1e-14 * R)


@pytest.mark.parametrize("cell_type", TYPES)
def test_disc_builds_a_structure(cell_type):
    """Counter-clockwise cells, x >= 0: an axisymmetric (sphere) and a plane strain (cylinder) model."""
    mesh = disc(R, R / 40, cell_type=cell_type)
    for hypothesis in ("axisymmetric", "plane_strain"):
        setup = Setup(mesh)
        setup.material("polymer", E=3000.0, nu=0.3)
        setup.elements("disc", formulation=hypothesis)
        setup.displacement("press", nodes="TOP", y=0.0)
        setup.displacement("symmetry", nodes="AXIS", x=0.0)
        assert setup.build().dofmap.dofs_per_node == 2


# ---------------------------------------------------------------------------------------------- block
@pytest.mark.parametrize("cell_type", TYPES)
@pytest.mark.parametrize("width, depth", [(1.0, 1.0), (2.0, 1.0), (1.0, 1.5), (1.03, 1.0),
                                          (1.8179801870082093, 1.3788010515887954)])
def test_block(cell_type, width, depth):
    """A fan on the square of side min(width, depth), refined toward (0, top), extended by a structured grid:
    exact area, sets equal to the boundary, size over fine along the top, bounded angles and aspect."""
    size, fine, top = 0.004, 0.06, -R
    mesh = block(width, depth, size, fine=fine, top=top, cell_type=cell_type)
    assert list(mesh.cells) == [cell_type]
    assert (jacobians(mesh) > 0.0).all()
    assert np.array_equal(mesh.used_nodes(), np.arange(mesh.n_nodes))
    assert np.unique(mesh.nodes, axis=0).shape[0] == mesh.n_nodes
    np.testing.assert_allclose(area(mesh), width * depth, rtol=1e-13)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    names = ["TOP", "BOTTOM", "AXIS", "SIDE"]
    for name, values, value in (("TOP", y, top), ("BOTTOM", y, top - depth), ("AXIS", x, 0.0), ("SIDE", x, width)):
        np.testing.assert_array_equal(mesh.node_sets[name], np.flatnonzero(values == value))   # exactly
    facets = boundary_facets(mesh)
    on = sides(mesh, facets, names)
    for name in names:
        np.testing.assert_array_equal(np.unique(facets[on == name]), mesh.node_sets[name])
    linear = block(width, depth, size, fine=fine, top=top,
                   cell_type="quad4" if cell_type.startswith("quad") else "tri3")
    surface = np.diff(np.sort(linear.nodes[linear.node_sets["TOP"], 0]))   # refined toward (0, top)
    n_fine = round(fine / size)
    np.testing.assert_allclose(surface[:n_fine], size, rtol=1e-11)
    assert (surface[n_fine:] > size).all() and (np.diff(surface[n_fine:]) > -1e-12).all()
    angles = corner_angles(linear)
    if cell_type.startswith("quad"):
        assert angles[4].min() > 44.0 and angles[4].max() < 136.0
    else:
        assert angles[3].min() > 10.0 and angles[3].max() < 125.0
    assert aspect_ratios(mesh).max() < 1.3 * ASPECT


def test_block_grows_its_layers_with_the_cells_across():
    """growth 1 keeps the layers within ASPECT of the cells across (they widen from size to square / n)."""
    for growth in (1.0, 1.02):
        mesh = block(1.0, 1.0, 0.004, growth=growth)
        assert (jacobians(mesh) > 0.0).all() and aspect_ratios(mesh).max() < 1.3 * ASPECT


@pytest.mark.parametrize("seed", range(4))
def test_random_parameters(seed):
    """Random radii, sizes, fine zones, growths and proportions: valid cells, exact sets, bounded shapes."""
    rng = np.random.default_rng(seed)
    for _ in range(10):
        radius = rng.uniform(0.1, 5.0)
        size = radius * 10 ** rng.uniform(-2.5, np.log10(0.25))
        fine, growth = rng.choice([0.0, rng.uniform(0.0, 0.3)]) * radius, rng.uniform(1.0, 1.5)
        mesh = disc(radius, size, fine=fine, growth=growth, cell_type=rng.choice(TYPES))
        x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
        assert (jacobians(mesh) > 0.0).all() and aspect_ratios(mesh).max() < 1.3 * ASPECT
        np.testing.assert_array_equal(mesh.node_sets["AXIS"], np.flatnonzero(x == 0.0))
        np.testing.assert_array_equal(mesh.node_sets["TOP"], np.flatnonzero(y == 0.0))
        np.testing.assert_allclose(np.hypot(x, y)[mesh.node_sets["ARC"]], radius, rtol=1e-14, atol=0.0)

        width, depth, top = *rng.uniform(0.2, 3.0, 2), rng.uniform(-3.0, 1.0)
        size = min(width, depth) * 10 ** rng.uniform(-2.5, -1.3)
        fine = rng.uniform(0.0, 0.3) * min(width, depth)
        mesh = block(width, depth, size, fine=fine, growth=rng.uniform(1.0, 1.5), top=top,
                     cell_type=rng.choice(TYPES))
        x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
        assert (jacobians(mesh) > 0.0).all() and aspect_ratios(mesh).max() < 1.4 * ASPECT
        np.testing.assert_allclose(area(mesh), width * depth, rtol=1e-13)
        for name, values, value in (("TOP", y, top), ("BOTTOM", y, top - depth), ("AXIS", x, 0.0),
                                    ("SIDE", x, width)):
            np.testing.assert_array_equal(mesh.node_sets[name], np.flatnonzero(values == value))


# -------------------------------------------------------------------------------------------- combine
def test_combine_keeps_the_bodies_apart_and_names_their_sets():
    cylinder = disc(R, R / 100, fine=R / 20, cell_type="quad8")
    foundation = block(1.5 * R, R, R / 140, fine=R / 20, top=-R, cell_type="tri6")
    plate = rectangle(4, 2, 0.5, 0.2, (0.0, -3.5 * R), tri_from_x=0.25)        # quad4 and tri3
    plate = plate.with_sets(element_sets={"RIGHT": plate.cells_where(lambda x, y, z: x > 0.25)})
    bodies = {"DISC": cylinder, "BLOCK": foundation, "PLATE": plate}
    mesh = combine(bodies)
    assert list(mesh.cells) == ["quad8", "tri6", "quad4", "tri3"]
    assert mesh.n_nodes == sum(body.n_nodes for body in bodies.values())
    assert mesh.n_cells == sum(body.n_cells for body in bodies.values())
    assert mesh.node_ids is None and mesh.cell_ids is None
    centres = mesh.cell_centers()
    for name, body in bodies.items():
        nodes = mesh.node_sets[name]
        np.testing.assert_array_equal(mesh.nodes[nodes], body.nodes)
        np.testing.assert_array_equal(centres[mesh.element_sets[name]], body.cell_centers())
        for key, ids in body.node_sets.items():
            np.testing.assert_array_equal(mesh.nodes[mesh.node_sets[f"{name}.{key}"]], body.nodes[ids])
        for key, ids in body.element_sets.items():
            np.testing.assert_array_equal(centres[mesh.element_sets[f"{name}.{key}"]], body.cell_centers()[ids])
    cells = np.concatenate([mesh.element_sets[name] for name in bodies])
    np.testing.assert_array_equal(np.sort(cells), np.arange(mesh.n_cells))      # the bodies partition the cells
    touching = mesh.nodes_where(lambda x, y, z: (x == 0.0) & (y == -R))         # one node in each body
    assert touching.size == 2 and np.isin(touching, mesh.node_sets["DISC.ARC"]).sum() == 1
    assert np.isin(touching, mesh.node_sets["BLOCK.TOP"]).sum() == 1
    setup = Setup(combine({"DISC": cylinder, "BLOCK": foundation}))
    setup.material("polymer", E=3000.0, nu=0.3)
    setup.elements("bodies", formulation="plane_strain")
    assert setup.build().dofmap.n_free == 2 * (cylinder.n_nodes + foundation.n_nodes)


@pytest.mark.parametrize("bodies", [{}, {"A.B": None}, {"": None}, {3: None}])
def test_combine_refusals(bodies):
    mesh = rectangle(1, 1)
    with pytest.raises(ValueError):
        combine({name: mesh for name in bodies} if bodies else bodies)


@pytest.mark.parametrize("call", [
    lambda: disc(0.0, 0.1), lambda: disc(1.0, 0.0), lambda: disc(1.0, 0.3), lambda: disc(1.0, 0.01, fine=-1.0),
    lambda: disc(1.0, 0.01, growth=0.9), lambda: disc(1.0, 0.01, growth=1.6), lambda: disc(1.0, 0.01, cell_type="hex8"),
    lambda: block(1.0, 0.0, 0.01), lambda: block(1.0, 1.0, 0.01, fine=0.6), lambda: block(1.0, 0.03, 0.01)])
def test_refusals(call):
    with pytest.raises(ValueError):
        call()
