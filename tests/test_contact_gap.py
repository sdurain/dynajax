"""The initial gap given to a contact (``Setup.contact(..., gap=)``, the value ``"<contact>.gap"``): it replaces the gap
of the geometry, lifts the refusal of initial penetrations, follows the values of a rigid master, and has a zero
derivative with respect to the shape.

The references are independent of the solver: the uniform compression of a block on a rigid line, in closed form
p = (delta - gap) / (1 / kappa + H / E') (every planar element represents it exactly, with the consistent weights
of the contact); for a field of gaps, the linear system of the closed pairs solved densely by NumPy, with the
stiffness of each pair written by hand (k = c E / h times the length its node carries); finite differences.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle
from dyna_jax.analysis import static
from dyna_jax.model import Mesh

pytestmark = pytest.mark.usefixtures("on_the_cpu")
E, NU, C = 1000.0, 0.3, 100.0
W, H, NX = 1.0, 2.0, 4


def plate(cell, origin=(0.0, 0.0), nx=NX, ny=6, width=W, height=H):
    mesh = rectangle(nx, ny, width, height, origin=origin, cell_type="tri3" if cell in ("tri3", "tri6") else "quad4")
    return mesh.with_degree(2) if cell in ("quad8", "tri6") else mesh


def modulus(hypothesis):
    """E' of a uniaxial stress: E / (1 - nu^2) in plane strain, E otherwise."""
    return E / (1.0 - NU ** 2) if hypothesis == "plane_strain" else E


def area(hypothesis):
    return np.pi * W ** 2 if hypothesis == "axisymmetric" else W


def on_a_floor(cell, hypothesis, gap, delta, lift=0.0):
    """A block of NX x 6 cells, its bottom at y = lift, on the rigid line y = 0, pressed by u_y = -delta on its
    top ("press.y"), with the given gap ("touch.gap"): (mesh, structure)."""
    mesh = plate(cell, origin=(0.0, lift))
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation=hypothesis)
    setup.displacement("symmetry", nodes="x0", x=0.0)
    setup.displacement("press", nodes="y1", y=-delta)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", penalty=C, gap=gap)
    return mesh, setup.build()


@pytest.mark.parametrize("cell, hypothesis", [("quad4", "plane_strain"), ("quad8", "axisymmetric"),
                                              ("tri6", "plane_stress")])
@pytest.mark.parametrize("gap, delta, lift", [(2e-4, 1e-3, 0.0), (-3e-4, 0.0, 0.05), (2e-4, 1e-3, -0.01)])
def test_a_given_gap_on_a_rigid_line_is_exact(cell, hypothesis, gap, delta, lift):
    """A clearance closed by the approach delta, an interference (gap < 0) without approach (a shrink fit), a
    clearance on a block placed inside the floor (no refusal: the given gap replaces the geometry): p = (delta -
    gap) / (1 / kappa + H / E'), the gap at equilibrium -p / kappa, the reaction p A, to 1e-10; at rest, the gap of
    every pair is the given one exactly."""
    mesh, structure = on_a_floor(cell, hypothesis, gap, delta, lift)
    rest = structure.contact_state(jnp.zeros((mesh.n_nodes, 2)))
    np.testing.assert_array_equal(rest.gap, gap)
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    kappa = C * E / (W / NX)
    p = (delta - gap) / (1.0 / kappa + H / modulus(hypothesis))
    state = result.contact
    np.testing.assert_allclose(state.gap, -p / kappa, rtol=1e-10)
    weighted = np.asarray(state.force[structure.contact_nodes, 1]) > 0       # the axis corner of a line3 weighs 0
    np.testing.assert_allclose(np.asarray(state.pressure)[weighted], p, rtol=1e-10)
    top = mesh.node_sets["y1"]
    np.testing.assert_allclose(-jnp.sum(result.reactions[top, 1]), p * area(hypothesis), rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(state.force[:, 1]), p * area(hypothesis), rtol=1e-10)


def test_a_field_of_gaps_is_exact():
    """A gap growing along the face, g = 1e-4 + 2e-4 x on the slave nodes (7 elsewhere: only the entries of the
    slave count), pressed by delta = 2e-3 so that every pair closes: the displacements equal the solution of the
    linear system of the closed pairs, (K + D) u = f - k g on the free dofs, D the stiffnesses k = c E / h times the
    length each node carries (h / 2 at the ends, h inside), solved densely by NumPy, to 1e-10; the pressures are
    kappa (-g - u_y) and the gaps at rest the field."""
    mesh = plate("quad4")
    bottom = mesh.node_sets["y0"]
    field = np.full(mesh.n_nodes, 7.0)
    field[bottom] = 1e-4 + 2e-4 * mesh.nodes[bottom, 0]
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("symmetry", nodes="x0", x=0.0)
    setup.displacement("press", nodes="y1", y=-2e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", penalty=C, gap=field)
    structure = setup.build()
    pairs = structure.contact_nodes
    np.testing.assert_array_equal(np.sort(pairs), bottom)
    np.testing.assert_array_equal(structure.contact_state(jnp.zeros((mesh.n_nodes, 2))).gap, field[pairs])
    result = dj.analysis.static_analysis(structure, tol=1e-12)

    h = W / NX
    x = mesh.nodes[pairs, 0]
    length = np.where(np.isclose(x, 0.0) | np.isclose(x, W), h / 2, h)
    k = C * E / h * length
    dofmap = structure.dofmap
    stiffness, gaps = np.zeros((mesh.n_nodes, 2)), np.zeros((mesh.n_nodes, 2))
    stiffness[pairs, 1] = k
    gaps[pairs, 1] = k * field[pairs]
    K = np.asarray(structure.stiffness().todense()) + np.diag(np.asarray(dofmap.restrict(stiffness)))
    u_free = np.linalg.solve(K, np.asarray(structure.load()) - np.asarray(dofmap.restrict(gaps)))
    expected = np.array(dofmap.expand(u_free))
    expected[mesh.node_sets["y1"], 1] = -2e-3                                   # the imposed displacement
    np.testing.assert_allclose(result.displacement, expected, rtol=0, atol=1e-10 * np.abs(expected).max())
    closed = field[pairs] + expected[pairs, 1]
    assert np.all(closed < 0)
    np.testing.assert_allclose(result.contact.gap, closed, rtol=1e-10)
    np.testing.assert_allclose(result.contact.pressure, -C * E / h * closed, rtol=1e-10)


def test_derivatives_vmap_and_no_recompilation_in_the_gap():
    """dP/dgap = -A / (1 / kappa + H / E') (P linear in the gap while the pairs stay closed) to 1e-10, by grad and
    jacfwd; a field of gaps: its gradient is that number spread over the slave nodes (zero elsewhere), summing to
    it; vmap over the gap equals the loop and the closed form to 1e-10; a new gap compiles nothing again."""
    delta = 1e-3
    mesh, structure = on_a_floor("quad4", "plane_strain", 0.0, delta)
    top = mesh.node_sets["y1"]
    kappa = C * E / (W / NX)
    slope = W / (1.0 / kappa + H / modulus("plane_strain"))

    def force(values):
        return -jnp.sum(dj.analysis.static_analysis(structure, values).reactions[top, 1])

    gaps = jnp.array([-3e-4, 0.0, 2e-4, 5e-4])
    curve = jax.vmap(lambda g: force({"touch.gap": g}))(gaps)
    loop = jnp.array([force({"touch.gap": g}) for g in gaps])
    np.testing.assert_allclose(curve, loop, rtol=1e-12)
    np.testing.assert_allclose(curve, slope * (delta - gaps), rtol=1e-10)
    size = static._equilibrium._cache_size()
    force({"touch.gap": 1e-4})
    assert static._equilibrium._cache_size() == size
    in_gap = lambda g: force({"touch.gap": g})
    np.testing.assert_allclose(jax.grad(in_gap)(2e-4), -slope, rtol=1e-10)
    np.testing.assert_allclose(jax.jacfwd(in_gap)(2e-4), -slope, rtol=1e-10)
    spread = np.asarray(jax.grad(lambda f: force({"touch.gap": f}))(jnp.full(mesh.n_nodes, 2e-4)))
    bottom = mesh.node_sets["y0"]
    np.testing.assert_allclose(spread[bottom].sum(), -slope, rtol=1e-10)
    assert np.all(spread[bottom] < 0)
    np.testing.assert_array_equal(np.delete(spread, bottom), 0.0)


def test_the_gap_follows_the_rigid_and_not_the_shape():
    """The given gap is an offset from g0, the gap of the geometry at the declared values of the rigid master: moving
    the plane by its value moves the gap at rest by as much; the derivative of the gap at rest with respect to the
    node coordinates (`Structure.with_nodes`) is zero exactly, against a rigid plane and a deformable master (and
    not zero without a given gap)."""
    mesh, structure = on_a_floor("quad8", "plane_strain", 2e-4, 0.0, lift=0.05)
    zero = jnp.zeros((mesh.n_nodes, 2))
    moved = structure.contact_state(zero, {"floor.point": jnp.array([0.3, 1e-4])}).gap
    np.testing.assert_allclose(moved, 2e-4 - 1e-4, rtol=1e-12)
    X = jnp.asarray(mesh.nodes)
    initial = lambda model: jax.jit(lambda X: model.with_nodes(X).contact_state(jnp.zeros_like(X[:, :2])).gap)
    np.testing.assert_array_equal(jax.jacfwd(initial(structure))(X), 0.0)
    _, plain = on_a_floor("quad8", "plane_strain", None, 0.0, lift=0.05)
    assert np.abs(np.asarray(jax.jacfwd(initial(plain))(X))).max() > 0.5

    _, two = two_blocks(-2e-4, apart=0.1)
    zero = jnp.zeros((two.mesh.n_nodes, 2))
    np.testing.assert_array_equal(two.contact_state(zero).gap, -2e-4)
    np.testing.assert_array_equal(jax.jacfwd(initial(two))(jnp.asarray(two.mesh.nodes)), 0.0)


def two_blocks(gap, apart=0.0, cell="quad8"):
    """A block (slave, 5 cells across, height 1) on another (master, 3 cells across, height H), the upper one
    ``apart`` above the lower one, both held at their far ends (u_y = 0) and on x = 0: (mesh, structure)."""
    lower, upper = plate(cell, origin=(0.0, -H), nx=3), plate(cell, origin=(0.0, apart), nx=5, height=1.0)
    n = lower.n_nodes
    cells = {t: np.concatenate([lower.cells[t], upper.cells[t] + n]) for t in lower.cells}
    sets = {**{f"lower_{k}": v for k, v in lower.node_sets.items()},
            **{f"upper_{k}": v + n for k, v in upper.node_sets.items()}}
    mesh = Mesh(np.vstack([lower.nodes, upper.nodes]), cells, sets)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("symmetry", nodes=["lower_x0", "upper_x0"], x=0.0)
    setup.displacement("base", nodes="lower_y0", y=0.0)
    setup.displacement("press", nodes="upper_y1", y=0.0)
    setup.contact("touch", slave="upper_y0", master="lower_y1", penalty=C, gap=gap)
    return mesh, setup.build()


def test_an_interference_with_a_deformable_master():
    """Two blocks held at their far ends with an interference of 2e-4 (gap < 0), coincident nodes or not, touching
    or 0.1 apart (the given gap replaces the geometry): p = 2e-4 / (1 / kappa + H1 / E' + H2 / E') (kappa = c E / h,
    h that of the slave), the force through the contact and both reactions to 1e-10 (quad8, the slave 5 cells across
    on 3: one pass passes the force exactly, the pressure within the patch test only); the results apart equal those
    touching to 1e-10."""
    kappa = C * E / (W / 5)
    p = 2e-4 / (1.0 / kappa + (1.0 + H) / modulus("plane_strain"))
    forces = []
    for apart in (0.0, 0.1):
        mesh, structure = two_blocks(-2e-4, apart)
        result = dj.analysis.static_analysis(structure, tol=1e-12)
        s = mesh.node_sets
        top = -float(jnp.sum(result.reactions[s["upper_y1"], 1]))
        np.testing.assert_allclose(jnp.sum(result.reactions[s["lower_y0"], 1]), top, rtol=1e-10)
        np.testing.assert_allclose(jnp.sum(result.contact.force[s["upper_y0"], 1]), top, rtol=1e-10)
        np.testing.assert_allclose(top, p * W, rtol=1e-4)
        forces.append(np.asarray(result.contact.force))
    np.testing.assert_allclose(forces[1], forces[0], rtol=0, atol=1e-10 * np.abs(forces[0]).max())


def test_the_declaration_of_a_gap():
    """``gap=None`` creates no value and keeps the refusal of initial penetrations; a number or a field per node
    becomes ``"touch.gap"`` (to_mapping and from_mapping keep it); refused: not finite, a wrong shape, a bool; a
    value given to an analysis is checked as declared."""
    mesh = plate("quad4", origin=(0.0, -0.01))                                  # inside the floor
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("held", nodes="y1", x=0.0, y=0.0)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor")
    with pytest.raises(ValueError, match="entered the master initially.*or give the initial gap"):
        setup.build()
    setup.contact("touch", slave="y0", master="floor", gap=1e-3)
    structure = setup.build()
    assert "touch.gap" in structure.values and float(structure.values["touch.gap"]) == 1e-3
    field = np.linspace(0.0, 1e-3, mesh.n_nodes)
    setup.contact("touch", slave="y0", master="floor", gap=field)
    again = dj.model.Setup.from_mapping(setup.to_mapping(), mesh)
    np.testing.assert_array_equal(again.build().values["touch.gap"], field)
    assert "touch.gap" in repr(setup)
    for bad, error, match in ((np.inf, ValueError, "gap= has values that are not finite"),
                              (np.zeros(3), ValueError, r"gap= is a number or one value per node"),
                              (True, TypeError, "gap= is a number")):
        with pytest.raises(error, match=match):
            setup.contact("touch", slave="y0", master="floor", gap=bad)
    with pytest.raises(ValueError, match="'touch.gap' has values that are not finite"):
        dj.analysis.static_analysis(structure, {"touch.gap": np.nan})
    plain = dj.model.Setup(plate("quad4"))
    plain.material("polymer", E=E, nu=NU)
    plain.elements("bodies", formulation="plane_strain")
    plain.displacement("held", nodes="y1", x=0.0, y=0.0)
    plain.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    plain.contact("touch", slave="y0", master="floor")
    assert "touch.gap" not in plain.build().values
