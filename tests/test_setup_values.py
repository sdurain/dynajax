"""The named values of a structure of ``Setup.build`` (step A of the plan of the app
``docs/plans/2026-11-21-mise-en-donnees.md``): the base of ``jax.vmap``, ``jax.grad``, the DOE and the reduced models.

Checked here, on a small Hertz model that holds a value of every kind (E, nu, the thickness, the penalty, the point
and the normal of the rigid plane, two imposed displacements, a total force): every named value moves the result, and
``jax.vmap`` over them equals a loop, ``jax.grad`` equals central differences, ``jax.jacfwd`` equals ``jax.jacrev``;
the compilation cache does not grow with new values; the values are optional and partial everywhere, a key unknown
fails with the close names, a shape that the value does not take fails; ``StaticResult.values`` reaches the scene
(the stresses of each case, ``steps=`` by name); ``K u_f = load()`` with nonzero imposed displacements, and the
global balance of the forces; the rule of the dofs shared by two displacements (the first holds them, the derivative
goes to one name) and of the nodes of no cell (dropped); the blocks by elements declaration and type, the thickness
at the use and ``cell_volume`` in the global cell order; the former paths removed without alias (step C3 of the plan
of 21/11, ``Setup.section`` and ``Structure.hypothesis`` at step A of the plan of 22/11).
"""
import logging
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle
from disc import disc
from devices import on_the_gpu
from dyna_jax.model import Mesh, Setup
from helpers import relative_error

R = 1.0
DECLARED = {"polymer.E": 3000.0, "polymer.nu": 0.3, "disc.thickness": 2.0, "touch.penalty": 100.0,
            "floor.point": [0.0, -R], "floor.normal": [0.05, 1.0], "press.y": -0.01, "symmetry.x": 0.0,
            "push.x": 1.5}


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def hertz_setup(mesh=None):
    """A quarter disc (quad4) pressed on a tilted rigid plane in plane strain, of thickness 2, pushed sideways on
    its cut: a value of every kind of step A."""
    mesh = disc(R, 0.1, fine=0.2, cell_type="quad4") if mesh is None else mesh
    setup = Setup(mesh)
    setup.material("polymer", E=3000.0, nu=0.3, rho=1.2e-9)
    setup.elements("disc", formulation="plane_strain", thickness=2.0)
    setup.displacement("symmetry", nodes="AXIS", x=0.0)
    setup.displacement("press", nodes="TOP", y=-0.01)
    setup.force("push", nodes="TOP", x=1.5, total=True)
    setup.rigid("floor", point=(0.0, -R), normal=(0.05, 1.0))
    setup.contact("touch", slave="ARC", master="floor", penalty=100.0)
    return mesh, setup


@pytest.fixture(scope="module")
def hertz():
    mesh, setup = hertz_setup()
    return mesh, setup.build()


def outputs(structure, mesh, values, preconditioner="auto"):
    """Three outputs of the equilibrium: the contact force along y, the slide of the arc, the reaction along x."""
    result = dj.analysis.static_analysis(structure, values, preconditioner=preconditioner)
    return jnp.stack([result.contact.force[:, 1].sum(), result.displacement[mesh.node_sets["ARC"], 0].sum(),
                      result.reactions[:, 0].sum()])


# ------------------------------------------------------------------------------------------- vmap and grad
def test_the_values_of_the_structure(hertz):
    """``structure.values``: every declared value, in its order, as float64 arrays; a new dict at each call."""
    mesh, structure = hertz
    values = structure.values
    assert list(values) == ["polymer.E", "polymer.nu", "polymer.rho", "disc.thickness", "symmetry.x", "press.y",
                            "push.x", "floor.point", "floor.normal", "touch.penalty"]
    assert all(isinstance(v, jax.Array) and v.dtype == jnp.float64 for v in values.values())
    values["press.y"] = 1.0
    assert float(structure.values["press.y"]) == -0.01
    assert structure.mesh is mesh and structure.tree is None and structure.contacts == ("touch",)
    assert structure.topology.hypotheses == ("plane_strain",)


def test_vmap_over_every_value_equals_a_loop(hertz):
    """Three cases where every named value changes, solved by ``jax.vmap(static_analysis, in_axes=(None, 0))`` and
    one by one: the same displacements, contact forces and reactions; ``StaticResult.values`` holds the cases."""
    mesh, structure = hertz
    k = np.arange(3.0)
    cases = {"polymer.E": 3000.0 * (1 + 0.1 * k), "polymer.nu": 0.3 - 0.02 * k, "disc.thickness": 2.0 + 0.5 * k,
             "touch.penalty": 100.0 * (1 + k), "floor.point": np.stack([0.01 * k, -R - 1e-3 * k], 1),
             "floor.normal": np.stack([0.05 - 0.02 * k, 1.0 + 0 * k], 1), "press.y": -0.01 * (1 + 0.5 * k),
             "symmetry.x": 1e-4 * k, "push.x": 1.5 - k}
    over = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0))
    swept = over(structure, cases)
    assert sorted(swept.values) == sorted(cases) and swept.values["press.y"].shape == (3,)
    for i in range(3):
        one = dj.analysis.static_analysis(structure, {key: value[i] for key, value in cases.items()})
        for field in ("displacement", "reactions"):
            assert relative_error(getattr(swept, field)[i], getattr(one, field)) < 1e-9, (i, field)
        assert relative_error(swept.contact.force[i], one.contact.force) < 1e-9
    assert len(set(np.asarray(swept.contact.force[:, :, 1].sum(1)).round(6))) == 3


def test_grad_equals_central_differences_and_jacfwd_equals_jacrev(hertz):
    """The derivatives of three outputs of the equilibrium in every named value: by ``jax.jacrev`` (reverse),
    ``jax.jacfwd`` (forward), and central differences along a direction of each value; every value moves them.
    ``jacfwd`` equals ``jacrev`` to 1e-9 (measured 7.1e-12), the differences to 1e-5 (measured 4.2e-9). On the GPU the
    equilibrium is solved by the factorization (cuDSS; measured 1.5e-12 and 4.4e-7): its default, Jacobi, stops its
    Newton at ``tol`` (1e-10), whose error the differences divide by h = 1e-6 (measured 3.8e-3 in "touch.penalty", and
    ``jacfwd`` against ``jacrev`` 2.6e-8 in "symmetry.x"; task T01.8)."""
    mesh, structure = hertz
    values = {key: jnp.asarray(value, dtype=jnp.float64) for key, value in DECLARED.items()}
    preconditioner = "factorization" if on_the_gpu() else "auto"
    function = lambda v: outputs(structure, mesh, v, preconditioner)
    reverse = jax.jacrev(function)(values)
    forward = jax.jacfwd(function)(values)
    rng = np.random.default_rng(0)
    for key, value in values.items():
        assert relative_error(forward[key], reverse[key]) < 1e-9, key
        direction = rng.standard_normal(value.shape)
        direction /= np.linalg.norm(direction) if direction.ndim else abs(direction)
        h = 1e-6 * max(float(jnp.abs(value).max()), 1.0)
        plus = function({key: value + h * direction})
        minus = function({key: value - h * direction})
        difference = (np.asarray(plus) - np.asarray(minus)) / (2 * h)
        exact = np.tensordot(np.asarray(reverse[key]), direction, axes=direction.ndim)
        assert np.abs(exact).max() > 0.0, f"{key} moves nothing"
        assert np.abs(difference - exact).max() <= 1e-5 * np.abs(exact).max(), (key, difference, exact)


def test_the_operators_take_the_values(hertz):
    """``stiffness``, ``mass`` and ``load`` take the values, optional and partial, differentiable: K is linear in E
    and in the thickness, M in rho and the thickness; the values of a jitted function are arguments."""
    mesh, structure = hertz
    K = structure.stiffness().to_scipy()
    assert relative_error(structure.stiffness({"polymer.E": 6000.0}).to_scipy().toarray(), 2 * K.toarray()) < 1e-14
    assert relative_error(structure.stiffness({"disc.thickness": 1.0}).to_scipy().toarray(), K.toarray() / 2) < 1e-14
    M = structure.mass().to_scipy().toarray()
    assert relative_error(structure.mass({"polymer.rho": 2.4e-9, "disc.thickness": 4.0}).to_scipy().toarray(),
                          4 * M) < 1e-14
    dK = jax.jacfwd(lambda E: structure.stiffness({"polymer.E": E}).values)(3000.0)
    assert relative_error(dK * 3000.0, structure.stiffness().values) < 1e-14
    traced = jax.jit(lambda s, v: s.stiffness(v).values)(structure, {"polymer.nu": 0.25})
    assert relative_error(traced, structure.stiffness({"polymer.nu": 0.25}).values) < 1e-14
    field = np.full(mesh.n_cells, 3000.0)
    assert relative_error(structure.stiffness({"polymer.E": field}).values, structure.stiffness().values) < 1e-14


def test_the_compilation_cache_does_not_grow(hertz):
    """A new value, a partial dict or none at all reuse the compiled equilibrium; a field given where a number was
    declared compiles once more (a new shape)."""
    from dyna_jax.analysis.static import _equilibrium

    mesh, structure = hertz
    static = dj.analysis.static_analysis
    static(structure, {"press.y": -0.012})
    size = _equilibrium._cache_size()
    for values in ({"press.y": -0.02}, None, {"polymer.E": 2000.0, "touch.penalty": 50.0},
                   {"press.y": np.float32(-0.01)}, {"floor.point": [0.0, -1.001]}, {"disc.thickness": 3},
                   structure.values):
        static(structure, values)
    assert _equilibrium._cache_size() == size
    static(structure, {"polymer.E": np.full(mesh.n_cells, 3000.0)})
    assert _equilibrium._cache_size() == size + 1


def test_the_values_are_checked(hertz):
    """A key unknown fails with the close names (a key is never split); a value of a shape its place does not take,
    or that is no number, fails; the inputs of the former path are refused."""
    mesh, structure = hertz
    static = dj.analysis.static_analysis
    with raises(ValueError, "static_analysis: 'pres.y' is no named value of this structure; close names: 'press.y'"):
        static(structure, {"pres.y": -0.1})
    with raises(ValueError, "stiffness: 'polymer.e' is no named value of this structure; close names: 'polymer.E'"):
        structure.stiffness({"polymer.e": 1.0})
    with raises(ValueError, "load: 'young' is no named value of this structure; the values are ['disc.thickness'"):
        structure.load({"young": 1.0})
    with raises(ValueError, f"the value 'press.y' is a number or one value per node [{mesh.n_nodes}], got shape [3]"):
        static(structure, {"press.y": [0.1, 0.2, 0.3]})
    with raises(ValueError, "the value 'floor.point' is a vector [2], got shape []"):
        structure.contact_state(np.zeros((mesh.n_nodes, 2)), {"floor.point": 0.0})
    with raises(ValueError, "the value 'push.x' is a number, got shape [" + str(mesh.n_nodes) + "]"):
        structure.load({"push.x": np.ones(mesh.n_nodes)})
    with raises(TypeError, "strain_energy: the value 'polymer.E' is a number or an array of numbers, got 'big'"):
        structure.strain_energy(np.zeros((mesh.n_nodes, 2)), {"polymer.E": "big"})
    with raises(TypeError, "mass: values is a dict {'<declaration>.<keyword>': value}"):
        structure.mass([3000.0])
    with raises(TypeError, "unexpected keyword argument 'imposed'"):          # the declarations hold them
        static(structure, imposed=np.zeros((mesh.n_nodes, 2)))
    with raises(ValueError, "u must be the nodal displacements"):
        structure.stress_state(np.zeros(mesh.n_nodes))
    # a value that is not traced is checked as its declaration was
    with raises(ValueError, "static_analysis: the value 'floor.normal' is a nonzero vector, got [0.0, 0.0]"):
        static(structure, {"floor.normal": [0.0, 0.0]})
    with raises(ValueError, "contact_state: the value 'touch.penalty' is positive, got -1"):
        structure.contact_state(np.zeros((mesh.n_nodes, 2)), {"touch.penalty": -1.0})
    with raises(ValueError, "stiffness: the value 'disc.thickness' is positive, got 0"):
        structure.stiffness({"disc.thickness": np.linspace(0.0, 1.0, mesh.n_cells)})
    with raises(ValueError, "mass: the value 'polymer.rho' is >= 0, got -1"):
        structure.mass({"polymer.rho": -1.0})
    with raises(ValueError, "load: the value 'press.y' has values that are not finite"):
        structure.load({"press.y": np.nan})
    penalty = np.zeros(mesh.n_nodes)                     # positive on the slave nodes only: the others do not count
    penalty[mesh.node_sets["ARC"]] = 100.0
    assert relative_error(structure.contact_state(np.zeros((mesh.n_nodes, 2)), {"touch.penalty": penalty}).gap,
                          structure.contact_state(np.zeros((mesh.n_nodes, 2))).gap) == 0.0
    dotted = Setup(mesh)
    dotted.material("Steel 8.8", E=210e3, nu=0.3)
    dotted.elements("all", formulation="plane_stress")
    dotted.displacement("Base.Line", nodes="AXIS", x=0.0)
    dotted.displacement("top", nodes="TOP", y=-0.001)
    built = dotted.build()
    assert {"Steel 8.8.E", "Base.Line.x", "all.thickness"} <= set(built.values)
    assert relative_error(built.stiffness({"Steel 8.8.E": 105e3}).values, built.stiffness().values / 2) < 1e-14


# ------------------------------------------------------------------------------------------- the scene
def test_the_values_of_the_result_reach_the_scene(hertz):
    """A sweep by ``jax.vmap`` keeps its values in ``StaticResult.values``; the scene takes them (with the declared
    ones) for the stresses of each case, and names its steps by them; never given twice: ``view.scene(structure,
    result)`` takes no values."""
    mesh, structure = hertz
    E = jnp.array([2000.0, 3000.0, 4500.0])
    sweep = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0))(structure, {"polymer.E": E})
    scene = dj.view.scene(structure, sweep, steps="polymer.E")
    assert scene.meta["steps"]["label"] == "polymer.E" and np.array_equal(scene.steps, np.asarray(E))
    assert [d["polymer.E"] for d in scene.meta["steps"]["data"]] == E.tolist()
    for i in range(3):
        state = structure.stress_state(sweep.displacement[i], {"polymer.E": E[i]})
        expected = dj.elements.materials.von_mises(state.stress)
        assert relative_error(scene.fields["von_mises"].values[i], expected) < 1e-12
    declared = structure.stress_state(sweep.displacement[0])          # E = 3000: not the stresses of case 0
    assert relative_error(dj.elements.materials.von_mises(declared.stress), scene.fields["von_mises"].values[0]) > 0.1

    one = dj.analysis.static_analysis(structure, {"disc.thickness": 5.0})
    scene = dj.view.scene(structure, one)
    state = structure.stress_state(one.displacement, {"disc.thickness": 5.0})
    assert relative_error(scene.fields["stress"].values[0], state.stress) < 1e-12
    contact, = scene.meta["contacts"]
    assert contact["master"]["kind"] == "plane" and contact["penalty"] == 100.0
    assert contact["slave"] == mesh.node_sets["ARC"].tolist() and contact["master"]["point"] == [0.0, -R]
    lowered = dj.analysis.static_analysis(structure, {"floor.point": [0.0, -1.001], "touch.penalty": 50.0})
    contact, = dj.view.scene(structure, lowered).meta["contacts"]              # the values of the result drawn
    assert contact["master"]["point"] == [0.0, -1.001] and contact["penalty"] == 50.0
    fixed = scene.fields["fixed"].values
    assert fixed[mesh.node_sets["TOP"], 1].all() and fixed[mesh.node_sets["AXIS"], 0].all()
    assert (fixed.sum() == structure.topology.prescribed.sum()
            == mesh.node_sets["TOP"].size + mesh.node_sets["AXIS"].size)
    with raises(TypeError, "unexpected keyword argument 'theta'"):
        dj.view.scene(structure, one, theta={"E": 1.0, "nu": 0.3})
    with raises(ValueError, "scene: steps='press.y' names a value given to each case; it is not in the values"):
        dj.view.scene(structure, sweep, steps="press.y")


# ------------------------------------------------------------------------------------------- the load
def plate(imposed=-0.002):
    """A quad8 plate in plane stress: held at x = 0, an imposed displacement and a force on x = 1, a force on a
    node whose x is imposed (its x share goes to the reactions)."""
    mesh = rectangle(6, 2, 1.0, 0.25).with_degree(2)
    mesh = mesh.with_sets(node_sets={"corner": mesh.node_sets["x1"][:1]})
    setup = Setup(mesh)
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.elements("plate", formulation="plane_stress", thickness=0.01)
    setup.displacement("held", nodes="x0", x=0.0, y=0.0)
    setup.displacement("pull", nodes="x1", x=imposed)
    setup.force("shear", nodes="x1", y=-3.0, total=True)
    setup.force("corner", nodes="corner", x=2.0, y=1.0)
    return mesh, setup.build()


@pytest.mark.slow
def test_the_load_holds_the_imposed_displacements():
    """``K u_f = load()`` gives the equilibrium of `static_analysis`, imposed displacements included; ``load`` is
    differentiable in them and linear (-K_fp u_p); the reactions balance the forces, those put on a support too."""
    mesh, structure = plate()
    K, f = structure.stiffness(), structure.load()
    result = dj.analysis.static_analysis(structure)
    u_f = dj.linalg.factorize(K).solve(f)
    assert relative_error(u_f, structure.dofmap.restrict(result.displacement)) < 1e-10
    assert relative_error(K @ structure.dofmap.restrict(result.displacement), f) < 1e-9
    assert np.allclose(result.displacement[mesh.node_sets["x1"], 0], -0.002)
    forces = structure.load({"pull.x": 0.0})                                    # the declared forces alone
    lifting = structure.load({"shear.y": 0.0, "corner.x": 0.0, "corner.y": 0.0})   # -K_fp u_p alone
    assert relative_error(forces + lifting, f) < 1e-12 and np.abs(lifting).max() > 0.0
    assert relative_error(structure.load({"shear.y": 0.0, "corner.x": 0.0, "corner.y": 0.0, "pull.x": -0.004}),
                          2 * lifting) < 1e-12
    d_load = jax.jacfwd(lambda p: structure.load({"pull.x": p}))(-0.002)
    assert relative_error(d_load * -0.002, lifting) < 1e-12
    total = result.reactions.sum(axis=0) + jnp.array([2.0, 1.0 - 3.0])      # the forces of the declarations
    assert np.abs(total).max() < 1e-9 * np.abs(result.reactions).max()
    corner = mesh.node_sets["corner"][0]
    internal = jax.grad(structure.strain_energy)(result.displacement)
    assert float(result.reactions[corner, 0]) == pytest.approx(float(internal[corner, 0]) - 2.0, rel=1e-12)
    assert float(result.reactions[corner, 1]) == 0.0


def test_the_global_balance_with_contact(hertz):
    """The reactions, the declared forces and the contact forces on the body sum to zero (the plane takes the
    contact forces); the reaction along x balances the push and the slide on the tilted plane. Without values given,
    the result keeps an empty dict."""
    mesh, structure = hertz
    result = dj.analysis.static_analysis(structure)
    assert result.values == {}
    total = result.reactions.sum(0) + result.contact.force.sum(0) + jnp.array([1.5, 0.0])
    assert np.abs(total).max() < 1e-9 * np.abs(result.reactions).max()
    assert float(result.contact.force[:, 1].sum()) > 0.0


# ------------------------------------------------------------------------------------------- dofs and nodes
def test_a_dof_of_two_displacements_takes_the_first_one(caplog):
    """The first displacement holds a shared dof (said at INFO level at the build): its value is the first one's,
    and the derivative goes to that name only."""
    mesh = rectangle(4, 2, 1.0, 0.5)
    setup = Setup(mesh)
    setup.material("steel", E=210e3, nu=0.3)
    setup.elements("plate", formulation="plane_strain")
    setup.displacement("held", nodes="x0", x=0.0, y=0.0)
    setup.displacement("pull", nodes="x1", x=0.01)
    setup.displacement("corner", nodes=mesh.node_sets["x1"][:1], x=0.5, y=0.0)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        structure = setup.build()
    assert "displacement 'corner': 1 dofs x are already prescribed by 'pull', which holds them" in caplog.text
    corner = mesh.node_sets["x1"][0]
    result = dj.analysis.static_analysis(structure)
    assert float(result.displacement[corner, 0]) == 0.01 and float(result.displacement[corner, 1]) == 0.0
    tip = lambda v: dj.analysis.static_analysis(structure, v).displacement[corner, 0]
    derivative = jax.grad(tip)({"pull.x": 0.01, "corner.x": 0.5})
    assert float(derivative["pull.x"]) == 1.0 and float(derivative["corner.x"]) == 0.0


def test_the_nodes_of_no_cell_are_dropped(caplog):
    """A node of no cell has no unknown (the same free dofs as without it), a zero displacement and no reaction,
    and the build says so at INFO level; the former path had to fix it."""
    mesh = rectangle(4, 2, 1.0, 0.5)
    lone = Mesh(np.vstack([mesh.nodes, [[2.0, 2.0, 0.0]]]), mesh.cells, dict(mesh.node_sets))
    structures = []
    for m in (mesh, lone):
        setup = Setup(m)
        setup.material("steel", E=210e3, nu=0.3)
        setup.elements("plate", formulation="plane_strain")
        setup.displacement("held", nodes="x0", x=0.0, y=0.0)
        setup.force("tip", nodes="x1", y=-1.0)
        with caplog.at_level(logging.INFO, logger="dyna_jax.model.structure"):
            structures.append(setup.build())
    assert "; 1 node in no cell (dropped); " in caplog.text
    plain, dropped = structures
    assert dropped.dofmap.n_free == plain.dofmap.n_free and dropped.dofmap.fixed[-2:].all()
    setup.force("spread", nodes=np.r_[lone.node_sets["x1"], lone.n_nodes - 1], y=-3.0, total=True)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.structure"):
        spread = setup.build()
    assert "force 'spread': 1 of its nodes are in no cell, left out" in caplog.text
    tip = mesh.node_sets["x1"].size
    assert float(spread.load()[1::2].sum()) == pytest.approx(-tip - 3.0, rel=1e-14)     # none of it lost
    result = dj.analysis.static_analysis(dropped)
    assert not result.displacement[-1].any() and not result.reactions[-1].any()
    assert relative_error(result.displacement[:-1], dj.analysis.static_analysis(plain).displacement) < 1e-12
    assert not dropped.topology.prescribed[-2:].any()


# ------------------------------------------------------------------------------------------- the blocks
def test_blocks_by_elements_and_type_and_the_thickness_at_the_use():
    """Two elements declarations that take the cells out of the mesh order, with their own thickness:
    ``cell_volume`` in the global cell order (area times thickness), K that of one declaration when the thicknesses
    agree, a field of thickness; a plane stress declaration beside a plane strain one (one block each, its own law);
    the volume follows the nodes."""
    mesh = rectangle(4, 2, 2.0, 1.0)
    area = np.full(mesh.n_cells, 0.25)
    right = mesh.cells_where(lambda x, y, z: x > 1.0)

    def build(thick_left, thick_right, right_hypothesis="plane_strain"):
        setup = Setup(mesh)
        setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
        setup.elements("right", right, formulation=right_hypothesis, thickness=thick_right)
        setup.elements("left", mesh.cells_where(lambda x, y, z: x < 1.0), formulation="plane_strain",
                       thickness=thick_left)
        setup.displacement("held", nodes="x0", x=0.0, y=0.0)
        setup.force("tip", nodes="x1", y=-1.0)
        return setup.build()

    two = build(0.1, 0.3)
    assert [c.tolist() for c in two.topology.cells] == [right.tolist(), np.setdiff1d(np.arange(8), right).tolist()]
    expected = np.where(np.isin(np.arange(mesh.n_cells), right), 0.3, 0.1) * area
    assert relative_error(two.cell_volume, expected) < 1e-14
    same = build(0.2, 0.2)
    one = Setup(mesh)
    one.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    one.elements("all", formulation="plane_strain", thickness=0.2)
    one.displacement("held", nodes="x0", x=0.0, y=0.0)
    one = one.build()
    assert relative_error(same.stiffness().to_scipy().toarray(), one.stiffness().to_scipy().toarray()) < 1e-14
    assert relative_error(same.mass().to_scipy().toarray(), one.mass().to_scipy().toarray()) < 1e-14
    assert relative_error(one.with_nodes(mesh.nodes * 2.0).cell_volume, 4 * 0.2 * area) < 1e-14
    field = np.linspace(0.1, 0.8, mesh.n_cells)
    assert relative_error(two.stiffness({"right.thickness": field, "left.thickness": field}).to_scipy().toarray(),
                          one.stiffness({"all.thickness": field}).to_scipy().toarray()) < 1e-14
    mixed = build(0.1, 0.1, "plane_stress")
    assert mixed.topology.hypotheses == ("plane_stress", "plane_strain")
    softer = mixed.stiffness().to_scipy().toarray()
    stiffer = build(0.1, 0.1).stiffness().to_scipy().toarray()
    assert np.trace(softer) < np.trace(stiffer)          # plane stress: E / (1 - nu^2) < the plane strain modulus
    solved = dj.analysis.static_analysis(mixed)
    assert "hypothesis" not in dj.view.scene(mixed, solved).meta                # each block has its own
    assert dj.view.scene(two, dj.analysis.static_analysis(two)).meta["hypothesis"] == "plane_strain"
    state = mixed.stress_state(solved.displacement)
    plane_stress, plane_strain = state.point_stress
    assert np.abs(plane_stress[..., 2, 2]).max() < 1e-12 * np.abs(plane_stress).max()
    assert np.abs(plane_strain[..., 2, 2]).max() > 0.1 * np.abs(plane_strain).max()


# ------------------------------------------------------------------------------------------- what stays
def test_what_the_build_refuses_and_the_former_path_is_gone(hertz):
    """The mass needs rho, and so does a gravity (refused by the build). The former path is removed without alias
    (step C3): ``Structure.build`` and theta, the public ``Contact`` and ``RigidPlane``, ``nodal_load``, ``loads=``
    of `static_analysis` (``imposed=``: `test_the_values_are_checked`); and at step A of the plan of 22/11,
    ``Setup.section`` and ``Structure.hypothesis``."""
    mesh, _ = hertz
    _, setup = hertz_setup(mesh)
    setup.material("polymer", E=3000.0, nu=0.3)
    with raises(ValueError, "the materials ['polymer'] have no rho (setup.material(name, ..., rho=...))"):
        setup.build().mass()
    setup.gravity("weight", y=-9810.0)
    with raises(ValueError, "gravity 'weight': the materials ['polymer'] of its cells have no rho"):
        setup.build()
    from dyna_jax.model import contact as contact_module, structure as structure_module
    assert not hasattr(dj.model.Structure, "build") and not hasattr(dj.model.Structure, "hypothesis")
    assert not hasattr(Setup, "section")
    for module, names in [(dj.model, ("Contact", "RigidPlane")), (contact_module, ("Contact", "RigidPlane")),
                          (dj.assembly, ("nodal_load",)), (structure_module, ("PARAMETERS",))]:
        assert not [name for name in names if hasattr(module, name)], module.__name__
    with raises(TypeError, "unexpected keyword argument 'loads'"):
        dj.analysis.static_analysis(hertz[1], loads=np.zeros(hertz[1].dofmap.n_free))


def test_the_structure_is_independent_of_its_setup_after_the_build(hertz):
    """The structure keeps a frozen copy of the declarations: declaring again in the setup or in a copy changes
    nothing in it; two builds of copies are two structures."""
    mesh, _ = hertz
    _, setup = hertz_setup(mesh)
    structure = setup.build()
    variant = setup.copy()
    variant.material("polymer", E=1.0, nu=0.2, rho=1.0)
    setup.displacement("press", nodes="TOP", y=-0.5)
    setup.force("extra", nodes="ARC", y=1.0)
    assert float(structure.values["polymer.E"]) == 3000.0 and float(structure.values["press.y"]) == -0.01
    assert "extra.y" not in structure.values and "extra" not in structure.topology.declarations
    assert float(variant.build().values["polymer.E"]) == 1.0 and float(setup.build().values["press.y"]) == -0.5
