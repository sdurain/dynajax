"""The forces of the contact pair by pair and the named statuses (task E3 of the plan ``to_do/15_exemples/PLAN.md``,
decision ``docs/decisions/2026-12-02-contact-pair-outputs.md``): `model.ContactState.normal` [n_pairs], the normal
force of each pair in N, and ``tangential`` [n_pairs, d], its tangential force; `model.Structure.contact_pairs`, the
pairs of a named contact; `model.STATUSES` and `model.OPEN`, `model.STUCK`, `model.SLIDING`; an integer observation
of a transient analysis in its dtype.

The references are independent of the new fields:

* the nodal contact forces `ContactState.force`, the pullback of the kinematics of the pairs (another path of the
  code): on a plane master the sum of ``normal`` over the pairs of a contact is the normal component of the sum of
  ``force`` over its slave nodes, the sum of ``tangential`` its tangential part (to the round-off);
* the weights of the pairs written here from the mesh (a quarter of the area of each regular quad4 facet at each of
  its nodes, half of the length of each segment in plane): ``normal = w pressure`` and ``tangential = w traction``;
* the full model for the reduced one (a complete basis, and the static modes that make a few modes exact in statics);
* a structure that holds one contact of two for the slice of each (`Structure.contact_pairs`);
* the run without ``observe`` for the observations of a transient analysis;
* central finite differences for ``jax.grad``, the CPU for the GPU.
"""
import re

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import transient as transient_module
from helpers import pressed_block, reduction, stack
from test_reduced_model import two_blocks, worst

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest): the identities hold to the round-off
pytestmark = pytest.mark.usefixtures("on_the_cpu")
TOL = 1e-12


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def nodal_totals(structure, state, name, normal_axis=-1):
    """The sums over the slave nodes of the contact ``name`` of the nodal contact force (the master rigid, or meshed
    on other nodes: the force on the slave), ``(normal, tangential [d])`` along the axis ``normal_axis`` of a plane
    master: the references of the sums of ``normal`` and ``tangential``."""
    slave = np.unique(structure.contact_nodes[structure.contact_pairs(name)])
    total = np.asarray(state.force)[..., slave, :].sum(axis=-2)
    tangential = total.copy()
    tangential[..., normal_axis] = 0.0
    return total[..., normal_axis], tangential


def weights_by_hand(mesh, slave, cell):
    """The weight w of each pair (its slave node ``slave``) on the regular bottom face of `helpers.pressed_block`: a
    quarter of the area of each quad4 facet of 0.25 x 0.2 at each of its nodes (hex8), half of each segment of 0.125
    in plane strain of unit thickness (quad4)."""
    x = mesh.nodes[slave]
    inner = lambda v, high: np.where((v > 1e-12) & (v < high - 1e-12), 2.0, 1.0)      # noqa: E731
    if cell == "hex8":
        return 0.25 * 0.2 / 4.0 * inner(x[:, 0], 1.0) * inner(x[:, 1], 0.6)
    return 0.125 / 2.0 * inner(x[:, 0], 1.0)


# --------------------------------------------------------------------------------------------- the statuses
def test_the_statuses_have_public_names():
    """`model.STATUSES` and its indices by name, the values of `ContactState.status` (int32): `OPEN` 0, `STUCK` 1,
    `SLIDING` 2, the same objects in ``dj.model`` and in its module ``dj.model.contact``."""
    assert dj.model.STATUSES == ("open", "stuck", "sliding")
    assert (dj.model.OPEN, dj.model.STUCK, dj.model.SLIDING) == (0, 1, 2)
    assert [dj.model.STATUSES[k] for k in (dj.model.OPEN, dj.model.STUCK, dj.model.SLIDING)] == list(dj.model.STATUSES)
    assert dj.model.contact.SLIDING is dj.model.SLIDING and dj.model.contact.STATUSES is dj.model.STATUSES
    assert {"OPEN", "STUCK", "SLIDING", "STATUSES"} <= set(dj.model.__all__)


# ------------------------------------------------------------------------------- the normal force of each pair
@pytest.mark.parametrize("cell, method, friction", [("hex8", "penalty", None), ("hex8", "penalty", 0.3),
                                                    ("quad4", "penalty", 0.3), ("hex20", "penalty", None),
                                                    ("hex8", "augmented", 0.3), ("hex8", "lagrange", 0.3)])
def test_the_forces_of_the_pairs_of_a_block_on_a_plane(cell, method, friction):
    """A block pressed by 1e-3 onto a rigid plane (`helpers.pressed_block`; its top held across, so that the Poisson
    effect loads the friction: 6 pairs stuck and 14 sliding of 20 in hex8, 7 and 2 of 9 in plane, with mu 0.3), every
    method: the sum of ``normal`` over the pairs is the normal component of the sum of the nodal contact force over the
    slave nodes, the sum of ``tangential`` its tangential part (to 1e-12 of the normal force: 1.5e-16 at most
    measured); ``normal`` is positive or zero, zero where the pair is open, within Coulomb's disc |t| <= mu N; on the
    linear facets (hex8, quad4) ``normal`` is w ``pressure`` and ``tangential`` w ``traction``, w the weight written by
    hand (1e-12: 3.9e-16 at most); with the multipliers (``"augmented"``, ``"lagrange"``) the force of the method, the
    gap then about zero (below 1e-4 h, the tolerance of the augmented Lagrangian: 1.5e-6 h measured; Lagrange's below
    1e-12 h: 4e-19 h); on the quadratic facets (hex20) the force of the pair in the positive basis, its sum the normal
    force (1.5e-16). The tangential forces are zero without friction; the statuses int32, read by ``np.bincount``."""
    mesh, structure, bottom = pressed_block(cell, friction=friction, method=method)
    result = dj.analysis.static_analysis(structure, tol=TOL)
    state = result.contact
    pairs = structure.contact_pairs("touch")
    assert pairs == slice(0, structure.contact_nodes.size)
    normal, tangential = np.asarray(state.normal), np.asarray(state.tangential)
    d = structure.dofmap.dofs_per_node
    assert normal.shape == structure.contact_nodes.shape and tangential.shape == normal.shape + (d,)
    N_nodes, T_nodes = nodal_totals(structure, state, "touch")
    total = normal.sum()
    assert total > 0.0
    measured = {"sum normal": abs(total - N_nodes) / total,
                "sum tangential": np.abs(tangential.sum(axis=0) - T_nodes).max() / total}
    assert max(measured.values()) < 1e-12, measured
    status = np.asarray(state.status)
    assert status.dtype == np.int32
    counts = np.bincount(status, minlength=3)
    assert np.all(normal >= 0.0) and np.all(normal[status == dj.model.OPEN] == 0.0)
    assert counts[dj.model.OPEN] < status.size
    if friction is None:
        assert np.all(tangential == 0.0) and counts[dj.model.STUCK] == 0
    else:
        assert np.abs(tangential).max() > 1e-3 * np.abs(normal).max()
        assert counts[dj.model.STUCK] > 0 and (method != "penalty" or cell != "hex8" or counts[dj.model.SLIDING] > 0)
        assert np.all(np.linalg.norm(tangential, axis=1) <= friction * normal + 1e-12 * normal.max())
    if cell in ("hex8", "quad4"):
        w = weights_by_hand(mesh, structure.contact_nodes, cell)
        measured["w pressure"] = np.abs(normal - w * np.asarray(state.pressure)).max() / normal.max()
        measured["w traction"] = np.abs(tangential - w[:, None] * np.asarray(state.traction)).max() / normal.max()
        assert max(measured.values()) < 1e-12, measured
    h = np.concatenate([np.asarray(g.length) for g in structure.contact_geometry])
    closed = normal > 0.0
    measured["gap / h"] = np.max(np.abs(np.asarray(state.gap)[closed]) / h[closed])
    print(f"{cell} {method} {friction}: statuses {counts.tolist()}, " +
          ", ".join(f"{k} {v:.1e}" for k, v in measured.items()))
    if method == "augmented":
        assert np.max(-np.asarray(state.gap)[closed] / h[closed]) < 1e-4
    elif method == "lagrange":
        assert measured["gap / h"] < 1e-12


def two_contacts(friction=None, rho=None):
    """``(mesh, structure, single)``: two hex8 blocks (`helpers.stack`), the upper one (1 x 0.6 x 0.4) pressed by
    1e-3 by its top onto the lower one (held by its bottom); the bottom facets of the upper block split in two
    contacts on the top of the lower one, "left" (x <= 0.5) and "right" (x >= 0.5, the nodes at x = 0.5 in both);
    ``single``, the same model with the contact "left" alone; ``rho``: a density (a reduced model needs one)."""
    lower = box(4, 3, 2, 1.2, 0.8, 0.3, origin=(-0.1, -0.1, -0.3))
    upper = box(4, 3, 2, 1.0, 0.6, 0.4)
    mesh = stack(lower, upper)
    bottom = mesh.node_sets["upper_z0"]
    x = mesh.nodes[bottom, 0]
    mesh = mesh.with_sets(node_sets={"LEFT": bottom[x <= 0.5 + 1e-12], "RIGHT": bottom[x >= 0.5 - 1e-12]})

    def build(names):
        setup = dj.model.Setup(mesh)
        setup.material("polymer", E=1000.0, nu=0.3, **({} if rho is None else {"rho": rho}))
        setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
        setup.displacement("press", nodes="upper_z1", x=0.0, y=0.0, z=-1e-3)
        for name in names:
            setup.contact(name.lower(), slave=name, master="lower_z1", friction=friction)
        return setup.build()

    return mesh, build(("LEFT", "RIGHT")), build(("LEFT",))


def test_the_pairs_of_each_named_contact():
    """Two contacts of one structure on a meshed master: `Structure.contact_pairs` gives the slice of the pairs of
    each, in their order of declaration (contiguous, the two together every pair), their slave nodes those of its
    region; the normal force of each (the sum of ``normal`` over its slice) is that of the structure with this contact
    alone at the same displacements (``contact_state``, the nodal forces on the slave nodes; its pairs the same: 1e-12,
    0 measured), the two together the force on the slave nodes (1e-12, 0); a name that is not a contact is refused with
    the close names, a name that is not a string too; a structure without contact has no pairs."""
    mesh, structure, single = two_contacts()
    left, right = structure.contact_pairs("left"), structure.contact_pairs("right")
    n = structure.contact_nodes.size
    assert left.start == 0 and left.stop == right.start and right.stop == n and left.step is None
    np.testing.assert_array_equal(structure.contact_nodes[left], mesh.node_sets["LEFT"])
    np.testing.assert_array_equal(structure.contact_nodes[right], mesh.node_sets["RIGHT"])
    result = dj.analysis.static_analysis(structure, tol=TOL)
    state = result.contact
    normal = np.asarray(state.normal)
    alone = single.contact_state(result.displacement)
    reference = np.asarray(alone.force)[mesh.node_sets["LEFT"], 2].sum()
    upper = mesh.node_sets["upper_z0"]
    whole = np.asarray(state.force)[upper, 2].sum()
    measured = {"left alone": abs(normal[left].sum() - reference) / abs(reference),
                "pairs alone": np.abs(np.asarray(alone.normal) - normal[left]).max() / normal.max(),
                "both": abs(normal.sum() - whole) / whole}
    print(", ".join(f"{k} {v:.1e}" for k, v in measured.items()))
    assert max(measured.values()) < 1e-12, measured
    assert normal[right].sum() > 0.0
    with raises(ValueError, "contact_pairs: no contact 'lft' in this structure (its contacts: ['left', 'right']); "
                "close names: 'left'"):
        structure.contact_pairs("lft")
    with raises(TypeError, "contact_pairs: name is the name of a contact (a string), got 0"):
        structure.contact_pairs(0)
    setup = dj.model.Setup(box(1, 1, 1))
    setup.material("steel", E=210e3, nu=0.3)
    setup.displacement("base", nodes="z0", x=0.0, y=0.0, z=0.0)
    with raises(ValueError, "contact_pairs: no contact 'left' in this structure (its contacts: [])"):
        setup.build().contact_pairs("left")


def test_a_contact_by_its_name():
    """``state[name]`` (task TR1, decision ``docs/decisions/2026-12-04-one-transient.md``): the `ContactState` of the
    pairs of one contact, its fields per pair (gap, pressure, traction, slip, status, normal, tangential) equal bit for
    bit to the slices of `Structure.contact_pairs`, ``force`` and ``energy`` None, its contacts its name alone; the same
    on the result of a ``jax.jit`` (inside it and on its output: the sum of ``normal`` equal to 1e-12, measured 0) and
    on the cases of a ``jax.vmap`` over the press (its leading axis kept, bit for bit), on the reduced model of the
    structure (6 modes and their static modes); a function of an ``observe`` reads it on a static result
    (``OBSERVE["N"](pressed)``: the sum of the normal forces of the pairs, bit for bit); the names survive a pickle;
    a name that is not a contact raises KeyError with the contacts and the close names; an integer still indexes the
    tuple of the fields."""
    import pickle

    mesh, structure, _ = two_contacts(friction=0.3, rho=1000.0)
    pressed = dj.analysis.static_analysis(structure, tol=TOL)
    state = pressed.contact
    assert repr(state.contacts) == "{'left': pairs 0:12, 'right': pairs 12:24}"
    per_pair = ("gap", "pressure", "traction", "slip", "status", "normal", "tangential")
    presses = jnp.array([-1e-3, -2e-3])
    cases = jax.vmap(lambda z: dj.analysis.static_analysis(structure, {"press.z": z}, tol=TOL).contact)(presses)
    reduced = reduction(structure, 6)
    on_reduced = dj.analysis.static_analysis(reduced, tol=TOL).contact
    for name in ("left", "right"):
        pairs = structure.contact_pairs(name)
        for whole, axes in ((state, ()), (cases, (slice(None),)), (on_reduced, ())):
            alone = whole[name]
            for field in per_pair:
                np.testing.assert_array_equal(getattr(alone, field), getattr(whole, field)[axes + (pairs,)])
            assert alone.force is None and alone.energy is None and alone.contacts.names == (name,)
            assert alone.normal.shape[-1] == 12 and alone[name].normal.shape == alone.normal.shape
    assert float(state["right"].normal.sum()) > 0.0 and cases["left"].normal.shape == (2, 12)
    OBSERVE = {"N": lambda r: r.contact["left"].normal.sum()}
    assert float(OBSERVE["N"](pressed)) == float(state.normal[structure.contact_pairs("left")].sum())
    inside = jax.jit(lambda z: OBSERVE["N"](dj.analysis.static_analysis(structure, {"press.z": z}, tol=TOL)))
    outside = jax.jit(lambda z: dj.analysis.static_analysis(structure, {"press.z": z}, tol=TOL).contact)
    for got in (inside(-1e-3), outside(-1e-3)["left"].normal.sum()):
        np.testing.assert_allclose(float(got), float(OBSERVE["N"](pressed)), rtol=1e-12)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(state))["left"].normal, state["left"].normal)
    with raises(KeyError, "ContactState: no contact 'lft' (its contacts: ['left', 'right']); close names: 'left'"):
        state["lft"]
    assert state[0] is state.gap and state[-1] is state.contacts


# ------------------------------------------------------------------------------------------- the reduced model
def test_the_reduced_model_gives_the_forces_of_the_pairs_of_the_structure():
    """The two blocks of `test_reduced_model.two_blocks` (friction, a drive: every closed pair in steady sliding, a
    gap field): a complete basis gives ``normal`` and ``tangential`` of the full model (1e-10: 1.9e-13 measured), a
    basis of 6 modes with its static modes too (exact in statics: 1e-10, 3.8e-13 measured), pair by pair as in
    the full model, while ``force`` is on the kept nodes; the sum of ``normal`` is the force on the slave nodes read
    among the kept nodes (``np.searchsorted(reduced.nodes, slave)``, the expression that it replaces: 1e-12, 0
    measured)."""
    mesh, structure = two_blocks()
    full = dj.analysis.static_analysis(structure, tol=TOL)
    slave = mesh.node_sets["upper_z0"]
    for modes, keep in ((None, "all"), (6, None)):                  # None: a complete basis
        reduced = reduction(structure, modes or 0, keep=keep, complete=modes is None)
        result = dj.analysis.static_analysis(reduced, tol=TOL)
        for name in ("normal", "tangential"):
            difference = worst(getattr(result.contact, name), getattr(full.contact, name))
            print(f"{modes} modes: {name} {difference:.1e}")
            assert difference < 1e-10, (modes, name, difference)
        assert result.contact.normal.shape == full.contact.normal.shape
        assert result.contact.force.shape == (reduced.nodes.size, 3)
        rows = np.searchsorted(reduced.nodes, slave)
        assert np.array_equal(reduced.nodes[rows], slave)
        normal = float(result.contact.normal.sum())
        by_rows = float(np.asarray(result.contact.force)[rows, 2].sum())
        print(f"{modes} modes: by rows {abs(normal - by_rows) / normal:.1e}")
        assert normal > 0.0 and abs(normal - by_rows) < 1e-12 * normal, (normal, by_rows)


# --------------------------------------------------------------------------------- a transient, observed
def planar_belt(kick=None):
    """``(mesh, structure)``: a block 1 x 0.5 of 8 x 4 quad4 (plane strain, E 1000, nu 0.3, rho 1e-3: its first period
    about 2e-3) pressed by 1e-3 by its top ("press", x held) onto the rigid belt y = 0 running at 2 along x ("touch",
    mu 0.3); ``kick``, an initial upward velocity of its nodes beyond x = 0.6 ("kick"), which opens pairs for a
    while."""
    mesh = rectangle(8, 4, 1.0, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3, rho=1e-3)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    if kick is not None:
        setup.initial_velocity("kick", nodes=np.flatnonzero(mesh.nodes[:, 0] > 0.6), x=0.0, y=kick)
    setup.rigid("belt", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="belt", friction=0.3, drive=(2.0, 0.0))
    return mesh, setup.build()


def test_a_transient_observes_the_forces_and_the_integer_statuses():
    """The belt kicked from its static (steady sliding), 40 steps of generalized-alpha that open pairs and close them
    again: observed at each instant through the contact by its name (``r.contact["touch"]``, task TR1), the sum of
    ``normal`` is the normal force on the slave nodes and the sum of ``tangential`` its friction force (1e-12 of the
    normal force: 1.3e-16 measured), equal bit for bit to the sum over the slice of `Structure.contact_pairs`, and they
    equal the fields of the run without ``observe`` (1e-12: 2.6e-16), whose ``contact["touch"]`` keeps the axis of
    the instants (bit for bit its slices); the same function on the static result gives its normal force (bit for
    bit); the counts of the statuses (``jnp.bincount``, notebook 13) those of the run; the
    observed statuses and the count of sliding pairs keep their integer dtypes
    (``throw=True``, the default), equal to those of the run without ``observe``, so that ``np.bincount`` reads them
    (an instant not reached, which ``throw=True`` makes impossible but under ``EQX_ON_ERROR=nan``, 0: `model.OPEN`,
    never the cast of a NaN); with ``throw=False`` they come back as floats (NaN where a failed case did not reach),
    the same values."""
    mesh, structure = planar_belt(kick=2.0)
    static = dj.analysis.static_analysis(structure, tol=TOL)
    slave = structure.contact_nodes
    pairs = structure.contact_pairs("touch")
    observe = {"normal": lambda r: r.contact["touch"].normal.sum(),
               "sliced": lambda r: r.contact.normal[pairs].sum(),
               "pressed": lambda r: r.contact.force[slave, 1].sum(),
               "friction": lambda r: r.contact["touch"].tangential.sum(axis=0),
               "dragged": lambda r: r.contact.force[slave, 0].sum(),
               "status": lambda r: r.contact["touch"].status,
               "statuses": lambda r: jnp.bincount(r.contact["touch"].status, length=3),
               "sliding": lambda r: jnp.sum(r.contact.status == dj.model.SLIDING)}
    t = jnp.linspace(0.0, 4e-3, 41)
    settings = dj.analysis.transient_settings(tol=TOL)
    run = dj.analysis.transient_analysis(structure, None, {"time": t}, static, settings=settings, observe=observe)
    whole = dj.analysis.transient_analysis(structure, None, {"time": t}, static, settings=settings)
    seen = {name: np.asarray(value) for name, value in run.observed.items()}
    scale = np.abs(seen["normal"]).max()
    normal, tangential = (np.asarray(getattr(whole.contact, name)).sum(axis=1) for name in ("normal", "tangential"))
    measured = {"normal": np.abs(seen["normal"] - seen["pressed"]).max() / scale,
                "friction": np.abs(seen["friction"][:, 0] - seen["dragged"]).max() / scale,
                "normal unobserved": np.abs(seen["normal"] - normal).max() / scale,
                "friction unobserved": np.abs(seen["friction"] - tangential).max() / scale}
    print(", ".join(f"{k} {v:.1e}" for k, v in measured.items()))
    assert max(measured.values()) < 1e-12, measured
    assert np.all(seen["friction"][:, 1] == 0.0)
    assert seen["status"].dtype == np.int32 and np.issubdtype(seen["sliding"].dtype, np.integer)
    np.testing.assert_array_equal(seen["status"], np.asarray(whole.contact.status))
    counts = np.array([np.bincount(row, minlength=3) for row in seen["status"]])
    np.testing.assert_array_equal(counts, seen["statuses"])
    np.testing.assert_array_equal(seen["normal"], seen["sliced"])
    assert float(observe["normal"](static)) == float(static.contact.normal.sum())
    for name in ("normal", "tangential", "status"):            # the result: the axis of the instants kept
        np.testing.assert_array_equal(getattr(whole.contact["touch"], name), getattr(whole.contact, name)[:, pairs])
    np.testing.assert_array_equal(counts[:, dj.model.SLIDING], seen["sliding"])
    assert counts[:, dj.model.OPEN].max() > 0 and counts[:, dj.model.SLIDING].min() > 0, counts
    restored = transient_module._restored(jnp.array([[2.0, 1.0], [jnp.nan, jnp.nan]]), jnp.dtype(jnp.int32), True)
    assert restored.dtype == jnp.int32 and np.asarray(restored).tolist() == [[2, 1], [0, 0]]
    floats = dj.analysis.transient_analysis(structure, None, {"time": t}, static, observe=observe,
                                            settings=dj.analysis.transient_settings(tol=TOL, throw=False))
    assert floats.status == dfx.RESULTS.successful
    for name in ("status", "sliding"):
        assert floats.observed[name].dtype == jnp.float64
        np.testing.assert_array_equal(np.asarray(floats.observed[name]).astype(int), seen[name])


@pytest.mark.slow
def test_a_transient_of_the_reduced_model_observes_the_forces_of_the_pairs():
    """The two blocks of `test_reduced_model.two_blocks` reduced on 6 modes (and their static modes), from
    their static (a drive: steady sliding), 20 steps observed: the sum of ``normal`` of the contact by its name
    (``r.contact["touch"]``) equals the normal force on the
    slave nodes read among the kept nodes (``np.searchsorted(reduced.nodes, slave)``, the expression of notebook 13
    that it replaces: 1e-12, 2.1e-16 measured), the observed statuses are integers; the fields of the run without
    ``observe`` are the same (1e-12: 2.1e-16)."""
    mesh, structure = two_blocks()
    reduced = reduction(structure, 6)
    static = dj.analysis.static_analysis(reduced, tol=TOL)
    rows = np.searchsorted(reduced.nodes, mesh.node_sets["upper_z0"])
    observe = {"normal": lambda r: r.contact["touch"].normal.sum(),
               "pressed": lambda r: r.contact.force[rows, 2].sum(),
               "status": lambda r: r.contact["touch"].status}
    t = jnp.linspace(0.0, 0.02, 21)
    settings = dj.analysis.transient_settings(tol=TOL)
    run = dj.analysis.transient_analysis(reduced, None, {"time": t}, static, settings=settings, observe=observe)
    whole = dj.analysis.transient_analysis(reduced, None, {"time": t}, static, settings=settings)
    normal, pressed = np.asarray(run.observed["normal"]), np.asarray(run.observed["pressed"])
    scale = np.abs(normal).max()
    measured = {"by rows": np.abs(normal - pressed).max() / scale,
                "unobserved": np.abs(normal - np.asarray(whole.contact.normal).sum(axis=1)).max() / scale}
    print(", ".join(f"{k} {v:.1e}" for k, v in measured.items()))
    assert scale > 0.0 and max(measured.values()) < 1e-12, measured
    status = np.asarray(run.observed["status"])
    assert status.dtype == np.int32
    np.testing.assert_array_equal(status, np.asarray(whole.contact.status))
    assert np.bincount(status.ravel(), minlength=3)[dj.model.SLIDING] > 0


# ----------------------------------------------------------------------------------------- the derivatives
@pytest.mark.parametrize("friction", [None, 0.3])
def test_the_derivatives_of_the_normal_force(friction):
    """The normal force of the contact of `helpers.pressed_block` (hex8), the sum of ``normal``, a function of the
    press, E and the penalty: ``jax.grad`` against central finite differences (relative steps 1e-5: 1e-6, 6.3e-10 at
    most measured, in the penalty) and ``jax.jvp`` along a direction equal to the gradient's product (1e-12: 6.3e-16),
    without and with friction (pairs stuck and sliding)."""
    mesh, structure, bottom = pressed_block("hex8", friction=friction)
    pairs = structure.contact_pairs("touch")
    names = ("press.z", "polymer.E", "touch.penalty")
    x0 = {name: jnp.asarray(structure.values[name], jnp.float64) for name in names}

    def force(values):
        return dj.analysis.static_analysis(structure, values, tol=TOL).contact.normal[pairs].sum()

    gradient = jax.grad(force)(x0)
    for name in names:
        step = 1e-5 * abs(float(x0[name]))
        plus = float(force({**x0, name: x0[name] + step}))
        minus = float(force({**x0, name: x0[name] - step}))
        difference = (plus - minus) / (2 * step)
        print(f"{friction} d/d{name}: {abs(float(gradient[name]) / difference - 1):.1e}")
        np.testing.assert_allclose(float(gradient[name]), difference, rtol=1e-6)
    direction = {name: jnp.asarray(0.5 + k) * x0[name] for k, name in enumerate(names)}
    _, tangent = jax.jvp(force, (x0,), (direction,))
    along = sum(float(gradient[name] * direction[name]) for name in names)
    print(f"{friction} jvp: {abs(float(tangent) - along) / abs(along):.1e}")
    assert abs(float(tangent) - along) < 1e-12 * abs(along)


# ------------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu():
    """The block of `helpers.pressed_block` with friction (hex8; pairs stuck and sliding) on the GPU (Jacobi) and on
    the CPU (the factorization) at tol 1e-10: ``normal`` and ``tangential`` within 1e-6 of the largest normal force
    (6.7e-12 and 1.1e-11 measured); the two blocks of `test_reduced_model.two_blocks` reduced (6 modes, dense) within
    1e-9 (1.4e-13), the statuses equal. 17 to 36 s on the V100S, the compilations included."""
    mesh, structure, bottom = pressed_block("hex8", friction=0.3)
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    with jax.default_device(gpu):
        on_gpu = dj.analysis.static_analysis(structure, tol=1e-10).contact
    with jax.default_device(cpu):
        on_cpu = dj.analysis.static_analysis(structure, tol=1e-10).contact
    scale = float(np.abs(np.asarray(on_cpu.normal)).max())
    for name in ("normal", "tangential"):
        difference = np.abs(np.asarray(getattr(on_gpu, name)) - np.asarray(getattr(on_cpu, name))).max() / scale
        print(f"full {name}: GPU - CPU {difference:.1e}")
        assert difference < 1e-6, name
    _, blocks = two_blocks()
    with jax.default_device(cpu):
        reduced = reduction(blocks, 6)
        on_cpu = dj.analysis.static_analysis(reduced, tol=TOL).contact
    with jax.default_device(gpu):
        on_gpu = dj.analysis.static_analysis(jax.device_put(reduced, gpu), tol=TOL).contact
    for name in ("normal", "tangential"):
        difference = worst(getattr(on_gpu, name), getattr(on_cpu, name))
        print(f"reduced {name}: GPU - CPU {difference:.1e}")
        assert difference < 1e-9, name
    np.testing.assert_array_equal(np.asarray(on_gpu.status), np.asarray(on_cpu.status))
