"""Reading the outputs of a reduced model by region (task E2 of the plan ``to_do/15_exemples``; decision
``docs/decisions/2026-12-02-reduced-addressing.md``): `ReducedModel.rows` and ``doe.Select(..., structure=reduced)``.

The fields of a reduced model are given at its kept nodes (``reduced.nodes``), not in the numbering of the mesh. The
references are independent of the two entries:

* the indexing by hand of notebook 13, ``np.searchsorted(reduced.nodes, nodes)`` checked by ``reduced.nodes[rows] ==
  nodes``, on the node sets of the mesh (exact);
* the full model at the same nodes: its static, to the tolerance of the reduced model (three modes and the static
  modes of the contact and of the loads, the static exact to 1e-10, ``test_reduced_model``);
* the loop for ``jax.vmap``, the stored fields of the transient for its ``observe``.

Before the task, ``Select(nodes=region, structure=structure)`` read a reduced field at the numbers of the mesh: JAX
clamped those beyond the field on its last row (three sensors, three times one value, without error). The old usage is
now refused at the call, as is any row beyond the field, also under ``jax.jit`` (a check of the shapes).
"""
import json
import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from dyna_jax.doe import Select
from helpers import reduction
from test_reduced_model import two_blocks, worst

#: on the CPU (the factorization of the full model) also with DYNA_JAX_GPU=1 (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
TOL = 1e-12


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


@pytest.fixture(scope="module")
def blocks():
    """``(mesh, structure, reduced, full, result)``: the two blocks of ``test_reduced_model`` with a pressure and a
    gravity, reduced to three modes with the static modes, ``keep="upper_z1"`` (the pressed top); the static of the
    full model and that of the reduced one at the declared values."""
    mesh, structure = two_blocks(drive=None, loads=True)
    reduced = reduction(structure, 3, keep="upper_z1")
    full = dj.analysis.static_analysis(structure, tol=TOL)
    result = dj.analysis.static_analysis(reduced, tol=TOL)
    return mesh, structure, reduced, full, result


def by_hand(reduced, nodes) -> np.ndarray:
    """The rows of ``nodes`` among the kept nodes, as notebook 13 finds them (checked)."""
    rows = np.searchsorted(reduced.nodes, nodes)
    np.testing.assert_array_equal(reduced.nodes[rows], nodes)
    return rows


# ------------------------------------------------------------------------------------------- the rows of a region
def test_a_region_of_a_reduced_result_is_read_at_its_rows(blocks):
    """For a node set kept by ``keep=``, the slave and the master of the contact, an explicit form, a union of node sets
    and node numbers in their order: ``reduced.rows`` equals the rows by hand, and ``Select(..., structure=reduced)``
    reads the static of the reduced model there (its nodes those of the mesh), the displacements and the contact
    forces equal to those of the full model at the same nodes (measured 2.6e-13 at most, tolerance 1e-10). The
    reductions read the same rows."""
    mesh, structure, reduced, full, result = blocks
    sets = mesh.node_sets
    numbers = sets["upper_x1"][[5, 0, 3]]                      # node numbers, in their order (that of the output)
    cases = [("upper_z1", sets["upper_z1"]), ("upper_z0", sets["upper_z0"]), (("node", "lower_z1"), sets["lower_z1"]),
             (["upper_z1", "upper_x1"], np.union1d(sets["upper_z1"], sets["upper_x1"])), (numbers, numbers)]
    fields = {"displacement": result.displacement, "force": result.contact.force}
    for region, nodes in cases:
        rows = by_hand(reduced, nodes)
        np.testing.assert_array_equal(reduced.rows(region), rows)
        for name, reference in (("displacement", full.displacement), ("force", full.contact.force)):
            select = Select(name, nodes=region, components="z", structure=reduced)
            np.testing.assert_array_equal(select.nodes, nodes)
            out = select(fields)
            np.testing.assert_array_equal(out, np.asarray(fields[name])[rows, 2])
            assert worst(out, np.asarray(reference)[nodes, 2]) < 1e-10, (region, name)
    select = Select("displacement", nodes="upper_z1", reduce="norm_max", structure=reduced)
    expected = np.linalg.norm(np.asarray(result.displacement)[by_hand(reduced, sets["upper_z1"])], axis=1).max()
    np.testing.assert_allclose(select(fields), expected, rtol=1e-15)
    assert reduced.rows("upper_z1").dtype == np.int64 and not reduced.rows("upper_z1").flags.writeable
    rows = by_hand(reduced, numbers)                            # node numbers as Select takes them
    for given in (int(numbers[0]), numbers.astype(float), tuple(numbers.tolist()), list(numbers)):
        expected = rows[:1] if isinstance(given, int) else rows
        np.testing.assert_array_equal(reduced.rows(given), expected)
        np.testing.assert_array_equal(Select("displacement", nodes=given, structure=reduced)._rows, expected)
    every = Select("displacement", reduce="max_abs", structure=reduced)           # no nodes: every row, any field
    np.testing.assert_array_equal(every(fields), np.abs(np.asarray(result.displacement)).max())


def test_a_node_that_the_model_does_not_keep_is_refused_with_keep(blocks):
    """A region whose nodes are not all kept (the base, held by its imposed displacement, is not kept but its edge y0,
    loaded by the pressure: 15 of its 20 nodes missing; the side y1 of the upper block, kept on its edges): refused
    by ``rows`` and by ``Select``, with the count of the missing nodes and the remedy ``keep=``; node numbers too.
    Reduced again with ``keep=`` that region, the model reads it: the full model there to 1.5e-14 (tolerance
    1e-10)."""
    mesh, structure, reduced, full, result = blocks
    sets = mesh.node_sets
    assert np.setdiff1d(sets["lower_z0"], sets["lower_y0"]).size == 15
    with raises(ValueError, "ReducedModel.rows: 15 of the 20 nodes of 'lower_z0' are not kept by the reduced model"):
        reduced.rows("lower_z0")
    missing = np.setdiff1d(sets["upper_y1"], reduced.nodes).size
    assert 0 < missing < sets["upper_y1"].size
    with raises(ValueError, f"Select('displacement'): nodes: {missing} of the {sets['upper_y1'].size} nodes of "
                            "'upper_y1' are not kept"):
        Select("displacement", nodes="upper_y1", structure=reduced)
    with raises(ValueError, "dj.reduction.reduce(basis, structure, ..., keep='upper_y1') (a list of regions keeps"):
        Select("displacement", nodes="upper_y1", structure=reduced)
    kept, lost = int(sets["upper_z1"][0]), int(np.setdiff1d(sets["lower_z0"], reduced.nodes)[0])
    with raises(ValueError, f"1 of the 2 nodes of node numbers [{kept}, {lost}] are not kept by the reduced model "
                            f"(nodes [{lost}])"):
        reduced.rows([kept, lost])
    with raises(ValueError, "keep=<these node numbers>"):
        Select("displacement", nodes=[kept, lost], structure=reduced)
    with raises(ValueError, "no node set 'upper_y2'"):
        reduced.rows("upper_y2")
    with raises(ValueError, f"node numbers outside [0, {mesh.n_nodes})"):
        reduced.rows([mesh.n_nodes])
    wider = reduction(structure, 3, keep=["upper_z1", "upper_y1"])
    rows = by_hand(wider, sets["upper_y1"])
    np.testing.assert_array_equal(wider.rows("upper_y1"), rows)
    out = Select("displacement", nodes="upper_y1", structure=wider)(
        {"displacement": dj.analysis.static_analysis(wider, tol=TOL).displacement})
    assert worst(out, np.asarray(full.displacement)[sets["upper_y1"]]) < 1e-10


def test_a_field_of_other_nodes_and_rows_beyond_the_field_are_refused(blocks):
    """The old usage, a region resolved on the structure read on a reduced field, is refused at the call ("pass
    structure=<the ReducedModel>"), also for nodes within the field (before: other rows, silently); the reverse, a
    Select of the reduced model on a field of the whole mesh, too ("pass structure=<the Structure>"); without a
    structure, node numbers beyond the field (before: clamped on its last row by JAX) and negative ones. The checks
    are on the shapes: under ``jax.jit`` too. A Select of the structure still reads the full model."""
    mesh, structure, reduced, full, result = blocks
    reduced_field, full_field = {"displacement": result.displacement}, {"displacement": full.displacement}
    n_kept = reduced.nodes.size
    old = Select("displacement", nodes="upper_z1", components="z", structure=structure)
    message = "a reduced result: pass structure=<the ReducedModel>"
    with raises(ValueError, f"Select('displacement'): 'displacement' has {n_kept} nodes (shape ({n_kept}, 3)), but the "
                            f"nodes of this Select are those of a structure of {mesh.n_nodes} nodes"):
        old(reduced_field)
    with raises(ValueError, message):
        jax.jit(lambda u: old({"displacement": u}))(result.displacement)
    with raises(ValueError, message):
        Select("displacement", nodes=[0, 1], structure=structure)(reduced_field)       # within the field
    np.testing.assert_array_equal(old(full_field), np.asarray(full.displacement)[mesh.node_sets["upper_z1"], 2])
    with raises(ValueError, f"has {mesh.n_nodes} nodes (shape ({mesh.n_nodes}, 3)), but this Select reads the rows of "
                            f"the {n_kept} kept nodes of a reduced model: a field of the whole mesh (a result of the "
                            "structure): pass structure=<the Structure>"):
        Select("displacement", nodes="upper_z1", structure=reduced)(full_field)
    beyond = Select("displacement", nodes=[0, mesh.n_nodes - 1])
    with raises(ValueError, f"Select('displacement'): node {mesh.n_nodes - 1} beyond the {n_kept} nodes of "
                            f"'displacement' (shape ({n_kept}, 3))"):
        beyond(reduced_field)
    with raises(ValueError, message):
        jax.jit(lambda u: beyond({"displacement": u}))(result.displacement)
    np.testing.assert_array_equal(beyond(full_field), np.asarray(full.displacement)[[0, mesh.n_nodes - 1]])
    with raises(ValueError, "node numbers >= 0 expected, got -1 (no counting from the end)"):
        Select("displacement", nodes=[0, -1])
    with raises(ValueError, "node numbers >= 0 expected"):
        Select("displacement", nodes=[0, -1], structure=reduced)


def test_jit_vmap_observe_run_and_the_mapping_of_a_reduced_select(blocks):
    """A Select of the reduced model under ``jax.jit(jax.vmap)`` over three frictions (the model an argument, the
    Select made outside or inside the traced function) equals the loop with the rows by hand (measured 7.2e-15,
    tolerance 1e-10; the friction changes them by 27 %); as ``observe`` of its transient, the stored displacements at
    those rows (measured 0, tolerance 1e-12); as an output of ``doe.run``, the loop (1.1e-14, tolerance 1e-10); its
    mapping through JSON keeps the nodes of the mesh, the rows and their count, and reads the same (refusing a field
    of the whole mesh)."""
    mesh, structure, reduced, full, result = blocks
    rows = by_hand(reduced, mesh.node_sets["upper_x1"])
    select = Select("displacement", nodes="upper_x1", components="xz", structure=reduced)

    def outside(model, mu):
        return select({"displacement": dj.analysis.static_analysis(model, {"touch.friction": mu}, tol=TOL)
                       .displacement})

    def inside(model, mu):
        mine = Select("displacement", nodes="upper_x1", components="xz", structure=model)
        return mine({"displacement": dj.analysis.static_analysis(model, {"touch.friction": mu}, tol=TOL)
                     .displacement})

    mus = jnp.array([0.1, 0.3, 0.6])
    loop = np.stack([np.asarray(dj.analysis.static_analysis(reduced, {"touch.friction": mu}, tol=TOL).displacement)
                     [rows][:, [0, 2]] for mu in mus])
    assert np.abs(loop[0] - loop[2]).max() > 1e-3 * np.abs(loop).max()          # the friction matters there
    for point in (outside, inside):
        batch = jax.jit(jax.vmap(point, in_axes=(None, 0)))(reduced, mus)
        np.testing.assert_allclose(np.asarray(batch), loop, rtol=0, atol=1e-10 * np.abs(loop).max())

    time = jnp.linspace(0.0, 0.004, 5)
    settings = dj.analysis.transient_settings(tol=TOL)
    stored = dj.analysis.transient_analysis(reduced, None, {"time": time}, settings=settings)
    observed = dj.analysis.transient_analysis(reduced, None, {"time": time}, settings=settings,
                                              observe={"side": select})
    reference = np.asarray(stored.displacement)[:, rows][..., [0, 2]]
    np.testing.assert_allclose(np.asarray(observed.observed["side"]), reference, rtol=0,
                               atol=1e-12 * np.abs(reference).max())

    def model(point):
        return {"displacement": dj.analysis.static_analysis(reduced, {"touch.friction": point["mu"]},
                                                            tol=TOL).displacement}

    run = dj.doe.run(model, {"mu": np.asarray(mus)}, outputs={"side": select}, batch_size=2)
    np.testing.assert_allclose(np.asarray(run["side"]), loop, rtol=0, atol=1e-10 * np.abs(loop).max())
    mapping = json.loads(json.dumps(select.to_mapping()))
    assert mapping["nodes"] == mesh.node_sets["upper_x1"].tolist() and mapping["rows"] == rows.tolist()
    assert mapping["kept"] == reduced.nodes.size
    back = Select.from_mapping(mapping)
    np.testing.assert_array_equal(back({"displacement": result.displacement}),
                                  select({"displacement": result.displacement}))
    assert back.to_mapping() == select.to_mapping()
    with raises(ValueError, "pass structure=<the Structure>"):
        back({"displacement": full.displacement})
    plain = Select("displacement", nodes="upper_x1", structure=structure).to_mapping()
    assert set(plain) == {"select", "nodes", "components", "reduce"}          # the mapping of before, unchanged
    for wrong in ({**mapping, "rows": mapping["rows"][:-1]}, {**mapping, "kept": max(mapping["rows"])},
                  {**mapping, "kept": None}):
        with raises(ValueError, "Select('displacement'): rows: one row among the 'kept' nodes per node expected"):
            Select.from_mapping(wrong)


# ----------------------------------------------------------------------------------------------- the pin-disc
@pytest.mark.slow
def test_the_eddy_current_sensors_of_the_pin_disc(monkeypatch):
    """The pin-disc of the author's thesis (``HYTWIN_PINDISC``: its deck; one material, the supports and the contact of
    notebook 13), the smallest basis that reads it (no free mode: the static modes of the contact and of the loads,
    orthonormal in K; by PARDISO when MKL is installed, the default of the CPU since task E0: 116 s in all on one socket
    of 10 cores, load 4 to 10, 03/12, task RB1, against 3 min 44 s, load 6 to 8, with the bases body by body of R1): its
    three eddy-current sensors (the node set ``FOUCAULT``, nodes 24459, 60690 and 62549), kept by ``keep="FOUCAULT"``
    (885 kept nodes), read by ``Select`` on the static of the reduced model at the rows by hand (exact), three different
    values; the old usage refused; reduced again on the same basis without ``keep=`` (882 kept nodes), refused with the
    remedy."""
    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    monkeypatch.delenv("DYNA_JAX_SOLVER", raising=False)       # the default: PARDISO when MKL is installed
    deck = dj.exchange.read_deck(Path(root) / "ansys" / "model.cdb", units="m")
    mesh = dj.model.Mesh.from_deck(deck)
    setup = dj.model.Setup(mesh, dj.model.ProductTree.from_deck(deck))
    setup.material("all", E=130e9, nu=0.25, rho=7000.0)
    setup.displacement("clamp", "CL_DISC", x=0.0, y=0.0, z=0.0)
    setup.displacement("ends", ["BC_ENTRE", "BC_SORTI"], x=0.0, y=0.0, z=-1.4e-4)
    setup.contact("rub", slave="CONTACTNODE", master="TARGETNODE", friction=0.4)
    structure = setup.build()
    sensors = mesh.node_sets["FOUCAULT"]
    np.testing.assert_array_equal(sensors, [24459, 60690, 62549])
    K = structure.stiffness()
    basis = dj.reduction.concatenate_basis([dj.reduction.static_basis(structure, ["rub", "loads"])], orthonormal=K)
    reduced = dj.reduction.reduce(basis, structure, keep="FOUCAULT")
    result = dj.analysis.static_analysis(reduced)
    fields = {"displacement": result.displacement}
    rows = by_hand(reduced, sensors)
    out = np.asarray(Select("displacement", nodes="FOUCAULT", components="z", structure=reduced)(fields))
    np.testing.assert_array_equal(out, np.asarray(result.displacement)[rows, 2])
    assert np.unique(out).size == 3, out
    with raises(ValueError, "a reduced result: pass structure=<the ReducedModel>"):
        Select("displacement", nodes="FOUCAULT", components="z", structure=structure)(fields)
    without = dj.reduction.reduce(basis, structure)
    assert without.nodes.size == reduced.nodes.size - 3
    with raises(ValueError, "3 of the 3 nodes of 'FOUCAULT' are not kept by the reduced model"):
        Select("displacement", nodes="FOUCAULT", structure=without)
