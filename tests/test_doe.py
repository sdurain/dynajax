"""Design of experiments: Latin hypercube, evaluation by batches, choice of outputs, storage, export.

References are independent of the library: exact properties of a Latin hypercube, SciPy's inverse
distribution functions and distances, and the exact scaling of a linear structure with a uniform
material (frequencies in sqrt(E / rho), static displacements in 1 / E).
"""
import csv
import json

import jax
import numpy as np
import pytest
import scipy.stats
from scipy.spatial.distance import pdist

import dyna_jax as dj
from dyna_jax.doe import Design, LogNormal, Normal, Select, Uniform, evaluate, export, lhs, load, results, run
from devices import on_the_gpu
from helpers import STEEL, clamped_beam

SPACE = {"E": (190e9, 230e9), "rho": Normal(7850.0, 100.0), "h": LogNormal(1.0, 0.03)}


# ------------------------------------------------------------------------------------------- drawing
def test_lhs_puts_one_point_in_every_stratum():
    n = 50
    design = lhs(SPACE, n, key=3)
    assert design.unit.shape == (n, 3) and design.names == ("E", "rho", "h") and len(design) == n
    assert np.all((design.unit > 0.0) & (design.unit < 1.0))
    for j in range(3):
        np.testing.assert_array_equal(np.sort(np.floor(design.unit[:, j] * n)), np.arange(n))


def test_lhs_is_reproducible_and_depends_on_the_key():
    a, b, c = lhs(SPACE, 20, key=1), lhs(SPACE, 20, key=1), lhs(SPACE, 20, key=2)
    np.testing.assert_array_equal(a.unit, b.unit)
    assert not np.allclose(a.unit, c.unit)
    np.testing.assert_array_equal(lhs(SPACE, 20, key=jax.random.key(1)).unit, a.unit)


def test_marginals_are_scipy_inverse_distribution_functions():
    design = lhs(SPACE, 40, key=0)
    u = design.unit
    np.testing.assert_allclose(design.samples["E"], scipy.stats.uniform(190e9, 40e9).ppf(u[:, 0]), rtol=1e-14)
    np.testing.assert_allclose(design.samples["rho"], scipy.stats.norm(7850.0, 100.0).ppf(u[:, 1]), rtol=1e-12)
    s2 = np.log1p(0.03**2)                                   # LogNormal takes the mean and std of X
    np.testing.assert_allclose(design.samples["h"],
                               scipy.stats.lognorm(np.sqrt(s2), scale=np.exp(-s2 / 2)).ppf(u[:, 2]), rtol=1e-12)
    np.testing.assert_array_equal(lhs({"E": Uniform(190e9, 230e9)}, 10, key=5).samples["E"],
                                  lhs({"E": (190e9, 230e9)}, 10, key=5).samples["E"])
    h = lhs({"h": LogNormal(1.0, 0.03)}, 20000, key=0).samples["h"]
    assert h.mean() == pytest.approx(1.0, rel=1e-6) and h.std() == pytest.approx(0.03, rel=1e-3)


def test_invalid_laws_and_spaces_are_refused():
    with pytest.raises(ValueError, match="low < high"):
        Uniform(2.0, 1.0)
    with pytest.raises(ValueError, match="std > 0"):
        Normal(1.0, 0.0)
    with pytest.raises(ValueError, match="mean > 0"):
        LogNormal(-1.0, 0.1)
    with pytest.raises(TypeError, match="give a law"):
        lhs({"E": 210e9}, 4)
    with pytest.raises(ValueError, match=">= 1"):
        lhs(SPACE, 0)


def test_maximin_keeps_the_candidate_with_the_largest_smallest_distance():
    key = jax.random.key(7)
    best = lhs(SPACE, 12, key=key, candidates=25)
    candidates = [lhs(SPACE, 12, key=k) for k in jax.random.split(key, 25)]
    scores = [pdist(c.unit).min() for c in candidates]
    i = int(np.argmax(scores))
    np.testing.assert_array_equal(best.unit, candidates[i].unit)
    assert best.settings["min_distance"] == pytest.approx(scores[i], rel=1e-10)
    assert scores[i] > np.median(scores)


def test_design_mapping_round_trip_through_json():
    design = lhs(SPACE, 9, key=4, candidates=3)
    back = Design.from_mapping(json.loads(json.dumps(design.to_mapping())))
    np.testing.assert_array_equal(back.unit, design.unit)
    for name in design.names:
        np.testing.assert_array_equal(back.samples[name], design.samples[name])
    assert back.space == {"E": Uniform(190e9, 230e9), "rho": Normal(7850.0, 100.0), "h": LogNormal(1.0, 0.03)}
    assert back.method == "lhs" and back.settings == design.settings
    assert back.fingerprint() == design.fingerprint()
    select = Select("displacement", nodes=[3, 1], components="z", reduce="rms")
    again = Select.from_mapping(json.loads(json.dumps(select.to_mapping())))
    assert again.to_mapping() == select.to_mapping()


# ---------------------------------------------------------------------------------------- evaluation
def same_runs(a, b):
    """Two runs of one design, equal to the bit on the CPU; on the GPU to 1e-12 of their largest value: the solves of
    cuDSS (``dj.linalg.factorize``, the direct solver of the GPU) are not reproducible to the bit from one run to the
    next (decision ``docs/decisions/2026-11-29-gpu-direct-solver.md``; measured on the GPU: the displacements of the
    model of ``beam`` 3.5e-14 apart, its frequencies equal; task T01.8)."""
    if on_the_gpu():
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * np.abs(np.asarray(b)).max())
    else:
        np.testing.assert_array_equal(a, b)


@pytest.fixture(scope="module")
def beam():
    mesh, structure = clamped_beam()
    load_vector = structure.load()

    def model(p):
        values = {"steel.E": p["E"], "steel.rho": p["rho"]}
        K, M = structure.stiffness(values), structure.mass(values)
        u = dj.linalg.factorize(K).solve(load_vector)
        return {"frequencies": dj.analysis.modal_analysis(K, M, 3).frequencies,
                "displacement": structure.dofmap.expand(u)}

    reference = jax.device_get(jax.jit(model)({"E": STEEL["E"], "rho": STEEL["rho"]}))
    points = {"E": np.linspace(180e9, 240e9, 7), "rho": np.linspace(8200.0, 7500.0, 7)}
    return mesh, model, reference, points


@pytest.mark.parametrize("batch_size", [3, 16])
def test_run_follows_the_exact_scaling_of_a_uniform_material(beam, batch_size):
    _, model, reference, points = beam
    out = run(model, points, batch_size=batch_size)
    E, rho = points["E"], points["rho"]
    np.testing.assert_allclose(out["frequencies"],
                               reference["frequencies"] * np.sqrt(E / STEEL["E"] * STEEL["rho"] / rho)[:, None],
                               rtol=1e-9)
    u = reference["displacement"]
    np.testing.assert_allclose(out["displacement"], u * (STEEL["E"] / E)[:, None, None], rtol=1e-9,
                               atol=1e-12 * np.abs(u).max())
    assert out.complete and out.info["batches"] == -(-7 // min(batch_size, 7))
    assert out.design.method == "given" and out.design.names == ("E", "rho")


def test_run_compiles_one_function_for_every_batch(beam):
    _, model, _, points = beam
    traces = []

    def counted(p):
        traces.append(1)
        return model(p)

    run(counted, points, outputs=["frequencies"], batch_size=3)             # batches of 3, 3 and 1 (padded)
    assert len(traces) == 2                                                  # eval_shape, then jit(vmap)


def test_a_design_and_its_arrays_give_the_same_results(beam):
    _, model, _, _ = beam
    design = lhs({"E": (190e9, 230e9), "rho": (7600.0, 8100.0)}, 5, key=0)
    a = run(model, design, outputs=["frequencies"])
    b = run(model, design.samples, outputs=["frequencies"])
    np.testing.assert_array_equal(a["frequencies"], b["frequencies"])
    assert a.design is design and list(a.outputs) == ["frequencies"]


def test_select_takes_nodes_components_and_reductions(beam):
    mesh, model, _, points = beam
    nodes = mesh.node_sets["x1"]
    out = run(model, points, outputs={
        "u": "displacement",
        "tip_z": Select("displacement", nodes=nodes, components="z"),
        "tip_xz": Select("displacement", nodes=nodes, components="xz"),
        "max_abs": Select("displacement", reduce="max_abs"),
        "rms": Select("displacement", nodes=nodes, reduce="rms"),
        "norm_max": Select("displacement", reduce="norm_max"),
        "ratio": lambda raw: raw["frequencies"][1] / raw["frequencies"][0],
    })
    assert list(out.outputs) == ["u", "tip_z", "tip_xz", "max_abs", "rms", "norm_max", "ratio"]   # user's order
    u = np.asarray(out["u"])
    np.testing.assert_array_equal(out["tip_z"], u[:, nodes, 2])
    np.testing.assert_array_equal(out["tip_xz"], u[:, nodes][:, :, [0, 2]])
    np.testing.assert_allclose(out["max_abs"], np.abs(u).max(axis=(1, 2)), rtol=1e-14)
    np.testing.assert_allclose(out["rms"], np.sqrt(np.mean(u[:, nodes] ** 2, axis=(1, 2))), rtol=1e-13)
    np.testing.assert_allclose(out["norm_max"], np.linalg.norm(u, axis=2).max(axis=1), rtol=1e-13)
    full = run(model, points)                                                # None: everything
    assert set(full.outputs) == {"frequencies", "displacement"}
    np.testing.assert_allclose(out["ratio"], full["frequencies"][:, 1] / full["frequencies"][:, 0], rtol=1e-13)
    assert out.selection["tip_z"] == {"select": "displacement", "nodes": nodes.tolist(), "components": "z",
                                      "reduce": None}
    assert out.selection["ratio"] == {"function": "test_select_takes_nodes_components_and_reductions.<locals>.<lambda>"}


def test_select_takes_the_regions_of_a_structure(beam):
    """The nodes of a Select are a region (the rule of `model._regions`): a node set, an element set (the nodes of
    its cells), a list of regions (their union), resolved on the structure into sorted node numbers; numbers stay in
    their order, checked against the mesh when a structure is given. A name without a structure, an unknown name,
    numbers outside the mesh are refused; the mapping keeps the numbers."""
    mesh, structure = clamped_beam()
    _, model, _, points = beam
    tip = Select("displacement", nodes="x1", components="z", structure=structure)
    np.testing.assert_array_equal(tip.nodes, mesh.node_sets["x1"])
    out = run(model, points, outputs={"tip": tip, "u": "displacement"})
    np.testing.assert_array_equal(out["tip"], np.asarray(out["u"])[:, mesh.node_sets["x1"], 2])
    union = Select("displacement", nodes=["x1", ("node", "x0")], structure=structure)
    np.testing.assert_array_equal(union.nodes, np.union1d(mesh.node_sets["x0"], mesh.node_sets["x1"]))
    last = mesh.with_sets(element_sets={"LAST": [mesh.n_cells - 1]})
    setup = dj.model.Setup(last)
    setup.material("steel", **STEEL)
    cell = Select("displacement", nodes="LAST", structure=setup.build())
    np.testing.assert_array_equal(cell.nodes, np.sort(mesh.cells["hex8"][-1]))
    assert Select("displacement", nodes=[5, 2], structure=structure).nodes.tolist() == [5, 2]
    assert Select("displacement", nodes=12).nodes.tolist() == [12]                  # numbers, as before regions
    assert Select("displacement", nodes=np.array([3.0, 1.0])).nodes.tolist() == [3, 1]
    assert Select("displacement", nodes=(4, 0)).nodes.tolist() == [4, 0]
    with pytest.raises(ValueError, match="indices must be integers"):
        Select("displacement", nodes=[1.5])
    with pytest.raises(ValueError, match="boolean mask"):
        Select("displacement", nodes=np.zeros(84, dtype=bool))
    assert Select.from_mapping(json.loads(json.dumps(tip.to_mapping()))).nodes.tolist() == tip.nodes.tolist()
    with pytest.raises(ValueError, match="nodes='x1' is a region: give structure="):
        Select("displacement", nodes="x1")
    with pytest.raises(ValueError, match="no node set 'x2'"):
        Select("displacement", nodes="x2", structure=structure)
    with pytest.raises(ValueError, match=r"node numbers outside \[0, 84\)"):
        Select("displacement", nodes=[0, 84], structure=structure)
    with pytest.raises(TypeError, match="positional"):
        Select("displacement", "x1", "z", None, structure)


def test_unknown_or_unfit_outputs_are_refused(beam):
    _, model, _, points = beam
    with pytest.raises(KeyError, match="returns no 'speed'"):
        run(model, points, outputs=["speed"])
    with pytest.raises(ValueError, match="nodal field"):
        run(model, points, outputs={"x": Select("frequencies", reduce="max_abs")})
    with pytest.raises(TypeError, match="must return a dict"):
        run(lambda p: model(p)["frequencies"], points)
    with pytest.raises(ValueError, match="components"):
        Select("displacement", components="w")
    with pytest.raises(ValueError, match="output name"):
        run(model, points, outputs={"a/b": "frequencies"})


def test_gradients_follow_the_exact_scaling(beam):
    mesh, model, _, points = beam
    tip = Select("displacement", nodes=mesh.node_sets["x1"], components="z")
    out = run(model, points, outputs={"f": "frequencies", "tip": tip}, gradients=True, batch_size=4)
    E, rho = points["E"][:, None], points["rho"][:, None]
    assert list(out.gradients) == ["f", "tip"] and list(out.gradients["tip"]) == ["E", "rho"]
    np.testing.assert_allclose(out.gradients["f"]["E"], out["f"] / (2 * E), rtol=1e-7)
    np.testing.assert_allclose(out.gradients["f"]["rho"], -out["f"] / (2 * rho), rtol=1e-7)
    np.testing.assert_allclose(out.gradients["tip"]["E"], -out["tip"] / E, rtol=1e-7)
    np.testing.assert_array_equal(out.gradients["tip"]["rho"], 0.0)


# ----------------------------------------------------------------------------------- memory and disk
def test_memory_limit_refuses_and_a_store_writes_to_disk(beam, tmp_path):
    """A run over the memory limit is refused; with a store it writes to disk (memmaps), the same results as in memory
    (`same_runs`: to the bit on the CPU, to 1e-12 on the GPU), read back to the bit."""
    _, model, _, points = beam
    with pytest.raises(ValueError, match="memory_limit"):
        run(model, points, memory_limit=1000)
    in_memory = run(model, points)
    on_disk = run(model, points, store=tmp_path / "study", memory_limit=1000)
    assert isinstance(on_disk["displacement"], np.memmap)
    same_runs(on_disk["displacement"], in_memory["displacement"])
    back = load(tmp_path / "study")
    assert isinstance(back["displacement"], np.memmap) and back.complete
    np.testing.assert_array_equal(back["frequencies"], on_disk["frequencies"])
    same_runs(back["frequencies"], in_memory["frequencies"])
    assert back.info["store"] == str(tmp_path / "study") and back.info["versions"]["dyna_jax"] == dj.__version__


def test_an_interrupted_run_resumes_where_it_stopped(beam, tmp_path, monkeypatch):
    """A run stopped after two batches keeps them (partial 4/7); run again it computes the missing points only, the
    same results as a whole run (`same_runs`: to the bit on the CPU, to 1e-12 on the GPU); a third run reads them back;
    another design or choice of outputs in the folder is refused."""
    _, model, _, points = beam
    outputs = {"f": "frequencies", "u": "displacement"}
    folder = tmp_path / "study"
    real, calls = evaluate._call, []

    def interrupted(batched, batch):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(batched, batch)

    monkeypatch.setattr(evaluate, "_call", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(model, points, outputs=outputs, batch_size=2, store=folder)
    partial = load(folder)
    assert not partial.complete and int(partial.done.sum()) == 4 and "partial 4/7" in repr(partial)
    assert np.isnan(partial.table()["f[0]"][4:]).all()

    calls.clear()
    monkeypatch.setattr(evaluate, "_call", lambda batched, batch: (calls.append(1), real(batched, batch))[1])
    resumed = run(model, points, outputs=outputs, batch_size=2, store=folder)
    assert len(calls) == 2 and resumed.complete                         # the 3 missing points only
    whole = run(model, points, outputs=outputs, batch_size=2)
    same_runs(resumed["u"], whole["u"])
    same_runs(resumed["f"], whole["f"])

    calls.clear()
    again = run(model, points, outputs=outputs, batch_size=2, store=folder)
    assert calls == [] and again.complete                                # read back, not computed
    with pytest.raises(FileExistsError, match="another design"):
        run(model, {k: v[:5] for k, v in points.items()}, outputs=outputs, store=folder)
    with pytest.raises(FileExistsError, match="another design or choice of outputs"):
        run(model, points, outputs=["frequencies"], store=folder)


# ------------------------------------------------------------------------------------------- export
@pytest.fixture(scope="module")
def study(beam):
    mesh, model, _, _ = beam
    design = lhs({"E": (190e9, 230e9), "rho": Normal(7850.0, 100.0)}, 6, key=2)
    outputs = {"f": "frequencies", "tip_z": Select("displacement", nodes=mesh.node_sets["x1"][:2], components="z")}
    return run(model, design, outputs=outputs, gradients=True, metadata={"units": "SI"})


@pytest.mark.parametrize("name", ["study.npz", "study"])
def test_export_and_load_round_trip(study, tmp_path, name):
    back = load(export(study, tmp_path / name))
    np.testing.assert_array_equal(back.design.unit, study.design.unit)
    assert back.design.space == study.design.space and back.design.settings == study.design.settings
    for k in study.outputs:
        np.testing.assert_array_equal(back[k], study[k])
        for p in study.design.names:
            np.testing.assert_array_equal(back.gradients[k][p], study.gradients[k][p])
    assert back.selection == study.selection and back.complete
    assert back.info["metadata"] == {"units": "SI"} and back.info["model"] == study.info["model"]


def test_export_table_as_csv_and_json(study, tmp_path):
    table = study.table()
    assert list(table)[:5] == ["E", "rho", "f[0]", "f[1]", "f[2]"]
    assert "d(f[0])/d(E)" in table and "d(tip_z[1])/d(rho)" in table
    np.testing.assert_array_equal(table["d(f[2])/d(rho)"], study.gradients["f"]["rho"][:, 2])

    path = export(study, tmp_path / "study.csv")
    with path.open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == list(table)
    np.testing.assert_array_equal(np.array(rows[1:], dtype=float), np.column_stack(list(table.values())))
    assert json.loads((tmp_path / "study.csv.json").read_text())["fingerprint"] == study.design.fingerprint()

    document = json.loads(export(study, tmp_path / "study.json").read_text())
    assert document["table"]["f[0]"] == table["f[0]"].tolist() and document["design"]["method"] == "lhs"

    with pytest.raises(FileExistsError, match="overwrite"):
        export(study, tmp_path / "study.csv")
    export(study, tmp_path / "study.csv", overwrite=True)
    with pytest.raises(ValueError, match="exchange"):
        load(tmp_path / "study.csv")
    with pytest.raises(ValueError, match=".npz"):
        export(study, tmp_path / "study.xlsx")


def test_table_refuses_whole_fields(study, monkeypatch):
    monkeypatch.setattr(results, "MAX_COLUMNS", 10)
    with pytest.raises(ValueError, match="'f'|'tip_z'|d\\("):
        study.table()


def test_where_keeps_some_points(study, tmp_path):
    mask = study["f"][:, 0] > np.median(study["f"][:, 0])
    part = study.where(mask)
    assert len(part) == mask.sum() == 3 and part.design.settings["selected_from"] == 6
    np.testing.assert_array_equal(part["tip_z"], study["tip_z"][mask])
    np.testing.assert_array_equal(part.gradients["f"]["E"], study.gradients["f"]["E"][mask])
    on_disk = load(export(study, tmp_path / "study"))
    np.testing.assert_array_equal(on_disk.where([0, 5])["f"], study["f"][[0, 5]])
