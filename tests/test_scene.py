"""The scene and its VTKHDF file (`exchange.Scene`, `Field`, `write_scene`, `read_scene`; step C of the viewer plan).

The exact round trip in float64 (nodes, cells, steps, every kind of field, sets, meta), the float32 file smaller
and rounded, the compression, the version and the layout of the VTKHDF part, the ranges and norms of the metadata,
the refusals. VTK's ``vtkHDFReader`` reads each step, and its cells have the volumes of the elements of dyna_jax
(the sum of the dV) and are valid (``vtkCellValidator``): the node order of every cell type.

VTK runs in a subprocess, by the interpreter ``DYNA_JAX_VTK_PYTHON`` (default: this one, VTK 9.7 of pyvista); to
check the files against VTK 9.3.1 (ParaView 5.12), point it at a venv that holds ``vtk==9.3.1`` and ``numpy``:
``DYNA_JAX_VTK_PYTHON=<venv>/bin/python pytest tests/test_scene.py -k vtk``.
"""
import json
import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from box import box, rectangle
from dyna_jax.elements import reference_element, solid
from dyna_jax.exchange import SCHEMA, Field, Scene, read_scene, write_scene
from dyna_jax.exchange.scene import TENSOR_COMPONENTS, VTK_CELLS

h5py = pytest.importorskip("h5py")

VTK_PYTHON = os.environ.get("DYNA_JAX_VTK_PYTHON", sys.executable)

#: Run by VTK_PYTHON: reads every file of argv[2:] with vtkHDFReader, each step, and writes JSON to argv[1]
#: (points, arrays, cell types, the sizes of vtkCellSizeFilter, the states of vtkCellValidator, 0 for a valid cell,
#: and the messages of VTK, kept apart from the data).
VTK_READER = r"""
import json, sys
from vtkmodules.vtkCommonCore import vtkOutputWindow, vtkStringOutputWindow, vtkVersion
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline
from vtkmodules.vtkFiltersGeneral import vtkCellValidator
from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter
from vtkmodules.vtkIOHDF import vtkHDFReader
from vtkmodules.util.numpy_support import vtk_to_numpy

def arrays(data):
    return {data.GetArrayName(i): vtk_to_numpy(data.GetArray(i)).tolist() for i in range(data.GetNumberOfArrays())}

messages = vtkStringOutputWindow()
vtkOutputWindow.SetInstance(messages)
out = {"vtk": vtkVersion.GetVTKVersion(), "files": []}
for path in sys.argv[2:]:
    reader = vtkHDFReader()
    reader.SetFileName(path)
    reader.UpdateInformation()
    info, key = reader.GetOutputInformation(0), vtkStreamingDemandDrivenPipeline.TIME_STEPS()
    values = [info.Get(key, i) for i in range(info.Length(key))] if info.Has(key) else []
    steps = []
    for k in range(max(len(values), 1)):
        reader.SetStep(k)
        reader.Update()
        grid = reader.GetOutput()
        sizes, valid = vtkCellSizeFilter(), vtkCellValidator()
        sizes.SetInputData(grid)
        valid.SetInputData(grid)
        sizes.Update()
        valid.Update()
        size_data = sizes.GetOutput().GetCellData()
        steps.append({"points": vtk_to_numpy(grid.GetPoints().GetData()).tolist(),
                      "types": [grid.GetCellType(i) for i in range(grid.GetNumberOfCells())],
                      "point_data": arrays(grid.GetPointData()), "cell_data": arrays(grid.GetCellData()),
                      "area": vtk_to_numpy(size_data.GetArray("Area")).tolist(),
                      "volume": vtk_to_numpy(size_data.GetArray("Volume")).tolist(),
                      "validity": vtk_to_numpy(valid.GetOutput().GetCellData().GetArray("ValidityState")).tolist()})
    out["files"].append({"values": values, "steps": steps})
out["messages"] = messages.GetOutput()
with open(sys.argv[1], "w") as handle:
    json.dump(out, handle)
"""


def read_with_vtk(*paths):
    """What VTK reads in ``paths`` (`VTK_READER`, by `VTK_PYTHON`), with its version and its messages (empty when
    it read without a warning); the test is skipped without VTK there."""
    probe = subprocess.run([VTK_PYTHON, "-c", "import vtkmodules.vtkIOHDF"], capture_output=True)
    if probe.returncode:
        pytest.skip(f"no VTK in {VTK_PYTHON}")
    report = paths[0].parent / "vtk.json"
    done = subprocess.run([VTK_PYTHON, "-c", VTK_READER, str(report), *map(str, paths)], capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(report.read_text())


def combined(*meshes):
    """The nodes and cell blocks of several meshes side by side (one block per type)."""
    nodes, cells, offset = [], {}, 0
    for mesh in meshes:
        nodes.append(mesh.nodes)
        for cell_type, conn in mesh.cells.items():
            cells[cell_type] = conn + offset
        offset += mesh.n_nodes
    return np.concatenate(nodes), cells


def planar_scene():
    """A quad8 + tri6 rectangle, 3 steps, a field of every kind, node and cell sets, a full meta."""
    mesh = rectangle(3, 2, lx=3.0, ly=2.0, tri_from_x=1.5).with_degree(2)
    rng = np.random.default_rng(0)
    n, m, k = mesh.n_nodes, mesh.n_cells, 3
    stress = rng.normal(size=(k, n, 3, 3))
    von_mises = rng.uniform(size=(k, n))
    von_mises[1, 4] = np.nan
    fields = {
        "displacement": Field(rng.normal(size=(k, n, 2)), unit="m"),
        "stress": Field(stress + np.swapaxes(stress, -1, -2), unit="Pa"),
        "von_mises": Field(von_mises),
        "principal": Field(rng.normal(size=(k, n, 3)), components=("1", "2", "3")),
        "contact_status": Field(rng.integers(-1, 4, size=(k, n)).astype(np.int8),
                                categories=("open", "closed", "stuck", "sliding")),
        "contact_traction": Field(rng.normal(size=(k, n, 2))),
        "fixed": Field(rng.integers(0, 2, size=(n, 2)).astype(np.int8), static=True),
        "active": Field(rng.uniform(size=n) > 0.5, static=True),
        "part": Field(np.arange(m, dtype=np.int16) % 2, "cell", True, categories=("left", "right")),
        "energy": Field(rng.uniform(size=(k, m)).astype(np.float32), "cell", unit="J"),
    }
    sets = {"node": mesh.node_sets, "cell": {"left": np.arange(m // 2), "a/b": [m - 1]}}
    meta = {"dimension": 2, "hypothesis": "plane_strain", "title": "a test",
            "steps": {"kind": "case", "label": "delta", "unit": "mm", "data": [{"delta": -0.1 * s} for s in range(k)]},
            "contacts": [{"slave": [0, 1], "master": {"kind": "plane", "point": [0.0, -1.0], "normal": [0.0, 1.0]},
                          "penalty": 100.0, "method": "penalty", "sliding": "small", "friction": None},
                         {"slave": [2], "master": {"kind": "sphere", "point": [0.0, 5.0], "radius": 2.0,
                                                   "steps": [{"point": [0.1 * s, 5.0], "radius": 2.0}
                                                             for s in range(k)]},
                          "penalty": 10.0, "method": "lagrange", "sliding": "small", "friction": 0.3}]}
    return Scene(mesh.nodes, mesh.cells, [0.0, 1.0, 2.0], fields, sets, meta)


def assert_same_scene(a: Scene, b: Scene):
    assert np.array_equal(a.nodes, b.nodes)
    assert list(a.cells) == list(b.cells)
    assert all(np.array_equal(a.cells[t], b.cells[t]) for t in a.cells)
    assert np.array_equal(a.steps, b.steps)
    assert list(a.fields) == list(b.fields)
    for name, f in a.fields.items():
        g = b.fields[name]
        assert (f.location, f.static, f.components, f.unit, f.categories) == \
               (g.location, g.static, g.components, g.unit, g.categories), name
        assert f.values.dtype == g.values.dtype and f.values.shape == g.values.shape, name
        assert np.array_equal(f.values, g.values, equal_nan=f.values.dtype.kind == "f"), name
    for location in ("node", "cell"):
        assert list(a.sets[location]) == list(b.sets[location])
        assert all(np.array_equal(a.sets[location][s], b.sets[location][s]) for s in a.sets[location])
    assert a.meta == b.meta


def test_a_scene_comes_back_exactly_in_float64(tmp_path):
    scene = planar_scene()
    path = write_scene(scene, tmp_path / "scene.vtkhdf", precision="float64")
    assert path == tmp_path / "scene.vtkhdf"
    back = read_scene(path)
    assert_same_scene(scene, back)
    assert back.meta["schema"] == SCHEMA and back.meta["steps"]["data"][2] == {"delta": -0.2}
    assert back.fields["stress"].components == TENSOR_COMPONENTS
    assert list(back.sets["cell"]) == ["left", "a/b"]                    # the exact names, "/" included


def test_a_float32_file_is_smaller_and_rounds_the_floats_only(tmp_path):
    scene = planar_scene()
    wide = write_scene(scene, tmp_path / "64.vtkhdf", precision="float64")
    narrow = write_scene(scene, tmp_path / "32.vtkhdf")                  # float32 by default
    assert narrow.stat().st_size < wide.stat().st_size                  # a small file: mostly HDF5 headers
    with h5py.File(wide) as w, h5py.File(narrow) as m:
        for name in ("Points", "PointData/displacement", "PointData/stress", "CellData/energy"):
            assert 2 * m[f"VTKHDF/{name}"].id.get_storage_size() == w[f"VTKHDF/{name}"].id.get_storage_size()
        assert m["VTKHDF/PointData/fixed"].id.get_storage_size() == w["VTKHDF/PointData/fixed"].id.get_storage_size()
    back = read_scene(narrow)
    assert back.nodes.dtype == np.float64
    assert np.array_equal(back.nodes, scene.nodes.astype(np.float32).astype(np.float64))
    for name, f in scene.fields.items():
        g = back.fields[name]
        assert g.values.dtype == f.values.dtype, name                    # each field in its own dtype
        expected = f.values.astype(np.float32).astype(f.values.dtype) if f.values.dtype.kind == "f" else f.values
        assert np.array_equal(g.values, expected, equal_nan=f.values.dtype.kind == "f"), name
    with h5py.File(narrow) as handle:
        assert handle["VTKHDF/Points"].dtype == np.float32
        assert handle["VTKHDF/PointData/contact_status"].dtype == np.int8   # integers keep their values
        assert handle["VTKHDF/PointData/active"].dtype == np.uint8          # bool as 0/1


def test_the_compression_is_gzip_and_loses_nothing(tmp_path):
    scene = planar_scene()
    smooth = {"smooth": Field(np.tile(np.linspace(0.0, 1.0, scene.n_nodes), (3, 1)))}
    scene = Scene(scene.nodes, scene.cells, scene.steps, {**scene.fields, **smooth}, scene.sets, scene.meta)
    plain = write_scene(scene, tmp_path / "plain.vtkhdf", precision="float64")
    packed = write_scene(scene, tmp_path / "packed.vtkhdf", precision="float64", compression=9)
    assert_same_scene(read_scene(packed), scene)
    with h5py.File(packed) as handle:
        assert handle["VTKHDF/PointData/smooth"].compression == "gzip"
        assert handle["VTKHDF/PointData/smooth"].compression_opts == 9
        assert handle["VTKHDF/Points"].compression == "gzip"
    with h5py.File(plain) as handle:
        assert handle["VTKHDF/PointData/smooth"].compression is None
    with h5py.File(write_scene(scene, tmp_path / "default.vtkhdf", compression="gzip")) as handle:
        assert handle["VTKHDF/Points"].compression_opts == 4


def test_the_vtkhdf_part_has_the_smallest_version_and_one_mesh(tmp_path):
    """1.0 without steps, 2.0 with steps; one partition whose mesh every step reuses; the steps of a field one
    after the other, a static field and the sets once; ``Type`` a fixed-length ASCII string (VTK 9.3 reads no
    other)."""
    scene = planar_scene()
    model = Scene(scene.nodes, scene.cells, (), {k: f for k, f in scene.fields.items() if f.static}, scene.sets,
                  {"dimension": 2})
    with h5py.File(write_scene(model, tmp_path / "model.vtkhdf")) as handle:
        root = handle["VTKHDF"]
        assert root.attrs["Version"].tolist() == [1, 0] and "Steps" not in root
        assert root.attrs["Type"] == b"UnstructuredGrid"
        assert h5py.check_string_dtype(root.attrs.get_id("Type").dtype).length == len("UnstructuredGrid")
        assert handle["dyna_jax"].attrs["schema"] == SCHEMA.encode()
    with h5py.File(write_scene(scene, tmp_path / "scene.vtkhdf")) as handle:
        root, n = handle["VTKHDF"], scene.n_nodes
        assert root.attrs["Version"].tolist() == [2, 0]
        assert root["NumberOfPoints"][()].tolist() == [n]
        assert root["NumberOfCells"][()].tolist() == [scene.n_cells]
        steps = root["Steps"]
        assert steps.attrs["NSteps"] == 3 and steps["Values"][()].tolist() == [0.0, 1.0, 2.0]
        assert steps["NumberOfParts"][()].tolist() == [1, 1, 1]
        for name in ("PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
            assert steps[name][()].tolist() == [0, 0, 0]
        assert root["PointData/displacement"].shape == (3 * n, 3)       # 2 components padded to 3
        assert np.all(root["PointData/displacement"][:, 2] == 0.0)
        assert root["PointData/stress"].shape == (3 * n, 6)
        assert steps["PointDataOffsets/displacement"][()].tolist() == [0, n, 2 * n]
        assert root["PointData/fixed"].shape == (n, 3)
        assert steps["PointDataOffsets/fixed"][()].tolist() == [0, 0, 0]
        assert root["PointData/set:x0"][()].sum() == scene.sets["node"]["x0"].size
        assert root["CellData/set:a|b"][()].tolist() == [0] * (scene.n_cells - 1) + [1]
        assert steps["CellDataOffsets/set:left"][()].tolist() == [0, 0, 0]


def test_the_metadata_holds_the_ranges_and_the_maximum_norms(tmp_path):
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    u = np.array([[[3.0, 4.0], [0.0, -1.0], [np.nan, 0.0]],
                  [[0.0, 0.0], [-6.0, 8.0], [1.0, 1.0]]])
    scene = Scene(nodes, {"tri3": [[0, 1, 2]]}, [0.0, 1.0],
                  {"u": Field(u), "s": Field(np.array([-2.0, 0.5, 1.0]), static=True)}, meta={"dimension": 2})
    with h5py.File(write_scene(scene, tmp_path / "ranges.vtkhdf")) as handle:
        document = json.loads(handle["dyna_jax/meta"].asstr()[()])
    u_doc, s_doc = document["fields"]["u"], document["fields"]["s"]
    assert u_doc["range"] == [-6.0, 8.0]
    assert u_doc["component_ranges"] == [[-6.0, 3.0], [-1.0, 8.0]]      # x and y: the padded z left out
    assert u_doc["max_norm"] == 10.0 and u_doc["step_max_norm"] == [5.0, 10.0]   # the NaN node left out
    assert s_doc == {**s_doc, "range": [-2.0, 1.0], "component_ranges": None, "max_norm": 2.0}
    assert "step_max_norm" not in s_doc
    assert document["cells"] == [["tri3", 1]] and document["precision"] == "float32"
    assert document["producer"]["library"] == "dyna_jax"


def test_vtk_reads_each_step_and_every_field(tmp_path):
    scene = planar_scene()
    paths = [write_scene(scene, tmp_path / "scene.vtkhdf", precision="float64"),
             write_scene(scene, tmp_path / "packed.vtkhdf", precision="float64", compression="gzip"),
             write_scene(Scene(scene.nodes, scene.cells, meta={"dimension": 2}), tmp_path / "model.vtkhdf")]
    read = read_with_vtk(*paths)
    assert read["messages"] == ""                                        # no error, no warning
    for found in read["files"][:2]:
        assert found["values"] == scene.steps.tolist()
        for k, step in enumerate(found["steps"]):
            assert np.array_equal(step["points"], scene.nodes)
            assert step["types"] == [VTK_CELLS[t][0] for t, conn in scene.cells.items() for _ in conn]
            for name, f in scene.fields.items():
                data = step["point_data" if f.location == "node" else "cell_data"][name]
                expected = f.vtk_values(None if f.static else k)
                assert np.array_equal(np.array(data, dtype=float), expected.astype(float), equal_nan=True), name
            for location, data in (("node", "point_data"), ("cell", "cell_data")):
                for name, ids in scene.sets[location].items():
                    flags = np.array(step[data]["set:" + name.replace("/", "|")])
                    assert np.array_equal(np.flatnonzero(flags), ids) and set(flags.tolist()) <= {0, 1}
    model, = read["files"][2]["steps"]
    assert read["files"][2]["values"] == [] and np.allclose(model["points"], scene.nodes)


def element_sizes(nodes, cells):
    """The sum of the dV of every cell (dyna_jax's reference elements, their default rules)."""
    sizes = []
    for cell_type, conn in cells.items():
        ref = reference_element(cell_type)
        sizes.append((solid.jacobian_determinants(ref, nodes[conn][..., :ref.dim]) * ref.weights).sum(axis=1))
    return np.concatenate(sizes)


def moved(mesh, amount, seed):
    """The mesh with its nodes moved at random (z kept for a planar mesh)."""
    shift = amount * np.random.default_rng(seed).uniform(-1.0, 1.0, mesh.nodes.shape)
    shift[:, 2] *= np.ptp(mesh.nodes[:, 2]) > 0.0
    return type(mesh)(mesh.nodes + shift, mesh.cells)


#: A map that makes parallelepipeds of the hexahedra (exact volumes both ways) and turns everything else.
SHEAR = np.array([[1.0, 0.3, 0.1], [0.2, 1.1, -0.2], [0.1, 0.25, 0.9]])


def wedge_faces_follow_the_shape_functions(version: str) -> bool:
    """The shape functions of VTK's wedge are those of DeckData's order in every version (a positive Jacobian);
    its faces, its cell size and its validator agree with them from VTK 9.7 on, and turn the wedge inside out
    in VTK 9.3 to 9.6 (decision ``2026-11-20-scene-schema.md``)."""
    return tuple(int(part) for part in version.split(".")[:2]) >= (9, 7)


def test_vtk_cells_have_the_volumes_of_the_elements_and_are_valid(tmp_path):
    """The node order of every cell type: VTK's area or volume of each cell equals the sum of the dV of the
    element of dyna_jax (quad4, quad8, tri3, tri6 with moved corners and straight edges; tet4, tet10 moved;
    hex8, hex20 sheared), the analytic volume for the wedges and the pyramid (DeckData's order, no permutation),
    and ``vtkCellValidator`` finds every cell valid; before VTK 9.7, the wedges come out inside out (their faces
    against their shape functions: `wedge_faces_follow_the_shape_functions`). The areas of VTK do not see the
    order of the midside nodes of quad8 and tri6, its validator does: a wrong order, last, is caught by one or
    the other."""
    quad, tri = moved(rectangle(4, 3, cell_type="quad4"), 0.06, 1), moved(rectangle(4, 3, cell_type="tri3"), 0.06, 2)
    tet = moved(box(2, 2, 2, cell_type="tet4"), 0.05, 3)
    hexa = box(2, 2, 1)
    hexa = type(hexa)(hexa.nodes @ SHEAR.T, hexa.cells)
    planar = combined(quad, tri, quad.with_degree(2), tri.with_degree(2))
    solids = combined(tet, tet.with_degree(2), hexa, hexa.with_degree(2))
    triangle = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    wedge = np.vstack([triangle, triangle + [0.0, 0.0, 1.0]])          # 0-1-2 turned towards 3-4-5
    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
    wedge15 = np.vstack([wedge, [(wedge[i] + wedge[j]) / 2 for i, j in edges]])
    pyramid = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.4, 0.3, 1.0]])
    others = np.vstack([wedge, wedge15, pyramid]) @ SHEAR.T
    other_cells = {"wedge6": [np.arange(6)], "wedge15": [6 + np.arange(15)], "pyramid5": [21 + np.arange(5)]}
    #: wrong orders: the middles of quad8 and tri6 turned by one edge, tet10's last two, hex20 in Nastran's order
    wrong = {"quad8": (quad.with_degree(2), [0, 1, 2, 3, 5, 6, 7, 4]), "tri6": (tri.with_degree(2), [0, 1, 2, 4, 5, 3]),
             "tet10": (tet.with_degree(2), [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]),
             "hex20": (hexa.with_degree(2), list(range(12)) + [16, 17, 18, 19, 12, 13, 14, 15])}
    paths = []
    for name, (nodes, cells, dimension) in {"planar": (*planar, 2), "solids": (*solids, 3),
                                             "others": (others, other_cells, 3)}.items():
        paths.append(write_scene(Scene(nodes, cells, meta={"dimension": dimension}), tmp_path / f"{name}.vtkhdf",
                                 precision="float64"))
    for cell_type, (mesh, order) in wrong.items():
        paths.append(write_scene(Scene(mesh.nodes, {cell_type: mesh.cells[cell_type][:, order]}, meta={"dimension": 3}),
                                 tmp_path / f"wrong_{cell_type}.vtkhdf", precision="float64"))
    read = read_with_vtk(*paths[:2])
    assert read["messages"] == ""                                        # the right orders: not a warning
    planar_read, solids_read = [f["steps"][0] for f in read["files"]]
    others = read_with_vtk(paths[2])
    others_read = others["files"][0]["steps"][0]
    wrong_read = [f["steps"][0] for f in read_with_vtk(*paths[3:])["files"]]

    assert np.allclose(planar_read["area"], element_sizes(*planar), rtol=1e-12, atol=0.0)
    assert np.allclose(solids_read["volume"], element_sizes(*solids), rtol=1e-12, atol=0.0)
    for found, cells in ((planar_read, planar[1]), (solids_read, solids[1])):
        assert found["validity"] == [0] * sum(len(conn) for conn in cells.values())
    volumes = np.array([0.5, 0.5, 1.0 / 3.0]) * np.linalg.det(SHEAR)    # wedge6, wedge15, pyramid5
    if wedge_faces_follow_the_shape_functions(others["vtk"]):
        assert np.allclose(others_read["volume"], volumes, rtol=1e-12)
        assert others_read["validity"] == [0, 0, 0] and others["messages"] == ""
    else:                                                                # VTK 9.3 to 9.6: the wedges inside out
        assert np.allclose(others_read["volume"], volumes * [-1.0, -1.0, 1.0], rtol=1e-12)
        assert others_read["validity"][0] & 32 and others_read["validity"][2] == 0   # 32: faces oriented wrongly
    for (cell_type, (mesh, _)), found in zip(wrong.items(), wrong_read):
        size = np.array(found["area" if cell_type in ("quad8", "tri6") else "volume"])
        right = element_sizes(mesh.nodes, mesh.cells)
        caught = np.any(np.array(found["validity"]) != 0) or not np.allclose(size, right)
        assert caught, cell_type


def test_fields_take_jax_arrays_and_scenes_count_their_parts():
    mesh = rectangle(2, 1)
    scene = Scene(mesh.nodes[:, :2], mesh.cells, [0.5], {"u": Field(jnp.ones((1, mesh.n_nodes, 2)))},
                  meta={"dimension": np.int64(2), "frequencies": np.array([1.5])})
    assert isinstance(scene.fields["u"].values, np.ndarray) and scene.nodes.shape == (mesh.n_nodes, 3)
    assert (scene.n_nodes, scene.n_cells, scene.n_steps) == (mesh.n_nodes, 2, 1)
    assert scene.meta == {"dimension": 2, "frequencies": [1.5], "schema": SCHEMA}
    types, offsets, connectivity = scene.vtk_cells()
    assert types.tolist() == [9, 9] and offsets.tolist() == [0, 4, 8]
    assert np.array_equal(connectivity, mesh.cells["quad4"].ravel())
    assert scene.fields["u"].vtk_values(0).shape == (mesh.n_nodes, 3)


def test_a_failed_write_leaves_no_file_and_a_written_one_its_usual_permissions(tmp_path, monkeypatch):
    scene = planar_scene()
    import dyna_jax.exchange.scene as module

    def broken(*args):
        raise RuntimeError("disk full")
    monkeypatch.setattr(module, "_write_field", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        write_scene(scene, tmp_path / "broken.vtkhdf")
    assert list(tmp_path.iterdir()) == []                               # neither the file nor its temporary
    monkeypatch.undo()
    mask = os.umask(0o022)
    try:
        path = write_scene(scene, tmp_path / "scene.vtkhdf")
    finally:
        os.umask(mask)
    assert path.stat().st_mode & 0o777 == 0o644
    with pytest.raises(FileExistsError, match="overwrite=True"):
        write_scene(scene, path)
    write_scene(scene, path, overwrite=True)


def hytwin_file(path):
    """A file as hytwin's ``SceneWriter`` marks it (schema ``dyna-scene/1``)."""
    with h5py.File(path, "w") as handle:
        handle.attrs["DynaSchema"] = np.bytes_("dyna-scene/1")
        handle.create_group("VTKHDF")


def test_read_scene_refuses_the_other_files(tmp_path):
    """A file of hytwin, of another schema, of VTK alone, not HDF5, missing: refused with the reason."""
    assert SCHEMA == "dyna_jax-scene/2"
    hytwin_file(tmp_path / "hytwin.vtkhdf")
    with pytest.raises(ValueError, match="written by hytwin .schema 'dyna-scene/1'"):
        read_scene(tmp_path / "hytwin.vtkhdf")
    other = write_scene(planar_scene(), tmp_path / "3.vtkhdf")
    with h5py.File(other, "r+") as handle:
        handle["dyna_jax"].attrs["schema"] = np.bytes_("dyna_jax-scene/3")
    with pytest.raises(ValueError, match="schema 'dyna_jax-scene/3'; this dyna_jax reads 'dyna_jax-scene/2' only"):
        read_scene(other)
    with h5py.File(tmp_path / "vtk.vtkhdf", "w") as handle:
        handle.create_group("VTKHDF")
    with pytest.raises(ValueError, match="a VTKHDF file without the group /dyna_jax"):
        read_scene(tmp_path / "vtk.vtkhdf")
    (tmp_path / "text.vtkhdf").write_text("not hdf5")
    with pytest.raises(ValueError, match="not an HDF5 file"):
        read_scene(tmp_path / "text.vtkhdf")
    with pytest.raises(FileNotFoundError):
        read_scene(tmp_path / "missing.vtkhdf")


def test_write_scene_refuses_its_wrong_options(tmp_path):
    scene = planar_scene()
    for options, message in (({"precision": "float16"}, "precision must be one of"),
                             ({"compression": "lzf"}, "compression must be None, 'gzip' or a gzip level"),
                             ({"compression": 10}, "gzip level 0-9"), ({"compression": True}, "gzip level 0-9")):
        with pytest.raises(ValueError, match=message):
            write_scene(scene, tmp_path / "x.vtkhdf", **options)
    with pytest.raises(TypeError, match="a Scene expected"):
        write_scene({"nodes": []}, tmp_path / "x.vtkhdf")
    assert list(tmp_path.iterdir()) == []


def test_scene_and_field_refuse_what_the_file_cannot_hold():
    mesh = rectangle(2, 1)
    n = mesh.n_nodes
    ok = {"nodes": mesh.nodes, "cells": mesh.cells, "meta": {"dimension": 2}}

    def scene(**changes):
        return Scene(**{**ok, **changes})

    refusals = [
        (lambda: Field(np.ones((1, n), complex)), TypeError, "complex values"),
        (lambda: Field(np.array([["a"]])), TypeError, "float, integer or bool"),
        (lambda: Field(np.ones((1, n)), "face"), ValueError, "location must be one of"),
        (lambda: Field(np.ones(n)), ValueError, "a step field has shape"),
        (lambda: Field(np.ones((n, 2, 2)), static=True), ValueError, "a scalar, a vector .c. or a tensor"),
        (lambda: Field(np.arange(9.0).reshape(1, 3, 3), static=True), ValueError, "not symmetric"),
        (lambda: Field(np.ones((n, 2)), static=True, components=("x",)), ValueError, "2 names"),
        (lambda: Field(np.ones(n), static=True, categories=("a",)), ValueError, "a scalar of integers"),
        (lambda: Field(np.ones(n, int), static=True, categories="ab"), TypeError, "non-empty strings"),
        (lambda: scene(cells={"beam3": [[0, 1, 2]]}), ValueError, "'beam3' has no VTK cell"),
        (lambda: scene(cells={"quad4": [[0, 1, 2]]}), ValueError, "shape .n, 4."),
        (lambda: scene(cells={"quad4": [[0, 1, 2, n]]}), ValueError, "outside"),
        (lambda: scene(steps=[1.0, 0.0]), ValueError, "strictly increasing"),
        (lambda: scene(fields={"u": Field(np.ones((1, n)))}), ValueError, "1 steps for 0 in steps"),
        (lambda: scene(fields={"u": Field(np.ones(n + 1), static=True)}), ValueError, "items for"),
        (lambda: scene(fields={"a/b": Field(np.ones(n), static=True)}), ValueError, "without '/'"),
        (lambda: scene(fields={"set:x": Field(np.ones(n), static=True)}), ValueError, "prefix 'set:'"),
        (lambda: scene(fields={"u": np.ones(n)}), TypeError, "must be a Field"),
        (lambda: scene(sets={"nodes": {}}), ValueError, "the keys"),
        (lambda: scene(sets={"node": {"a": np.ones(n, bool)}}), ValueError, "boolean mask"),
        (lambda: scene(sets={"cell": {"a": [2]}}), ValueError, "outside .0, 2."),
        (lambda: scene(sets={"node": {"a/b": [0], "a|b": [1]}}), ValueError, "both be shown as 'set:a|b'"),
        (lambda: scene(meta={"dimension": 2, "modes": {1: "bending"}}), ValueError, "the key 1"),
        (lambda: scene(meta={}), ValueError, "meta\\['dimension'\\] must be 2"),
        (lambda: scene(meta={"dimension": 2, "f": float("nan")}), ValueError, "without NaN"),
        (lambda: scene(meta={"dimension": 2, "f": object()}), ValueError, "meta must be JSON"),
        (lambda: scene(meta={"dimension": 2, "schema": "dyna-scene/1"}), ValueError, "a scene of this dyna_jax"),
        (lambda: scene(meta={"dimension": 2, "contacts": {}}), ValueError, "a list of dicts"),
        (lambda: scene(meta={"dimension": 2, "contacts": [{"master": {"kind": "sphere", "steps": [{}]}}]}),
         ValueError, "must be a list of 0 dicts"),
        (lambda: scene(meta={"dimension": 2, "steps": {"data": []}}), ValueError, "'kind': str"),
        (lambda: scene(meta={"dimension": 2, "steps": {"kind": "case", "data": [{}]}}), ValueError, "0 dicts"),
    ]
    for make, error, message in refusals:
        with pytest.raises(error, match=message):
            make()


def test_fields_from_float32_and_from_iterators_keep_what_they_mean(tmp_path):
    """A float32 tensor symmetric to its round-off is accepted (its symmetric part written; an exact symmetric
    tensor gives its own values); categories given by a generator are kept; the ranges are those of the values
    as stored: a float64 value beyond float32 is inf in a float32 file, left out of the ranges."""
    rng = np.random.default_rng(4)
    t = rng.normal(size=(5, 3, 3))
    t = (t + np.swapaxes(t, -1, -2)).astype(np.float32)
    t[:, 0, 1] = np.nextafter(t[:, 0, 1], np.float32(np.inf))           # off by one float32 ulp
    tensor = Field(t, static=True)
    upper = tensor.vtk_values()[:, 3]
    assert upper.dtype == np.float32 and np.allclose(upper, t[:, 0, 1], rtol=1e-6)
    exact = Field(t.astype(np.float64) + np.swapaxes(t, -1, -2), static=True)
    assert np.array_equal(exact.vtk_values()[:, 3], exact.values[:, 0, 1])
    assert Field(np.zeros(5, np.int8), static=True, categories=(c for c in "ab")).categories == ("a", "b")
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    big = Scene(nodes, {"tri3": [[0, 1, 2]]}, fields={"big": Field(np.array([1e300, 1.0, -2.0]), static=True)},
                meta={"dimension": 2})
    with h5py.File(write_scene(big, tmp_path / "big.vtkhdf")) as handle:
        stored = handle["VTKHDF/PointData/big"][()]
        document = json.loads(handle["dyna_jax/meta"].asstr()[()])["fields"]["big"]
    assert np.isinf(stored[0]) and document["range"] == [-2.0, 1.0] and document["max_norm"] == 2.0
