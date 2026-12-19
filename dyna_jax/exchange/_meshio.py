"""Mesh reader through meshio: gmsh, MED, VTK, VTU, XDMF, Exodus -> ``DeckData`` (WP140, D-018).

dyna_jax reads the **mesh** of a file and its **named sets** and stores them in
``dyna_jax.exchange.deck.DeckData`` (contract, schema 3: read ``dyna_jax/exchange/deck.py`` first). The
file is read by meshio 5.3.5 (MIT); this module translates the ``meshio.Mesh`` object into
``DeckData``: neutral element types, named sets, cells lying on a face of a volume stored as
surfaces, and report of everything that is not read (``DeckData.unsupported``: nothing is
ignored silently, X5).

Groups read (D-018 point 1): gmsh physical groups (``cell_data["gmsh:physical"]`` and
``field_data``, or ``cell_sets`` in MSH 4.1), MED cell and node groups
(families: ``cell_data["cell_tags"]``, ``point_data["point_tags"]``, ``mesh.cell_tags``,
``mesh.point_tags``), meshio ``cell_sets`` and ``point_sets`` (Exodus: node sets
only). VTK, VTU and XDMF have no named sets: their data are reported.

This module neither assembles nor solves anything: it reads a file. Nothing is differentiable.
It imports no other reader (``abaqus_inp``, ``unv``, ``nastran``: sibling work packages of
step1). The rules shared by the **five mesh readers** (WP35 Abaqus, WP139 UNV, WP36 Nastran
and Ansys, WP140 meshio) are in ``dyna_jax/exchange/_options.py`` (private, gate G4) and
exposed here under the same names: :func:`merge_units`, :func:`element_options`,
:func:`unknown_element_message`. The matching boundary cell -> (element, face) is in
``hytwin/exchange/fe/_facets.py`` (private), the same as that of ``components/mesh_bridge.py``.

Functions
---------
* :func:`cell_groups`, :func:`node_groups`: the named groups of a ``meshio.Mesh``;
* :func:`volume_faces`: the faces of the volume elements as a dictionary (view of
  ``_facets.face_table``; the reader matches with array operations, without going through it);
* :func:`read_meshio`: the reader, recorded in the registry (``reader`` ``"meshio"``,
  ``accepts={"deck"}``, extensions of :data:`MESH_FORMATS`).
"""

from __future__ import annotations

import importlib.util
import shlex
from pathlib import Path

import numpy as np

from dyna_jax.exchange.deck import ELEMENT_TYPES, DeckData, ElementBlock, UnsupportedCard
from dyna_jax.exchange._facets import MESHIO_ELEMENTS, face_table, facet_keys, match
from dyna_jax.exchange._options import element_options, merge_units, unknown_element_message

__all__ = ["MeshError", "MESH_FORMATS", "FORMAT_NAMES", "MESHIO_ELEMENTS", "VOLUME_TYPES",
           "SURFACE_TYPES", "MED_ORDER", "CONSUMED_DATA", "DATA_REASONS", "DEFAULT_REASON",
           "EMPTY_GROUP_REASON", "POINT_REASON", "FACET_REASON", "merge_units",
           "element_options", "unknown_element_message", "cell_groups", "node_groups",
           "volume_faces", "read_meshio"]

# The tables below are given: do not change them (the tests read them).

#: Extension (lower case) -> (meshio format, ``DeckData.source["format"]``).
MESH_FORMATS = {".msh": ("gmsh", "gmsh"), ".med": ("med", "med"), ".vtk": ("vtk", "vtk"),
                ".vtu": ("vtu", "vtu"), ".xdmf": ("xdmf", "xdmf"), ".xmf": ("xdmf", "xdmf"),
                ".e": ("exodus", "exodus"), ".exo": ("exodus", "exodus"),
                ".ex2": ("exodus", "exodus")}

#: ``DeckData.source["format"]`` -> name of the format in the messages (``<fmt>`` of section
#: 3.6 of WP36: :func:`merge_units`, :func:`unknown_element_message`).
FORMAT_NAMES = {"gmsh": "gmsh", "med": "MED", "vtk": "VTK", "vtu": "VTU", "xdmf": "XDMF",
                "exodus": "Exodus"}

#: meshio cell type (key of ``element_map`` and ``skip_elements``) -> neutral type of
#: ``dyna_jax.exchange.deck.ELEMENT_TYPES``: the table ``_facets.MESHIO_ELEMENTS`` (same object,
#: shared with ``mesh_bridge.ENGINE_TYPES``, of which it is a superset). ``"vertex"`` ->
#: None: a point cell is never an element; its groups give node sets. The node order of
#: meshio is that of ``DeckData`` (see ``dyna_jax/exchange/deck.py``): no permutation, except
#: for MED (:data:`MED_ORDER`). ``"line"`` -> ``bar2`` (D-018 to the letter: a boundary line
#: stays an element; ``skip_elements={"line"}`` skips them). ``"wedge15"``: meshio 5.3.5
#: cannot read it (``KeyError``), the file is then unreadable.

#: Neutral volume types: their faces (``FACES``) receive the surface cells lying on
#: them.
VOLUME_TYPES = frozenset({"tet4", "tet10", "pyramid5", "wedge6", "wedge15", "hex8", "hex20"})
#: Neutral surface types -> number of corner nodes (the first ones of the connectivity).
SURFACE_TYPES = {"tri3": 3, "tri6": 3, "quad4": 4, "quad8": 4}

#: MED node order -> ``DeckData`` order, per meshio type: ``p`` such that
#: ``neutral[i] = file[p[i]]``. meshio reads the MED connectivities without permuting them; yet
#: MED numbers the volumes the other way round (tetrahedron: the face 1-2-3 seen from outside
#: turns the other way than in VTK). Recorded on 10 Oct. 2026 with gmsh 4.15.2 (MED writing)
#: and meshio 5.3.5; same table as ``med2mshNodeIndex`` of gmsh. The 0D, 1D and 2D cells keep
#: the file order.
MED_ORDER = {"tetra": (0, 2, 1, 3), "tetra10": (0, 2, 1, 3, 6, 5, 4, 7, 9, 8),
             "pyramid": (0, 3, 2, 1, 4), "wedge": (0, 2, 1, 3, 5, 4),
             "hexahedron": (0, 3, 2, 1, 4, 7, 6, 5),
             "hexahedron20": (0, 3, 2, 1, 4, 7, 6, 5, 11, 10, 9, 8, 15, 14, 13, 12, 16, 19, 18,
                              17)}

#: meshio data read as groups, per format: ``(kind, name)``. They are not reported. (The
#: names of the gmsh ``field_data`` are the names of the physical groups: see
#: :func:`read_meshio`, step 7.)
CONSUMED_DATA = {"gmsh": frozenset({("cell_data", "gmsh:physical")}),
                 "med": frozenset({("cell_data", "cell_tags"), ("point_data", "point_tags")})}

#: Reason for a data item not read, by data name. A name absent from here takes
#: :data:`DEFAULT_REASON`.
DATA_REASONS = {
    "gmsh:geometrical": "geometric entities of gmsh not read (the physical groups are): "
                        "nothing to declare",
    "gmsh:dim_tags": "geometric entities of the nodes (gmsh) not read: nothing to declare",
    "gmsh:bounding_entities": "boundary entities (gmsh) not read: nothing to declare",
    "med:nom": "names of the components of the MED fields not read: nothing to declare",
}
#: Default reason for a data item not read.
DEFAULT_REASON = ("data not read (D-018: dyna_jax reads only the mesh and its named sets): "
                  "field, result or attribute; declare it with dyna_jax.model.Setup if it matters")
#: Reason for a gmsh physical group that carries no cell.
EMPTY_GROUP_REASON = ("physical group without a cell (Mesh.SaveAll of gmsh writes the cells "
                      "without their group): re-export without Mesh.SaveAll")
#: Reason for the point cells without a group.
POINT_REASON = "point cell without a group: ignored (its node stays)"
#: Reason for the cells lying on a face of a volume, without a group.
FACET_REASON = "cell lying on a face of a volume, without a group: ignored (its nodes stay)"


class MeshError(ValueError):
    """Mesh file that is unreadable, inconsistent, or refused by the reader (R5).

    ``ValueError``: ``except ValueError`` catches it. The message names the format and the
    file and says what to do.
    """


def _dimension(meshio_type: str) -> int:
    """Dimension of a meshio cell type: 0, 1, 2 or 3 (part of a physical group name).

    Parameters
    ----------
    meshio_type : str
        meshio type (``"vertex"``, ``"line3"``, ``"quad9"``, ``"hexahedron"``...).

    Returns
    -------
    int
    """
    if meshio_type == "vertex":
        return 0
    if meshio_type.startswith("line"):
        return 1
    if meshio_type.startswith(("triangle", "quad", "polygon")):
        return 2
    return 3


# --------------------------------------------------------------------------- groups
def cell_groups(mesh, source_format: str, declared=None, renamed=None) -> list:
    """Named groups of each cell of a ``meshio.Mesh``.

    Returns ``groups[b][i]``: the list of the group names of cell ``i`` of block ``b``
    (``mesh.cells[b]``), without duplicates, in the order of the sources below (an empty
    list: no group). Sources, in this order:

    1. Any format: ``mesh.cell_sets`` whose name does not start with ``"gmsh:"``. For
       each name, ``mesh.cell_sets[name][b]`` gives the indices (in block ``b``) of its
       cells; ``None`` or an empty array: none.
    2. ``source_format == "gmsh"`` and ``"gmsh:physical"`` in ``mesh.cell_data``: the
       physical tag ``t = cell_data["gmsh:physical"][b][i]`` (``0``: no group). Its name: the
       key ``k`` of ``mesh.field_data`` such that ``field_data[k] == [t, dim]`` (``dim`` =
       dimension of the cell type: 0 for ``vertex``, 1 for a type that starts with
       ``line``, 2 for ``triangle*``, ``quad*``, ``polygon*``, 3 otherwise); none:
       ``f"PHYSICAL_{dim}_{t}"`` (convention of D-018: a tag without a name). Two groups
       with the same name and different dimensions: meshio keeps in ``field_data`` only the
       last one declared; it keeps the bare name, the other takes ``PHYSICAL_<dim>_<t>`` (no
       other choice). **This renaming is reported**: ``declared`` (list ``[(dim, tag,
       name)]`` of the ``$PhysicalNames`` of the file, which ``field_data`` lost) gives the
       original name of the renamed group, and ``renamed`` (dictionary passed by the caller)
       receives ``{new name: (original name, dim, tag)}``; :func:`read_meshio` turns it into
       an ``UnsupportedCard``. Without ``declared`` (or for a tag that the file does not
       declare), ``PHYSICAL_<dim>_<t>`` is a tag without a name: nothing lost, nothing to
       report. (MSH 2.2: meshio does not fill ``cell_sets``; a cell of two groups is written
       twice. MSH 4.1: ``gmsh:physical`` keeps only the first tag, ``cell_sets`` has them
       all.)
    3. ``source_format == "med"`` and ``"cell_tags"`` in ``mesh.cell_data``: the family
       ``f = cell_data["cell_tags"][b][i]`` (``0``: no group); its names:
       ``mesh.cell_tags[f]`` (a list; a family can carry several groups). Family absent
       from ``mesh.cell_tags``: ``MeshError(f"MED: cell family {f} absent from the family
       table: inconsistent file; re-export it")``.

    Parameters
    ----------
    mesh : meshio.Mesh
    source_format : str
        ``DeckData.source["format"]``: ``"gmsh"``, ``"med"``, ``"vtk"``...
    declared : list of (int, int, str) or None
        ``$PhysicalNames`` of the gmsh file (:func:`_physical_names`), ``(dim, tag, name)``.
    renamed : dict or None
        Filled on output: ``{new name: (original name, dim, tag)}``.

    Returns
    -------
    list of list of list of str : one list per block, one list per cell.
    """
    original_names = {(int(d), int(t)): n for d, t, n in (declared or ())}
    groups = [[[] for _ in range(len(block.data))] for block in mesh.cells]

    def add(b, i, name):
        if name not in groups[b][i]:
            groups[b][i].append(name)

    for name, by_block in mesh.cell_sets.items():
        if name.startswith("gmsh:") or by_block is None:
            continue
        for b, indices in enumerate(by_block):
            if indices is None or b >= len(mesh.cells):
                continue
            for i in indices:
                add(b, int(i), name)
    if source_format == "gmsh" and "gmsh:physical" in mesh.cell_data:
        names = {(int(v[0]), int(v[1])): k for k, v in mesh.field_data.items()}
        for b, block in enumerate(mesh.cells):
            dim = _dimension(block.type)
            for i, t in enumerate(np.asarray(mesh.cell_data["gmsh:physical"][b]).tolist()):
                if t == 0:
                    continue
                name = names.get((t, dim))
                if name is None:
                    name = f"PHYSICAL_{dim}_{t}"
                    if renamed is not None and (dim, t) in original_names:
                        renamed[name] = (original_names[(dim, t)], dim, t)
                add(b, i, name)
    if source_format == "med" and "cell_tags" in mesh.cell_data:
        for b, tags in enumerate(mesh.cell_data["cell_tags"]):
            for i, f in enumerate(np.asarray(tags).tolist()):
                if f == 0:
                    continue
                if int(f) not in mesh.cell_tags:
                    raise MeshError(f"MED: cell family {f} absent from the family table: "
                                    "inconsistent file; re-export it")
                for name in mesh.cell_tags[int(f)]:
                    add(b, i, name)
    return groups


def node_groups(mesh, source_format: str) -> dict:
    """Named node groups of a ``meshio.Mesh`` (those that do not come from the cells).

    Sources: ``mesh.point_sets`` (any format; Exodus: its node sets); for
    ``source_format == "med"`` and ``"point_tags"`` in ``mesh.point_data``: the family
    ``f = point_data["point_tags"][j]`` of point ``j`` (``0``: no group), its names
    ``mesh.point_tags[f]``; absent family: ``MeshError(f"MED: node family {f} absent from
    the family table: inconsistent file; re-export it")``.

    Parameters
    ----------
    mesh : meshio.Mesh
    source_format : str

    Returns
    -------
    dict : ``{name: sorted list, without duplicates, of the point indices (from 0)}``, keys
    sorted.
    """
    groups = {}
    for name, indices in mesh.point_sets.items():
        if indices is None:
            continue
        for i in np.asarray(indices).tolist():
            groups.setdefault(name, set()).add(int(i))
    if source_format == "med" and "point_tags" in mesh.point_data:
        for j, f in enumerate(np.asarray(mesh.point_data["point_tags"]).tolist()):
            if f == 0:
                continue
            if int(f) not in mesh.point_tags:
                raise MeshError(f"MED: node family {f} absent from the family table: "
                                "inconsistent file; re-export it")
            for name in mesh.point_tags[int(f)]:
                groups.setdefault(name, set()).add(j)
    return {name: sorted(v) for name, v in sorted(groups.items())}


def _physical_names(path) -> list | None:
    """The ``$PhysicalNames`` of a gmsh file, as is: ``[(dim, tag, name)]``.

    Read again by hand because meshio stores it in a dictionary indexed by the name: of two
    groups with the same name, it keeps only one (see :func:`cell_groups`). The section comes
    before ``$Nodes`` (MSH 2.2 and 4.1, ASCII as well as binary). ``None``: no readable
    section (``field_data`` is then used). Same reading as
    ``hytwin_solver.preprocess.read_mesh._physical_names`` (hytwin).
    """
    try:
        with open(path, "rb") as stream:
            if stream.readline().strip() != b"$MeshFormat":
                return None
            for line in stream:
                marker = line.strip()
                if marker == b"$PhysicalNames":
                    break
                if marker in (b"$Entities", b"$Nodes", b"$Elements"):
                    return None
            else:
                return None
            names = []
            for _ in range(int(stream.readline())):
                dim, tag, name = shlex.split(stream.readline().decode())[:3]
                names.append((int(dim), int(tag), name))
            return names
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def volume_faces(elements) -> dict:
    """Faces of the volume elements: ``{frozenset(corner nodes): (element id, face)}``.

    For each block whose type is in :data:`VOLUME_TYPES`, for each element and each face
    ``f`` of ``FACES[type]`` (local indices of the corner nodes of the face, in the order of
    ``DeckData``): key = ``frozenset`` of the ids of these nodes, value = ``(id, f)``. A face
    shared by two elements (inner interface) keeps the element with the smallest id. The
    other blocks are ignored.

    Example: a tetrahedron of id 7 with connectivity ``[1, 2, 3, 4]`` gives
    ``{frozenset({1, 2, 4}): (7, 0), frozenset({2, 3, 4}): (7, 1), frozenset({1, 3, 4}): (7,
    2), frozenset({1, 2, 3}): (7, 3)}``.

    Parameters
    ----------
    elements : iterable of ElementBlock

    Returns
    -------
    dict
    """
    keys, pairs = face_table([b for b in elements if b.type in VOLUME_TYPES])
    # decreasing ids: the later write (the smallest id) wins
    order = np.argsort(-pairs[:, 0], kind="stable")
    faces = {}
    for key, (e, f) in zip(keys[order].tolist(), pairs[order].tolist()):
        faces[frozenset(c for c in key if c)] = (e, f)
    return faces


def _blocks(cells) -> list:
    """``ElementBlock`` per pair (neutral type, meshio type), in order of first appearance.

    ``cells``: the cells of a file (dictionaries of :func:`read_meshio`, keys
    ``"neutral"``, ``"type"``, ``"id"``, ``"nodes"``). In a block, the ids follow the rank
    of the cells (increasing).
    """
    by_key = {}
    for m in cells:
        by_key.setdefault((m["neutral"], m["type"]), []).append(m)
    return [ElementBlock(neutral, np.asarray([m["id"] for m in v], dtype=np.int64),
                         np.asarray([m["nodes"] for m in v], dtype=np.int64),
                         source_type=t)
            for (neutral, t), v in by_key.items()]


# --------------------------------------------------------------------------- the reader
def read_meshio(path, *, units=None, element_map=None, skip_elements=None) -> DeckData:
    """Read the mesh of a file through meshio and return a ``DeckData`` (schema 3, D-018).

    ``name`` = name of the file without directory; ``fmt`` = ``FORMAT_NAMES[source]``. The
    ``location`` of a cell is written ``f"{name}:cell {id}"`` (meshio does not give the
    line numbers); that of a data item, ``name``.

    0. Arguments (in this order)
    ----------------------------
    ``element_options(element_map, skip_elements)`` (keys: meshio types, ``"quad9"``);
    extension (``Path(path).suffix.lower()``) outside :data:`MESH_FORMATS`:
    ``MeshError(f"meshio: extension {ext!r} of {name} not read; extensions read: {list}")``
    (``list`` = ``", ".join(sorted(MESH_FORMATS))``); then
    ``deck_units = merge_units({}, units, fmt=fmt, name=name)`` (none of these formats states
    the unit: ``units`` with ``"length"`` is mandatory, and checked before the file);
    missing file: ``FileNotFoundError``; Exodus without netCDF4
    (``importlib.util.find_spec("netCDF4") is None``): ``MeshError``, exact message::

        f"Exodus: {name}: meshio reads Exodus through netCDF4, absent from the environment; "
        f"what to do: install netCDF4 (pip install netCDF4), or export the mesh to gmsh "
        f"(.msh) or to MED (.med)"

    Then ``meshio.read(str(path), file_format=<meshio format>)`` (``import meshio`` inside
    the function). Any exception, ``SystemExit`` included (meshio writes to stderr then calls
    ``sys.exit`` on an unreadable file): ``MeshError`` (``from None``), message::

        f"{fmt}: {name} unreadable by meshio {meshio.__version__} ({type(e).__name__}: {e}); "
        f"what to do: re-export it from the mesher (gmsh: .msh 4.1 or 2.2, physical "
        f"groups, without Mesh.SaveAll; Salome: .med)"

    1. Nodes
    --------
    ``coords`` = ``mesh.points`` as native float64 (``np.asarray(..., dtype=np.float64)``: VTK
    returns big-endian reals ``>f8``, converted to native float64); 2 columns: z = 0; other
    shape: ``MeshError(f"{fmt}: {name}: points of shape {shape}: 2 or 3 columns
    expected")``. ``node_ids`` = 1..N in the meshio order (meshio does not return the numbers
    of the file).

    2. Cells
    --------
    * MED: each block whose type is in :data:`MED_ORDER` is permuted
      (``neutral[i] = file[p[i]]``).
    * Id of a cell = 1 + its rank among all the cells, in the order of the meshio blocks
      then of the rows; nodes = meshio indices + 1.
    * Groups of each cell: :func:`cell_groups`.
    * Duplicates: two cells of the same meshio type and with the same node sequence are a
      single cell (gmsh MSH 2.2 writes a cell once per physical group): the first keeps its
      id, their groups are merged (order of first appearance), the next one disappears. Same
      nodes in another order: two cells (never a comparison as sets). All the counts below
      are on the cells after merging.

    3. Types (key ``t`` = meshio type)
    ----------------------------------
    ``t`` in ``skip_elements`` -> skipped; in :data:`MESHIO_ELEMENTS` -> this neutral type
    (``"vertex"``: point cell); otherwise in ``element_map`` -> this neutral type, nodes in
    the file order, number of nodes different from ``ELEMENT_TYPES[neutral]``:
    ``MeshError`` that names ``element_map``, the cell (``f"{name}:cell {id}"``) and the two
    numbers; otherwise **unknown**: after the pass over all the cells,
    ``MeshError(unknown_element_message(fmt, {t: (n, loc)}, read))`` for all the unknown
    types (``n`` = their cells, ``loc`` = the first one, ``read`` = keys of the cells not
    skipped, of a known type or of ``element_map``, ``"vertex"`` included).

    4. Cells lying on a face of a volume (D-018 point 1)
    ----------------------------------------------------
    Matching with array operations (``_facets.py``, that of ``mesh_bridge``) against the
    faces of the volume elements (not skipped). A cell of neutral type in
    :data:`SURFACE_TYPES` whose first ``SURFACE_TYPES[type]`` nodes form the key of a face
    is **not an element**: for each of its groups ``g``, ``(id, face)`` goes into
    ``surfaces[g]``; a facet shared by two elements (interface) is attached to the element
    with the **smallest id**; without a group, it is reported (step 7). Any other cell
    (boundary line included) stays an element.

    5. Sets
    -------
    * ``node_sets[g]``: for each group ``g`` of a cell, whatever the cell (element, point
      cell, cell on a face, skipped cell), all its nodes; merged with :func:`node_groups`
      (indices + 1).
    * ``element_sets[g]``: the ids of the **elements** (cells that go into a block) of group
      ``g``; a group without an element has no element set.
    * ``surfaces[g]``: int64 array ``[n, 2]`` of the ``(id, face)`` pairs of step 4.
    * Sorted, without duplicates (rows sorted for ``surfaces``); keys of the three
      dictionaries sorted.

    6. Blocks
    ---------
    One ``ElementBlock`` per pair (neutral type, meshio type), in order of first
    appearance: increasing ``ids``, ``property=None`` (gmsh, MED: D-018 point 2),
    ``source_type`` = meshio type, ``data={}``.

    7. Nothing silent (``unsupported``)
    -----------------------------------
    One ``UnsupportedCard`` per card, ``reason = f"{count} {card}: {text}"`` (except the card
    of ``skip_elements``, with the text of :func:`element_options`). The order is not
    imposed.

    * key of ``skip_elements`` present: card of :func:`element_options` (``count`` =
      skipped cells, ``location`` = the first one);
    * point cells without a group: ``card = "vertex"``, ``text =`` :data:`POINT_REASON`
      (``count`` = their number, ``location`` = ``f"{name}:cell {id}"`` of the first one);
    * cells on a face of a volume without a group: ``card`` = their meshio type, ``text =``
      :data:`FACET_REASON` (``count`` and ``location`` per type: the first facet without a
      group, ``f"{name}:cell {id}"``);
    * data: each name ``k`` of ``mesh.point_data``, ``mesh.cell_data``,
      ``mesh.field_data`` and ``mesh.cell_sets`` that is not read: ``card =
      f"{kind}:{k}"`` (``kind`` = ``point_data``, ``cell_data``, ``field_data``,
      ``cell_sets``), ``count = 1``, ``location = name``, ``text = DATA_REASONS.get(k,
      DEFAULT_REASON)``. Read are: the pairs of ``CONSUMED_DATA[source]``; the
      ``cell_sets`` whose name does not start with ``"gmsh:"``; for gmsh, the names of
      ``field_data`` that are the group of at least one cell (step 2, whatever its role:
      element, point, face, skipped); a gmsh ``field_data`` name that is the group of no
      cell is reported with ``text =`` :data:`EMPTY_GROUP_REASON`;
    * gmsh: a physical group with the same name as another one, renamed
      ``PHYSICAL_<dim>_<tag>`` by :func:`cell_groups`: ``card = f"gmsh:homonym:{new name}"``,
      ``count = 1``, ``location = name``, text that gives the original name, the dimension,
      the tag and the new name;
    * gmsh: ``mesh.gmsh_periodic`` not empty: ``card = "gmsh:periodic"``, ``count = 1``,
      ``location = name``, ``text = "periodic nodes not read (dyna_jax.model.Setup has no
      periodic condition)"``.

    8. Output
    ---------
    ``DeckData(node_ids, coords, elements=..., node_sets=..., element_sets=..., surfaces=...,
    units=deck_units, unsupported=..., source={"format": source, "path": str(path), "files":
    []})``; ``check()`` is empty; two reads give equal ``DeckData``
    (``dyna_jax.exchange.deck.same``).

    Parameters
    ----------
    path : str or Path
    units : None, str or dict
        ``"length"`` mandatory (``units="mm"``).
    element_map : dict or None
        ``{meshio type: neutral type}`` for an unknown type (``{"polygon": "quad4"}``).
    skip_elements : collection or None
        meshio types to skip (``{"line"}``: boundary lines; their groups stay node sets).

    Returns
    -------
    DeckData

    Raises
    ------
    TypeError, ValueError
        Malformed options; missing length unit, unknown key.
    FileNotFoundError
        Missing file.
    MeshError
        Extension, unreadable file, Exodus without netCDF4, unknown type, missing MED family
        (it is a ``ValueError``).
    """
    # -- step 0: options, extension, units, file
    type_map, skipped_types = element_options(element_map, skip_elements)
    file_path = Path(path)
    name = file_path.name
    ext = file_path.suffix.lower()
    if ext not in MESH_FORMATS:
        raise MeshError(f"meshio: extension {ext!r} of {name} not read; extensions read: "
                        f"{', '.join(sorted(MESH_FORMATS))}")
    source, meshio_format = MESH_FORMATS[ext]
    fmt = FORMAT_NAMES[source]
    deck_units = merge_units({}, units, fmt=fmt, name=name)
    if not file_path.is_file():
        raise FileNotFoundError(f"meshio: {name}: file not found ({file_path}); check the "
                                "path")
    if source == "exodus" and importlib.util.find_spec("netCDF4") is None:
        raise MeshError(f"Exodus: {name}: meshio reads Exodus through netCDF4, absent from "
                        f"the environment; what to do: install netCDF4 (pip install "
                        f"netCDF4), or export the mesh to gmsh (.msh) or to MED (.med)")
    import meshio
    try:
        mesh = meshio.read(str(file_path), file_format=meshio_format)
    except (Exception, SystemExit) as e:
        raise MeshError(
            f"{fmt}: {name} unreadable by meshio {meshio.__version__} "
            f"({type(e).__name__}: {e}); what to do: re-export it from the mesher "
            f"(gmsh: .msh 4.1 or 2.2, physical groups, without Mesh.SaveAll; Salome: "
            f".med)") from None

    # -- step 1: nodes
    pts = np.asarray(mesh.points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise MeshError(f"{fmt}: {name}: points of shape {tuple(mesh.points.shape)}: 2 or 3 "
                        f"columns expected")
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(pts.shape[0], dtype=np.float64)])
    node_ids = np.asarray(np.arange(1, pts.shape[0] + 1, dtype=np.int64),
                               dtype=np.int64)
    coords = np.asarray(pts, dtype=np.float64)

    # -- step 2: cells (id = rank, duplicates merged)
    renamed = {}
    groups_by_block = cell_groups(mesh, source,
                                  _physical_names(file_path) if source == "gmsh" else None,
                                  renamed)
    cells, seen, rank = [], {}, 0
    for b, block in enumerate(mesh.cells):
        data = np.asarray(block.data)
        if source == "med" and block.type in MED_ORDER:
            data = data[:, list(MED_ORDER[block.type])]
        for i in range(data.shape[0]):
            rank += 1
            nodes = tuple(int(v) + 1 for v in data[i])
            j = seen.get((block.type, nodes))
            if j is None:
                seen[(block.type, nodes)] = len(cells)
                cells.append({"type": block.type, "nodes": nodes, "id": rank,
                              "groups": list(groups_by_block[b][i])})
            else:
                known = cells[j]["groups"]
                known.extend(g for g in groups_by_block[b][i] if g not in known)

    # -- step 3: types (the unknown ones are counted, then raised after the pass)
    read_types, unknown, skipped, lone_points = set(), {}, {}, {}
    for m in cells:
        t = m["type"]
        if t in skipped_types:
            m["neutral"], m["role"] = None, "skipped"
            e = skipped.setdefault(t, [0, f"{name}:cell {m['id']}"])
            e[0] += 1
        elif t in MESHIO_ELEMENTS:
            m["neutral"] = MESHIO_ELEMENTS[t]
            m["role"] = "point" if m["neutral"] is None else "element"
            read_types.add(t)
        elif t in type_map:
            neutral = type_map[t]
            if len(m["nodes"]) != ELEMENT_TYPES[neutral]:
                raise MeshError(f"element_map[{t!r}]: {name}:cell {m['id']} has "
                                f"{len(m['nodes'])} nodes, but {neutral} expects "
                                f"{ELEMENT_TYPES[neutral]}; fix element_map=")
            m["neutral"], m["role"] = neutral, "element"
            read_types.add(t)
        else:
            m["neutral"], m["role"] = None, "unknown"
            e = unknown.setdefault(t, [0, f"{name}:cell {m['id']}"])
            e[0] += 1
    if unknown:
        raise MeshError(unknown_element_message(fmt, {t: tuple(v) for t, v in
                                                       unknown.items()}, read_types))

    for m in cells:
        if m["role"] == "point" and not m["groups"]:
            e = lone_points.setdefault("vertex", [0, f"{name}:cell {m['id']}"])
            e[0] += 1

    # -- steps 4 and 5: facets on a face of a volume, sets
    # matching with array operations (_facets.py, that of mesh_bridge): faces of the volumes
    # sorted by id, the first face with the same key is that of the smallest id
    surfaces, lone_facets = {}, {}
    blocks = _blocks([m for m in cells if m["role"] == "element"])
    surface_blocks = [b for b in blocks if b.type in SURFACE_TYPES]
    if surface_blocks:
        face_keys, pairs = face_table([b for b in blocks if b.type in VOLUME_TYPES])
        by_id = np.argsort(pairs[:, 0], kind="stable")
        face_keys, pairs = face_keys[by_id], pairs[by_id]
        cell_by_id = {m["id"]: m for m in cells}
        for b in surface_blocks:
            keys = facet_keys(b.connectivity, SURFACE_TYPES[b.type])
            order, left, counts = match(face_keys, keys, pts.shape[0] + 1)
            found = np.flatnonzero(counts > 0)
            chosen = pairs[order[left[found]]].tolist()
            for i, c in zip(found.tolist(), chosen):
                m = cell_by_id[int(b.ids[i])]
                m["role"] = "facet"
                if m["groups"]:
                    for g in m["groups"]:
                        surfaces.setdefault(g, set()).add(tuple(c))
                else:
                    e = lone_facets.setdefault(m["type"], [0, f"{name}:cell {m['id']}"])
                    e[0] += 1
    node_members, element_members = {}, {}
    for m in cells:
        for g in m["groups"]:
            node_members.setdefault(g, set()).update(m["nodes"])
            if m["role"] == "element":
                element_members.setdefault(g, set()).add(m["id"])
    for g, indices in node_groups(mesh, source).items():
        node_members.setdefault(g, set()).update(i + 1 for i in indices)

    # -- step 6: blocks
    elements = _blocks([m for m in cells if m["role"] == "element"])
    node_sets = {g: np.asarray(sorted(v), dtype=np.int64)
                 for g, v in sorted(node_members.items())}
    element_sets = {g: np.asarray(sorted(v), dtype=np.int64)
                    for g, v in sorted(element_members.items())}
    surfaces = {g: np.asarray(sorted(v), dtype=np.int64)
                for g, v in sorted(surfaces.items())}

    # -- step 7: nothing silent
    cards = []
    for t, (n, location) in sorted(skipped.items()):
        cards.append(UnsupportedCard(
            t, location, f"{n} element(s) {t} skipped by skip_elements: absent from the "
            "mesh and from the sets", count=n))
    for t, (n, location) in sorted(lone_points.items()):
        cards.append(UnsupportedCard(t, location, f"{n} {t}: {POINT_REASON}", count=n))
    for t, (n, location) in sorted(lone_facets.items()):
        cards.append(UnsupportedCard(t, location, f"{n} {t}: {FACET_REASON}", count=n))
    for new, (original, dim, t) in sorted(renamed.items()):
        cards.append(UnsupportedCard(
            f"gmsh:homonym:{new}", name,
            f"1 gmsh:homonym:{new}: physical group {original!r} (dimension {dim}, "
            f"tag {t}) renamed {new!r}: another group of a different dimension also has "
            f"the name {original!r} and meshio keeps only that one; rename one of the two "
            f"in the mesher to keep its name", count=1))
    group_names = {g for m in cells for g in m["groups"]}
    consumed = set(CONSUMED_DATA.get(source, frozenset()))
    consumed.update(("cell_sets", k) for k in mesh.cell_sets if not k.startswith("gmsh:"))
    if source == "gmsh":
        consumed.update(("field_data", k) for k in mesh.field_data if k in group_names)
    for kind, entries in (("point_data", mesh.point_data), ("cell_data", mesh.cell_data),
                          ("field_data", mesh.field_data), ("cell_sets", mesh.cell_sets)):
        for k in sorted(entries):
            if (kind, k) in consumed:
                continue
            text = (EMPTY_GROUP_REASON if source == "gmsh" and kind == "field_data"
                    else DATA_REASONS.get(k, DEFAULT_REASON))
            cards.append(UnsupportedCard(f"{kind}:{k}", name,
                                         f"1 {kind}:{k}: {text}", count=1))
    if source == "gmsh" and mesh.gmsh_periodic:
        cards.append(UnsupportedCard("gmsh:periodic", name, "1 gmsh:periodic: periodic "
                                     "nodes not read (dyna_jax.model.Setup has no periodic "
                                     "condition)", count=1))

    # -- step 8: output
    return DeckData(node_ids, coords, elements=elements, node_sets=node_sets,
                    element_sets=element_sets, surfaces=surfaces, units=deck_units,
                    unsupported=cards,
                    source={"format": source, "path": str(path), "files": []})
