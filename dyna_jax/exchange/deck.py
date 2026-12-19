"""``DeckData``: the mesh read from a finite-element model file, in neutral form (from hytwin, D-018).

Every mesh reader (Abaqus ``.inp``, Nastran/OptiStruct, Ansys, gmsh/MED/VTK/Exodus, UNV) returns
a ``DeckData`` (``dyna_jax.exchange.read_deck``); ``dyna_jax.model.Mesh.from_deck`` builds the
computational mesh from it. Nothing here depends on a solver or on JAX: these are NumPy arrays
on the host.

By default only the **mesh and its named sets** are read (nodes, elements, node, element and
face sets, parts and instances, assemblies, output coordinate systems), and dyna_jax assembles K
and M with its own elements. Two things of the file are kept as data, never declared (decision
``docs/decisions/2026-12-02-deck-hints.md``): the element options of a block
(``ElementBlock.options``, the Ansys KEYOPT), from which ``Setup.build`` says the formulation of
the file's elements; and the constants of the material cards (``DeckData.materials``), in the
convention and with the names of the file.

**The model setup** (materials, sections, supports, loads, contacts, relations, steps and their
amplitudes) is read when ``read_deck(..., setup=True)`` asks for it, by the readers that read it
(Abaqus today): ``DeckData.setup``, plain data of the schema `SETUP_SCHEMA` that
``dyna_jax.model.Setup.from_deck`` declares (decision ``docs/decisions/2026-12-04-deck-setup.md``;
its form below, at `DeckData`). Without it, ``setup`` is None and nothing else changes.

Conventions
-----------
* **Ids**: ``int64`` integers, unique in the file. The ids of the file when they are unique;
  otherwise (repeated Abaqus parts: Bolt-1 to Bolt-4 numbered 1..n) the reader offsets each
  instance and records it in ``instances``: the original id can be recovered.
* **Nodes**: ``node_ids [N]`` and ``coords [N, 3]`` in float64, global coordinate system, units
  of the file (``units``). A local definition coordinate system (Nastran CP) is converted on
  reading; a coordinate system of the DOFs (Nastran CD, Abaqus *TRANSFORM, the angles of the
  Ansys NBLOCK) goes to ``frames`` and ``node_frames`` if it is rectangular, to ``unsupported``
  otherwise: `DeckData` says how to declare its supports and loads.
* **Elements**: in homogeneous blocks (same neutral type, same property group). Node order of
  meshio: that of VTK, the wedge included (triangle 0-1-2 whose normal points towards 3-4-5, as
  in gmsh and Abaqus C3D6: a positive Jacobian for the shape functions of VTK's wedge; VTK 9.3
  to 9.6 orient its faces the other way, ``exchange/scene.py``); ``source_type`` keeps the
  solver name (``CQUAD4``, ``S4R``, ``SHELL181``); ``data`` carries the geometry specific to
  each element (see ``ElementBlock``), never a physical value.
* **Surfaces**: ``[n, 2]`` = (element id, face). The face is the index in ``FACES[type]``
  (faces of the linear parent, VTK numbering, outward normal for the node order above); for a
  surface element (shell), ``-1`` denotes its positive face (normal by the right-hand rule on
  the node order) and ``-2`` its negative face. A "node-based" surface (Abaqus ``type=NODE``)
  is a node set.
* **Units**: ``units`` has the keys ``length``, ``mass``, ``time``, ``force``,
  ``temperature`` (those the file makes known; a missing key is unknown). No value is
  converted.
* **Cards not taken**: ``source`` keeps the origin of the file; every keyword not taken (model
  setup included) goes to ``unsupported``: never dropped silently. A material card whose
  constants are in ``materials`` is reported there too: it is read, not declared.
"""

from __future__ import annotations

import numbers
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["DeckData", "ElementBlock", "UnsupportedCard", "ELEMENT_TYPES", "FACES", "UNIT_KEYS", "SETUP_SCHEMA"]

#: Neutral type -> number of nodes per element. ``spring1``, ``damper1``, ``bush1``: to ground
#: (Nastran CELAS1, CDAMP1, single-node CBUSH; the ground is not a node).
ELEMENT_TYPES = {"mass": 1, "spring1": 1, "damper1": 1, "bush1": 1, "spring": 2, "damper": 2,
                 "bush": 2, "gap": 2, "bar2": 2, "beam2": 2, "beam3": 3,
                 "tri3": 3, "tri6": 6, "quad4": 4, "quad8": 8, "tet4": 4, "tet10": 10,
                 "pyramid5": 5, "wedge6": 6, "wedge15": 15, "hex8": 8, "hex20": 20}

_TET = ((0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1))
_HEX = ((0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7))
_WEDGE = ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))   # meshio order
_PYRAMID = ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))
_TRI = ((0, 1), (1, 2), (2, 0))
_QUAD = ((0, 1), (1, 2), (2, 3), (3, 0))
#: Faces (edges for a planar element) of each type, as local indices of the corner nodes, in
#: meshio order (wedge included, see the module): outward normal. A quadratic element has the
#: faces of its linear parent.
FACES = {"tet4": _TET, "tet10": _TET, "hex8": _HEX, "hex20": _HEX, "wedge6": _WEDGE,
         "wedge15": _WEDGE, "pyramid5": _PYRAMID, "tri3": _TRI, "tri6": _TRI, "quad4": _QUAD,
         "quad8": _QUAD}
#: The keys of the units of a deck (`DeckData.units`): the ones a file may give, none converted.
UNIT_KEYS = frozenset({"length", "mass", "time", "force", "temperature"})
#: The schema of ``DeckData.setup`` (decision ``docs/decisions/2026-12-04-deck-setup.md``), which
#: ``dyna_jax.model.Setup.from_deck`` reads.
SETUP_SCHEMA = "dyna_jax-deck-setup/1"
#: The analyses of a step of ``DeckData.setup``.
_ANALYSES = ("static", "modal", "transient")
#: The keys of ``DeckData.setup``, of one of its steps and of the sets the reader added.
_SETUP_KEYS = ("schema", "declarations", "steps", "sets")
_STEP_KEYS = ("name", "analysis", "declarations", "inactive", "path", "times", "settings", "source")
_SET_KINDS = ("node", "element", "surface")
#: The keys of a declaration that hold a region (a name of a set, or a list of them); the regions
#: of a constraint are in its ``terms``.
_REGION_KEYS = ("cells", "nodes", "facets", "slave", "master")


# --------------------------------------------------------------------------- #
# input checks: one message per cause, saying what to fix
# --------------------------------------------------------------------------- #
def _check_choice(owner: str, attr: str, value, allowed) -> None:
    try:
        ok = value in allowed
    except TypeError:                                 # list, dict: not hashable
        ok = False
    if not ok:
        raise ValueError(f"{owner}.{attr} = {value!r}: allowed values {sorted(allowed, key=str)}")


def _check_name(owner: str, attr: str, value) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{owner}.{attr} must be a non-empty string, got {value!r}")


def _check_names(owner: str, attr: str, value) -> list:
    """List (or tuple) of non-empty strings; a single string is refused (it would be split
    into letters)."""
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{owner}.{attr}: expected a list of strings, got {value!r}")
    for v in value:
        _check_name(owner, attr, v)
    return list(value)


def _check_int(owner: str, attr: str, value, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{owner}.{attr} must be an integer, got {value!r}")
    v = int(value)
    if minimum is not None and v < minimum:
        raise ValueError(f"{owner}.{attr} = {v}: expected an integer >= {minimum}")
    return v


def _check_ids(owner: str, attr: str, x, *, columns: int | None = None) -> None:
    """Array of int64 integers (1-d, or 2-d with ``columns`` columns)."""
    if not isinstance(x, np.ndarray) or x.dtype != np.int64:
        got = x.dtype if isinstance(x, np.ndarray) else type(x).__name__
        raise TypeError(f"{owner}.{attr}: expected a numpy int64 array (file ids), "
                        f"got {got}; convert with .astype(np.int64)")
    if columns is None and x.ndim != 1:
        raise ValueError(f"{owner}.{attr}: expected a 1-d array, got shape {tuple(x.shape)}")
    if columns is not None and (x.ndim != 2 or x.shape[1] != columns):
        raise ValueError(f"{owner}.{attr}: expected shape [n, {columns}], got {tuple(x.shape)}")


def _check_dict(owner: str, attr: str, value) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"{owner}.{attr} must be a dict")


def _check_rows(owner: str, attr: str, x, n: int, what: str) -> None:
    if not isinstance(x, np.ndarray) or x.ndim == 0:
        raise TypeError(f"{owner}.{attr} must be an array whose first dimension counts the "
                        f"{what}, got {type(x).__name__}")
    if x.shape[0] != n:
        raise ValueError(f"{owner}.{attr} has {x.shape[0]} rows for {n} {what}: "
                         "one row per element, in the same order")


#: The keys of a material of ``DeckData.materials``.
_MATERIAL_KEYS = ("card", "constants", "element_sets", "location")


def _check_material(name, material) -> None:
    """A material of ``DeckData.materials``: the keys of `_MATERIAL_KEYS`, its card and location strings, its
    constants a number or a tuple of numbers and strings by label, its element sets a list of names."""
    _check_name("DeckData", "materials", name)
    where = f"materials[{name!r}]"
    if not isinstance(material, dict) or sorted(material) != sorted(_MATERIAL_KEYS):
        raise ValueError(f"DeckData.{where}: expected a dict with the keys {list(_MATERIAL_KEYS)}, "
                         f"got {material!r}")
    _check_name("DeckData", f"{where}['card']", material["card"])
    _check_name("DeckData", f"{where}['location']", material["location"])
    _check_dict("DeckData", f"{where}['constants']", material["constants"])
    for label, value in material["constants"].items():
        _check_name("DeckData", f"{where}['constants']", label)
        items = value if isinstance(value, tuple) else (value,)
        if not all(isinstance(v, str) or (isinstance(v, numbers.Real) and not isinstance(v, bool))
                   for v in items):
            raise TypeError(f"DeckData.{where}['constants'][{label!r}]: expected a number or a tuple of "
                            f"numbers, got {value!r}")
    material["element_sets"] = _check_names("DeckData", f"{where}['element_sets']", material["element_sets"])


def _is_number(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _check_value(where: str, key: str, value) -> None:
    """A value of a declaration of ``DeckData.setup``: a number, a list of numbers, or a field by
    id ``{"ids": [integers], "values": [numbers]}`` of equal lengths."""
    if _is_number(value):
        return
    if isinstance(value, list) and value and all(_is_number(v) for v in value):
        return
    if isinstance(value, dict) and sorted(value) == ["ids", "values"] \
            and isinstance(value["ids"], list) and isinstance(value["values"], list) \
            and len(value["ids"]) == len(value["values"]) and value["ids"] \
            and all(isinstance(i, numbers.Integral) and not isinstance(i, bool) for i in value["ids"]) \
            and all(_is_number(v) for v in value["values"]):
        return
    raise ValueError(f"DeckData.setup: {where}: the value {key!r} is a number, a list of numbers "
                     "or a field by id {'ids': [...], 'values': [...]} of equal lengths, got "
                     f"{value!r}")


def _check_declaration(where: str, body) -> None:
    """A declaration of ``DeckData.setup``: ``kind`` and ``name`` strings, ``values`` a dict of
    values (`_check_value`), ``source`` a dict with ``file``, ``line`` and ``values``."""
    if not isinstance(body, dict) or not isinstance(body.get("kind"), str) \
            or not isinstance(body.get("name"), str) or not body["name"]:
        raise ValueError(f"DeckData.setup: {where}: a declaration is a dict with the strings 'kind' "
                         f"and 'name', got {body!r}")
    where = f"{where} ({body['kind']} {body['name']!r})"
    values = body.get("values", {})
    if not isinstance(values, dict):
        raise ValueError(f"DeckData.setup: {where}: 'values' is a dict, got {values!r}")
    for key, value in values.items():
        _check_value(where, key, value)
    source = body.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("file"), str) \
            or not isinstance(source.get("line"), int) or not isinstance(source.get("values"), dict):
        raise ValueError(f"DeckData.setup: {where}: 'source' is a dict with 'file' (a str), 'line' "
                         f"(an int) and 'values' (a dict), got {source!r}")


def _check_setup(setup) -> None:
    """The form of ``DeckData.setup`` (its sets are checked by ``DeckData.check``)."""
    if not isinstance(setup, dict) or sorted(setup) != sorted(_SETUP_KEYS):
        raise ValueError(f"DeckData.setup: a dict with the keys {list(_SETUP_KEYS)} (or None), got "
                         f"{setup if not isinstance(setup, dict) else sorted(setup)!r}")
    if setup["schema"] != SETUP_SCHEMA:
        raise ValueError(f"DeckData.setup: schema {setup['schema']!r}; this dyna_jax writes "
                         f"{SETUP_SCHEMA!r}")
    if not isinstance(setup["declarations"], list) or not isinstance(setup["steps"], list):
        raise ValueError("DeckData.setup: 'declarations' and 'steps' are lists")
    for k, body in enumerate(setup["declarations"]):
        _check_declaration(f"declarations[{k}]", body)
    for k, step in enumerate(setup["steps"]):
        if not isinstance(step, dict) or sorted(step) != sorted(_STEP_KEYS):
            raise ValueError(f"DeckData.setup: steps[{k}] is a dict with the keys {list(_STEP_KEYS)}, "
                             f"got {step!r}")
        _check_name("DeckData", f"setup['steps'][{k}]['name']", step["name"])
        _check_choice("DeckData", f"setup['steps'][{k}]['analysis']", step["analysis"], _ANALYSES)
        for j, body in enumerate(step["declarations"]):
            _check_declaration(f"steps[{k}]['declarations'][{j}]", body)
        _check_names("DeckData", f"setup['steps'][{k}]['inactive']", step["inactive"])
        for attr in ("path", "settings", "source"):
            _check_dict("DeckData", f"setup['steps'][{k}][{attr!r}]", step[attr])
        times = step["times"]
        if not isinstance(times, list) or not all(_is_number(t) for t in times):
            raise ValueError(f"DeckData.setup: steps[{k}]['times'] is a list of numbers, got {times!r}")
        for key, path in step["path"].items():
            if not isinstance(path, list) or len(path) != len(times) or not all(_is_number(v) for v in path):
                raise ValueError(f"DeckData.setup: steps[{k}]['path'][{key!r}] is a list of numbers, one "
                                 f"per time of 'times' ({len(times)}), got {path!r}")
    sets = setup["sets"]
    if not isinstance(sets, dict) or sorted(sets) != sorted(_SET_KINDS):
        raise ValueError(f"DeckData.setup: 'sets' is a dict with the keys {list(_SET_KINDS)}, got "
                         f"{sets!r}")
    for kind in _SET_KINDS:
        _check_names("DeckData", f"setup['sets'][{kind!r}]", sets[kind])


def _region_names(region) -> list:
    """The names of the sets that a region of ``DeckData.setup`` names (a name or a list of them)."""
    if isinstance(region, str):
        return [region]
    if isinstance(region, list):
        return [name for r in region for name in _region_names(r)]
    return []


@dataclass(eq=False)
class ElementBlock:
    """Elements of one neutral type and one property group.

    ``ids [n]``; ``connectivity [n, k]`` (node ids, k = ``ELEMENT_TYPES``); ``property``: name
    of the property group of the file, following the convention of the groups by element
    attribute (Nastran ``PID_7``, Ansys ``SECNUM_3``; see ``DeckData``), present under this name
    in ``DeckData.element_sets`` (``DeckData.check`` verifies it), or None (Abaqus, gmsh, MED);
    ``source_type``: solver name; ``data``: ``{name: array [n, ...]}``, the geometry carried by
    the element card (``"orientation"`` [n, 3] of a beam, ``"frame"`` [n, 3, 3] of a bush,
    ``"components"`` of a scalar spring, ``"offset"``: eccentricity), never a physical value
    (stiffness, mass, inertia: they are declared in dyna_jax); ``options``: ``{name: integer}``,
    the options that the file gives the element type of these elements, named as in the file and
    never interpreted by the reader: the Ansys reader puts there the nonzero ``"KEYOPT(<k>)"`` of
    their element type (a zero is the default and is not listed; a block holds the elements of one
    set of options); the other readers leave it empty. ``dyna_jax.model.Mesh.from_deck`` reads
    from ``source_type`` and ``options`` the formulation that the file gives the cells, which
    ``Setup.build`` compares with the declared one (at INFO level).
    """

    type: str
    ids: Any
    connectivity: Any
    property: str | None = None
    source_type: str = ""
    data: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        _check_choice("ElementBlock", "type", self.type, ELEMENT_TYPES)
        _check_ids("ElementBlock", "ids", self.ids)
        _check_ids("ElementBlock", "connectivity", self.connectivity, columns=ELEMENT_TYPES[self.type])
        if self.connectivity.shape[0] != self.ids.shape[0]:
            raise ValueError(f"ElementBlock {self.type}: {self.ids.shape[0]} ids for "
                             f"{self.connectivity.shape[0]} connectivity rows")
        if self.property is not None:
            _check_name("ElementBlock", "property", self.property)
        _check_dict("ElementBlock", "data", self.data)
        for k, v in self.data.items():
            _check_rows("ElementBlock", f"data[{k!r}]", v, self.ids.shape[0], "elements")
        _check_dict("ElementBlock", "options", self.options)
        for k, v in self.options.items():
            _check_name("ElementBlock", "options", k)
            _check_int("ElementBlock", f"options[{k!r}]", v)


@dataclass(eq=False)
class UnsupportedCard:
    """A card read but not taken, or taken approximately: ``card`` (name), ``location``
    (``file:line``), ``reason`` (what the user needs to know, and what to declare in dyna_jax),
    ``count`` (number of cards of this type skipped, integer >= 1; a reader that groups the
    cards of one type puts the first one in ``location``).
    """

    card: str
    location: str
    reason: str
    count: int = field(default=1, kw_only=True)

    def __post_init__(self):
        _check_name("UnsupportedCard", "card", self.card)
        _check_name("UnsupportedCard", "reason", self.reason)
        self.count = _check_int("UnsupportedCard", "count", self.count, minimum=1)


@dataclass(eq=False)
class DeckData:
    """The mesh read from a finite-element model file, in neutral form (see the module
    conventions).

    ``node_ids`` and ``coords`` are passed by position; the other fields by name.

    Specific fields: ``instances`` (``{name: {"part": str, "node_offset": int,
    "element_offset": int}}``, plus, if the file gives them, ``"translation"``: 3 numbers
    (x, y, z), and ``"rotation"``: 7 numbers (xa, ya, za, xb, yb, zb, angle): axis from a to
    b, angle in degrees (right hand), the data lines of the Abaqus ``*Instance``, which applies
    the translation then the rotation; the reader stores the nodes and elements of the instance
    in ``node_sets`` and ``element_sets`` under the instance name),
    ``frames`` (``{name: {"origin": (x, y, z), "axes": array [3, 3]}}``, rows = axes:
    rectangular coordinate systems only; a cylindrical or spherical coordinate system (CORD2C,
    CORD2S, cylindrical ``*TRANSFORM``...) goes to ``unsupported``),
    ``node_frames`` (``{coordinate system name: ids of the nodes whose DOFs are expressed in
    it}``; the names: ``CORD2R_<CID>`` in Nastran, ``<set>_FRAME`` in Abaqus, ``ROTATED_<k>`` in
    Ansys, one per distinct orientation), ``assemblies`` (``{name: [member names]}``: the product structure the file
    declares, root included (Abaqus ``*Assembly`` and its instances, HyperMesh components,
    Ansys CMGRP groups); a member is an instance, an element set or another assembly, never a
    node set (the reader removes it and reports it); an assembly name differs from those of
    the instances and of the element sets).

    **From a frame read to** ``Setup.frame``: the supports and the loads of these nodes have their
    components along the axes of the frame, which the file gives and dyna_jax does not declare. One
    frame, on the nodes of a set that has it (in a planar model, its first two rows and columns)::

        setup.frame("ramp", axes=deck.frames["RAMP_FRAME"]["axes"])
        setup.displacement("slide", nodes="RAMP", z=0.0, frame="ramp")

    Or all of them in one frame, with one set of axes per node (the global ones elsewhere), when each
    node has its own, such as the rotated nodes of an Ansys cylinder::

        axes = np.tile(np.eye(3), (mesh.n_nodes, 1, 1))              # mesh = Mesh.from_deck(deck)
        for name, ids in deck.node_frames.items():
            axes[np.isin(mesh.node_ids, ids)] = deck.frames[name]["axes"]
        setup.frame("nodal", axes=axes)

    ``surfaces`` (``{name: faces}``, int array [n, 2]: the element id and its face, ``-1`` the positive face
    and ``-2`` the negative one, as in the module conventions): the named surfaces of the file, and the faces
    of its contacts. ``units`` (``length``, ``mass``, ``time``, ``force``, ``temperature``: the units the file
    gives, a missing key unknown; no value converted).

    ``element_sets`` (``{name: element ids}``): the named sets of the file, and the groups by
    element attribute, under names ``<ATTRIBUTE>_<n>``: ``MAT_<n>``, ``REAL_<n>``,
    ``TYPE_<n>``, ``SECNUM_<n>`` (Ansys MAT, REAL, TYPE, SECNUM), ``PID_<n>`` (Nastran PID;
    UNV 2412 property table), ``MAT_<n>`` also for the UNV 2412 material table.
    ``ElementBlock.property`` names one of them.

    ``materials`` (``{name: {"card": str, "constants": {label: value}, "element_sets": [names],
    "location": "file:line"}}``): the constants of the material cards, as data in the convention
    of the file, never declared in the model (the materials are declared with
    ``dyna_jax.model.Setup.material``; copy them from here). ``name``: ``MAT_<n>`` for an Ansys
    material number (the name of its element set) and a Nastran MID, the name of an Abaqus
    ``*MATERIAL``. ``card``: the card that gives it (``"MP"`` or ``"MPDATA"``, ``"MAT1"``,
    ``"MATERIAL"``). ``constants``: an Ansys label and its value (``"EX"``, ``"PRXY"`` or
    ``"NUXY"``, ``"DENS"``, ``"ALPD"``...; constant properties only, a temperature table is
    reported in ``unsupported``), a field of the Nastran MAT1 (``"E"``, ``"G"``, ``"NU"``,
    ``"RHO"``...), an Abaqus material option (``"ELASTIC"``, ``"ELASTIC, TYPE=ENGINEERING
    CONSTANTS"``, ``"DENSITY"``: its keyword line without ``*``, the parameters as written) and the
    tuple of the numbers of its data lines. The meaning of each value is that of the file (the
    Poisson ratio of an Ansys ``NUXY`` is not that of a ``PRXY``: see
    ``dyna_jax.elements.materials.orthotropic_elastic``). ``element_sets``: the sets whose elements
    carry the material, when the file says it (``MAT_<n>`` in Ansys, the ``PID_<n>`` of the Nastran
    properties that name the MID, the ``ELSET`` of the Abaqus sections that name the material;
    empty otherwise). The UNV and meshio readers read no material.

    ``setup`` (None by default; read by ``read_deck(..., setup=True)``): the model setup of the
    file as plain data, which ``dyna_jax.model.Setup.from_deck`` declares (decision
    ``docs/decisions/2026-12-04-deck-setup.md``)::

        {"schema": SETUP_SCHEMA,
         "declarations": [...],   # the model data, active in every step unless a step makes it inactive
         "steps": [{"name", "analysis", "declarations", "inactive", "path", "times", "settings",
                    "source"}, ...],
         "sets": {"node": [...], "element": [...], "surface": [...]}}   # the sets the reader added

    A declaration is a body of ``Setup.to_mapping()["declarations"]`` (``kind``, ``name``, the
    descriptors, ``values``) plus its ``source`` (``file``, ``line``, and ``values``: the place
    ``[line, field]`` of each value as written, a list of places for a field by id or a number
    written on several lines). A value is a number, a list of numbers (a vector) or a field by id
    ``{"ids": [file ids], "values": [...]}``. A step: ``analysis`` among ``"static"``, ``"modal"``,
    ``"transient"``; ``declarations``, its supports and loads as active in it; ``inactive``, the
    model declarations it removes; ``path``, the named values of its increments as its analysis
    takes them, ``times`` their step times; ``settings``, the keywords of its analysis that the
    file gives. A list of nodes, elements or faces written in a card becomes a set added to
    ``node_sets``, ``element_sets`` or ``surfaces``, named as the declaration that takes it and
    listed in ``setup["sets"]``. ``check()`` verifies these sets and the regions of the
    declarations; ``setup`` is left out of the repr (a field by id may hold thousands of numbers).

    ``source`` (free dict; conventional keys): ``"format"`` (``"abaqus-inp"``,
    ``"nastran-bdf"``, ``"ansys-cdb"``, ``"unv"``, ``"gmsh"``, ``"med"``...), ``"path"``
    (file read), ``"files"`` (list of the INCLUDE files read); other keys beyond these. For the formats that
    ``write_deck`` writes (Abaqus, Ansys) ``read_deck`` adds ``"encoding"`` (the text encoding used) and
    ``"sha256"`` (``{file: hex digest}`` of the main file and of the included ones, as read), which ``write_deck``
    compares before copying the file.

    ``check()`` lists the broken references (unknown node, element, set, surface, property
    group, coordinate system or assembly member, assembly that contains itself or has the name
    of an instance, duplicate member, malformed instance placement); construction only raises
    on the form of the fields.
    """

    node_ids: Any
    coords: Any
    elements: list = field(default_factory=list, kw_only=True)
    node_sets: dict = field(default_factory=dict, kw_only=True)
    element_sets: dict = field(default_factory=dict, kw_only=True)
    surfaces: dict = field(default_factory=dict, kw_only=True)
    units: dict = field(default_factory=dict, kw_only=True)
    unsupported: list = field(default_factory=list, kw_only=True)
    source: dict = field(default_factory=dict, kw_only=True)
    instances: dict = field(default_factory=dict, kw_only=True)
    frames: dict = field(default_factory=dict, kw_only=True)
    node_frames: dict = field(default_factory=dict, kw_only=True)
    assemblies: dict = field(default_factory=dict, kw_only=True)
    materials: dict = field(default_factory=dict, kw_only=True)
    setup: dict | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        owner = "DeckData"
        _check_ids(owner, "node_ids", self.node_ids)
        if not isinstance(self.coords, np.ndarray) or self.coords.dtype != np.float64 \
                or tuple(self.coords.shape) != (self.node_ids.shape[0], 3):
            raise ValueError(f"DeckData.coords: expected float64 [{self.node_ids.shape[0]}, 3]")
        if not np.isfinite(self.coords).all():
            raise ValueError("DeckData.coords contains NaN or infinite values")
        if np.unique(self.node_ids).size != self.node_ids.size:
            raise ValueError("DeckData.node_ids: duplicate ids (repeated parts: offset them "
                             "and record the instance in instances)")
        for attr, cls in (("elements", ElementBlock), ("unsupported", UnsupportedCard)):
            setattr(self, attr, list(getattr(self, attr)))
            for x in getattr(self, attr):
                if not isinstance(x, cls):
                    raise TypeError(f"DeckData.{attr}: expected {cls.__name__}, "
                                    f"got {type(x).__name__}")
        for attr in ("node_sets", "element_sets", "surfaces", "units", "source", "instances",
                     "frames", "node_frames", "assemblies", "materials"):
            _check_dict(owner, attr, getattr(self, attr))
        for name, material in self.materials.items():
            _check_material(name, material)
        if self.setup is not None:
            _check_setup(self.setup)
        for name, members in self.assemblies.items():
            _check_name(owner, "assemblies", name)
            self.assemblies[name] = _check_names(owner, f"assemblies[{name!r}]", members)
        for name, ids in self.node_sets.items():
            _check_ids(owner, f"node_sets[{name!r}]", ids)
        for name, ids in self.element_sets.items():
            _check_ids(owner, f"element_sets[{name!r}]", ids)
        for name, faces in self.surfaces.items():
            _check_ids(owner, f"surfaces[{name!r}]", faces, columns=2)
        for name, ids in self.node_frames.items():
            _check_ids(owner, f"node_frames[{name!r}]", ids)
        unknown = set(self.units) - UNIT_KEYS
        if unknown:
            raise ValueError(f"DeckData.units: unknown keys {sorted(unknown)}; "
                             f"allowed {sorted(UNIT_KEYS)}")
        all_ids = np.concatenate([b.ids for b in self.elements]) if self.elements \
            else self.node_ids[:0]
        if np.unique(all_ids).size != all_ids.size:
            raise ValueError("DeckData.elements: duplicate element ids")
        if bool((self.node_ids <= 0).any()) or bool((all_ids <= 0).any()):
            raise ValueError("DeckData: node and element ids must be > 0 "
                             "(-1 is the surface sentinel)")

    @property
    def n_nodes(self) -> int:
        """The number of nodes of the file."""
        return int(self.node_ids.shape[0])

    @property
    def n_elements(self) -> int:
        """The number of elements of the file, over all its element blocks."""
        return sum(int(b.ids.shape[0]) for b in self.elements)

    def check(self) -> list[str]:
        """Broken references, one sentence each (empty list: consistent)."""
        nodes = set(self.node_ids.tolist())
        type_of = {int(i): b.type for b in self.elements for i in b.ids.tolist()}
        problems = []

        def report_missing(what, ids, where):
            known = nodes if what == "nodes" else type_of      # set and dict: O(1)
            missing = sorted({i for i in ids if i not in known})
            if missing:
                problems.append(f"{where}: unknown {what} {missing[:10]}"
                                + (f" (+{len(missing) - 10})" if len(missing) > 10 else ""))

        for b in self.elements:
            report_missing("nodes", b.connectivity.reshape(-1).tolist(), f"block {b.type}/{b.property}")
            if b.property is not None and b.property not in self.element_sets:
                problems.append(f"block {b.type}: property group {b.property!r} missing from "
                                "element_sets (the reader stores the elements of each property "
                                "group there under this name)")
        for name, ids in self.node_sets.items():
            report_missing("nodes", ids.tolist(), f"node set {name!r}")
        for name, ids in self.element_sets.items():
            report_missing("elements", ids.tolist(), f"element set {name!r}")
        for name, faces in self.surfaces.items():
            report_missing("elements", faces[:, 0].tolist(), f"surface {name!r}")
            for e, f in faces.tolist():
                t = type_of.get(e)
                n_faces = len(FACES.get(t, ()))
                surface = t in ("tri3", "tri6", "quad4", "quad8")
                if t is not None and not (0 <= f < n_faces or (surface and f in (-1, -2))):
                    problems.append(f"surface {name!r}: face {f} out of range for element {e} ({t})")
                    break
        for name, ids in self.node_frames.items():
            if name not in self.frames:
                problems.append(f"node_frames: unknown coordinate system {name!r}")
            report_missing("nodes", ids.tolist(), f"coordinate system {name!r}")
        for name, inst in self.instances.items():
            for key, n in (("translation", 3), ("rotation", 7)):
                v = inst.get(key) if isinstance(inst, dict) else None
                if v is not None and (isinstance(v, (str, bytes)) or not hasattr(v, "__len__")
                                      or len(v) != n):
                    problems.append(f"instance {name!r}: expected a {key} of {n} numbers, got {v!r}")
        known = set(self.instances) | set(self.element_sets) | set(self.assemblies)
        for name, members in self.assemblies.items():
            if name in self.instances or name in self.element_sets:
                problems.append(f"assembly {name!r}: has the name of an instance or of an element "
                                "set; a member is referred to by its name, rename the assembly")
            missing = [m for m in members if m not in known]
            if missing:
                problems.append(f"assembly {name!r}: unknown members {missing} (expected an "
                                "instance, an element set or an assembly)")
            duplicates = sorted(m for m, k in Counter(members).items() if k > 1)
            if duplicates:
                problems.append(f"assembly {name!r}: duplicate members {duplicates}")
        for name, material in self.materials.items():
            missing = [m for m in material["element_sets"] if m not in self.element_sets]
            if missing:
                problems.append(f"material {name!r}: unknown element sets {missing}")
        if self.setup is not None:
            problems.extend(self._setup_problems())
        for name in self.assemblies:                   # an assembly does not contain itself
            if name in self.instances or name in self.element_sets:
                continue                               # already reported: name of an instance
            seen, stack = set(), list(self.assemblies[name])
            while stack:
                m = stack.pop()
                if m == name:
                    problems.append(f"assembly {name!r}: it contains itself")
                    break
                if m in self.assemblies and m not in seen:
                    seen.add(m)
                    stack.extend(self.assemblies[m])
        return problems

    def _setup_problems(self) -> list[str]:
        """The broken references of ``setup``: an added set missing from its field, a region that
        names no set of the deck."""
        problems = []
        fields = {"node": ("node_sets", self.node_sets), "element": ("element_sets", self.element_sets),
                  "surface": ("surfaces", self.surfaces)}
        for kind, names in self.setup["sets"].items():
            attr, sets = fields[kind]
            missing = [name for name in names if name not in sets]
            if missing:
                problems.append(f"setup: the {kind} sets {missing} that the reader added are missing "
                                f"from DeckData.{attr}")
        known = set(self.node_sets) | set(self.element_sets) | set(self.surfaces)
        bodies = [("", body) for body in self.setup["declarations"]]
        bodies += [(f"step {step['name']!r}: ", body) for step in self.setup["steps"]
                   for body in step["declarations"]]
        for where, body in bodies:
            regions = [body[key] for key in _REGION_KEYS if key in body]
            regions += [term.get("nodes") for term in body.get("terms", []) if isinstance(term, dict)]
            unknown = sorted({name for region in regions for name in _region_names(region)
                              if name not in known})
            if unknown:
                problems.append(f"setup: {where}{body['kind']} {body['name']!r}: unknown sets {unknown}")
        return problems
