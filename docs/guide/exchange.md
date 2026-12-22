# Reading and writing files

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## read_deck

Read the mesh of a finite-element model file and its named groups, and with ``setup=True`` its model setup.

Parameters
----------
path : str or Path
format : str, optional
    ``"nastran"``, ``"abaqus"``, ``"ansys"``, ``"unv"`` or ``"meshio"``; by default chosen from
    the file extension (see the module table, or ``EXTENSIONS``).
units : str or dict, optional
    Units of the file when it does not state them: a length unit (``"mm"``) or a dict with
    keys among ``length, mass, time, force, temperature``. Values are never converted; a unit
    that contradicts the file raises.
element_map : dict, optional
    Element type of the file (``"CQUAD4"``, ``"C3D10"``, ``"SOLID187"``, ``"tetra"``...) ->
    neutral type of ``ELEMENT_TYPES``, for a type the reader does not know.
skip_elements : iterable of str, optional
    Element types of the file to drop (reported in ``DeckData.unsupported``).
encoding : str, optional
    Text encoding of a Nastran, Abaqus or Ansys file (default ``"latin-1"``).
setup : bool, optional
    False (the default): the mesh and its named groups only, ``DeckData.setup`` None. True: the
    model setup too (materials, sections, supports, loads, contacts, relations, steps and their
    paths), as plain data in ``DeckData.setup`` that ``dyna_jax.model.Setup.from_deck``
    declares; the cards it translates leave ``unsupported``, the others stay there with what
    dyna_jax does of them, and the node, element or face lists written in its cards become sets
    added to the deck (``DeckData.setup["sets"]``). Read by the Abaqus reader;
    another format raises a
    ``ValueError`` (declare its setup with ``dyna_jax.model.Setup``).

Returns
-------
DeckData
    File ids, element blocks in the node order of VTK, node and element sets, surfaces,
    instances, units, and ``unsupported``: every card read but not taken, with the reason.

Example::

    deck = read_deck("model.inp", units="mm", setup=True)
    setup = dyna_jax.model.Setup.from_deck(deck, step=0)

## write_deck

Write a deck read by `read_deck` again, with new node coordinates and new values of its setup.

The file the deck was read from is copied and **only the patched fields are rewritten**: every other byte
(comments, line ends, encoding, the fields whose number does not change) is kept, so the written deck is read
again, up to the patch, by dyna_jax and by the code the file comes from. The included files referenced by a
relative path are written beside ``path`` (patched or copied as they are). Formats: Abaqus ``.inp`` (nodes and
values) and ANSYS ``.cdb`` (nodes; the ANSYS reader does not read the setup yet, so no value). Nothing is
converted: the numbers are in the units of the file.

Parameters
----------
deck : DeckData
    Rendered by ``read_deck`` (``setup=True`` for ``values``). The file it was read from must exist and be
    unchanged (SHA-256 of ``deck.source["sha256"]``), else ``ValueError``.
path : str or Path
    The file written: the extension of the format of the deck, and not the original file.
nodes : array [n_nodes, 3] or [n_nodes, 2], optional
    The coordinates in the order of ``deck.node_ids`` (that of ``Mesh.from_deck``: ``np.asarray(
    structure.mesh.nodes)`` after ``Structure.with_nodes``), in the units of the file; a plane model (two
    columns) keeps its z. A node of an Abaqus instance is written in the frame of its part by the inverse of
    the placement of the instance; a part instanced several times takes one shape: the instances that ask
    for different ones are refused. A coordinate equal to the one read is not rewritten.
values : dict, optional
    ``{"<declaration>.<keyword>": number}`` of the declarations of ``deck.setup`` whose value is written in one
    field of a card (E, nu, rho, the orthotropic constants...); a number read in several
    places takes a list. A value computed by the reader, a field by node or by cell, a deck without
    ``setup`` are refused, saying why.

Returns
-------
Path
    ``path``. The INFO message of the logger ``dyna_jax.exchange`` gives the files, the number of nodes and
    of values rewritten.

Raises
------
ValueError
    The file changed since its reading, the output is the original or has another extension, a key without
    place, an Abaqus part with two shapes, a number that does not fit its columns.
TypeError
    A traced value (``write_deck`` writes numbers, outside ``jax.jit``).

The text is patched on the host, with NumPy only: nothing runs on the GPU.

Example::

    deck = read_deck("brake.inp", units="mm", setup=True)
    write_deck(deck, "brake_updated.inp", values={"S355M.E": 1.9e5}, nodes=moved)

## write_scene

Write ``scene`` to one VTKHDF file, which ParaView 5.12 or newer opens and `read_scene` reads back.

Parameters
----------
scene : Scene
path : str or Path; ``.vtkhdf`` is the extension ParaView knows
precision : ``"float32"`` (the default, enough to look at: about half the file) or ``"float64"`` (the values
    to the bit) for the coordinates and the float fields; integer and bool fields keep their values
compression : None (the default), ``"gzip"`` (level 4) or a gzip level 0-9: the HDF5 datasets compressed, as
    h5py's ``compression=``; ParaView reads them
overwrite : an existing file is replaced only when True (FileExistsError otherwise)

Returns
-------
Path of the file, written whole or not at all (a temporary file in the same folder, renamed at the end).

The ranges and the maximum norms of each field (overall, per component, per step) go into the JSON document
of ``/dyna_jax``; the module docstring describes the file.

## DeckData

The mesh read from a finite-element model file, in neutral form (see the module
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
file as plain data, which ``dyna_jax.model.Setup.from_deck`` declares::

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
