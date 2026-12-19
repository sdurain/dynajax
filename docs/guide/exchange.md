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
