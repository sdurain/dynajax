# The former text of the short docstrings

The text that the docstrings of these functions had and that their short form no longer carries,
function by function and as it was. The docstring is what the editor shows; this page is what to read when it is not
enough.

## model.Mesh.with_sets

A new mesh with these named sets added (``node_sets``, ``element_sets``, ``facet_sets``: each a dict of
name -> the members; a name already present is replaced), checked as the
sets of the constructor: node indices, cell indices in the global cell order (not boolean
masks), and rows (cell, side) of facets. Build them with `nodes_where`, `cells_where`, `nodes_of`,
``ProductTree.cells`` or `boundary` (``np.stack([skin.cell, skin.side], axis=1)``). This mesh does
not change (frozen); the new one shares its node and cell arrays, read-only by convention like
every array of a mesh.

## linalg.get_backend

Backend by name; ``None`` gives the default of the host (the CPU) for a large matrix: the backend named by the
environment variable ``DYNA_JAX_SOLVER`` when it is set (a backend of the host, else ValueError), else PARDISO
when Intel MKL is installed and loads, else SuperLU (`_host_default`; the library's own factorizations take
SuperLU below `SMALL` rows). On the GPU, `linalg.factorize` with ``backend=None`` takes cuDSS when it is
registered and loads (`_default`), whatever ``DYNA_JAX_SOLVER``.

## model.ProductTree.from_deck

The tree a mesh file describes (``deck``: a `dyna_jax.exchange.DeckData`).

``by``: ``"auto"`` (Abaqus assembly, else instances, else property groups ``PID_n``/``SECNUM_n``,
else one part per element set), ``"instances"``, ``"properties"`` or ``"sets"``. ``root`` names a
root created above everything. ``tree.metadata`` records the mode applied (``"by"``), the element
sets that made no part (``"ignored_sets"``), the elements in no part (``"unassigned_elements"``)
and the link elements not read as joints (``"link_elements"``).

## model.ProductTree.without

A copy of the tree without the node ``path`` and its subtree (the root stays). Part
definitions stay declared even when no instance is left.

The cells a removed node took (``take_from`` of `with_node`) go back to the nodes that gave
them: their zones exclude, instead of its element sets, the sets it had itself given away.

``keep_children``: only the assembly ``path`` goes; its children take its place in its parent,
in their order (the inverse of `with_group`). Their names must be free there.

## integrators.GeneralizedAlpha.init

Diffrax's start of the solver: the solver state (the cache of ``args.prepare`` from scratch, the
coefficients NaN; the size of the first step from ``t0`` to ``t1``; the largest reach, 0), ``y0`` a
`SecondOrderState` (ValueError otherwise), ``args`` the system, ``terms`` unused (`TERM`). A traced
``rho_inf`` out of [0, 1] stops the solve (``eqx.error_if``: the steps would diverge or give NaN, with a
status ``successful``).

## assembly.DofMap.build

Numbering of ``n_nodes`` nodes, with zero displacements imposed on ``fixed``: pairs ``(node_indices,
"xyz")`` (letters among ``"xy"`` when ``dofs_per_node`` is 2), or a tuple of names, ``(nodes, ("x",
"rz"))``, the rotations ``"rx"``, ``"ry"``, ``"rz"`` with ``dofs_per_node`` 6. ``relations`` (private,
`model.Setup.constraint`): ``(C, slaves)``, C [m, n_dofs] the coefficients of the equations C u = v (SciPy
sparse) and ``slaves`` [m] the global dof of the slave of each (distinct, none fixed), eliminated master-slave
(see the module); raises `_SingularRelations` when they do not determine their slaves.

## linalg.SparsePattern.from_coordinates

Pattern of the coordinates ``(rows, cols)`` (duplicates allowed) of a square matrix of order ``n``, plus
their slots.

Returns
-------
pattern : SparsePattern
slots : int array, same length as ``rows``: position of each coordinate in the values array.
    Summing contributions with ``segment_sum(contrib, slots, nnz)`` assembles the matrix.

## model.Structure.contact_pairs

The pairs of the contact ``name`` (``Setup.contact``) among the fields per pair of `ContactState`
[..., n_pairs, ...] (the contacts in their order of declaration): a ``slice`` of the pair axis, static (host).
Its normal force, in N, of a static result and at each instant of a transient one:

    pairs = structure.contact_pairs("rub")
    result.contact.normal[pairs].sum()              # static: a scalar
    history.contact.normal[:, pairs].sum(axis=-1)   # transient (or a load path): [n_t]
    structure.contact_nodes[pairs]                  # the slave node of each of its pairs

The same for a reduced model of the structure (``reduced.structure.contact_pairs(name)``): its pairs are those
of the structure. Raises a ValueError for a name that is not a contact, with the close names.

## model.ProductTree.cells

Indices of the mesh cells of the node ``path``: the element zones of its subtree, in the global cell
order of ``mesh`` (`dyna_jax.model.Mesh`), sorted and unique.

## linalg.register_backend

Make ``backend`` (an object with ``name`` and ``factorize(csc)``, or a backend of the device: see the module)
available by name. A ``"pardiso"`` registered forgets why PARDISO could not be the default (`_mkl_failure`).

## integrators.SecondOrderSystem.prepare

The cache (``solver_state``) of the step ending at t, what a restart recomputes (no gradient), any pytree
of a fixed structure (the scheme carries it through Diffrax's loop), or None (the default).

Called by the scheme at the start of every step, ``u`` and ``history`` those of the start of the step (``t``
its end). ``coefficients`` = (c_a, c_v, c_u) of an implicit step, None in explicit; ``cache`` the previous
one, None for a cache from scratch, of the structure of every later one (``solver.init`` passes the
coefficients NaN: what needs them is a placeholder that the first step computes). A system decides itself
what to compute again, by ``lax.cond`` on ``equinox.internal.unvmap_any`` (one decision for the cases of a
``jax.vmap``): a factorization when the coefficients change (a step of another size), a search when a node
moved by more than its margin.

## integrators.CentralDifference.init

Diffrax's start of the solver: the solver state (the cache of ``args.prepare`` from scratch, coefficients
None; the size of the first step from ``t0`` to ``t1``), ``y0`` a `SecondOrderState` (ValueError otherwise),
``args`` the system, ``terms`` unused (`TERM`).

## exchange.read_scene

Read, from ``path``, a scene written by `write_scene`, with h5py (no VTK).

The coordinates come back in float64 and every field in its dtype (a float field written in float32 holds
its float32 values); with ``precision="float64"``, the scene comes back exactly. A file of another schema is
refused (ValueError, the schema found and `SCHEMA`): hytwin's ``"dyna-scene/1"``, any other schema of dyna_jax
(an earlier or a later one: no former form is read), a
VTKHDF file written elsewhere.

## assembly.DofMap.dimension

The number of translations of a node, 2 or 3: ``dofs_per_node``, but 3 for the 6 dofs of a model with
rotations. What the geometry (contact, the kernels of the solids) reads.

## assembly.Assembler.build

Pattern and scatter map for the cells ``blocks`` (node connectivities, one array per type), numbered
by ``dofmap`` (a `DofMap`). ``components``: one tuple per block of the components that its element matrices
carry, node-major ([n_cells, k n, k n] with k the length of the tuple; None: all the ``dofs_per_node``,
the matrices [n_cells, d n, d n]); a block of solids in a model with rotations carries ``(0, 1, 2)``. A tuple
of tuples gives the components in groups that the matrices of the block couple within themselves only,
``((0, 1, 2), (3,), (4,), (5,))`` for a spring or a point mass (the pattern keeps the entries of the groups).
