# Reduction

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## ReducedModel.rows

The rows of the nodes of ``region`` in the fields of the analyses of this model: these are given at its
kept nodes (``[..., n_kept, d]``, row i at the node ``nodes[i]``), not in the numbering of the mesh; ``nodes[
rows]`` are the nodes of ``region``.

``region``: a region of the structure, by the rule of ``Setup`` (``model._regions``: a part path, an element
set, a node set, a facet set, ``(kind, name)``, a list of them), its nodes sorted (the rows then sorted too);
or node numbers of the mesh (an integer, a list or an array of integers, as ``doe.Select`` takes them), their
rows in their order. A node that the model does not keep (neither the support of a contact, nor a node of a
force or of a pressure, nor one of ``keep=``) is refused (ValueError), with the remedy:
``reduction.reduce(basis, structure, ..., keep=region)``. Host data (int64 [n]), static under ``jax.jit``::

    pad = reduced.rows("CONTACTNODE")              # the pad face among the kept nodes
    result.contact.force[pad, 2].sum()             # the normal force on the pad (static or transient)

`doe.Select` reads a field of the model by region with these rows (``Select("displacement",
nodes="FOUCAULT", structure=reduced)``).

## concatenate_basis

The basis [n, m] of the columns of ``blocks``, side by side (see the module).

* ``blocks``: a list of [n, k] arrays on the same dofs (NumPy or JAX, ``ModalResult.modes``, a column per vector) or
  `StaticBasis` (`static_basis`), in the order of the columns.
* ``orthonormal`` (required): the matrix A of the orthonormalization, ``K`` or ``M`` (`linalg.SparseMatrix`, a
  SciPy sparse matrix, or a dense [n, n] array: symmetric positive semi-definite), or None. With A, the basis is
  B = X T, B^T A B = I, its directions dependent under ``tol`` dropped (an INFO says how many); None only puts
  the columns side by side (B = X: nothing scaled, nothing dropped). The constraint modes of a `StaticBasis`
  (rigid motions) have no energy in K: orthonormalized by K they are refused, take the mass.
* ``tol``: the eigenvalue of the Gram matrix scaled to a unit diagonal, relative to its largest, under which a
  direction is dropped (`DEPENDENT`, 1e-12).

Returns a NumPy array [n, m] (m <= the columns given), the basis of `reduction.reduce`; on the host, without
derivative. Raises for blocks of different rows, a block that is not [n, k] real, ``orthonormal`` not [n, n], the
constraint modes of a `StaticBasis` without energy in ``orthonormal``.

Example::

    basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)
    np.abs(dj.reduction.reduce(basis, K) - np.eye(basis.shape[1])).max()        # about 1e-13

## homotopy_basis

The basis of the method ``"homotopy"`` of `analysis.modal_analysis`,
built once and returned:
the ``real_modes`` lowest real modes of the symmetric nominal problem
(K0, M0) and the real and imaginary parts of the static corrections of the series of its ``n_modes`` modes nearest
the shift, up to the order ``order``, of the problem and of its transposed (the left modes) unless ``symmetric``;
M0-orthonormal, the columns dependent on the others (`linalg._homotopy.DEPENDENT`) dropped. The same code as the
method (`linalg._homotopy._basis`): the method projects (K, M, C) on this basis, its columns set aside decoupled.

* ``K``, ``M``, ``C``: the matrices of the problem, sparse on one pattern or dense; for a sliding contact the
  tangent of ``analysis.linearize`` (K_T, M_T and C_T, not symmetric). C None: no damping.
* ``n_modes``: the complex modes of interest, as many real modes perturbed (the lowest, or those nearest |Im
  sigma|); ``real_modes``: ``n_modes <= real_modes < n``, default ``2 * n_modes`` (the best basis of the paper).
* ``nominal``: (K0, M0) on the pattern of K, symmetric, positive semi-definite: ``linearize(..., friction=False)``
  for a sliding contact; None takes the symmetric parts of K and M (refused, after the computation, where they are
  indefinite: the symmetric part of a tangent with friction).
* ``order``: 3 by default; 0 gives the real modes alone (the classical projection).
* ``sigma``: the shift of the modes (rad/s), real or complex; its |Im| chooses the real modes perturbed.
* ``cache``: a file (its folder made) read back when its key is that of these matrices and settings (their bytes,
  ``nominal``, ``n_modes``, the settings, the device and the sources of the code: `CODE`), written otherwise.

Returns a NumPy array [n, p], p <= real_modes + 4 n_modes order (2 n_modes order with ``symmetric``), on the
host, without derivative: the dependent columns are dropped on the host, a size of the data, so the call is made
outside ``jax.jit``, ``jax.vmap`` and ``jax.grad`` (refused under them), once. Its columns are the unknowns of K:
for a structure with bonded contacts, ``system.free_dofs(T)`` gives the motion of its free dofs, which
``analysis.linearize(structure, static, basis=V)`` projects at every equilibrium. On the device of the matrices
(Lanczos and PARDISO on the CPU, LOBPCG and cuDSS on the GPU; its line ``"reduction.homotopy_basis"`` of
`linalg._devices`). Refused as the method refuses: real_modes out of [n_modes, n), a negative order, a nominal of
another kind, shape or pattern, not symmetric, or with a negative eigenvalue, a shift above the real modes.

**One basis per set of statuses.** At the statuses of the pairs where it was built, the tangent is affine in the
friction and the basis holds the series of every friction:
on the coarse brake of Sadet et al. (`examples/usecase/CEA_homotopique.ipynb`), where no pair changes status, the basis of μ = 0.6 gives every eigenvalue of
Arnoldi to 2.6e-7 from μ = 0 to 0.8. Where pairs open or stick, it does not: on the mesh of the paper 16 of 960
pairs are open at μ = 0.6 and none at 0.3, and the basis of 0.6 misses λ by 1.2e-3 there. Compare
``static.contact.status`` with that of the basis, and build one basis per set of statuses met.

Example::

    reference = dj.analysis.static_analysis(brake, {"rub.friction": 0.6})
    system = dj.analysis.linearize(brake, reference)
    bonded = dj.analysis.linearize(brake, reference, friction=False)
    T = dj.reduction.homotopy_basis(system.stiffness, system.mass, 52, C=system.damping,
                                    nominal=(bonded.stiffness, bonded.mass), cache="results/basis.npz")
    small = dj.analysis.linearize(brake, dj.analysis.static_analysis(brake, {"rub.friction": 0.3}),
                                  basis=system.free_dofs(T))

## reduce

``basis^T A basis`` [m, m] for a sparse matrix A, ``basis^T f`` [m] (or [m, k]) for a vector f [n] ([n, k]),
and the reduced model of a structure (`ReducedModel`) for A a `model.Structure`.

Parameters
----------
basis : [n, m] reduction basis (for instance M-normalised modes; `concatenate_basis`)
A : `SparseMatrix` [n, n], load vector(s) [n] / [n, k], or a `model.Structure` (``Setup.build``: basis on its
    free dofs)
values : a structure only: its named values (optional and partial, the others declared), those of K, M and C
    frozen in the reduced model (`reduction.reduced.FROZEN`), the others live in its analyses
keep : a structure only: the nodes whose rows of the basis are kept, beside the support of the contacts and the
    nodes of the forces, of the pressures and of the supports driven by a force: a region (``Setup``'s rule: a
    node set, a part, numbers...), or ``"all"`` (every node: the fields of the whole structure)

**The reduced model of a structure** (`reduction.reduced`): what `analysis.static_analysis`,
`analysis.transient_analysis` and `analysis.linearize` take in place of the structure, its fields at the kept
nodes (``ReducedModel.nodes``, ``ReducedModel.rows(region)``): K_r, M_r and C_r, the rows of the pairs G B, the
loads B^T F, the couplings and the blocks of the liftings of the imposed displacements, the projections of the
initial velocities, the rows of B at the kept nodes. On the host, without derivative in the basis. K_r is the
identity when the basis is orthonormal in K (within `reduction.reduced.IDENTITY`), dense otherwise. Raises for a
basis that is not [n_free, m], a contact that is not rows of the displacements or of method ``"lagrange"``, a
structure that its displacements do not hold (but by a support driven by a force with the contact), a material
without density, and ``values`` or ``keep`` given with a matrix or a load.

Example::

    basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)
    reduced = dj.reduction.reduce(basis, structure, keep="TOP")
    pressed = dj.analysis.static_analysis(reduced, {"rub.friction": 0.5})     # a live value

## static_basis

The static responses of ``structure`` (``Setup.build``) at the named values ``values`` (optional and partial,
the others declared): a `StaticBasis` of columns on its free dofs, a block of `concatenate_basis` (see the
module).

* ``what``: a list of the names of contacts (``Setup.contact``: K^-1 G^T, one column per direction of each of its
  pairs) and of ``"loads"`` (K^-1 F, one column per load value: forces, pressures, gravities, imposed displacements,
  right-hand sides of the linear relations), or one of them; the columns in that order (the contacts in the order of
  their declaration, ``"loads"`` last: another order refused). A load value is a number (one response each: a field
  refused). The constraint modes of the supports driven by a force that hold a body with the contact come last,
  whatever ``what``.
* ``cache``: the path of a file (str or `pathlib.Path`, ``"results/static.npz"``; its folder is made), or None (the
  default: nothing read nor written). When the file holds the columns of this structure (its key the same: the bytes
  of K, G and F, the masters held, ``what``, the solver that factorizes (``backend``, or the default of the host
  that None takes), and the sources of the code that computes them, `CODE`; `reduction._cache`), they are read back,
  nothing factorized; otherwise they are computed and the file written over (into a temporary file renamed: never
  half a file), after an INFO that says why. A file that cannot be written leaves a WARNING.
* ``backend``: the sparse direct solver of the factorization of K (`linalg.backend_names`, a backend of the host:
  one of the GPU, ``"cudss"``, refused), or None: the default of the host for the size (``DYNA_JAX_SOLVER`` if
  set, else PARDISO when Intel MKL is installed, SuperLU in its symmetric mode without it).

On the host, without derivative. Raises for values under a trace of JAX, a backend of the GPU, a structure that
its displacements do not hold (and no force of a support driven by a force with the contact), a contact named
that is not rows of the displacements (large sliding, quadratic facets) or of method ``"lagrange"``, an unknown
name in ``what``, a load value that is not a number, and a ``cache`` that is a folder.

Example::

    static = dj.reduction.static_basis(structure, ["rub", "loads"], cache="results/static.npz")
    static.sources[:3]                                  # ('rub[0].x', 'rub[0].y', 'rub[0].z')
