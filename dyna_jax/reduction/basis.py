"""The blocks of a reduction basis and their concatenation (task RB1, decision
``docs/decisions/2026-12-03-reduction-basis.md``)::

    K, M = structure.stiffness(), structure.mass()
    modal = dj.analysis.modal_analysis(K, M, 50, cache="results/modes.npz")          # Phi, the free modes
    static = dj.reduction.static_basis(structure, ["rub", "loads"], cache="results/static.npz")
    basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)     # B^T K B = I
    reduced = dj.reduction.reduce(basis, structure, keep="TOP")                      # the reduced model

**The static basis** (`static_basis`) holds the static responses that a basis of free modes misses: for a contact,
Psi = K^-1 G^T, one column per direction of each of its pairs (G the rows of their relative motion,
`model.contact._relative_rows`: the static modes of the contact of the thesis); for ``"loads"``, Psi_f = K^-1 F, one
column per named value of a force, a pressure, a gravity, an imposed displacement (its load -K_fp L, L its lifting)
and a right-hand side of a linear relation (`model.Structure.load` is linear in these values: F its derivative). With
Psi_f, the static of the reduced model is that of the full one whenever the forces of the contact and the loads are
those of the pairs and of the declarations. One factorization of K on the free dofs (symmetric positive definite: the
symmetric path of `linalg.factorize`, the default backend of the host, PARDISO with Intel MKL) gives every column, by
blocks of `CHUNK` right-hand sides. A body that the force of a support driven by a force holds with the contact
(``Structure.topology.drive_holds``, decision ``2026-12-03-linear-constraints.md``) has K singular: the masters of
those supports are held (K_h, a fixed-interface basis of Craig and Bampton), every column zero there, and their
constraint modes R = [I; -K_h^-1 K_hm] are appended (the motion of each master with the rest free: a rigid motion of
the body, of no stiffness).

**The concatenation** (`concatenate_basis`) puts the blocks side by side, X [n, c], and with ``orthonormal=A`` (K or M)
gives B = X T, B^T A B = I: the Gram matrix X^T A X (`_structure.products`: by blocks of columns, on threads), scaled to
a unit diagonal, its ``eigh``, the directions of eigenvalue below ``tol`` times the largest (`DEPENDENT`) and the
columns of no energy dropped (a complete basis leaves its static modes dependent to the round-off), T = D^-1 V s^-1/2.
The method of the basis of ``analysis.reduced_model``, whose
Gram matrix came from the identities of the free modes and of the static modes: here A is applied, whatever the blocks.
B is formed in place of X, by blocks of rows: the peak of memory is X and the blocks given (the basis of the pin-disc of
case 736 of the pin-disc, 337 074 free dofs by 1379 columns: 3.7 GB each).

**The basis of the homotopy** (`homotopy_basis`, task T02.12, decision ``docs/decisions/2026-12-17-reduced-cea.md``)
is that of ``modal_settings(method="homotopy")`` of `analysis.modal_analysis` (`linalg._homotopy._basis`, the same
code): the real modes of a symmetric nominal problem and the static corrections of their series of the homotopy
perturbation, M0-orthonormal, built once (at a friction of reference) and returned without its columns set aside, for
``linearize(structure, static, basis=system.free_dofs(T))`` at every equilibrium: the CEA reduced on one basis.

Everything here is on the host (NumPy, SciPy), without derivative, but the basis of the homotopy, computed in JAX on
the device of the matrices and returned to the host; the analyses of the reduced model differentiate its live values
(`reduction.reduce`), those of ``linearize(..., basis=)`` its basis and its values.

Messages (loggers ``dyna_jax.reduction.basis``): INFO, the factorization, the columns and their times, the columns
kept and dropped by the concatenation, the vectors of the basis of the homotopy, and with ``cache=`` whether the file
was read (or why not) and written;
WARNING, a file that could not be written (the result is returned all the same); DEBUG, the dropped directions.
"""
from __future__ import annotations

import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.tree_util import register_pytree_node_class

from dyna_jax.linalg import _devices, _homotopy
from dyna_jax.linalg.backends import SingularMatrixError, _factorize, _host_default, _label
from dyna_jax.linalg.eigen import Options, _integer, _is_dense, _options, _size
from dyna_jax.linalg.eigen_complex import _complex_check, _complex_method
from dyna_jax.linalg.sparse import SparseMatrix, _CSCStructure
from dyna_jax.model.structure import Structure
from dyna_jax.reduction import _cache
from dyna_jax.reduction import _structure as _on
from dyna_jax.reduction._structure import CHUNK
import os
from collections.abc import Sequence

_log = logging.getLogger(__name__)

#: Eigenvalue of the Gram matrix in the matrix of ``orthonormal=``, scaled to a unit diagonal (each column of X of
#: unit energy), relative to its largest, under which a direction of X is dropped as dependent on the others (the
#: default of ``tol``): a complete basis (every mode) leaves its static modes dependent to the round-off (eigenvalues
#: near 1e-15), and a direction kept at s carries the errors of eigh over s (about 1e-16 n / s) into B^T A B = I.
DEPENDENT = 1e-12
#: A constraint mode of `static_basis` (a rigid motion of a body) whose energy in the matrix of ``orthonormal=``,
#: relative to the largest diagonal entry of that matrix times its squared norm, is below this has none there: B^T A
#: B = I cannot hold (the stiffness K), `concatenate_basis` refuses it. Measured on the pin-disc of case 736 (the blade
#: held by the force of its ends, 03/12): 1.2e-19 in K, 5.1e-3 in M.
NO_ENERGY = 1e-10
#: Rows of B per product X T (`concatenate_basis`, in place of X: the memory of one block, ROWS x m floats).
ROWS = 4096
#: The source files whose code computes the static basis from K, G and F (its key with ``cache=``, `reduction._cache`):
#: the factorizations and the solves, and this module.
CODE = ("linalg", "reduction/basis.py", "reduction/_cache.py")
#: `linalg._homotopy._basis` compiled whole, once per shape and settings: op by op, each sparse product on the basis
#: gathers x on the entries of K ([nnz, p] in memory: 35 GB on the brake of the paper, more than the GPU holds);
#: compiled, XLA fuses the gather into the sum (measured: the same eigenvalues, 2.8 s against 11 s on 3 240 dofs)
_BASIS = jax.jit(_homotopy._basis, static_argnums=(4, 5))


@register_pytree_node_class
class StaticBasis:
    """The static responses of `static_basis`, on the free dofs of the structure (host).

    Attributes
    ----------
    vectors : [n_free, k] float64 (NumPy), one column per static response, in the order of ``what``: per contact one
        per direction of each pair (``d`` per pair), then one per load value, then the constraint modes
    sources : k strings, where each column comes from: ``"rub[12].z"`` (the contact ``rub``, its pair 12, the direction
        z of its relative motion), ``"press.z"`` (a load value: the key of its named value), ``"ends.z_force: constraint
        mode"`` (the motion of the master of a support driven by a force, the rest free)
    constraint : the columns of the constraint modes (a tuple of int): rigid motions of no stiffness, which
        `concatenate_basis` orthonormalizes by the mass only

    A block of `concatenate_basis` (``concatenate_basis([modal.modes, static], orthonormal=K)``); ``np.asarray(static)``
    gives ``vectors``. A JAX pytree (``vectors`` its leaf, the rest static).
    """

    def __init__(self, vectors, sources: tuple, constraint: tuple = ()):
        self.vectors = vectors
        self.sources = tuple(sources)
        self.constraint = tuple(int(j) for j in constraint)

    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the vectors are the child, the sources and the constraint are static.

        """
        return (self.vectors,), (self.sources, self.constraint)

    @classmethod
    def tree_unflatten(cls, aux: object, children: tuple) -> StaticBasis:
        """Rebuild the basis from its static ``aux`` and its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        aux : object
            The sources and the constraint, as `tree_flatten` gave them.
        children : tuple
            The vectors, as `tree_flatten` gave them.
        """
        return cls(children[0], *aux)

    @property
    def shape(self) -> tuple:
        """The shape of the vectors array."""
        return tuple(self.vectors.shape)

    def __array__(self, dtype=None, copy=None):
        out = np.asarray(self.vectors, dtype=dtype)
        return out.copy() if copy else out

    def __repr__(self) -> str:
        constraint = set(self.constraint)
        contacts, loads = {}, 0
        for j, source in enumerate(self.sources):
            if j in constraint:
                continue
            if "[" in source:
                name = source.split("[", 1)[0]
                contacts[name] = contacts.get(name, 0) + 1
            else:
                loads += 1
        parts = [f"{count} of the contact {name!r}" for name, count in contacts.items()]
        parts += [f"{loads} load values"] if loads else []
        parts += [f"{len(constraint)} constraint modes"] if constraint else []
        shape = self.shape
        size = (f"{shape[-1]} columns on {shape[-2]} free dofs" if len(shape) == 2 else
                f"{len(self.sources)} columns, vectors {list(shape)}")        # a leaf mapped by jax.vmap: not [n, k]
        return f"StaticBasis({size}: {', '.join(parts) or 'none'})"


def static_basis(structure: Structure, what: str | Sequence[str], values: dict | None = None, *,
                 cache: str | os.PathLike | None = None, backend: str | None = None) -> StaticBasis:
    """Compute the static responses of ``structure`` as a `StaticBasis` of columns on its free dofs.

    Parameters
    ----------
    structure : Structure
        A built model that its displacements hold.
    what : str or list of str
        Contact names (``K^-1 G^T``, one column per direction of each pair) and ``"loads"`` (``K^-1 F``, one column per
        load value, a number each). Contacts in declaration order, ``"loads"`` last.
    values : dict, optional
        Named values (partial). Not traced.
    cache : str or Path, optional
        A file read back when it holds these columns, written otherwise.
    backend : str, optional
        Sparse solver of the factorization of K (host only). Default: the default of the host.

    Returns
    -------
    StaticBasis
        A block for `concatenate_basis`. On the host, without derivative.

    Notes
    -----
    See ``docs/guide/reduction.md#static_basis``.

    Examples
    --------
    >>> static = dj.reduction.static_basis(structure, ["rub", "loads"], cache="results/static.npz")
    """
    began = time.perf_counter()
    if not isinstance(structure, Structure):
        raise TypeError(f"static_basis: takes a Structure (setup.build()), got {type(structure).__name__}")
    _on.concrete(values, "static_basis: the static basis is built on the host from concrete values: call it outside "
                 "jax.jit, jax.vmap and jax.grad (the analyses of the reduced model are differentiable in the live "
                 "values)")
    contacts, loaded = _what(structure, what)
    impl = _on.host_backend(backend, "static_basis")
    _on.check_contacts(structure, "static_basis", contacts)
    _on.held(structure, "static_basis")
    params, _ = structure._merged(values, "static_basis")
    dofmap, d = structure.dofmap, structure.dofmap.dofs_per_node
    K = structure.stiffness(params).to_scipy().tocsc()
    G = _on.rows(structure, contacts)
    loads = _on.load_keys(structure, params, "static_basis")[0] if loaded else ()
    F = _on.load_columns(structure, params, loads)
    held = _on.masters(structure)
    sources = [f"{p.contact}[{i}].{axis}" for p in structure.topology.contacts if p.contact in contacts
               for i in range(p.slave.size) for axis in "xyz"[:d]]
    sources += list(loads) + _constraint_sources(structure, held)
    constraint = tuple(range(G.shape[0] + F.shape[1], len(sources)))
    m = dofmap.n_free - held.size                                 # the size of the factorization
    chosen = impl if impl is not None else _host_default(m)
    assembled = time.perf_counter()
    if cache is not None:
        path = _cache.path_of(cache, "static_basis")
        key = _cache.key(_cache.code(CODE), {"the stiffness K": K, "the rows of the pairs G": G, "the loads F": F,
                                             "the masters held": held},
                         {"what": [*contacts, *(["loads"] if loaded else [])], "backend": chosen.name})
        try:
            manifest, arrays = _cache.read(path, "static_basis", key)
            if manifest.get("sources") != sources or arrays["vectors"].shape != (dofmap.n_free, len(sources)):
                raise _cache.Mismatch(f"{path} holds other columns")
        except _cache.Mismatch as why:
            _log.info("static basis: %s: the columns are computed, then written there", why)
        else:
            out = StaticBasis(np.asfortranarray(arrays["vectors"]), sources, constraint)
            _log.info("static basis: read from %s (%.3g MB; computed by %s in %.3g s, %s) in %.3g s: %s", path,
                      path.stat().st_size / 1e6, manifest.get("backend"), manifest.get("seconds", float("nan")),
                      manifest.get("date"), time.perf_counter() - began, out)
            return out

    n, c = dofmap.n_free, len(sources)
    free = np.setdiff1d(np.arange(n), held) if held.size else None
    Kh = K if free is None else K[free][:, free].tocsc()
    times = {"operators": assembled - began}
    began = time.perf_counter()
    try:
        factor = _factorize(chosen, _CSCStructure(m, Kh.indptr, Kh.indices), Kh.data, True)
    except SingularMatrixError as err:
        raise SingularMatrixError(f"static_basis: the stiffness of the structure ({m} free dofs"
                                  f"{', its masters held' if held.size else ''}) is singular: is every body held by "
                                  f"its displacements? ({err})") from None
    times["factorization"] = time.perf_counter() - began
    began = time.perf_counter()
    X = np.zeros((n, c), order="F")
    right = sp.hstack([G.T.tocsc(), sp.csc_matrix(F)], format="csc")          # the right-hand sides [n, rows + loads]
    if held.size:                                                                 # and K_hm of the constraint modes
        right = sp.hstack([right, -K[:, held]], format="csc")
        X[held, right.shape[1] - held.size + np.arange(held.size)] = 1.0
    if free is not None:
        right = right[free]
    touched = np.flatnonzero(np.diff(right.indptr))                              # the columns that are not zero
    for start in range(0, touched.size, CHUNK):
        columns = touched[start:start + CHUNK]
        block = np.asarray(right[:, columns].toarray(), order="F")
        if free is None:
            X[:, columns] = factor.solve(block)
        else:
            X[np.ix_(free, columns)] = factor.solve(block)
    del factor
    times["solves"] = time.perf_counter() - began
    out = StaticBasis(X, sources, constraint)
    times["total"] = sum(times.values())
    if _log.isEnabledFor(logging.INFO):
        _log.info("static basis: %d free dofs%s, factorization (%s) %.3g s, %d solves in %.3g s (by %d), the "
                  "operators in %.3g s: %s", n, f" ({held.size} masters of supports driven by a force held: their "
                  "constraint modes)" if held.size else "", _label(chosen.name, backend), times["factorization"],
                  touched.size, times["solves"], CHUNK, times["operators"], out)
    if cache is not None:
        began = time.perf_counter()
        try:
            size = _cache.write(path, "static_basis", key, {"vectors": X},
                                {"sources": sources, "backend": chosen.name, "seconds": times["total"],
                                 "times": times})
        except OSError as err:
            _log.warning("static basis: the columns could not be written to %s (%s): returned, not kept", path, err)
        else:
            _log.info("static basis: written to %s (%.3g MB) in %.3g s", path, size / 1e6,
                      time.perf_counter() - began)
    return out


def _what(structure: Structure, what) -> tuple:
    """``(contacts, loads)``: the names of the contacts of ``what`` in its order, and whether it holds ``"loads"``."""
    names = [what] if isinstance(what, str) else what
    known = [p.contact for p in structure.topology.contacts]
    if not isinstance(names, (list, tuple)) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError(f"static_basis: what is a list of the names of contacts {known} and 'loads' (the static "
                         f"responses to compute), got {what!r}")
    unknown = [name for name in names if name != "loads" and name not in known]
    if unknown:
        raise ValueError(f"static_basis: {unknown} in what are neither contacts of the structure {known} nor 'loads'")
    if len(set(names)) < len(names):
        raise ValueError(f"static_basis: what names a contact or 'loads' twice: {list(names)}")
    contacts = tuple(name for name in known if name in names)          # in the order of the structure (its rows)
    if [name for name in names if name != "loads"] != list(contacts):
        raise ValueError(f"static_basis: the contacts of what in the order of their declaration, {list(contacts)} "
                         f"(the rows of the pairs), got {list(names)}")
    if "loads" in names[:-1]:
        raise ValueError(f"static_basis: 'loads' comes last in what (the columns follow its order: the contacts, then "
                         f"the loads), got {list(names)}")
    return contacts, "loads" in names


def _constraint_sources(structure: Structure, held: np.ndarray) -> list:
    """The source of each constraint mode (``held``, the free dofs of the masters): the force keys of the supports
    whose masters reach it."""
    dofmap, d = structure.dofmap, structure.dofmap.dofs_per_node
    out = []
    for dof in held:
        keys = [key for key, _, column, master in structure.topology.driven
                if dof in dofmap._reached([d * master + column])]
        out.append(f"{', '.join(keys)}: constraint mode")
    return out


def concatenate_basis(blocks: Sequence, *, orthonormal: object, tol: float = DEPENDENT) -> np.ndarray:
    """Return the basis [n, m] of the columns of ``blocks`` side by side, orthonormalized or not.

    Parameters
    ----------
    blocks : list of array [n, k] or StaticBasis
        On the same dofs: modes (``ModalResult.modes``) and static bases (`static_basis`), in the order of the columns.
    orthonormal : SparseMatrix, array [n, n] or None
        Required. The matrix A of the orthonormalization (``K`` or ``M``, symmetric positive semi-definite): ``B^T A B =
        I``, dependent directions dropped. None: the columns are only put side by side. The constraint modes of a
        `StaticBasis` have no energy in K: take the mass.
    tol : float, default 1e-12
        Eigenvalue of the unit-diagonal Gram matrix, relative to its largest, under which a direction is dropped.

    Returns
    -------
    np.ndarray
        [n, m], m <= the columns given. On the host, without derivative.

    Notes
    -----
    See ``docs/guide/reduction.md#concatenate_basis``.

    Examples
    --------
    >>> basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)
    """
    began = time.perf_counter()
    if not isinstance(blocks, (list, tuple)) or not blocks:
        raise TypeError(f"concatenate_basis: blocks is a list of [n, k] arrays or StaticBasis, got {blocks!r}")
    arrays, constraint, first = [], [], 0
    for index, block in enumerate(blocks):
        vectors = block.vectors if isinstance(block, StaticBasis) else block
        _concrete(vectors)
        array = np.asarray(vectors)
        if array.ndim != 2 or not np.issubdtype(array.dtype, np.floating):
            raise ValueError(f"concatenate_basis: the block {index} is a real [n, k] array (one column per vector), "
                             f"got {array.dtype} {list(array.shape)}")
        if arrays and array.shape[0] != arrays[0].shape[0]:
            raise ValueError(f"concatenate_basis: the blocks are on the same dofs, got {arrays[0].shape[0]} rows for "
                             f"the block 0 and {array.shape[0]} for the block {index}")
        if isinstance(block, StaticBasis):
            constraint += [first + j for j in block.constraint]
        arrays.append(array)
        first += array.shape[1]
    n, widths = arrays[0].shape[0], [a.shape[1] for a in arrays]
    X = np.empty((n, sum(widths)), order="F")
    start = 0
    for array in arrays:
        X[:, start:start + array.shape[1]] = array
        start += array.shape[1]
    del arrays
    if orthonormal is None:
        _log.info("concatenate_basis: %d columns (%s) side by side, not orthonormalized, in %.3g s", X.shape[1],
                  " + ".join(map(str, widths)), time.perf_counter() - began)
        return X
    A = _matrix(orthonormal, n)
    gram = _on.products(A, X)
    if constraint:
        scale = np.abs(A.diagonal()).max(initial=0.0)
        energy = np.diag(gram)[constraint] / np.maximum(scale * np.square(X[:, constraint]).sum(axis=0),
                                                         np.finfo(float).tiny)
        if np.any(energy < NO_ENERGY):
            raise ValueError(f"concatenate_basis: the constraint modes of the static basis (the motion of the masters "
                             "of the supports driven by a force, the rest free: rigid motions) have no energy in the "
                             f"matrix of orthonormal= ({float(energy.min()):.2g} of its scale): B^T A B = I cannot "
                             "hold; orthonormalize by the mass, orthonormal=M (structure.mass()), or give "
                             "orthonormal=None")
    T, idle, dependent = _orthonormal(gram, tol)
    B = _times(X, T)
    _log.info("concatenate_basis: %d columns (%s), orthonormalized in the matrix given: %d directions kept, %d dropped "
              "(%d columns of no energy, %d dependent below tol %g), in %.3g s", X.shape[1],
              " + ".join(map(str, widths)), B.shape[1], idle + dependent, idle, dependent, tol,
              time.perf_counter() - began)
    return B


def _concrete(array) -> None:
    _on.concrete(array, "concatenate_basis: the basis is built on the host from concrete arrays: call it outside "
                 "jax.jit, jax.vmap and jax.grad")


def _matrix(A, n: int):
    """The matrix of ``orthonormal=`` on the host: SciPy CSR (sparse given) or a NumPy array [n, n]."""
    if isinstance(A, SparseMatrix):
        _concrete(A.values)
        A = A.to_scipy()
    if sp.issparse(A):
        A = A.tocsr()
    else:
        _concrete(A)
        A = np.asarray(A)
    if A.shape != (n, n):
        raise ValueError(f"concatenate_basis: orthonormal is a matrix [n, n] on the dofs of the blocks ({n}), K or M, "
                         f"or None; got {list(A.shape)}")
    return A


def _orthonormal(gram: np.ndarray, tol: float) -> tuple:
    """``(T, idle, dependent)``: T [c, m] such that T^T gram T = I, from ``eigh`` of the Gram matrix scaled to a unit
    diagonal, its directions of eigenvalue below ``tol`` times the largest (and the columns of no energy) dropped;
    the counts of those columns and of those directions."""
    scale = np.sqrt(np.clip(np.diag(gram), 0.0, None))
    alive = scale > np.finfo(float).eps * max(scale.max(initial=0.0), np.finfo(float).tiny)
    inverse = np.where(alive, 1.0 / np.where(alive, scale, 1.0), 0.0)
    scaled = gram[np.ix_(alive, alive)] * np.outer(inverse[alive], inverse[alive])
    s, V = np.linalg.eigh(0.5 * (scaled + scaled.T))
    kept = s > tol * max(s.max(initial=0.0), 1.0)
    T = np.zeros((gram.shape[0], int(kept.sum())))
    T[alive] = inverse[alive][:, None] * V[:, kept] / np.sqrt(s[kept])
    idle, dependent = int((~alive).sum()), int((~kept).sum())
    if _log.isEnabledFor(logging.DEBUG):
        _log.debug("concatenate_basis: the scaled Gram matrix, eigenvalues %.3g to %.3g; %d columns of no energy, %d "
                   "directions below %g", s.min(initial=0.0), s.max(initial=0.0), idle, dependent, tol)
    return T, idle, dependent


def _times(X: np.ndarray, T: np.ndarray) -> np.ndarray:
    """X T [n, m] written over the first m columns of X (Fortran order, m <= its columns), by blocks of `ROWS` rows:
    the memory of one block of rows beside X."""
    m = T.shape[1]
    for start in range(0, X.shape[0], ROWS):
        rows = slice(start, start + ROWS)
        X[rows, :m] = X[rows] @ T
    return X[:, :m]


def homotopy_basis(K: SparseMatrix | jax.Array, M: SparseMatrix | jax.Array, n_modes: int, *,
                   C: SparseMatrix | jax.Array | None = None,
                   nominal: tuple[SparseMatrix | jax.Array, SparseMatrix | jax.Array] | None = None, order: int = 3,
                   real_modes: int | None = None, sigma: float | complex | None = None, symmetric: bool = False,
                   cache: str | os.PathLike | None = None) -> np.ndarray:
    """Return the basis of the homotopy method: real modes of a nominal problem and the vectors of their series.

    Parameters
    ----------
    K, M : SparseMatrix or array [n, n]
        Stiffness and mass of the problem (``linearize``: K_T and M_T, not symmetric with friction).
    n_modes : int
        The complex modes of interest: as many real modes perturbed, those nearest the shift.
    C : SparseMatrix or array [n, n], optional
        Damping. Default None: none.
    nominal : (SparseMatrix, SparseMatrix) or (array, array), optional
        The symmetric nominal (K0, M0) on the pattern of K, ``linearize(..., friction=False)``. Default: the symmetric
        parts of K and M.
    order : int, default 3
        Order d of the series; 0: the real modes alone.
    real_modes : int, optional
        Real modes of the nominal, ``n_modes <= real_modes < n``. Default ``min(2 * n_modes, n - 1)``.
    sigma : float or complex, optional
        Shift (rad/s): the real modes perturbed are those nearest ``|Im sigma|``. Default: the lowest.
    symmetric : bool, default False
        True: no vectors of the transposed problem (the left modes), for K, M and C symmetric.
    cache : str or Path, optional
        A file read back when it holds this basis, written otherwise.

    Returns
    -------
    np.ndarray
        [n, p], M0-orthonormal, the dependent columns dropped: ``p <= real_modes + 4 n_modes order`` (2 with
        ``symmetric``). On the host, without derivative.

    Notes
    -----
    The basis of the homotopy built once: ``linearize(structure, static, basis=system.free_dofs(T))`` at every
    equilibrium. Outside ``jit``, ``vmap`` and ``grad``. See ``docs/guide/reduction.md#homotopy_basis``.

    Examples
    --------
    >>> T = dj.reduction.homotopy_basis(system.stiffness, system.mass, 52, C=system.damping,
    ...                                 nominal=(bonded.stiffness, bonded.mass))
    >>> small = dj.analysis.linearize(structure, static, basis=system.free_dofs(T))
    """
    began = time.perf_counter()
    _on.concrete((K, M, C, nominal), "homotopy_basis: the basis is built once, its dependent columns dropped on the "
                 "host (a number of columns that depends on the values): call it outside jax.jit, jax.vmap and "
                 "jax.grad (linearize(..., basis=) projects on it under them)")
    k = _integer("n_modes", n_modes)
    options = _options(Options("homotopy", sigma, homotopy_order=order, real_modes=real_modes), symmetric)
    options = _complex_method(K, M, C, options, bool(symmetric), "mass")
    options = _homotopy._defaults(options, k, _size(K))
    _complex_check(K, M, C, k, options, nominal)
    platform = _devices.platform((K, M))
    path = key = None
    if cache is not None:
        path = _cache.path_of(cache, "homotopy_basis")
        inputs = {"the stiffness K": K, "the mass M": M, "the damping C": C}
        if nominal is not None:
            inputs.update({"the nominal stiffness K0": nominal[0], "the nominal mass M0": nominal[1]})
        key = _cache.key(_cache.code(CODE), inputs, {"n_modes": k, "the settings": options._asdict(),
                                                     "the device": platform})
        try:
            manifest, arrays = _cache.read(path, "homotopy_basis", key)
            if arrays["vectors"].ndim != 2 or arrays["vectors"].shape[0] != _size(K):
                raise _cache.Mismatch(f"{path} holds vectors of another shape")
        except _cache.Mismatch as why:
            _log.info("homotopy basis: %s: the basis is computed, then written there", why)
        else:
            out = np.asarray(arrays["vectors"])
            _log.info("homotopy basis: read from %s (%.3g MB; computed in %.3g s, %s) in %.3g s: %d vectors on %d "
                      "dofs", path, path.stat().st_size / 1e6, manifest.get("seconds", float("nan")),
                      manifest.get("date"), time.perf_counter() - began, out.shape[1], out.shape[0])
            return out
    if C is None:                                                      # no damping: a zero matrix
        C = jnp.zeros_like(jnp.asarray(K)) if _is_dense(K) else K.with_values(jnp.zeros_like(K.values))
    T, aside, checks, shift, _ = _BASIS(*_homotopy._arrays(K, M, C, nominal), k, options)
    _homotopy._check_nominal("homotopy_basis", np.asarray(checks), complex(np.asarray(shift)), options.real_modes)
    aside = np.asarray(aside)
    out = np.asarray(T)[:, ~aside]
    seconds = time.perf_counter() - began
    if _log.isEnabledFor(logging.INFO):
        _log.info("homotopy basis: %d real modes, order %d, %d modes perturbed%s: %d vectors on %d dofs (%d dependent "
                  "dropped), in %.3g s%s", options.real_modes, options.homotopy_order, k,
                  "" if options.symmetric else " and their left modes", out.shape[1], out.shape[0], int(aside.sum()),
                  seconds, _devices.suffix(platform, _devices.resolved("reduction.homotopy_basis", None, platform,
                                                                       entry="homotopy_basis")))
    if cache is not None:
        began = time.perf_counter()
        try:
            size = _cache.write(path, "homotopy_basis", key, {"vectors": out}, {"seconds": seconds})
        except OSError as err:
            _log.warning("homotopy basis: the basis could not be written to %s (%s): returned, not kept", path, err)
        else:
            _log.info("homotopy basis: written to %s (%.3g MB) in %.3g s", path, size / 1e6,
                      time.perf_counter() - began)
    return out
