"""Projection on a basis: u ~ basis @ q.

    modal = dj.analysis.modal_analysis(K, M, 20)
    Kr = reduce(modal.modes, K)          # basis^T K basis, dense [20, 20]  (= diag(eigenvalues))
    Mr = reduce(modal.modes, M)          #                                  (= identity)
    pr = reduce(modal.modes, load)       # basis^T f, [20]
    reduced = reduce(basis, structure)   # the reduced model of a structure (`reduction.ReducedModel`)

The reduced matrices are dense (`analysis.modal_analysis` takes them); the transient of a reduced model is
``analysis.transient_analysis(reduce(basis, structure), ...)``. Physical quantities come back as ``basis @ q`` (or
``basis[dofs] @ q`` for a few dofs). The projection of a matrix or of a load is differentiable in the basis and in
the matrix; the reduced model of a structure is built on the host, its analyses differentiable in its live values
(`reduction.reduced`).
"""
from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.linalg.sparse import SparseMatrix
from dyna_jax.model.matrices import MatrixModel
from dyna_jax.model.structure import Structure
from dyna_jax.reduction.reduced import ReducedModel, _reduced


def reduce(basis: np.ndarray, A: SparseMatrix | jax.Array | Structure, values: dict | None = None, *,
           keep: str | Sequence | None = None) -> np.ndarray | ReducedModel:
    """Project onto a reduction basis: a matrix, a load vector, or a structure (its `ReducedModel`).

    Returns ``basis^T A basis`` [m, m] for a sparse matrix, ``basis^T f`` for a vector.

    Parameters
    ----------
    basis : array [n, m]
        The reduction basis (`concatenate_basis`).
    A : SparseMatrix, array [n] or [n, k], or Structure
        What to project. For a structure the basis is on its free dofs.
    values : dict, optional
        Structure only: named values frozen in the reduced model for K, M and C; the others stay live in its analyses.
    keep : str or list, optional
        Structure only: the nodes whose rows of the basis are kept, beside the contacts, forces and pressures. A region,
        or ``"all"``.

    Returns
    -------
    np.ndarray or ReducedModel
        A `ReducedModel` is what `static_analysis`, `transient_analysis` and `linearize` take in place of the structure.
        On the host, without derivative in the basis.

    Notes
    -----
    See ``docs/guide/reduction.md#reduce``.

    Examples
    --------
    >>> reduced = dj.reduction.reduce(basis, structure, keep="TOP")
    >>> pressed = dj.analysis.static_analysis(reduced, {"rub.friction": 0.5})
    """
    if isinstance(A, Structure):
        A._unspun("reduce", "a reduced model does not hold its Coriolis forces G (a reduced model in a rotating "
                  "frame is not in dyna_jax): analyse the structure itself, or reduce its matrices, reduce(basis, "
                  "structure.stiffness()), reduce(basis, structure.gyroscopic())...")
        return _reduced(basis, A, values, keep)
    if isinstance(A, MatrixModel):
        raise TypeError("reduce: a model.MatrixModel is reduced by its matrices, a new MatrixModel: "
                        "MatrixModel(B^T K B, B^T M B, B^T C B, loads={name: B^T f}), reduce(B, A) of a SparseMatrix "
                        "(model.stiffness(), model.mass(), model.damping()), B.T @ A @ B of a dense one, reduce(B, f) "
                        "of a shape of load")
    if values is not None or keep is not None:
        raise ValueError("reduce: values and keep reduce a structure (reduce(basis, structure, values, keep=...)); a "
                         "matrix or a load takes neither")
    basis = jnp.asarray(basis)
    if isinstance(A, SparseMatrix):
        return basis.T @ (A @ basis)
    return basis.T @ jnp.asarray(A)
