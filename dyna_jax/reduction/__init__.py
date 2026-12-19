"""Model reduction: the blocks of a basis, their concatenation, and the projection on it (decision
``docs/decisions/2026-12-03-reduction-basis.md``)::

    K, M = structure.stiffness(), structure.mass()
    modal = dj.analysis.modal_analysis(K, M, 50)                          # Phi, the free modes
    static = dj.reduction.static_basis(structure, ["rub", "loads"])       # K^-1 G^T of the pairs, K^-1 F of the loads
    basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)
    reduced = dj.reduction.reduce(basis, structure, keep="TOP")           # the reduced model of the analyses
    Kr = dj.reduction.reduce(basis, K)                                    # a matrix alone

* ``static_basis(structure, what, values=None, *, cache=None, backend=None)`` -> ``StaticBasis``: the static modes of
  the contacts named and of the loads, on the free dofs (one factorization of K, on the host);
* ``concatenate_basis(blocks, *, orthonormal, tol=DEPENDENT)`` -> [n, m]: the blocks side by side, orthonormalized in
  K or M (B^T A B = I, the dependent directions dropped) or not (``orthonormal=None``);
* ``homotopy_basis(K, M, n_modes, *, C=None, nominal=None, order=3, real_modes=None, sigma=None, symmetric=False,
  cache=None)`` -> [n, p]: the basis of the method ``"homotopy"`` of the complex modes (real modes of a nominal and
  the vectors of their series), built once, for ``analysis.linearize(..., basis=)`` (task T02.12);
* ``reduce(basis, A, values=None, *, keep=None)``: basis^T A basis for a sparse matrix, basis^T f for a load, and
  for a `model.Structure` its ``ReducedModel``, which ``analysis.static_analysis``, ``transient_analysis`` and
  ``linearize`` take in place of the structure (its live values: loads, imposed displacements, friction, gap,
  penalty, drive, rigid bodies; those of K, M and C frozen).

The free modes are those of ``analysis.modal_analysis(K, M, n, cache=)``.
"""
from dyna_jax.reduction.basis import DEPENDENT, StaticBasis, concatenate_basis, homotopy_basis, static_basis
from dyna_jax.reduction.projection import reduce
from dyna_jax.reduction.reduced import ReducedModel

__all__ = ["DEPENDENT", "ReducedModel", "StaticBasis", "concatenate_basis", "homotopy_basis", "reduce",
           "static_basis"]
