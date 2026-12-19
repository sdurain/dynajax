"""Matrices on a fixed pattern and reusable factorizations, all differentiable.

Sparse factorizations run on the host through callbacks; dense ones are factorized in JAX.
Use ``factorize(A).solve(b)`` for all linear solves and ``STORE`` to manage factor lifetime.
Modal analysis is exposed only by ``dyna_jax.analysis.modal_analysis``.
"""
from dyna_jax.linalg.backends import (Pardiso, SingularMatrixError, SuperLU, backend_names, get_backend,
                                      register_backend)
from dyna_jax.linalg.dense import DenseFactorization
from dyna_jax.linalg.factor_cache import STORE, FactorizationEvictedError
from dyna_jax.linalg.factorization import Factorization, factorize
from dyna_jax.linalg.sparse import SparseMatrix, SparsePattern

__all__ = ["DenseFactorization", "Factorization", "FactorizationEvictedError", "Pardiso", "STORE",
           "SingularMatrixError", "SparseMatrix", "SparsePattern", "SuperLU", "backend_names", "factorize",
           "get_backend", "register_backend"]
