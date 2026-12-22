"""Matrices given, without a mesh: the model of an analysis that is no `Structure` (task TR3, decision
``docs/decisions/2026-12-04-matrix-model.md``)::

    model = dj.model.MatrixModel(K, M, C=None, loads={"shaker": f})       # f [n]: the shape of the load
    path = {"time": t, "shaker.scale": lambda t: jnp.sin(w * t)}         # the load is scale(t) f
    motion = dj.analysis.transient_analysis(model, None, path, {"displacement": u0, "velocity": v0})
    motion.displacement                                                   # [n_t, n]
    preload = dj.analysis.static_analysis(model, {"shaker.scale": 2.0})   # K u = 2 f
    modal = dj.analysis.modal_analysis(model.stiffness(), model.mass(), 10, C=model.damping())

The export of another code, an academic model of masses and springs, the reduced model of another tool: M a + C v + K
u = sum_j s_j f_j on n unknowns, those that the user keeps (the fixed dofs taken out). ``loads`` names the shapes f_j
[n]; the named value ``"<name>.scale"`` (a number, 1 by default) multiplies its shape, in ``values``, on the path of
an analysis per instant, or as a function of time: ``result.path`` then holds [n_t] per load, not [n_t, n].

**The matrices**: square [n, n], real, of one kind: sparse (`linalg.SparseMatrix`, or a matrix of ``scipy.sparse``
converted on the host) or dense (arrays). Sparse ones of different patterns are put on their union at the build
(`linalg.sparse._on_one_pattern`), so that the step matrix c_a M + c_v C + c_u K of generalized-alpha is one sparse
matrix. M is symmetric positive definite (the inverse of the mass makes the start and the solvers of Diffrax); K and C
anything (a gyroscopic C, the K of a follower force): with K not symmetric, u^T K u / 2 is no energy (the strain energy
of `analysis.TransientResult.energy` says so). Checked when the values are concrete (a model built outside ``jax.jit``,
``jax.vmap`` and ``jax.grad``): finite; M symmetric (to `linalg.factorization.SYMMETRY_TOL` of its rows) and definite
(dense: its Cholesky; sparse: its diagonal positive when it is diagonal, else the pivots of SuperLU's symmetric mode,
`linalg.backends._why_not_definite`: one factorization of M at the build); and whether K and C are symmetric too,
which lets the factorizations take the symmetric mode of SuperLU (`linalg.factorization._factorize`, ``definite``:
never on matrices that are not verified, trap ``superlu-symetrique``). Built under a transformation (the values
traced: ``jax.grad`` in the values of K) nothing is checked and the factorizations take partial pivoting. The
analyses verify the symmetry of K, M and C again on concrete values (`MatrixModel._rechecked`: a model whose leaves a
``jax.tree.map`` changed keeps the facts of its build); on traced values (the model an argument of a ``jax.jit`` or
of a ``jax.grad``) they trust its build: change its values within their symmetry, or build it again.

**The names of a structure**: ``values``, ``stiffness()``, ``mass()``, ``damping()`` (None without C), ``load(values=
None)``, so that ``modal_analysis(model.stiffness(), model.mass(), 10, C=model.damping())`` and ``linalg.factorize(
model.stiffness()).solve(model.load())`` take it as they take a structure. A JAX pytree: its matrices and its shapes of
loads are leaves (differentiable: ``jax.grad`` reaches the values of K, M, C and the shapes f_j), the names of the loads
and what the build verified static, compared by value: a model built again on the same `linalg.SparseMatrix` objects
(``model.stiffness().with_values(...)``, ``model.mass()``...) has their pattern and compiles nothing again, while a
matrix of ``scipy.sparse`` is converted at each build, a new pattern that compiles again (convert it once: build one
model, then take its matrices); ``jax.jit``, ``jax.vmap`` and ``jax.eval_shape`` take it, its ``repr`` is short.

What it is not: a mesh (no node, no field [n_nodes, d], no region: ``doe.Select`` and ``view`` refused), a support
(no imposed displacement: the user takes the fixed dofs out), a contact. The analyses that take it:
``static_analysis`` (K u = f) and ``transient_analysis``; ``harmonic_analysis``, ``linearize`` and
``reduction.reduce(basis, model)`` refuse it with the way to do it on its matrices.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.tree_util import register_pytree_node_class

from dyna_jax.linalg.backends import _why_not_definite
from dyna_jax.linalg.factorization import SYMMETRY_TOL, _symmetric
from dyna_jax.linalg.sparse import SparseMatrix, _on_one_pattern
from dyna_jax.model._regions import close_names

#: The suffix of the named value of a load: ``"<name>.scale"`` multiplies its shape f [n].
SCALE = "scale"


class _Facts(NamedTuple):
    """The static part of a `MatrixModel`, compared by value: the names of its loads (the columns of its shapes), and
    what its build verified on concrete values (False when it could not: traced values): ``mass`` M symmetric positive
    definite, ``symmetric`` K, M and C symmetric (the symmetric mode of the factorizations)."""

    names: tuple
    mass: bool
    symmetric: bool


@register_pytree_node_class
class MatrixModel:
    """A model given by its matrices, M a + C v + K u = sum_j s_j f_j, for `static_analysis` and `transient_analysis`.

    Parameters
    ----------
    K, M : SparseMatrix, scipy.sparse matrix or array [n, n]
        Real stiffness and mass, all sparse or all dense. M is symmetric positive definite.
    C : the same kind as K and M, optional
        The damping. Default None: no damping.
    loads : dict, optional
        ``{"<name>": f}``, f [n] the shape of a load. Its named value ``"<name>.scale"`` (1 by default) is the factor of
        the analyses: a number, one per instant of a path, or a function of time. Default None: no load.

    Raises
    ------
    TypeError
        A type that is no matrix, or a mix of sparse and dense.
    ValueError
        Shapes that differ, a complex matrix, values that are not finite, an M that is not symmetric or not definite
        (concrete values), a shape of load that is not [n].

    Examples
    --------
    >>> n, k, m = 20, 1e4, 1.0                              # a chain of masses and springs, both ends fixed
    >>> K = k * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    >>> model = dj.model.MatrixModel(K, m * np.eye(n), loads={"push": np.eye(n)[-1]})
    >>> result = dj.analysis.static_analysis(model, {"push.scale": 10.0})     # result.displacement [n]
    """

    def __init__(self, K, M, C=None, *, loads=None):
        K, M, C = _matrices(K, M, C)
        n = M.shape[-1]
        names, forms = _loads(loads, n)
        self._K, self._M, self._C, self._forms = K, M, C, forms
        self._facts = _Facts(names, *_verified(K, M, C, forms))

    # -- the pytree ---------------------------------------------------------------------------------------------
    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the matrices and the load forms are the children, the facts are static.

        """
        return (self._K, self._M, self._C, self._forms), self._facts

    @classmethod
    def tree_unflatten(cls, facts: object, children: tuple) -> MatrixModel:
        """Rebuild the model from its static ``facts`` and its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        facts : object
            The static part, as `tree_flatten` gave it.
        children : tuple
            The matrices and load forms, as `tree_flatten` gave them.
        """
        model = object.__new__(cls)
        model._K, model._M, model._C, model._forms = children
        model._facts = facts
        return model

    # -- what it is ---------------------------------------------------------------------------------------------
    @property
    def n_dofs(self) -> int:
        """The number n of unknowns."""
        return int(self._M.shape[-1])

    @property
    def sparse(self) -> bool:
        """Whether its matrices are sparse (`linalg.SparseMatrix`, on one pattern), else dense."""
        return isinstance(self._M, SparseMatrix)

    @property
    def names(self) -> tuple:
        """The names of its loads, in their order (the columns of their shapes)."""
        return self._facts.names

    @property
    def values(self) -> dict:
        """Return the named values ``{"<name>.scale": 1.0}``, one per load, which the analyses take when given none.

        """
        return {f"{name}.{SCALE}": jnp.ones(()) for name in self._facts.names}

    def __repr__(self) -> str:
        n = self.n_dofs
        kind = f"sparse, {self._M.nnz} entries" if self.sparse else "dense"
        matrices = "K, M" + (", C" if self._C is not None else "")
        verified = f"{matrices} symmetric" if self._facts.symmetric else \
            ("M symmetric positive definite" if self._facts.mass else "not verified (traced)")
        return f"MatrixModel({n} dofs, {kind}; {verified}; loads {list(self._facts.names)})"

    def _rechecked(self) -> "MatrixModel":
        """This model, its symmetry verified again when its values are concrete (by `analysis.transient_analysis` and
        `analysis.static_analysis`, out of their trace): a transform of its leaves (``jax.tree.map``, ``eqx.tree_at``)
        keeps the facts of its build, and the symmetric mode of the factorizations must never take a matrix that is
        no longer symmetric. M no longer symmetric raises ValueError; K or C no longer symmetric gives the model whose
        facts say so (partial pivoting). Traced values keep the facts of the build. Two products per matrix."""
        matrices = [(name, A) for name, A in (("K", self._K), ("M", self._M), ("C", self._C)) if A is not None]
        if any(isinstance(_values_of(A), jax.core.Tracer) for _, A in matrices):
            return self
        if not bool(jnp.all(_symmetric(self._M, _values_of(self._M)))):
            raise ValueError(f"MatrixModel: M is no longer symmetric (to {SYMMETRY_TOL:g} of its rows): its values "
                             "were changed after its build; a mass is symmetric positive definite")
        symmetric = all(bool(jnp.all(_symmetric(A, _values_of(A)))) for _, A in matrices)
        if symmetric == self._facts.symmetric:
            return self
        return MatrixModel.tree_unflatten(self._facts._replace(symmetric=symmetric),
                                          (self._K, self._M, self._C, self._forms))

    # -- the names of a structure -------------------------------------------------------------------------------
    def stiffness(self) -> SparseMatrix | jax.Array:
        """K [n, n], as given (a `linalg.SparseMatrix` on the pattern of the model, or a dense array).

        Returns
        -------
        SparseMatrix or jax.Array
            K [n, n].
        """
        return self._K

    def mass(self) -> SparseMatrix | jax.Array:
        """M [n, n], as given (on the pattern of the model).

        Returns
        -------
        SparseMatrix or jax.Array
            M [n, n].
        """
        return self._M

    def damping(self) -> SparseMatrix | jax.Array | None:
        """C [n, n] (on the pattern of the model), or None without damping.

        Returns
        -------
        SparseMatrix, jax.Array or None
            C [n, n], None without damping.
        """
        return self._C

    def load(self, values: dict | None = None) -> jax.Array:
        """Return the load ``sum_j s_j f_j`` [n] at the scales ``s_j``.

        Parameters
        ----------
        values : dict, optional
            ``{"<name>.scale": s}`` (partial; the others are 1). Differentiable in the scales and the shapes.

        Returns
        -------
        jax.Array
            The static response is ``linalg.factorize(model.stiffness()).solve(model.load())``.
        """
        return self._load(self._merged(values, "load")[0])

    def _load(self, params):
        """sum_j s_j f_j [n] at the merged values ``params``."""
        if not self._facts.names:
            return jnp.zeros(self._forms.shape[:-1], self._forms.dtype)
        scales = jnp.stack([jnp.asarray(params[f"{name}.{SCALE}"], jnp.float64) for name in self._facts.names])
        return self._forms @ scales

    # -- the values of an analysis ------------------------------------------------------------------------------
    def _merged(self, values, what: str) -> tuple:
        """``(merged, given)``: the scales of the loads (1) with the given ones in place, and the given ones checked
        (numbers, finite when concrete) as float64 arrays; a key unknown fails with the close names."""
        declared = self.values
        if values is None:
            return declared, {}
        if not isinstance(values, Mapping):
            raise TypeError(f"{what}: values is a dict {{'<name>.scale': number}} (model.values lists them), got "
                            f"{type(values).__name__}")
        given = {key: self._value(key, value, what) for key, value in values.items()}
        return {**declared, **given}, given

    def _path(self, path, given, what: str, *, analysis: str = "static") -> dict:
        """The values of a ``path`` (its reserved key taken out by the analysis): each a number per increment or
        instant [n], the same n for every key; a key given in ``given`` refused (give it once). An empty path gives
        {}."""
        if not isinstance(path, Mapping):
            raise TypeError(f"{what}: path is a dict {{'<name>.scale': values per increment}}, got "
                            f"{type(path).__name__}")
        if not path:
            if analysis == "static":
                raise ValueError(f"{what}: the path is empty; give at least one named value with a leading axis of "
                                 "increments, or no path (path=None: one increment)")
            return {}
        steps = {}
        for key, value in path.items():
            if key in given:
                raise ValueError(f"{what}: the value {key!r} is given in values and on the path: give it once (on the "
                                 "path, every increment has its own)")
            steps[key] = self._value(key, value, what, path=True)
        counts = {key: value.shape[0] for key, value in steps.items()}
        if len(set(counts.values())) > 1:
            raise ValueError(f"{what}: the values of the path have different numbers of increments (their leading "
                             f"axis): {counts}")
        return steps

    def _value(self, key, value, what: str, *, path: bool = False):
        """The value ``value`` of ``key`` as a float64 array: a number ([n] with ``path``), finite when concrete."""
        known = [f"{name}.{SCALE}" for name in self._facts.names]
        if key not in known:
            listed = repr(known) if known else "none: the model has no load (MatrixModel(..., loads={name: f}))"
            raise ValueError(f"{what}: {key!r} is no named value of this MatrixModel"
                             f"{close_names(str(key), known, f'its values are {listed}')}")
        if value is None or isinstance(value, (bool, np.bool_, str)) or callable(value):
            raise TypeError(f"{what}: the value {key!r} is {'per increment ' if path else ''}a number, got {value!r}")
        array = jnp.asarray(value, dtype=jnp.float64)
        if array.ndim != (1 if path else 0) or (path and array.shape[0] < 1):
            wanted = "an array [n_increments] (a number at each)" if path else \
                "a number (several cases: jax.vmap over them)"
            raise ValueError(f"{what}: the value {key!r} is {wanted}, got shape {list(array.shape)}")
        if not isinstance(array, jax.core.Tracer) and not np.all(np.isfinite(np.asarray(array))):
            raise ValueError(f"{what}: the value {key!r} is not finite")
        return array


# ---------------------------------------------------------------------------------------------------- the build
def _kind(A, name: str):
    """``"sparse"``, ``"dense"`` or None (``A`` None), TypeError for another type."""
    if A is None:
        return None
    if isinstance(A, SparseMatrix) or sp.issparse(A):
        return "sparse"
    if isinstance(A, (np.ndarray, jax.Array)) or isinstance(A, jax.core.Tracer):
        return "dense"
    raise TypeError(f"MatrixModel: {name} is a linalg.SparseMatrix, a matrix of scipy.sparse or a dense array, got "
                    f"{type(A).__name__}")


def _matrices(K, M, C) -> tuple:
    """K, M, C of one kind, real float64, square of one size; sparse ones on one pattern."""
    if K is None or M is None:
        raise TypeError("MatrixModel: K and M are required (C may be None)")
    kinds = {name: _kind(A, name) for name, A in (("K", K), ("M", M), ("C", C))}
    if len({kind for kind in kinds.values() if kind is not None}) > 1:
        raise TypeError(f"MatrixModel: K, M and C are all sparse (linalg.SparseMatrix or scipy.sparse) or all dense "
                        f"arrays, got {', '.join(f'{name} {kind}' for name, kind in kinds.items() if kind)}")
    if kinds["M"] == "sparse":
        for name, A in (("K", K), ("M", M), ("C", C)):
            if A is not None and (A.shape[0] != A.shape[1] or len(A.shape) != 2):
                raise ValueError(f"MatrixModel: {name} is square [n, n], got shape {list(A.shape)}")
            if isinstance(A, SparseMatrix) and jnp.ndim(A.values) != 1:
                raise ValueError(f"MatrixModel: {name} holds one case, its values [nnz], got shape "
                                 f"{list(jnp.shape(A.values))}: for several, build the model inside jax.vmap")
        sizes = {name: A.shape[0] for name, A in (("K", K), ("M", M), ("C", C)) if A is not None}
        if len(set(sizes.values())) > 1:
            raise ValueError(f"MatrixModel: K, M and C are of one size n, got {sizes}")
        out = _on_one_pattern(K, M, C)
        return tuple(None if A is None else A.with_values(_real(A.values, name))
                     for name, A in zip(("K", "M", "C"), out))
    out = []
    for name, A in (("K", K), ("M", M), ("C", C)):
        if A is None:
            out.append(None)
            continue
        A = jnp.asarray(A)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"MatrixModel: {name} is square [n, n], got shape {list(A.shape)}")
        out.append(_real(A, name))
    sizes = {name: A.shape[0] for name, A in zip(("K", "M", "C"), out) if A is not None}
    if len(set(sizes.values())) > 1:
        raise ValueError(f"MatrixModel: K, M and C are of one size n, got {sizes}")
    return tuple(out)


def _real(values, name: str):
    """``values`` as float64, a complex or non-numeric dtype refused."""
    if not (jnp.issubdtype(values.dtype, jnp.floating) or jnp.issubdtype(values.dtype, jnp.integer)):
        raise ValueError(f"MatrixModel: {name} is real (M a + C v + K u = f in time), got values of {values.dtype}")
    return values.astype(jnp.float64)


def _loads(loads, n: int) -> tuple:
    """``(names, forms [n, k])`` of ``loads`` ``{name: f [n]}``."""
    if loads is None:
        return (), jnp.zeros((n, 0))
    if not isinstance(loads, Mapping):
        raise TypeError(f"MatrixModel: loads is a dict {{name: f}}, f [n] the shape of a load, got "
                        f"{type(loads).__name__}")
    names, forms = [], []
    for name, f in loads.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"MatrixModel: the names of the loads are non-empty strings, got {name!r}")
        f = jnp.asarray(f)
        if f.shape != (n,) or not (jnp.issubdtype(f.dtype, jnp.floating) or jnp.issubdtype(f.dtype, jnp.integer)):
            raise ValueError(f"MatrixModel: the load {name!r} is a real vector [n] = [{n}] (its shape; its named value "
                             f"'{name}.{SCALE}' scales it), got {f.dtype} of shape {list(f.shape)}")
        names.append(name)
        forms.append(f.astype(jnp.float64))
    if not names:
        return (), jnp.zeros((n, 0))
    return tuple(names), jnp.stack(forms, axis=1)


def _values_of(A):
    return None if A is None else (A.values if isinstance(A, SparseMatrix) else A)


def _verified(K, M, C, forms) -> tuple:
    """``(mass, symmetric)`` (`_Facts`): the checks of concrete values (finite; M symmetric and definite, else
    ValueError), and whether M, and K, M, C together, are symmetric; False when a value is traced (not verified)."""
    concrete = {name: _values_of(A) for name, A in (("K", K), ("M", M), ("C", C), ("loads", forms)) if A is not None}
    concrete = {name: v for name, v in concrete.items() if not isinstance(v, jax.core.Tracer)}
    for name, v in concrete.items():
        if not np.all(np.isfinite(np.asarray(v))):
            raise ValueError(f"MatrixModel: {name} has values that are not finite")
    if "M" not in concrete:
        return False, False
    if not bool(_symmetric(M, concrete["M"])):
        raise ValueError(f"MatrixModel: M is not symmetric (to {SYMMETRY_TOL:g} of its rows): a mass is symmetric "
                         "positive definite")
    if isinstance(M, SparseMatrix):
        if not bool(jnp.all(M.diagonal() > 0.0)):
            raise ValueError("MatrixModel: M has a diagonal entry that is not positive: a mass is symmetric positive "
                             "definite (every unknown has a mass)")
        values = np.asarray(concrete["M"])
        if np.any(values[M.pattern.rows != M.pattern.cols] != 0.0):         # not diagonal: its pivots
            reason = _why_not_definite(M.pattern.csc.matrix(values))
            if reason is not None:
                raise ValueError(f"MatrixModel: M is not positive definite (SuperLU's symmetric mode: {reason}): a "
                                 "mass is symmetric positive definite (every unknown has a mass)")
    else:
        try:
            np.linalg.cholesky(np.asarray(M))
        except np.linalg.LinAlgError:
            raise ValueError("MatrixModel: M is not positive definite (its Cholesky fails): a mass is symmetric "
                             "positive definite (every unknown has a mass)") from None
    symmetric = all(name in concrete and bool(_symmetric(A, concrete[name]))
                    for name, A in (("K", K), ("C", C)) if A is not None)
    return True, symmetric
