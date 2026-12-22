"""Latin hypercube sampling, drawn in JAX, and the `Design` it gives.

Each of the d parameters is cut into n strata of equal probability; every stratum holds exactly one
point. Points are drawn in the unit hypercube, ``(permutation + jitter) / n`` column by column, then
mapped to physical values by the law of each parameter. With ``candidates > 1``, that many designs
are drawn at once (``vmap`` over keys) and the one whose smallest distance between two points is the
largest (maximin criterion, in the unit hypercube) is kept.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.doe.distributions import _as_law, _law_from_mapping

#: Memory budget of one batch of maximin scores (n x n distances per candidate).
_SCORE_BYTES = 2**28
#: Above this many points the maximin distance of a single design is not computed (n^2 memory).
_SCORE_MAX_POINTS = 4096


@dataclass(frozen=True, eq=False)
class Design:
    """The points of a design of experiments.

    Attributes
    ----------
    unit : float array [n, d] or None
        Points in the unit hypercube, columns in the order of ``names`` (None for a given design).
    samples : dict[str, float array [n]]
        Physical values of each parameter: ``law.ppf(unit[:, j])``.
    space : dict[str, law]
        The law of each parameter (empty for a design given as plain arrays).
    method : str
        ``"lhs"``, or ``"given"`` for points passed as plain arrays to `dyna_jax.doe.run`.
    settings : dict
        What reproduces the draw: ``key``, ``candidates``, ``min_distance`` (maximin criterion of the
        kept design in the unit hypercube, None when not computed).
    """

    unit: np.ndarray | None
    samples: dict
    space: dict = field(default_factory=dict)
    method: str = "given"
    settings: dict = field(default_factory=dict)

    @property
    def names(self) -> tuple:
        """The names of the parameters, in the order of the columns of ``unit``."""
        return tuple(self.samples)

    def __len__(self) -> int:
        return len(next(iter(self.samples.values())))

    def __repr__(self) -> str:
        laws = ", ".join(f"{n}={type(self.space[n]).__name__}" if n in self.space else n for n in self.names)
        return f"Design({self.method}, {len(self)} points: {laws})"

    def fingerprint(self) -> str:
        """SHA-256 of the parameter names and values: two designs with the same points share it.

        Returns
        -------
        str
            64 hexadecimal digits.
        """
        digest = hashlib.sha256()
        for name in self.names:
            digest.update(name.encode() + b"\0")
            digest.update(np.ascontiguousarray(self.samples[name], dtype=np.float64).tobytes())
        return digest.hexdigest()

    def to_mapping(self, arrays: bool = True) -> dict:
        """Return the design as a JSON-ready mapping.

        Parameters
        ----------
        arrays : bool, default True
            False leaves out ``unit`` and ``samples`` (stored apart).

        Returns
        -------
        dict
            ``method``, ``names``, ``space``, ``settings``, ``n_samples`` and, with ``arrays``, ``unit`` and ``samples``
            as lists.
        """
        out = {"method": self.method, "names": list(self.names),
               "space": {name: law.to_mapping() for name, law in self.space.items()},
               "settings": dict(self.settings), "n_samples": len(self)}
        if arrays:
            out["unit"] = None if self.unit is None else np.asarray(self.unit).tolist()
            out["samples"] = {name: np.asarray(v).tolist() for name, v in self.samples.items()}
        return out

    @classmethod
    def from_mapping(cls, mapping: dict) -> "Design":
        """Rebuild a design from the mapping of `to_mapping` (with its arrays).

        Parameters
        ----------
        mapping : dict
            The mapping, with its arrays.

        Returns
        -------
        Design
            The same points: its `fingerprint` is that of the design written.
        """
        unit = mapping.get("unit")
        return cls(None if unit is None else np.asarray(unit, dtype=np.float64),
                   {name: np.asarray(mapping["samples"][name], dtype=np.float64) for name in mapping["names"]},
                   {name: _law_from_mapping(law) for name, law in mapping.get("space", {}).items()},
                   mapping.get("method", "given"), dict(mapping.get("settings", {})))


def lhs(space: dict, n_samples: int, key: int | jax.Array = 0, candidates: int = 1) -> Design:
    """Draw a Latin hypercube design of ``n_samples`` points over ``space``.

    Parameters
    ----------
    space : dict
        One entry per parameter, in the order of the design columns: a `Uniform`, `Normal` or `LogNormal` law, or bounds
        ``(low, high)`` of a uniform law.
    n_samples : int
        Number of points, and of strata per parameter.
    key : int or jax.random key, default 0
        Seed of the draw: the same key gives the same design.
    candidates : int, default 1
        Number of hypercubes drawn together; the maximin one is kept.

    Returns
    -------
    Design
        ``unit`` [n_samples, n_params] in (0, 1) and ``samples`` in physical values.

    Notes
    -----
    See ``docs/guide/doe.md#lhs``.

    Examples
    --------
    >>> design = dj.doe.lhs({"steel.E": (190e9, 210e9), "pad.mu": dj.doe.Normal(0.4, 0.05)}, 64)
    """
    if not isinstance(space, dict) or not space:
        raise TypeError("space: a non-empty dict {name: law or (low, high)} expected")
    laws = {str(name): _as_law(name, value) for name, value in space.items()}
    n, d, candidates = int(n_samples), len(laws), int(candidates)
    if n < 1 or candidates < 1:
        raise ValueError(f"n_samples and candidates must be >= 1, got {n_samples} and {candidates}")
    key_in = key
    key = jax.random.key(key) if isinstance(key, (int, np.integer)) else key

    if candidates == 1:
        unit = _unit_lhs(key, n, d)
        score = _min_distance(unit) if n <= _SCORE_MAX_POINTS else None
    else:
        keys = jax.random.split(key, candidates)
        batch = max(1, min(candidates, _SCORE_BYTES // (8 * n * n)))
        scores = jax.lax.map(lambda k: _min_distance(_unit_lhs(k, n, d)), keys, batch_size=batch)
        best = int(jnp.argmax(scores))
        unit, score = _unit_lhs(keys[best], n, d), scores[best]

    unit = np.asarray(unit)
    samples = {name: np.asarray(law.ppf(jnp.asarray(unit[:, j]))) for j, (name, law) in enumerate(laws.items())}
    settings = {"key": _key_record(key_in), "candidates": candidates,
                "min_distance": None if score is None else float(score)}
    return Design(unit, samples, laws, "lhs", settings)


@partial(jax.jit, static_argnums=(1, 2))
def _unit_lhs(key, n: int, d: int):
    """One Latin hypercube in the open unit hypercube, [n, d]."""
    k_perm, k_jitter = jax.random.split(key)
    perms = jax.vmap(lambda k: jax.random.permutation(k, n))(jax.random.split(k_perm, d))   # [d, n]
    jitter = jax.random.uniform(k_jitter, (n, d), dtype=jnp.float64)
    unit = (perms.T + jitter) / n
    # Open interval: ppf stays finite (rounding can reach 1 at the top of the last stratum).
    return jnp.clip(unit, jnp.finfo(jnp.float64).tiny, 1.0 - jnp.finfo(jnp.float64).epsneg)


@jax.jit
def _min_distance(unit):
    """Smallest Euclidean distance between two points of ``unit`` [n, d] (inf for one point)."""
    sq = jnp.sum(unit**2, axis=1)
    d2 = jnp.maximum(sq[:, None] + sq[None, :] - 2.0 * unit @ unit.T, 0.0)
    d2 = jnp.where(jnp.eye(unit.shape[0], dtype=bool), jnp.inf, d2)
    return jnp.sqrt(jnp.min(d2))


def _key_record(key):
    """The key as JSON: the integer seed, or the raw key data."""
    if isinstance(key, (int, np.integer)):
        return int(key)
    data = jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key
    return np.asarray(data).tolist()
