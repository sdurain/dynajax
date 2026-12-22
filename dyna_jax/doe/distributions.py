"""Probability laws of the parameters of a design: inverse distribution functions in JAX.

A design method draws points in the unit hypercube [0, 1]^d; each law maps its column to physical
values through its inverse distribution function ``ppf(u)``. A plain tuple ``(low, high)`` in a
parameter space means ``Uniform(low, high)``. Laws are pytrees: ``ppf`` is differentiable in the
parameters of the law as well as in ``u``.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtri


class _Law:
    """Common part of the laws: JSON mapping ``{"law": <class name>, <field>: <float>...}``."""

    def to_mapping(self) -> dict:
        """The law as a JSON-ready mapping, e.g. ``{"law": "Normal", "mean": 7850.0, "std": 100.0}``."""
        return {"law": type(self).__name__, **{f.name: float(getattr(self, f.name)) for f in dataclasses.fields(self)}}

    def _check(self, condition, text: str) -> None:
        """Check ``condition()`` on concrete parameters; skipped for tracers and pytree placeholders."""
        try:
            ok = bool(condition())
        except (jax.errors.ConcretizationTypeError, TypeError):
            return
        if not ok:
            raise ValueError(f"{type(self).__name__}: {text}, got {self}")


@dataclass(frozen=True)
class Uniform(_Law):
    """Uniform law on [low, high].

    Parameters
    ----------
    low, high : float
        The bounds, low < high.
    """

    low: float
    high: float

    def __post_init__(self):
        self._check(lambda: self.low < self.high, "low < high expected")

    def ppf(self, u: float | jax.Array) -> jax.Array:
        """Return the value at the quantile ``u``: linear between ``low`` and ``high``.

        Parameters
        ----------
        u : float or array
            Quantile, in [0, 1].

        Returns
        -------
        jax.Array
            The value, of the shape of ``u``, in the unit of the parameter.
        """
        return self.low + (self.high - self.low) * u


@dataclass(frozen=True)
class Normal(_Law):
    """Normal law.

    Parameters
    ----------
    mean : float
        Its mean.
    std : float
        Its standard deviation, > 0.
    """

    mean: float
    std: float

    def __post_init__(self):
        self._check(lambda: self.std > 0, "std > 0 expected")

    def ppf(self, u: float | jax.Array) -> jax.Array:
        """Return the value at the quantile ``u`` of the normal law (inverse of the cumulative distribution).

        Parameters
        ----------
        u : float or array
            Quantile, in (0, 1).

        Returns
        -------
        jax.Array
            The value, of the shape of ``u``, in the unit of the parameter.
        """
        return self.mean + self.std * ndtri(u)


@dataclass(frozen=True)
class LogNormal(_Law):
    """Lognormal law given by the mean and standard deviation of X itself (not of ln X).

    ln X is normal with ``sigma^2 = ln(1 + (std / mean)^2)`` and ``mu = ln(mean) - sigma^2 / 2``.

    Parameters
    ----------
    mean : float
        The mean of X, > 0.
    std : float
        The standard deviation of X, > 0.
    """

    mean: float
    std: float

    def __post_init__(self):
        self._check(lambda: (self.mean > 0) & (self.std > 0), "mean > 0 and std > 0 expected")

    def ppf(self, u: float | jax.Array) -> jax.Array:
        """Return the value at the quantile ``u`` of the lognormal law of ``mean`` and ``std``.

        Parameters
        ----------
        u : float or array
            Quantile, in (0, 1).

        Returns
        -------
        jax.Array
            The value, of the shape of ``u``, in the unit of the parameter.
        """
        s2 = jnp.log1p((self.std / self.mean) ** 2)
        return jnp.exp(jnp.log(self.mean) - 0.5 * s2 + jnp.sqrt(s2) * ndtri(u))


_LAWS = {cls.__name__: cls for cls in (Uniform, Normal, LogNormal)}
for _cls in _LAWS.values():
    jax.tree_util.register_dataclass(_cls, data_fields=[f.name for f in dataclasses.fields(_cls)], meta_fields=[])


def _as_law(name: str, value) -> _Law:
    """A law of the parameter space: a law, or ``(low, high)`` for a uniform law."""
    if isinstance(value, _Law):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return Uniform(float(value[0]), float(value[1]))
    raise TypeError(f"parameter {name!r}: give a law (Uniform, Normal, LogNormal) or bounds (low, high), "
                    f"got {value!r}")


def _law_from_mapping(mapping: dict) -> _Law:
    """Inverse of `to_mapping`."""
    body = dict(mapping)
    law = body.pop("law", None)
    if law not in _LAWS:
        raise ValueError(f"unknown law {law!r}: expected one of {sorted(_LAWS)}")
    return _LAWS[law](**body)
