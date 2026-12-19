"""The start of a static analysis (private; task T02.6, decision ``docs/decisions/2026-12-14-static-from-a-state.md``):
``static_analysis(structure, values, path, start)``, ``start`` a `StaticResult` (its last increment) or the
`TransientState` of an instant in place of the rest.

A start is what an increment leaves to the next one, the carry of `analysis.static._increment`:

* **its displacements**, where the Newton of the first increment begins, without gradient: an equilibrium does not
  depend on them, but where it is not unique (a friction that sticks: the history);
* **the history**, what the equilibrium depends on, with its gradient: the state of the contacts (the slips of the
  friction, the contact points of large sliding and the candidate facets searched there, the orientation at which the
  pairs stuck to a rigid that turns; the multipliers, a start too);
* **the unit of the displacements**, the largest one so far: that of the start, of every increment of its path (the
  unit of a path does not shrink, `analysis.static`, "Scales"; the residual keeps its own test, so that a start far from
  the equilibrium does not loosen it).

The first increment goes from there to the first values of the analysis, as an increment of a path to the next. The
velocities, the accelerations and the forces of a `TransientState` are not read, nor ``"contact_time"`` (a static
analysis has no time).

This module imports `analysis.static` and `analysis.transient` (the checks of a start, `transient._start`, and the state
of the contacts as floats, `_transient_system._hooked`, are theirs): `static_analysis` imports it when it has a start,
as it does its other branches (`_reduced`, `_matrices`), so that nothing moves and no import is circular.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from dyna_jax.analysis._transient_system import _floats, _hooked, _matched, _searched
from dyna_jax.analysis.static import StaticResult, _last_values
from dyna_jax.analysis.transient import TransientResult, TransientState, _reduced_start, _start
from dyna_jax.model import contact as _contact
from dyna_jax.model._values import take
from dyna_jax.model.structure import Structure

_log = logging.getLogger("dyna_jax.analysis.static")
_ENTRY = "static_analysis"

#: A value of a start that differs from the declared one by less than this, relative to the larger: the round-off of a
#: path interpolated in time (`_reverted`).
_SAME = 1e-9
_NOT_FINITE = ("static_analysis: the start is not finite (NaN): its analysis failed there (read its ok and its "
               "message), or its instant was not reached (transient_settings(throw=False)): start from an equilibrium, "
               "or from an instant before the failure")


def _read(start) -> None:
    """Refuses a start that is not a `StaticResult` nor a `TransientState` (what to give instead)."""
    if isinstance(start, (StaticResult, TransientState)):
        return
    what = f"{_ENTRY}: start is None, a StaticResult or the TransientState of an instant"
    if isinstance(start, Mapping):
        raise ValueError(f"{what}: a start given as data has no history of the contact, and without one the "
                         "equilibrium does not depend on the displacement it starts from")
    if isinstance(start, TransientResult):
        raise TypeError(f"{what}, got a TransientResult: give one instant of its state, jax.tree.map(lambda a: a[-1], "
                        "result.state) (with observe, result.state itself)")
    raise TypeError(f"{what}, got {type(start).__name__}")


def _finite(trees):
    """``trees`` (the arrays read of a start), as JAX arrays (a result read from a pickle holds NumPy's): ValueError
    where a concrete one is not finite; a traced one raises when it runs."""
    trees = jax.tree.map(jnp.asarray, trees)
    floats = [a for a in jax.tree.leaves(trees) if jnp.issubdtype(a.dtype, jnp.inexact)]
    if any(isinstance(a, jax.core.Tracer) for a in floats):
        return eqx.error_if(trees, ~jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in floats])), _NOT_FINITE)
    if not all(np.all(np.isfinite(np.asarray(a))) for a in floats):
        raise ValueError(_NOT_FINITE)
    return trees


def _last(start: StaticResult, tree):
    """``tree``, a field of ``start``, at its last increment: of a path, the last entry of every array."""
    return jax.tree.map(lambda a: a[-1], tree) if jnp.ndim(start.iterations) else tree


def _history(structure: Structure, start, hook) -> tuple:
    """``(the state of the contacts, whether it is in floats)`` of a start whose fields are checked, None for the state
    that the structure has not; refused where the start and the structure do not have the same."""
    held = isinstance(start, TransientState)
    kind = "TransientState" if held else "StaticResult"
    contact = start.history.get("contact") if held else _last(start, start.state)
    if hook is None:
        if contact is not None or (held and "contact" in start.history):
            raise ValueError(f"{_ENTRY}: the {kind} start has the state of a contact, and this structure has none: it "
                             "is that of another structure")
        return None, False
    names = None if held or start.contact is None else start.contact.contacts
    if names is not None and names != _contact._Contacts.of(structure):
        raise ValueError(f"{_ENTRY}: the StaticResult start is not one of this structure: its contacts are {names}, "
                         f"those of the structure {_contact._Contacts.of(structure)}")
    def rest_state(values):
        state = hook.rest(structure, values)
        return _floats(structure, state) if held else state

    _matched(contact, jax.eval_shape(rest_state, structure.values), f"{_ENTRY}: the contact state of the {kind} start")
    return contact, held


@partial(jax.jit, static_argnames=("held",))
def _carry(structure: Structure, u, contact, largest, *, held: bool) -> tuple:
    """The carry of `static._increment` from the displacements ``u`` [n_nodes, d] of a start, the state of its
    contacts (``held``: the floats of a `TransientState`, whose candidate facets are searched at u) and its
    ``largest`` displacement."""
    free = structure.dofmap.restrict(u)
    if held:
        contact = _hooked(structure, contact, _searched(structure, u))
    return jax.lax.stop_gradient(free), contact, jax.lax.stop_gradient(largest)


def _carried(structure: Structure, start, hook) -> tuple:
    """``(the carry of the first increment from ``start``, its name in the INFO message)``: the start checked, its
    last increment when it is a path; ``hook`` that of the contacts of the structure (None without)."""
    _read(start)
    form, payload = _start(structure, start, _ENTRY)
    contact, held = _history(structure, start, hook)
    u = payload[0] if form == "static" else payload.displacement
    reached = start.displacement if form == "static" else u                    # of every increment of a path
    u, reached, contact = _finite((u, jnp.asarray(reached, jnp.float64), contact))
    carry = _carry(structure, u, contact, jnp.max(jnp.abs(reached)), held=held)
    return carry, f", from {'a static equilibrium' if form == 'static' else 'a state of a transient analysis'}"


def _reduced_carried(reduced, start) -> tuple:
    """`_carried` for a `reduction.ReducedModel`: ``((the coordinates [m], the state of the contacts), the name)``, the
    carry of `analysis._reduced._increment`, from a static of the reduced model or the state of its unknowns."""
    _read(start)
    form, payload = _reduced_start(reduced, start, None, _ENTRY)
    structure = reduced.structure
    rest = partial(_contact._rest_states, structure) if structure.topology.contacts else (lambda params: None)
    if form == "static":
        q, contact, kind = payload.coordinates, payload.contact, "StaticResult"
    else:
        q, contact, kind = payload.displacement[:reduced.n_dofs], payload.history.get("contact"), "TransientState"
        if contact is None:                     # the frictionless penalty in a solver of Diffrax: no state
            contact = rest(structure.values)
    if jnp.shape(q) != (reduced.n_dofs,):
        raise ValueError(f"{_ENTRY}: the {kind} start has {jnp.shape(q)[0]} coordinates, this reduced model "
                         f"{reduced.n_dofs}: it is that of another one")
    _matched(contact, jax.eval_shape(rest, structure.values), f"{_ENTRY}: the contact state of the {kind} start")
    q, contact = _finite((q, contact))
    return (jax.lax.stop_gradient(q), contact), \
        f", from {'a static equilibrium' if form == 'static' else 'a state of a transient analysis'}"


def _imposed(structure: Structure, start, values, reduced) -> tuple:
    """``(before, declared)``, {key: [k]} each: the imposed displacements at the nodes of each of their declarations and
    the second members of the equations of each linear relation that has one, those that a `TransientState` has and the
    declared ones of ``values`` (of a reduced model, its unknowns after its coordinates)."""
    u = jnp.asarray(start.displacement)
    if reduced is not None:
        lifts = reduced._host.lifts
        return {key: u[reduced.n_dofs + i] for i, key in enumerate(lifts)}, {key: values[key] for key in lifts}
    lifting, dofs = structure.topology.lifting, structure.topology.lifting_dofs
    ends = np.cumsum([nodes.size for _, nodes in lifting])
    before = {key: u.reshape(-1)[dofs[end - nodes.size:end]] for (key, nodes), end in zip(lifting, ends)}
    declared = {key: take(values[key], nodes) for key, nodes in lifting}
    groups = structure.topology.relation_values
    if any(isinstance(a, jax.core.Tracer) for a in (u, *(values[key] for key, _ in groups if key is not None))) or \
            all(key is None for key, _ in groups):
        return before, declared
    # the slaves of the relations: T_S q + B_S u_P + V_S v (`Structure._lifting`), v the second members
    r, flat = structure.dofmap._relations, np.asarray(u).reshape(-1)
    slaves = flat - np.asarray(structure.dofmap.expand(structure.dofmap.restrict(u))).reshape(-1)
    slaves = slaves[r.slaves] - np.bincount(r.held_rows, r.held_vals * flat[r.held_cols], r.size)
    inverse = sp.csc_matrix((r.value_vals, (r.value_rows, r.value_cols)), shape=(r.size, r.size))
    members = np.atleast_1d(spsolve(inverse, slaves))
    ends = np.cumsum([nodes.size for _, nodes in groups])
    for (key, nodes), end in zip(groups, ends):
        if key is not None:
            had, now = members[end - nodes.size:end], np.asarray(take(values[key], nodes))
            same = np.abs(had - now) <= _SAME * np.abs(flat).max()                  # the round-off of the displacements
            before[key], declared[key] = np.where(same, now, had), now
    return before, declared


def _told(structure: Structure, params, steps: dict, given, start, reduced=None) -> None:
    """The WARNINGs of a start, of concrete values: the values it had and that the analysis does not give, which go
    back to the declared ones (`_reverted`; a `TransientState` has its imposed displacements alone, `_imposed`), and the
    rigids that turn by much under a friction, in the first increment from their orientation in the start or in a later
    one (`model.contact._jumped`, `_coarse_turn`). ``reduced``: the reduced model analysed, if one, of ``structure``."""
    names, contacts = {*given, *steps}, structure.topology.contacts
    declared = structure.values if reduced is None else {**structure.values, **reduced.values}
    if isinstance(start, StaticResult):
        before = _last_values(start)
        texts = [_reverted(before, declared, names)]
    else:
        texts = [_reverted(*_imposed(structure, start, declared, reduced), names,
                           " (the state of a transient analysis keeps no other value of its path: give its loads, its "
                           "rigids and its penalties too)")]
        before = {**params, **{key: value[0] for key, value in steps.items()}}             # its first turn: `_jumped`
        if contacts:
            texts.extend(_contact._jumped(structure, params, steps, start.history.get("contact_turn"), names))
    if contacts:
        texts.append(_contact._coarse_turn(structure, params, steps, start=before))
    for text in filter(None, texts):
        _log.warning("%s: %s", _ENTRY, text)


def _reverted(had: dict, declared: dict, names: set, more: str = ""):
    """The text of the values ``had`` by a start that are not among those given to the analysis (``names``) and differ
    from the ``declared`` ones, which it takes: None without one, or where they are traced."""
    out = []
    for key, value in had.items():
        pair = (value, declared.get(key, value))
        if key in names or any(isinstance(x, jax.core.Tracer) for x in pair):
            continue
        try:                                        # a number, a vector [d], one per cell or node, a vector per node
            np.broadcast_shapes(np.shape(value), np.shape(pair[1]))
        except ValueError:
            raise ValueError(f"{_ENTRY}: the value {key!r} of the start has the shape {np.shape(value)}, that of the "
                             f"structure {np.shape(pair[1])}: it is the result of another structure, or its values "
                             "were sliced with its increments, an axis that they have not: slice "
                             "result._replace(values={})") from None
        before, after = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in pair))
        apart = np.abs(before - after)
        if np.any(apart > _SAME * np.maximum(np.abs(before), np.abs(after))):
            k = np.argmax(apart)
            out.append(f"{key!r} ({before.ravel()[k]:.6g} -> {after.ravel()[k]:.6g})")
    if not out:
        return None
    return (f"the values {', '.join(out)} of the start are not given: they go back to the declared ones in the first "
            f"increment; give them in values to keep them{more}")
