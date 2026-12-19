"""The scene of a model or of its results: `scene` builds the `exchange.Scene` that the viewer draws (``view.show``,
``shot``, ``film``) and that ``exchange.write_scene`` writes to a VTKHDF file.

    structure = setup.build()
    dj.view.scene(structure)                                  # the model: no step
    dj.view.scene(structure, static_analysis(structure))      # one case, with the values of the result
    over = jax.vmap(static_analysis, in_axes=(None, 0))
    dj.view.scene(structure, over(structure, {"press.y": -deltas}), steps="press.y")   # a step per case
    dj.view.scene(structure, static_analysis(structure, None, {"ball.point": centres}))  # one per increment
    dj.view.scene(structure, modal_analysis(K, M, 6))         # one step per mode
    dj.view.scene(structure, transient_analysis(structure, None, {"time": t}))       # one per instant
    dj.view.scene(mesh, tree=tree)                            # a mesh alone: its sets, its parts

The values are never given twice: those of a `analysis.StaticResult` (``result.values``, per case under
``jax.vmap``) merged with the declared ones (``structure.values``) give its stresses, its loads, its imposed
displacements and its rigid masters; on a load path, its values with the slice of the path of each increment
(``result.path``); for a `analysis.TransientResult`, its values with the path at each instant. A modal result keeps
no values: its scene has no stress. A scene holds plain
arrays (NumPy, float64), read from JAX once: building one is host work, outside ``jit``. The names of its fields and
the keys of its ``meta`` are the schema ``dyna_jax-scene/2`` (the entries ``2026-11-20-scene-files.md``,
``2026-11-20-scene-of-a-model.md``, ``2026-11-25-scene-of-the-contacts.md`` and
``2026-11-27-scene-of-a-transient-analysis.md`` of ``docs/api-audit/``).
`scene` writes what it built at INFO level to the logger ``dyna_jax.view._scene``.
"""
from __future__ import annotations

import logging
import time

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.analysis.modal import ModalResult
from dyna_jax.analysis.static import StaticResult
from dyna_jax.analysis.transient import TransientResult
from dyna_jax.elements import materials
from dyna_jax.exchange.scene import Field, Scene
from dyna_jax.model import _frames
from dyna_jax.model import contact as _contact
from dyna_jax.model.matrices import MatrixModel
from dyna_jax.model.mesh import Mesh
from dyna_jax.model.product import ProductTree
from dyna_jax.model.structure import Structure
from collections.abc import Sequence

#: Categories of the field ``contact_status`` (-1 on the nodes of no pair), from the pressure: open where it is zero;
#: where it is positive, closed (a contact without friction), stuck or sliding (with friction: the status of its pair).
#: The codes 0 and 1 are those of the schema /1.
_STATUS = ("open", "closed", "stuck", "sliding")
#: The most samples of each local frame that `scene` keeps (``frames=``): the arrows that `view.show(frames=)` draws.
FRAMES_MAX = 200
#: The fields `scene` writes (the schema's names): ``point_data`` and ``cell_data`` may not take them, the viewer
#: reads them with their meaning.
_NAMES = ("cell_type", "part", "material", "fixed", "loads", "imposed", "displacement", "displacement_imag",
          "velocity", "acceleration", "reactions", "contact_force", "contact_gap", "contact_pressure",
          "contact_status", "contact_traction", "contact_slip", "stress", "strain", "von_mises", "principal",
          "pressure", "rotation", "moments", "reaction_moments")
#: Keys of the data of a step that `scene` writes for a case or an increment, which ``steps={name: ...}`` may not
#: take.
_CASE_KEYS = ("iterations",)
#: A complex mode is unstable when -damping_ratio = Re(lambda) / |lambda| exceeds this: a threshold of reading,
#: far above the round-off of a converged mode and far below a structural damping (hytwin's ``UNSTABLE_RATIO``).
_UNSTABLE_RATIO = 1e-6
#: Steps whose stresses are computed together (``jax.lax.map``): the memory of their points is that of so many.
_STRESS_BATCH = 16
#: The fields of the stresses, computed together for each step.
_STRESSES = ("stress", "strain", "von_mises", "principal", "pressure")

_log = logging.getLogger(__name__)


def scene(structure: Structure | Mesh,
          result: StaticResult | ModalResult | TransientResult | None = None, *,
          steps: Sequence | dict | str | None = None, tree: ProductTree | None = None, point_data: dict | None = None,
          cell_data: dict | None = None, frames: int | None = FRAMES_MAX) -> Scene:
    """Build the `exchange.Scene` of a model or its results: the mesh, its sets, one step per case or mode.

    Parameters
    ----------
    structure : Structure or Mesh
        The built model (``setup.build()``), or a `Mesh` alone (no result).
    result : StaticResult, ModalResult or TransientResult, optional
        Default None: the model alone. A static result (or several grouped by ``jax.vmap``: a step per case; or a load
        path: a step per increment), the modes of a modal result (a step per mode), or a transient result without
        ``observe`` (a step per instant). Stresses, loads and contact fields follow.
    steps : list, dict or str, optional
        Labels of the cases or increments: values [n_steps], ``{name: values}``, or a name of a value (``"press.y"``).
        Not for modes and instants.
    tree : ProductTree, optional
        The product tree, for a mesh alone (a structure has its own).
    point_data, cell_data : dict, optional
        ``{name: values}``: more fields on the nodes or the cells, [n_steps, n, ...] or [n, ...] for all steps.
    frames : int, optional
        Most samples kept of each local frame (default `FRAMES_MAX` = 200). None keeps none.

    Returns
    -------
    Scene
        Fields ``displacement``, ``reactions``, ``stress``, ``von_mises``, ``loads``, ``fixed``, ``contact_*``,
        ``part``, ``material``; ``meta`` with ``steps``, ``contacts``, ``frames``. No unit is written.

    Notes
    -----
    Several cases on a path, or one increment taken out of a path, are refused. The fields of each result and the layout
    of ``meta``: ``docs/guide/viewer.md#scene``.

    Examples
    --------
    >>> scene = dj.view.scene(structure, result)
    >>> dj.view.show(scene)
    """
    began = time.perf_counter()
    mesh, structure, tree = _check(structure, result, tree)
    if frames is not None and (not isinstance(frames, (int, np.integer)) or isinstance(frames, bool) or frames < 1):
        raise ValueError(f"scene: frames is the most samples of a local frame kept (a positive integer, default "
                         f"{FRAMES_MAX}) or None for none, got {frames!r}")
    fields = _model_fields(mesh, structure, tree)
    given = None                                                 # the values of a static result: (shared, per step)
    if result is not None:
        values, described, results = _result(structure, result, steps)
        n_steps = values.size
        computed = {}
        if isinstance(result, (StaticResult, TransientResult)):  # the results that keep their values
            given = _given(result, n_steps)
            computed = _computed(structure, given, results["displacement"], loads=True)
        results = _translations(structure, results)
    else:
        if steps is not None:
            raise ValueError("scene: steps= numbers the cases of a StaticResult grouped by jax.vmap; this scene has "
                             "no result, so no step")
        values, described, results, n_steps = np.zeros(0), None, {}, 0
        computed = _computed(structure, ({}, {}), None, loads=True) if structure is not None else {}
    fields.update({name: computed.pop(name) for name in ("loads", "imposed") if name in computed})   # the model's
    results.update(computed)
    fields.update({name: v if isinstance(v, Field) else Field(v) for name, v in results.items()})
    counts, own = {"node": mesh.n_nodes, "cell": mesh.n_cells}, set(fields) | set(_NAMES)
    cut = "" if described is None or "status" not in described else \
        f" (the scene of this transient run keeps its {n_steps} instants before it stopped: give their values)"
    for location, extra in (("node", point_data), ("cell", cell_data)):
        fields.update(_extra(extra, location, counts[location], n_steps, own, fields, cut))

    meta = {"dimension": structure.dofmap.dimension if structure is not None
            else 2 if not np.any(mesh.nodes[:, 2]) else 3}
    hypotheses = set(structure.topology.hypotheses) if structure is not None else {None}
    if len(hypotheses) == 1 and None not in hypotheses:          # elements that mix plane strain and stress: none
        meta["hypothesis"], = hypotheses
    if described is not None:
        meta["steps"] = described
    if structure is not None and structure.contacts:
        meta["contacts"] = _contacts(structure, given)
    held = _frames_meta(structure, frames, given) if structure is not None else []
    if held:
        meta["frames"] = held
    if structure is not None and structure.topology.supports is not None:
        nodes, directions = structure.topology.supports
        meta["supports"] = {"nodes": nodes.tolist(), "directions": directions.tolist()}
    out = Scene(mesh.nodes, mesh.cells, values, fields, {"node": mesh.node_sets, "cell": mesh.element_sets}, meta)
    if _log.isEnabledFor(logging.INFO):
        kind = f" ({described['kind']})" if described else ""
        _log.info("scene: %d nodes, %d cells, %d steps%s, fields %s; built in %.3g s", out.n_nodes, out.n_cells,
                  out.n_steps, kind, ", ".join(out.fields), time.perf_counter() - began)
    return out


def _spread(points: np.ndarray, ids: np.ndarray, count: int) -> np.ndarray:
    """At most ``count`` of the sorted indices ``ids``, spread over space: the ``points`` [n, d] of all the cells or
    nodes are cut by a grid of g boxes per axis over the box that holds those of ``ids`` (g the largest whose occupied
    boxes are at most ``count``, found by bisection), and the first index of each occupied box is kept; deterministic,
    all of ``ids`` when there are at most ``count``. A sample in the order of the indices folds on a structured mesh
    (the numbering runs along the lines: the diagonals of a 100 x 100 sheet)."""
    if ids.size <= count:
        return ids
    where = points[ids]
    low = where.min(axis=0)
    extent = np.where(np.ptp(where, axis=0) > 0, np.ptp(where, axis=0), 1.0)

    def first(g: int) -> np.ndarray:
        box = np.minimum(((where - low) / extent * g).astype(np.int64), g - 1)
        _, which = np.unique(np.ravel_multi_index(box.T, (g,) * box.shape[1]), return_index=True)
        return which

    ok, big = 1, 2
    while big < 1 << 20 and first(big).size <= count:
        ok, big = big, 2 * big
    while big - ok > 1:
        middle = (ok + big) // 2
        ok, big = (middle, big) if first(middle).size <= count else (ok, middle)
    return ids[np.sort(first(ok))]


def _frames_meta(structure, limit: int | None, given: tuple | None = None) -> list:
    """The ``meta["frames"]`` of a structure: its local frames (``Setup.frame``) that a material or a support names,
    sampled (`_spread`) to ``limit`` samples per use (a frame used by a material and by supports gives two items).
    A frame of a material: its cells, at the centre of each (`Mesh.cell_centers`; a cylindrical frame is evaluated
    there), ``axes`` [m, 3, d] the rows x_m, y_m, z_m in global components (`model._frames.material_axes`, its
    columns); the numbers are the values of the structure with those of the result (``given``, ``(shared, per step)``
    as `_given`): when a number of the frame varies from step to step (a sweep, a path), ``axes`` is [n_steps, m, 3, d]
    and the item has ``"per_step": True``. A frame of the supports: the nodes of the displacements, forces and
    initial velocities that name it, ``axes`` [m, d, d] (`model._frames.axes_at`); a node on the axis of a cylindrical
    frame has no radial direction and is left out, and a frame with no sample left is not written."""
    if limit is None:
        return []
    t, mesh = structure.topology, structure.mesh
    dim = structure.dofmap.dimension
    declarations = t.declarations or {}
    shared, per_step = given or ({}, {})
    out = []
    mode = "axisymmetric" if "axisymmetric" in t.hypotheses else "solid" if dim == 3 else "planar"
    if t.material_frames:
        owner = np.full(mesh.n_cells, -1, dtype=np.int64)
        for index, cells in zip(t.cell_frames, t.cells):
            if index is not None:
                owner[np.asarray(cells)] = index
        values = {**structure.values, **shared}
        centres = mesh.cell_centers()[:, :dim]
        for k, f in enumerate(t.material_frames):
            cells = _spread(centres, np.flatnonzero(owner == k), limit)
            if not cells.size:
                continue
            moving = {key: np.asarray(per_step[key]) for key in f.keys if key in per_step}
            steps = range(len(next(iter(moving.values())))) if moving else [None]
            R = np.stack([_material_axes(f, mode, {**values, **{key: v[i] for key, v in moving.items()}}
                                         if moving else values, centres[cells], cells.size) for i in steps])
            keep = ~np.isnan(R).any(axis=(0, 2, 3))
            if keep.any():
                axes = np.swapaxes(R[:, keep], 2, 3)[..., :dim]
                out.append({"name": f.name, "kind": "material", "cells": cells[keep].tolist(),
                            **({"per_step": True, "axes": axes.tolist()} if moving else {"axes": axes[0].tolist()})})
    named = {}
    for d in declarations.values():
        frame = (d.given or {}).get("frame") if d.kind != "assign" else None
        if frame is not None and "nodes" in d.found:
            named.setdefault(frame, []).append(np.asarray(d.found["nodes"], dtype=np.int64))
    for name, nodes in named.items():
        nodes = _spread(mesh.nodes[:, :dim], np.unique(np.concatenate(nodes)), limit)
        axes = _frames.axes_at(declarations[name], nodes, mesh.nodes[:, :dim])
        keep = ~np.isnan(axes).any(axis=(1, 2))
        if keep.any():
            out.append({"name": name, "kind": "support", "nodes": nodes[keep].tolist(),
                        "axes": axes[keep].tolist()})
    return out


def _material_axes(f, mode: str, values: dict, centres: np.ndarray, m: int) -> np.ndarray:
    """The axes [m, 3, 3] (columns x_m, y_m, z_m) of the material frame ``f`` at the ``centres`` [m, d], from the
    named ``values``."""
    numbers = tuple(values[key] for key in f.keys) if f.keys else tuple(map(jnp.asarray, f.fixed))
    R = np.asarray(_frames.material_axes(f.shape, mode, numbers, jnp.asarray(centres)))
    return np.broadcast_to(R, (m, 3, 3))


def _check(structure, result, tree) -> tuple:
    """``(mesh, structure or None, tree or None)`` of the inputs, after their checks."""
    if tree is not None and not isinstance(tree, ProductTree):
        raise TypeError(f"scene: tree must be a model.ProductTree, got {type(tree).__name__}")
    if isinstance(structure, Mesh):
        if result is not None:
            raise ValueError("scene: a result needs the structure that gave it (its dofs, its values, its contacts): "
                             "scene(structure, result); a mesh alone has its cells and its sets")
        return structure, None, tree
    if isinstance(structure, MatrixModel):
        raise TypeError("scene: a model.MatrixModel has no mesh to draw (its fields are vectors [n] of its "
                        "unknowns): plot them (matplotlib), or draw the structure whose matrices it holds")
    if not isinstance(structure, Structure):
        raise TypeError(f"scene: draws a model.Structure (setup.build()) or a model.Mesh alone, got "
                        f"{type(structure).__name__}")
    if tree is not None:
        raise ValueError("scene: a structure has its tree (structure.tree, given to its Setup); tree= is for a mesh "
                         "alone")
    return structure.mesh, structure, structure.tree


# ------------------------------------------------------------------------------------------------- the model
def _model_fields(mesh: Mesh, structure, tree) -> dict:
    """``cell_type``; ``part`` from the tree; ``material`` from the materials of the structure, or from the tree
    for a mesh alone; ``fixed`` from the structure."""
    kinds = np.concatenate([np.full(conn.shape[0], i, np.int8) for i, conn in enumerate(mesh.cells.values())])
    fields = {"cell_type": Field(kinds, "cell", True, categories=tuple(mesh.cells))}
    parts, part = tree.part_index(mesh) if tree is not None else ((), None)  # a cell in several: the first in the tree
    if parts:
        part = part.astype(np.int32)
        fields["part"] = Field(part, "cell", True, categories=parts)
    if structure is not None:
        t = structure.topology
        material = np.full(mesh.n_cells, -1, np.int32)
        for i, cells in enumerate(t.material_cells):
            material[cells] = i
        fields["material"] = Field(material, "cell", True, categories=tuple(t.materials))
        prescribed = t.prescribed.reshape(-1, structure.dofmap.dofs_per_node)[:, :structure.dofmap.dimension]
        fields["fixed"] = Field(prescribed.astype(np.int8), static=True)
    elif parts:
        # the material of the part each cell shows: two parts that share cells may differ (the overlap is what the
        # view shows; tree.material_index refuses it, tree.check lists it)
        names, material = [], np.full(mesh.n_cells, -1, np.int32)
        for i, path in enumerate(parts):
            name, cells = tree.material(path), part == i
            if name is not None and cells.any():
                if name not in names:
                    names.append(name)
                material[cells] = names.index(name)
        if names:
            fields["material"] = Field(material, "cell", True, categories=names)
    return fields


def _contacts(structure, given=None) -> list:
    """``meta["contacts"]``: per contact, its name (that of its declaration, which the legend writes), the slave nodes
    of its facets, its master (the facets of its region, or its rigid plane, sphere or cylinder), its penalty and its
    friction coefficient (a number, or a list per node), its method and its sliding. ``given`` is ``(shared, per step)``
    (`_given`, None without result): the declared values with the shared ones in place (the values of a result of one
    case), and the rigid master of each step when the values of the steps move it (the cases of a sweep, the increments
    of a path)."""
    shared, per_step = given or ({}, {})
    values = {**structure.values, **shared}
    # the values of each step of the rigid masters alone, read from JAX once
    rigid = {key for p in structure.topology.contacts if p.rigid is not None for key in _rigid_keys(p)}
    moving = {key: np.asarray(v) for key, v in per_step.items() if key in rigid}
    n = len(next(iter(moving.values()))) if moving else 0
    steps = [{**values, **{key: v[k] for key, v in moving.items()}} for k in range(n)]
    return [_declared_contact(structure, p, values, steps, set(moving)) for p in structure.topology.contacts]


def _rigid_keys(p) -> set:
    """The keys of the values of the rigid master of the pairs ``p``: its point, those of its shape, its rotation."""
    turn = () if p.turn is None else filter(None, (p.turn.angle, p.turn.axis))
    return {f"{p.rigid}.{key}" for key in ("point", *_contact.SHAPES[p.shape])} | set(turn)


def _rigid(values: dict, p) -> dict:
    """The rigid master of the pairs ``p`` at ``values``: ``{"point", "normal"}`` (the unit normal of a plane),
    ``{"point", "radius"}`` (a sphere) or ``{"point", "axis", "radius"}`` (a cylinder, its unit axis), the normal and
    the axis turned by its angle (``Setup.rigid(..., angle=)``)."""
    values = {key: np.asarray(values[key], dtype=np.float64) for key in _rigid_keys(p)}
    out = {}
    for key, value in zip(("point", *_contact.SHAPES[p.shape]), _contact._values_of(p, values)):
        out[key] = value.tolist() if key == "point" else float(value) if key == "radius" else \
            (value / np.linalg.norm(value)).tolist()
    return out


def _declared_contact(structure, p, values: dict, steps=(), moving=frozenset()) -> dict:
    """The entry of ``meta["contacts"]`` of the pairs ``p`` of a contact, with ``values``; a rigid master whose
    values are among ``moving`` (the keys that change over the steps) has its place at each of the ``steps`` (the
    values of each) in ``master["steps"]``."""
    if p.rigid is not None:
        master = {"kind": p.shape, **_rigid(values, p)}
        if _rigid_keys(p) & set(moving):
            master["steps"] = [_rigid(v, p) for v in steps]
    else:
        declaration = structure.topology.declarations[p.contact]
        kind, facets, _ = _contact._facet_surface(structure.mesh.cells, declaration.found["master"], "", "master")
        master = {"kind": "surface", "nodes": np.unique(facets).tolist(), "facets": {kind: facets.tolist()}}

    def number(key):
        value = np.asarray(values[key], dtype=np.float64)
        return float(value) if value.ndim == 0 else value.tolist()

    return {"name": p.contact, "slave": np.unique(p.facets).tolist(), "master": master, "penalty": number(p.penalty),
            "method": p.method, "sliding": p.sliding, "friction": None if p.friction is None else number(p.friction)}


def _given(result, n: int) -> tuple:
    """``(shared, per step)``: the values of a static result, those of one case, or those of each of its n cases
    grouped by ``jax.vmap`` (a leading axis of n); on a load path, the values and the path (its slice per
    increment); for a transient result, its values and its path but ``"time"``, at its first n instants (those of its
    scene)."""
    given = dict(result.values)
    if isinstance(result, TransientResult):
        return given, {key: np.asarray(value)[:n] for key, value in result.path.items() if key != "time"}
    if result.path:
        return given, dict(result.path)
    if np.ndim(result.displacement) == 2:
        return given, {}
    wrong = [key for key, value in given.items() if np.shape(value)[:1] != (n,)]
    if wrong:
        raise ValueError(f"scene: the values {wrong} of the result have no leading axis of its {n} cases")
    return {}, given


def _computed(structure, given: tuple, displacement, *, loads: bool) -> dict:
    """The fields that the values of the structure give, over the steps: the stresses of the displacements [n_steps,
    n_nodes, d] (None: none), and with ``loads`` the fields ``loads`` and ``imposed`` (`_loads`). ``given`` is
    ``(shared, per case)``: the values given to every step, and those of each step (a leading axis of the steps),
    merged with the declared ones. A few steps at a time (``jax.lax.map``)."""
    t = structure.topology
    loads = loads and bool(t.forces or t.pressures or t.gravities or t.lifting
                           or t.supports is not None)
    if displacement is None and not loads:
        return {}
    shared, cases = given
    U = jnp.zeros((1, t.dofmap.n_nodes, t.dofmap.dofs_per_node)) if displacement is None else jnp.asarray(displacement)

    def one(model, values, u):
        out = {}
        if loads:
            params = model._params(values, "scene")
            out["loads"], out["imposed"] = model._external(params), model._imposed(params)
        if displacement is not None:
            state = model.stress_state(u, values)
            s = state.stress
            out.update(stress=s, strain=state.strain, von_mises=materials.von_mises(s),
                       principal=materials.principal(s), pressure=-jnp.trace(s, axis1=-2, axis2=-1) / 3.0)
        return out

    # the structure and the values are arguments (their arrays are not constants of the program); the function dies
    # with the call, and its compiled program with it: no cache holds the structure
    def every(model, shared, cases, U):
        return jax.lax.map(lambda case: one(model, {**shared, **case[0]}, case[1]), (cases, U),
                           batch_size=_STRESS_BATCH)

    computed = {name: np.asarray(v) for name, v in jax.jit(every)(structure, shared, cases, U).items()}
    out = {}
    if displacement is not None:
        out = {name: computed[name] for name in _STRESSES}
        out["principal"] = Field(out["principal"], components=("1", "2", "3"))
    if loads:
        dim = t.dofmap.dimension
        for name in ("loads", "imposed"):
            values = computed[name]
            moments = values[..., dim:]                     # the rotations: the moments (the imposed rotations: none)
            values = values[..., :dim]
            for key, part in ((name, values), ("moments", moments)):
                if not np.any(part) or (key == "moments" and name == "imposed"):
                    continue
                same = bool(np.all(part == part[:1]))
                out[key] = Field(part[0], static=True) if same else Field(part)
    return out


def _translations(structure, results: dict) -> dict:
    """``results`` (the fields of a result, [n_steps, n_nodes, dofs_per_node]) with the vectors of a structure with
    rotations cut in their translations (``displacement``, ``velocity``, ``acceleration``, ``reactions``: the vector
    fields of the schema, ``dimension`` components) and their rotations: ``rotation`` (the rotations of the
    displacements, radians), ``reaction_moments`` (the moments of the reactions, N m); without rotations ``results``
    itself (task T04.3: the schema stays ``dyna_jax-scene/2``, with three fields more)."""
    dofmap = structure.dofmap if structure is not None else None
    if dofmap is None or dofmap.dofs_per_node == dofmap.dimension:
        return results
    dim = dofmap.dimension
    out = {}
    for name, values in results.items():
        if name in ("displacement", "displacement_imag", "velocity", "acceleration", "reactions"):
            part = np.asarray(values)
            out[name] = part[..., :dim]
            if name == "displacement":
                out["rotation"] = part[..., dim:]
            elif name == "reactions":
                out["reaction_moments"] = part[..., dim:]
        else:
            out[name] = values
    return out


# ----------------------------------------------------------------------------------------------- the results
def _result(structure, result, steps) -> tuple:
    """``(step values [n_steps], meta["steps"], {name: values [n_steps, ...] or Field})`` of a result."""
    if isinstance(result, StaticResult):
        return _static(structure, result, steps)
    if steps is not None and isinstance(result, (ModalResult, TransientResult)):
        raise ValueError(f"scene: the steps of a {type(result).__name__} are its "
                         f"{'instants' if isinstance(result, TransientResult) else 'modes'}; steps= numbers the cases "
                         "of a StaticResult grouped by jax.vmap")
    if isinstance(result, ModalResult):
        return _modal(structure, result)
    if isinstance(result, TransientResult):
        return _transient(structure, result)
    raise TypeError(f"scene: result is a StaticResult, a ModalResult or a TransientResult, got "
                    f"{type(result).__name__}")


def _static(structure, result: StaticResult, steps) -> tuple:
    """One step per case: a StaticResult, or several grouped by jax.vmap; one step per increment of a load path (one
    case)."""
    shape = (structure.dofmap.n_nodes, structure.dofmap.dofs_per_node)
    found = np.shape(result.displacement)
    path = bool(result.path)
    if path and len(found) != 3:
        if len(found) == 2:
            raise ValueError("scene: this StaticResult is one increment taken out of a load path (result.path holds "
                             "its slice, no axis of increments): draw the result of the whole path, a step per "
                             "increment (view.show(scene, step=k))")
        raise ValueError(f"scene: this StaticResult holds several cases on a load path (jax.vmap; displacements "
                         f"{list(found)}): draw one case, a step per increment: scene(structure, "
                         "jax.tree.map(lambda a: a[i], result))")
    if found == shape:
        stacked = lambda a: np.asarray(a)[None]
    elif len(found) == 3 and found[1:] == shape:
        stacked = np.asarray
    else:
        many = "[n_increments, ...] on a load path" if path else "grouped by jax.vmap"
        raise ValueError(f"scene: the StaticResult has displacements {list(found)}; those of this structure are "
                         f"{list(shape)}, or [n_cases, {shape[0]}, {shape[1]}] {many}")
    fields = {"displacement": stacked(result.displacement), "reactions": stacked(result.reactions)}
    n = fields["displacement"].shape[0]
    if result.contact is not None:
        fields.update(_contact_fields(structure, jax.tree.map(stacked, result.contact)))
    kind = "increment" if path else "case"
    if isinstance(steps, str):
        steps = _named_steps(result, steps, n, found != shape)
    values, label, data = _cases(steps, n, kind)
    for entry, count in zip(data, stacked(result.iterations).reshape(n)):
        entry["iterations"] = int(count)
    return values, {"kind": kind, "label": label, "unit": "", "data": data}, fields


def _named_steps(result: StaticResult, name: str, n: int, mapped: bool) -> dict:
    """``{name: values [n]}`` of ``steps=name``: the named value ``name`` of the cases of a mapped result, or of the
    increments of a load path."""
    path = bool(result.path)
    values = (result.path if path else result.values) or {}
    each = "increment" if path else "case"
    if not mapped or name not in values:
        what = "a result of several cases (jax.vmap) or of a load path" if not mapped else \
            f"the {'path' if path else 'values'} of the result {sorted(values)}"
        raise ValueError(f"scene: steps={name!r} names a value given to each {each}; it is not in {what}")
    values = np.asarray(values[name], dtype=np.float64)
    if values.shape != (n,):
        raise ValueError(f"scene: steps={name!r}: one number per {each} is expected, got shape {list(values.shape)}")
    return {name: values}


def _cases(steps, n: int, kind: str = "case") -> tuple:
    """``(step values [n], label, data [n dicts])`` of the cases (0, 1, ...) or the increments (1, 2, ...) numbered by
    ``steps`` (see `scene`)."""
    numbers = np.arange(n, dtype=np.float64) + (1.0 if kind == "increment" else 0.0)
    if steps is None:
        return numbers, kind, [{} for _ in range(n)]
    if isinstance(steps, dict):
        if len(steps) != 1 or not all(isinstance(name, str) and name for name in steps):
            raise ValueError(f"scene: steps is {{name: values}} with one name, got {sorted(map(str, steps))}")
        (label, values), = steps.items()
        if label in _CASE_KEYS:
            raise ValueError(f"scene: steps={{{label!r}: ...}}: {label!r} is a key of the data of each {kind} that "
                             "scene writes (the Newton iterations); name the values otherwise")
    else:
        label, values = "value", steps
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.shape != (n,):
        raise ValueError(f"scene: steps gives {n} values (one per {kind}), got {values.size}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"scene: the values of steps must be finite, got {values.tolist()}")
    data = [{label: float(v)} for v in values]
    increasing = n > 0 and bool(np.all(np.diff(values) > 0.0))
    return (values if increasing else numbers), label, data


def _contact_fields(structure, state) -> dict:
    """The contact fields of the steps from a `model.ContactState` stacked over them (its fields per pair [n_steps,
    n_pairs, ...], its forces [n_steps, n_nodes, d]): a node in several pairs shows the smallest gap, the largest
    pressure, and the status, traction and slip of its pair of largest pressure (the first of them; of smallest gap
    where they are all open). The status from the pressure: open where it is zero, else closed without friction, the
    status of the pair (stuck, sliding) with it."""
    nodes = structure.contact_nodes
    gap, pressure = np.asarray(state.gap, np.float64), np.asarray(state.pressure, np.float64)
    if gap.shape[1:] != nodes.shape:
        raise ValueError(f"scene: the result has {gap.shape[1:]} contact pairs, the structure {nodes.size}")
    n_steps, n_nodes = gap.shape[0], structure.dofmap.n_nodes
    frictional = np.concatenate([np.full(p.slave.size, p.friction is not None) for p in structure.topology.contacts])
    # stuck 1 -> 2, sliding 2 -> 3; a positive pressure without a status of its own (the field of the quadratic
    # facets at a node whose pair is open) closed
    code = np.where(pressure > 0.0, np.where(frictional, np.asarray(state.status) + 1, 1), 0)
    # the pair shown at each node: by node, the largest pressure, then the smallest gap (lexsort is stable: the first)
    order = np.lexsort((gap, -pressure, np.broadcast_to(nodes, gap.shape)), axis=-1)
    leading = np.zeros((n_steps, n_nodes), dtype=np.int64)
    for k, ranked in enumerate(order):
        first = np.ones(ranked.size, dtype=bool)
        first[1:] = nodes[ranked][1:] != nodes[ranked][:-1]
        leading[k, nodes[ranked[first]]] = ranked[first]
    paired = np.zeros(n_nodes, dtype=bool)
    paired[nodes] = True
    steps = np.arange(n_steps)[:, None]

    def shown(values, empty):
        """The values of the pair shown at each node [n_steps, n_nodes, ...], ``empty`` off the pairs."""
        values = np.asarray(values)
        out = values[steps, leading]
        out[:, ~paired] = empty
        return out

    node_gap = np.full((n_nodes, n_steps), np.inf)
    np.minimum.at(node_gap, nodes, gap.T)
    node_pressure = np.full((n_nodes, n_steps), -np.inf)
    np.maximum.at(node_pressure, nodes, pressure.T)
    node_gap[~paired], node_pressure[~paired] = np.nan, np.nan
    return {"contact_force": np.asarray(state.force), "contact_gap": node_gap.T, "contact_pressure": node_pressure.T,
            "contact_status": Field(shown(code, -1).astype(np.int8), categories=_STATUS),
            "contact_traction": shown(np.asarray(state.traction, np.float64), np.nan),
            "contact_slip": shown(np.asarray(state.slip, np.float64), np.nan)}


def _nodal(structure, values, what: str) -> np.ndarray:
    """Vectors on the free dofs [n, n_free] -> nodal fields [n, n_nodes, d], zero on the fixed dofs."""
    if np.ndim(values) != 2 or np.shape(values)[1] != structure.dofmap.n_free:
        raise ValueError(f"scene: {what} are [n, n_free] on the {structure.dofmap.n_free} free dofs of the structure, "
                         f"got shape {list(np.shape(values))} (a reduced model: project on the structure's dofs first)")
    return np.asarray(structure.dofmap.expand(jnp.asarray(values)))


def _modal(structure, result: ModalResult) -> tuple:
    """One step per mode; complex modes turned and split in real and imaginary parts."""
    modes = jnp.asarray(result.modes)
    shapes = _nodal(structure, modes.T, "the modes (transposed: [n_free, n_modes] as modal_analysis gives them)")
    k = shapes.shape[0]
    frequencies = np.asarray(result.frequencies).reshape(-1)
    eigenvalues = np.asarray(result.eigenvalues).reshape(-1)
    if frequencies.shape != (k,) or eigenvalues.shape != (k,):
        raise ValueError(f"scene: a ModalResult of {k} modes has {k} frequencies and {k} eigenvalues, got "
                         f"{list(frequencies.shape)} and {list(eigenvalues.shape)}")
    if np.iscomplexobj(frequencies):
        if np.any(frequencies.imag != 0.0):
            raise ValueError("scene: the frequencies of a ModalResult are real (Hz; omega / 2 pi of complex modes), "
                             f"got complex values {frequencies[frequencies.imag != 0.0][:3].tolist()}")
        frequencies = frequencies.real
    if np.iscomplexobj(shapes):
        turned = shapes * np.exp(1j * _phase(shapes))[:, None, None]
        fields = {"displacement": turned.real, "displacement_imag": turned.imag}
    else:
        fields = {"displacement": shapes}
    data = []
    for frequency, eigenvalue in zip(frequencies, eigenvalues):
        entry = {"frequency": float(frequency)}
        if np.iscomplexobj(eigenvalues):
            growth = float(eigenvalue.real)
            ratio = 0.0 - growth / max(abs(complex(eigenvalue)), np.finfo(np.float64).tiny)     # not -0.0
            entry.update(growth_rate=growth, damping_ratio=ratio, unstable=bool(-ratio > _UNSTABLE_RATIO))
        else:
            entry["eigenvalue"] = float(eigenvalue)
        data.append(entry)
    return np.arange(1.0, k + 1.0), {"kind": "mode", "label": "mode", "unit": "", "data": data}, fields


def _phase(shapes: np.ndarray) -> np.ndarray:
    """The phase of each complex mode [k, ...] that makes it the most real: p = -arg(sum phi_i^2) / 2 maximises
    ||Re(phi e^{i p})|| (hytwin's ``complex_mode_phase``)."""
    flat = shapes.reshape(shapes.shape[0], -1)
    return -0.5 * np.angle(np.sum(flat * flat, axis=1))


def _transient(structure, result: TransientResult) -> tuple:
    """One step per instant of a transient analysis (one case, without ``observe``): displacements, velocities,
    accelerations, reactions and the contact; the instants before a failure (``throw=False``)."""
    if result.displacement is None:
        raise ValueError("scene: this TransientResult was run with observe=: it keeps the observations of its instants "
                         "(result.observed) and the state of the last one, no field to draw; run the analysis again "
                         "without observe= to draw its instants")
    shape = (structure.dofmap.n_nodes, structure.dofmap.dofs_per_node)
    found = np.shape(result.displacement)
    if len(found) == 4 and found[2:] == shape:
        raise ValueError(f"scene: this TransientResult holds {found[0]} cases (jax.vmap; displacements {list(found)}): "
                         "draw one case, a step per instant: scene(structure, jax.tree.map(lambda a: a[i], result))")
    time_ = np.asarray(result.time, dtype=np.float64)
    if len(found) != 3 or found[1:] != shape or time_.shape != found[:1]:
        raise ValueError(f"scene: the TransientResult has displacements {list(found)} at {list(time_.shape)} instants; "
                         f"those of this structure are [n_t, {shape[0]}, {shape[1]}] at [n_t] instants")
    u, v, a, reactions = (np.asarray(field, dtype=np.float64) for field in (
        result.displacement, result.velocity, result.acceleration, result.reactions))
    energies = {name: np.asarray(values, dtype=np.float64) for name, values in result.energy.items()}
    # the instants drawn: every field written finite (the drawing and the JSON of the meta refuse NaN)
    written = [u, v, a, reactions, *energies.values()]
    if result.contact is not None:
        written.append(np.asarray(result.contact.force, dtype=np.float64))
    reached = np.all(np.isfinite(np.concatenate([w.reshape(w.shape[0], -1) for w in written], axis=1)), axis=1)
    n = u.shape[0] if reached.all() else int(np.argmin(reached))           # the first instant not reached
    described = {"kind": "time", "label": "time", "unit": ""}
    successful = bool(np.all(np.asarray(result.status == diffrax.RESULTS.successful)))
    if not successful or n < u.shape[0]:
        reason = diffrax.RESULTS[result.status] if not successful else "its fields are not finite"
        if n == 0:
            raise ValueError(f"scene: this TransientResult reached no instant ({reason!r}; its state is not finite "
                             "from the start): nothing to draw")
        described["status"] = reason
        _log.warning("scene: the transient run stopped (%s) after the instant %.6g: the scene keeps the %d of its %d "
                     "instants before it", reason, time_[n - 1], n, u.shape[0])
    iterations, steps = np.asarray(result.iterations)[:n].tolist(), np.asarray(result.steps)[:n].tolist()
    energies = {name: values[:n].tolist() for name, values in energies.items()}
    data = [{"iterations": int(iterations[k]), "steps": int(steps[k]),
             "energy": {name: values[k] for name, values in energies.items()}} for k in range(n)]
    fields = {"displacement": u[:n], "velocity": v[:n], "acceleration": a[:n], "reactions": reactions[:n]}
    if result.contact is not None:
        fields.update(_contact_fields(structure, jax.tree.map(lambda leaf: np.asarray(leaf)[:n], result.contact)))
    return time_[:n], {**described, "data": data}, fields


def _extra(data, location: str, count: int, n_steps: int, own: set, taken: dict, cut: str = "") -> dict:
    """The fields of ``point_data`` or ``cell_data``; ``own`` the names of the scene's own fields and of the
    schema's, ``taken`` those of the fields so far (the other extras included); ``cut`` ends the refusal of a
    shape on a transient run cut before its last instant."""
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"scene: {'point' if location == 'node' else 'cell'}_data is a dict {{name: values}}, got "
                        f"{type(data).__name__}")
    out = {}
    for name, values in data.items():
        if name in own:
            raise ValueError(f"scene: {name!r} is a field the scene writes itself (a name of the schema, read with "
                             "its meaning by the viewer); give yours another name")
        if name in taken:
            raise ValueError(f"scene: {name!r} is in both point_data and cell_data: one name per field")
        if isinstance(values, Field):
            if values.location != location:
                raise ValueError(f"scene: the Field {name!r} lies on the {values.location}s, not the {location}s")
            out[name] = values
            continue
        values = np.asarray(values)
        over = n_steps > 0 and values.ndim >= 2 and values.shape[:2] == (n_steps, count)
        if not over and (values.ndim == 0 or values.shape[0] != count):
            kind = "point_data" if location == "node" else "cell_data"
            steps = f", or [{n_steps}, {count}, ...] over the {n_steps} steps" if n_steps else \
                " (this scene has no step: its steps come from a result)"
            raise ValueError(f"scene: {kind} {name!r} is [{count}, ...] once for all{steps}, got shape "
                             f"{list(values.shape)}{cut}")
        out[name] = Field(values, location, static=not over)
    return out
