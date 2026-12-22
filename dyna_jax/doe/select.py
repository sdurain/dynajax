"""Choice of the outputs kept from a model: whole quantities, parts of nodal fields, reductions.

The model of a design returns its raw quantities by name. Nodal fields have the shape
``[..., n_nodes, d]`` of ``DofMap.expand``, d = 3 for solids (x, y, z) and 2 for planar cells (x, y; r, z in
axisymmetry): modes ``[n_modes, n_nodes, d]``, a displacement ``[n_nodes, d]``, the displacements of a transient
analysis at its instants ``[n_t, n_nodes, d]``. The choice is applied inside the compiled evaluation: unselected
fields never leave it, and JAX drops the computations that only they need. A `Select` is also a choice of the
``observe`` of `analysis.transient_analysis`, evaluated at each saved instant on the result of that instant (its
attribute ``name``: ``r.displacement``), and of `analysis.harmonic_analysis`, at each frequency on its complex fields
(its reductions take their modulus); and it reads a result itself, ``select(static_result)``.

A status of Diffrax (``diffrax.RESULTS``, `analysis.TransientResult.status`) returned by the model is kept as its
integer code (int32, 0 for success; the messages of the codes in ``results.info["statuses"]``).

The nodes of a `Select` are a region, by the one rule of the library (``model._regions``, that of ``Setup`` and of
the viewer): a name (a part path, an element set, a node set, a facet set), ``(kind, name)``, a list of them, or
node numbers. A named region needs the structure whose mesh and tree name it::

    Select("displacement", nodes="TIP", components="z", structure=structure)

The fields of a reduced model (`reduction.reduce`) are given at its kept nodes (``reduced.nodes``), not in the
numbering of the mesh: a `Select` of them takes the reduced model, which reads its region at their rows
(`reduction.ReducedModel.rows`; a node not kept refused, the remedy ``keep=``)::

    Select("displacement", nodes="FOUCAULT", structure=reduced)

At the call, a `Select` of nodes refuses a field whose nodes are not those it was made for (the nodes of the mesh of
its structure, the kept nodes of its reduced model), and any node beyond the field: no row is read in place of another
(a `Select` without nodes reads every row of any field).
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import KW_ONLY, InitVar, dataclass

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.reduction.reduced import ReducedModel
from dyna_jax.assembly.dofs import COMPONENTS
from dyna_jax.model._regions import _is_region, _node_numbers, regions_of

REDUCTIONS = ("max_abs", "rms", "norm_max")


@dataclass(frozen=True, eq=False)
class Select:
    """Part of a nodal field ``[..., n_nodes, d]`` returned by the model under ``name`` (d = 3 for solids, 2 for
    planar cells).

    Parameters
    ----------
    name : str
        Name of the field in the model's output dict, or of the attribute of a result (``observe=``).
    nodes : a region, or None
        The nodes kept (axis -2): a region of the library (``model._regions``: a name among the part paths, element
        sets, node sets and facet sets, ``(kind, name)``, a list of them; the nodes of their cells, their nodes, the
        nodes of their facets), resolved on ``structure`` into its sorted node numbers; or node numbers (an
        integer array, a list), kept in their order (that of the output), which need no structure (given one, they
        are checked to be nodes of its mesh; numbers >= 0 always). None keeps every node. Given a reduced model,
        the nodes are those of the mesh as well (the region resolved on its structure, ``reduced.structure``), and
        the field is read at their rows among its kept nodes (`reduction.ReducedModel.rows`), a node it does not keep
        refused (ValueError: ``reduction.reduce(basis, structure, keep=<region>)``).
    components : str, tuple of str or None
        Letters among ``"xyz"`` (axis -1), among ``"xy"`` on a planar field ``[..., n_nodes, 2]`` (x, y; r, z in
        axisymmetry: ``"z"`` refused there at the call); or a tuple of names among `assembly.COMPONENTS`, ``("z",
        "rx")``, the rotations ``"rx"``, ``"ry"``, ``"rz"`` on a field with rotations ``[..., n_nodes, 6]`` (the
        columns 3 to 5 of the displacements and the reactions of a model with rotations, task T04.3); None keeps every
        component of the field. One component drops the component axis.
    reduce : str or None
        Reduction over the kept nodes and components, keeping the leading axes:
        ``"max_abs"`` (largest absolute value), ``"rms"`` (root mean square), ``"norm_max"`` (largest
        norm of the displacement vector of a node, over the kept components). On a complex field (the amplitudes
        of `analysis.harmonic_analysis`) each takes the modulus: |x| (``"max_abs"``), the root mean square of |x|,
        the largest sqrt(sum |x_c|^2) of a node; the result is real.
    structure : model.Structure or reduction.ReducedModel, optional, keyword only
        The structure whose mesh and product tree name the region ``nodes`` (``structure.mesh``,
        ``structure.tree``), or the reduced model whose results are read (its fields at its kept nodes,
        ``reduced.nodes``); not kept. With ``nodes``, the call then refuses a field of another number of nodes: a
        result of a reduced model read with ``structure=structure`` ("pass structure=<the ReducedModel>"), or the
        reverse. Without it, the call refuses node numbers beyond the nodes of the field.
    """

    name: str
    nodes: object = None
    components: str | tuple | None = None
    reduce: str | None = None
    _: KW_ONLY
    structure: InitVar[object] = None
    #: The rows of ``nodes`` in the field (a reduced model: among its kept nodes), None when they are ``nodes``.
    _rows: object = dataclasses.field(default=None, init=False, repr=False)
    #: The number of nodes of the fields this Select reads (the nodes of the mesh of its structure, or the kept nodes
    #: of its reduced model), None without a structure (the nodes checked against the field only).
    _size: object = dataclasses.field(default=None, init=False, repr=False)

    def __post_init__(self, structure):
        if not isinstance(self.name, str) or not self.name:
            raise TypeError(f"Select.name: a non-empty str expected, got {self.name!r}")
        if self.nodes is not None and isinstance(structure, ReducedModel):
            what = f"Select({self.name!r}): nodes"
            rows = structure._rows_of(self.nodes, what)
            nodes = np.array(structure.nodes[rows], dtype=np.int64)
            nodes.setflags(write=False)
            object.__setattr__(self, "nodes", nodes)
            object.__setattr__(self, "_rows", rows)
            object.__setattr__(self, "_size", int(structure.nodes.size))
        elif self.nodes is not None:
            what = f"Select({self.name!r}): nodes"
            regions = None if structure is None else regions_of(structure.mesh, structure.tree)
            if not _is_region(self.nodes):
                nodes = _node_numbers(self.nodes, what)          # in their order, the order of the output
                if regions is not None:
                    regions.nodes(nodes, what)                   # in the mesh
            elif regions is None:
                raise ValueError(f"{what}={self.nodes!r} is a region: give structure= (the structure whose mesh and "
                                 "tree name it), or node numbers")
            else:
                nodes = regions.nodes(self.nodes, what)
            nodes = np.array(nodes, dtype=np.int64)
            nodes.setflags(write=False)
            object.__setattr__(self, "nodes", nodes)
            if structure is not None:
                object.__setattr__(self, "_size", int(structure.mesh.n_nodes))
        if isinstance(self.components, list):
            object.__setattr__(self, "components", tuple(self.components))
        if self.components is not None and (not isinstance(self.components, (str, tuple)) or not self.components
                                            or any(c not in COMPONENTS for c in self.components)
                                            or (isinstance(self.components, str) and any(c not in "xyz"
                                                                                         for c in self.components))
                                            or len(set(self.components)) != len(self.components)):
            raise ValueError(f"Select.components: distinct letters among 'xyz', a tuple of distinct names among "
                             f"{list(COMPONENTS)} or None expected, got {self.components!r}")
        if self.reduce is not None and self.reduce not in REDUCTIONS:
            raise ValueError(f"Select.reduce: one of {REDUCTIONS} or None expected, got {self.reduce!r}")

    def __call__(self, raw):
        """The selection of the field ``name`` of ``raw``: the dict of the model of `run`, or a result (the result of
        an instant in ``observe=``, a `analysis.StaticResult`), its attribute."""
        field = _quantity(raw, self.name)
        if field.ndim < 2 or field.shape[-1] not in (2, 3, 6):
            raise ValueError(f"Select({self.name!r}) needs a nodal field [..., n_nodes, 3] (planar: [..., n_nodes, "
                             f"2]; with rotations [..., n_nodes, 6]), and the model returns {self.name!r} with shape "
                             f"{tuple(field.shape)}: give its name instead")
        if self.nodes is not None:
            field = field[..., self._read(field.shape), :]
        if self.components is not None:
            _letters(self.name, self.components, field.shape[-1])
            if field.shape[-1] == 6 or self.components != "xyz"[:field.shape[-1]]:
                field = field[..., [COMPONENTS[c] for c in self.components]]
        turns = None if self.components is None else {c in ("rx", "ry", "rz") for c in self.components}
        if self.reduce is not None and (field.shape[-1] == 6 or turns == {True, False}):
            raise ValueError(f"Select({self.name!r}, reduce={self.reduce!r}) would mix translations (length) and "
                             "rotations (radians) in one norm: choose the translations (components='xyz') or the "
                             "rotations (components=('rx', 'ry', 'rz')), a Select each")
        if self.reduce == "max_abs":
            return jnp.max(jnp.abs(field), axis=(-2, -1))
        if self.reduce == "rms":
            return jnp.sqrt(jnp.mean(_squared(field), axis=(-2, -1)))
        if self.reduce == "norm_max":                       # sqrt after max: no 0 * inf at still nodes
            return jnp.sqrt(jnp.max(jnp.sum(_squared(field), axis=-1), axis=-1))
        return field[..., 0] if self.components is not None and len(self.components) == 1 else field

    def _read(self, shape: tuple) -> np.ndarray:
        """The rows read in a field of ``shape`` [..., n_nodes, d], after its checks (static: under ``jax.jit`` too):
        the number of nodes the Select was made for, and no row beyond the field (JAX would clamp it on the last)."""
        n, rows = shape[-2], self.nodes if self._rows is None else self._rows
        if self._size is not None and n != self._size:
            if self._rows is None:
                raise ValueError(f"Select({self.name!r}): {self.name!r} has {n} nodes (shape {tuple(shape)}), but the "
                                 f"nodes of this Select are those of a structure of {self._size} nodes. A result of a "
                                 "reduced model gives its fields at its kept nodes (reduced.nodes): a reduced result: "
                                 "pass structure=<the ReducedModel> (Select(..., structure=reduced))")
            raise ValueError(f"Select({self.name!r}): {self.name!r} has {n} nodes (shape {tuple(shape)}), but this "
                             f"Select reads the rows of the {self._size} kept nodes of a reduced model: a field of the "
                             "whole mesh (a result of the structure): pass structure=<the Structure>")
        if rows.size and int(rows.max()) >= n:
            raise ValueError(f"Select({self.name!r}): node {int(rows.max())} beyond the {n} nodes of {self.name!r} "
                             f"(shape {tuple(shape)}). A result of a reduced model gives its fields at its kept nodes "
                             "(reduced.nodes), not in the numbering of the mesh: a reduced result: pass "
                             "structure=<the ReducedModel> (Select(..., structure=reduced)), which reads the region "
                             "or the node numbers of the mesh at their rows")
        return rows

    def to_mapping(self) -> dict:
        """Return a JSON-ready form of the selection.

        A selection of a reduced model adds ``"rows"`` and ``"kept"``; one of a structure keeps node numbers and the
        check of the bounds only.

        Returns
        -------
        dict
            ``select`` (the name), ``nodes``, ``components`` and ``reduce``, as strings, numbers and lists.
        """
        mapping = {"select": self.name, "nodes": None if self.nodes is None else self.nodes.tolist(),
                   "components": list(self.components) if isinstance(self.components, tuple)
                   else self.components, "reduce": self.reduce}
        if self._rows is not None:
            mapping.update(rows=self._rows.tolist(), kept=self._size)
        return mapping

    @classmethod
    def from_mapping(cls, mapping: dict) -> "Select":
        """Rebuild a selection from the mapping of `to_mapping`.

        Parameters
        ----------
        mapping : dict
            Nodes come back as numbers (no structure); the rows of a reduced model are checked against its kept nodes.

        Returns
        -------
        Select
            The same choice, its nodes as numbers.
        """
        select = cls(mapping["select"], mapping.get("nodes"), mapping.get("components"), mapping.get("reduce"))
        if mapping.get("rows") is not None:
            what = f"Select({select.name!r}): rows"
            rows, kept = _node_numbers(mapping["rows"], what), mapping.get("kept")
            if not isinstance(kept, int) or select.nodes is None or rows.size != select.nodes.size or (
                    rows.size and int(rows.max()) >= kept):
                raise ValueError(f"{what}: one row among the 'kept' nodes per node expected, got {rows.size} rows "
                                 f"below {kept!r} for {0 if select.nodes is None else select.nodes.size} nodes")
            rows.setflags(write=False)
            object.__setattr__(select, "_rows", rows)
            object.__setattr__(select, "_size", int(mapping["kept"]))
        return select


def _squared(field):
    """|x|^2 of each entry: x^2 for a real field (bit for bit that of before), Re(x)^2 + Im(x)^2 for a complex one
    (the amplitudes of `analysis.harmonic_analysis`: the reductions take their modulus), both smooth where x = 0."""
    if jnp.issubdtype(field.dtype, jnp.complexfloating):
        return field.real**2 + field.imag**2
    return field**2


def _letters(name: str, components: str, dofs_per_node: int) -> None:
    """The components of a `Select` on a field of ``dofs_per_node`` components: ``"z"`` refused on a planar one."""
    if dofs_per_node == 2 and "z" in components:
        raise ValueError(f"Select({name!r}): components={components!r}, but {name!r} is a planar nodal field "
                         "[..., n_nodes, 2] (x, y; r, z in axisymmetry): letters among 'xy', or None for both")
    if dofs_per_node < 6 and any(c in ("rx", "ry", "rz") for c in components):
        raise ValueError(f"Select({name!r}): components={components!r}, but {name!r} is a nodal field "
                         f"[..., n_nodes, {dofs_per_node}] without rotations: the rotations (rx, ry, rz) are the "
                         "columns 3 to 5 of the field of a model with rotational dofs (springs with rx=, ry=, rz=, "
                         "masses with inertia_x=, inertia_y=, inertia_z=, beams or shells)")


def _named(raw, name: str):
    """The quantity ``name`` of ``raw``: the dict returned by the model of `run`, or a result (``observe=`` of
    `analysis.transient_analysis` and `analysis.harmonic_analysis`: the result of an instant, of a frequency; a
    `analysis.StaticResult`), its attribute."""
    if isinstance(raw, Mapping):
        if name not in raw:
            raise KeyError(f"the model returns no {name!r}; it returns {sorted(raw)}")
        return raw[name]
    fields = getattr(raw, "_fields", ())
    if name not in fields:
        raise KeyError(f"the {type(raw).__name__} read has no field {name!r}; its fields: {list(fields)}")
    value = getattr(raw, name)
    if value is None:
        raise ValueError(f"the {type(raw).__name__} read has no {name!r} (None: a reduced model has no reactions; "
                         "a result with observe keeps no fields)")
    return value


def _quantity(raw, name: str):
    return jnp.asarray(_named(raw, name))


class _Selection:
    """The ``outputs`` argument of `run`, normalized to ``{stored name: str | Select | callable}``."""

    def __init__(self, outputs):
        self.traced_names = None
        self.statuses = []
        if outputs is None:
            self.choices = None
        elif isinstance(outputs, str):
            self.choices = {outputs: outputs}
        elif isinstance(outputs, (list, tuple)):
            self.choices = {name: name for name in outputs}
        elif isinstance(outputs, dict):
            self.choices = dict(outputs)
        else:
            raise TypeError(f"outputs: None, a list of names or a dict {{name: choice}} expected, got {outputs!r}")
        for stored, choice in (self.choices or {}).items():
            _check_name(stored, "output")
            if not (isinstance(choice, (str, Select)) or callable(choice)):
                raise TypeError(f"outputs[{stored!r}]: a name, a Select or a function of the model's dict "
                                f"expected, got {choice!r}")

    def __call__(self, raw) -> dict:
        """The kept outputs of the model's dict ``raw``; their names, in order, go to ``traced_names``."""
        if not isinstance(raw, dict) or not all(isinstance(k, str) for k in raw):
            raise TypeError("the model must return a dict {name: array}, e.g. {'frequencies': modal.frequencies, "
                            f"'displacement': dofmap.expand(u)}}; it returned {type(raw).__name__}")
        if self.choices is None:
            for name in raw:
                _check_name(name, "output")
            out = dict(raw)
        else:
            out = {stored: _named(raw, choice) if isinstance(choice, str) else choice(raw)
                   for stored, choice in self.choices.items()}
        self.statuses = [name for name, value in out.items() if isinstance(value, dfx.RESULTS)]
        out = {name: _array(value) for name, value in out.items()}
        self.traced_names = list(out)
        return out

    def to_mapping(self):
        """JSON-ready form: None (every output), or ``{stored: name | Select mapping | {"function": name}}``."""
        if self.choices is None:
            return None
        return {stored: choice if isinstance(choice, str) else choice.to_mapping() if isinstance(choice, Select)
                else {"function": getattr(choice, "__qualname__", repr(choice))}
                for stored, choice in self.choices.items()}


def _array(value):
    """An output as an array: a status of Diffrax (an item of ``diffrax.RESULTS``) as its integer code."""
    if isinstance(value, dfx.RESULTS):
        return jnp.asarray(jax.tree.leaves(value)[0], dtype=jnp.int32)
    return jnp.asarray(value)


def _messages() -> list:
    """The messages of the codes of a status of Diffrax kept by `run`, by code (``""`` for 0, success)."""
    item = jax.tree.structure(dfx.RESULTS.successful)
    return [dfx.RESULTS[jax.tree.unflatten(item, [np.asarray(code, dtype=np.int32)])]
            for code in range(len(dfx.RESULTS))]


def _check_name(name, what: str) -> None:
    """Names become file names of the stored arrays."""
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"{what} name {name!r}: a non-empty str without '/', '\\' or leading '.' expected")
