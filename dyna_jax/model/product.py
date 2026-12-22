"""Product structure: the assembly -> sub-assemblies -> parts tree of a model (hytwin decision D-017).

Like the tree of a CAD tool, a `ProductTree` breaks the product down into **assemblies** (`Assembly`:
children) and **parts** (`Part`: the leaves). Each tree node points to its zone of the finite-element
model (`Zone`: named sets of the mesh) and may carry a material name and free properties. A part used
several times (the four bolts of a joint) gives four `Part`s that share a `PartDefinition`, whose
material applies to every instance that does not set its own.

    tree = ProductTree(Assembly("bracket", children=[
        Part("plate", zone=Zone(elements="PLATE"), material="Steel"),
        Part("bolt_1", definition="M8", zone=Zone(elements="BOLT-1")),
    ]), definitions={"M8": PartDefinition("M8", material="Steel 8.8")})
    tree.material("bracket/bolt_1")            # 'Steel 8.8', from its definition

Vocabulary (D-017): a *part* (`Part`) or *sub-assembly* (`Assembly`) is what a CAD tool calls a
component; "component" keeps its meaning of a geometric set of the mesh (a HyperMesh component, an
Abaqus ``*ELSET``). A *zone* names such sets (never a tree path). Paths join names with ``"/"`` from
the root (``"bracket/bolt_1"``); a name is a non-empty string without ``"/"`` nor leading or trailing
blank, other than ``"."`` and ``".."`` (`node_name` turns any file name into one).

Materials are names only: their values are declared by whoever builds K and M (`material_index` maps
every mesh cell to one material, `part_index` to one part). There is no inheritance from a parent assembly.
The face zones name the facet sets of the mesh (`Mesh.facet_sets`, the surfaces of the file): one notion of a
named surface. The tree is
immutable for its queries: `with_material`, `with_node`, `with_group` and `without` return modified
copies (nothing shared with the original):

    mesh = mesh.with_sets(element_sets={"RIB": mesh.cells_where(lambda x, y, z: x > 0.5)})
    tree = tree.with_node("bracket", Part("rib", zone=Zone(elements="RIB"), material="Steel"))
    tree = tree.with_group("bracket", "frame", ["bracket/plate", "bracket/rib"])   # bracket/frame/...
    tree = tree.without("bracket/bolt_1")

A node added with ``take_from`` takes its cells from the parts that held them, as a partition does in a
CAD tool: their zones then exclude its element sets (`Zone.excluded`), and `without` gives the cells back:

    mesh = mesh.with_sets(element_sets={"ROOT": mesh.cells_where(lambda x, y, z: x < 0.02)})
    tree = tree.with_node("bracket", Part("root", zone=Zone(elements="ROOT"), material="Steel"),
                          take_from=["bracket/plate"])     # plate: its cells but those of ROOT

Ported from hytwin (``core/product.py``, ``product/mapping.py``) without joints, parameter groups,
posteriors or placements; `to_mapping` / `from_mapping` keep hytwin's key names.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dyna_jax.exchange import DeckData
    from dyna_jax.model.mesh import Mesh


SEPARATOR = "/"
#: Kinds of ids a zone may name, in the order of `Zone.names`.
ZONE_KINDS = ("elements", "nodes", "faces")
#: Keys of hytwin's mapping that this version does not read (refused when not empty).
_NOT_READ = ("joints", "parameters", "posterior", "placement", "groups")


# ------------------------------------------------------------------------------------------- names
def node_name(name: str, taken=()) -> str:
    """A permitted tree name made from a file name, free among ``taken`` (hytwin's rule).

    ``"/"`` becomes ``"_"``, leading and trailing blanks are removed, an empty result or ``"."``
    becomes ``"_"`` and ``".."`` becomes ``"__"``; a name already in ``taken`` gets the smallest free
    suffix ``_<n>``: ``node_name("a", {"a", "a_1"}) == "a_2"``.
    """
    if not isinstance(name, str):
        raise TypeError(f"node_name: a name (str) is expected, got {type(name).__name__}")
    out = name.replace(SEPARATOR, "_").strip()
    out = {"": "_", ".": "_", "..": "__"}.get(out, out)
    taken = set(taken)
    if out not in taken:
        return out
    i = 1
    while f"{out}_{i}" in taken:
        i += 1
    return f"{out}_{i}"


def _name(owner: str, value) -> str:
    if not isinstance(value, str) or not value or node_name(value) != value:
        raise ValueError(f"{owner}: {value!r} is not a permitted name (non-empty, no {SEPARATOR!r}, no "
                         "leading or trailing blank, not '.' or '..'); node_name() makes one")
    return value


def _optional_name(owner: str, value):
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{owner}: a non-empty name or None is expected, got {value!r}")
    return value


def _free_dict(owner: str, value) -> dict:
    if not isinstance(value, dict) or not all(isinstance(k, str) and k for k in value):
        raise TypeError(f"{owner}: a dict with non-empty string keys is expected")
    return value


# -------------------------------------------------------------------------------------------- zone
def _reference(kind: str, value):
    """None, a set name, a list of set names, or file ids (int array [n], or [n, 2] for faces)."""
    if value is None or isinstance(value, str):
        if isinstance(value, str) and not value:
            raise ValueError(f"Zone.{kind}: empty set name")
        return value
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value):
        if len(set(value)) != len(value):
            raise ValueError(f"Zone.{kind}: duplicate set names {list(value)}")
        return list(value)
    ids = np.asarray(value)
    if ids.dtype.kind not in "iu" or ids.size == 0:
        raise TypeError(f"Zone.{kind}: a set name, a list of set names or a non-empty integer id array "
                        f"is expected, got {value!r}")
    ids = ids.astype(np.int64)
    if kind == "faces":
        if ids.ndim != 2 or ids.shape[1] != 2:
            raise ValueError(f"Zone.faces: ids of shape [n, 2] (element, face) expected, got {ids.shape}")
        return np.unique(ids, axis=0)
    if ids.ndim != 1 or (ids < 1).any():
        raise ValueError(f"Zone.{kind}: 1-d ids >= 1 expected")
    return np.unique(ids)


@dataclass(eq=False)
class Zone:
    """What a part or an assembly occupies in the finite-element model. It names elements, nodes or faces.

    Parameters
    ----------
    elements, nodes, faces : str, list of str or array of int, optional
        The cells, the nodes and the facets (the surface of a contact or a pressure) of the zone: the **name** of a set
        of the mesh (an ``*ELSET``, a CMBLOCK, a gmsh physical group, ``PID_7``...), a list of names (their union), or
        file ids.
    excluded : str or list of str, optional
        Element sets whose cells the zone leaves out, for the parts that took cells from this one
        (`ProductTree.with_node` with ``take_from``). It needs ``elements`` and never names one of them. It leaves cells
        out, not nodes: the nodes on the cut belong to both parts. The mesh must hold these sets too (`Mesh.with_sets`).
    """

    elements: object = None
    nodes: object = None
    faces: object = None
    excluded: object = None

    def __post_init__(self):
        for kind in ZONE_KINDS:
            setattr(self, kind, _reference(kind, getattr(self, kind)))
        if all(getattr(self, kind) is None for kind in ZONE_KINDS):
            raise ValueError("empty Zone: give elements, nodes or faces (a node without zone has zone=None)")
        if isinstance(self.excluded, (list, tuple)) and not self.excluded:
            self.excluded = None
        if self.excluded is not None:
            if not (isinstance(self.excluded, str)
                    or isinstance(self.excluded, (list, tuple)) and all(isinstance(n, str) for n in self.excluded)):
                raise TypeError("Zone.excluded: element set names are expected (a name or a list of names)")
            excluded = _reference("excluded", self.excluded)
            if self.elements is None:
                raise ValueError("Zone.excluded: it leaves cells out of the elements; give elements")
            self.excluded = [excluded] if isinstance(excluded, str) else excluded
            own = set(self._element_names()) & set(self.excluded)
            if own:
                raise ValueError(f"Zone.excluded: {sorted(own)} are also its elements; the zone would leave "
                                 "out its own cells")

    def _element_names(self) -> list:
        """The element sets the zone names (empty when it has no elements or gives file ids)."""
        value = self.elements
        return [value] if isinstance(value, str) else list(value) if isinstance(value, list) else []

    def names(self) -> list:
        """Return ``[(kind, set name)]`` of the named sets, then the excluded element sets (kind ``"excluded"``).

        Returns
        -------
        list of tuple
            Empty when the zone holds ids only.
        """
        out = []
        for kind in ZONE_KINDS:
            value = getattr(self, kind)
            if isinstance(value, str):
                out.append((kind, value))
            elif isinstance(value, list):
                out.extend((kind, n) for n in value)
        return out + [("excluded", n) for n in self.excluded or []]


# --------------------------------------------------------------------------------------- tree nodes
@dataclass(eq=False)
class Part:
    """A part: a leaf of the product tree.

    Parameters
    ----------
    name : str
        Its name in the tree.
    definition : str, optional
        The name of the `PartDefinition` that it instantiates.
    zone : Zone, optional
        The cells and nodes it occupies.
    material : str, optional
        The name of its material. Default: that of its definition.
    properties : dict, optional
        Free data.
    metadata : dict, optional
        Free data.
    """

    name: str
    definition: str | None = None
    zone: Zone | None = None
    material: str | None = None
    properties: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    kind = "part"

    def __post_init__(self):
        _name("Part.name", self.name)
        if self.definition is not None:
            _name("Part.definition", self.definition)
        _check_node(self, "Part")


@dataclass(eq=False)
class Assembly:
    """An assembly: a node of the product tree that has children.

    Parameters
    ----------
    name : str
        Its name in the tree.
    children : list of Assembly or Part
        Its children, with unique names.
    zone : Zone, optional
        Its own zone, beside those of its children.
    material : str, optional
        The name of a material it gives.
    properties : dict, optional
        Free data.
    metadata : dict, optional
        Free data.
    """

    name: str
    children: list = field(default_factory=list)
    zone: Zone | None = None
    material: str | None = None
    properties: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    kind = "assembly"

    def __post_init__(self):
        _name("Assembly.name", self.name)
        _check_node(self, "Assembly")
        self.children = list(self.children)
        for child in self.children:
            if not isinstance(child, (Assembly, Part)):
                raise TypeError(f"Assembly {self.name!r}: children are Assembly or Part, got {type(child).__name__}")
        names = [c.name for c in self.children]
        doubles = sorted({n for n in names if names.count(n) > 1})
        if doubles:
            raise ValueError(f"Assembly {self.name!r}: duplicate child names {doubles}")


@dataclass(eq=False)
class PartDefinition:
    """What the instances of one part share (an Abaqus ``*Part``).

    Parameters
    ----------
    name : str
        The name that the parts give in their ``definition``.
    material : str, optional
        The name of the material of the instances that give none.
    properties : dict, optional
        Free data.
    metadata : dict, optional
        Free data.
    """

    name: str
    material: str | None = None
    properties: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        _name("PartDefinition.name", self.name)
        _optional_name("PartDefinition.material", self.material)
        _free_dict("PartDefinition.properties", self.properties)
        _free_dict("PartDefinition.metadata", self.metadata)


def _check_node(node, cls: str) -> None:
    if node.zone is not None and not isinstance(node.zone, Zone):
        raise TypeError(f"{cls}.zone: Zone or None expected, got {type(node.zone).__name__}")
    _optional_name(f"{cls}.material", node.material)
    _free_dict(f"{cls}.properties", node.properties)
    _free_dict(f"{cls}.metadata", node.metadata)


# --------------------------------------------------------------------------------------------- tree
@dataclass(eq=False)
class ProductTree:
    """The product structure: a root and the shared part definitions.

    The construction checks unique paths, the same object in two places, known definitions, and zones that would name a
    tree path. `check` checks the zones against a mesh.

    Parameters
    ----------
    root : Assembly or Part
        The product; a `Part` for a product of one part.
    definitions : dict, optional
        ``{name: PartDefinition}``.
    metadata : dict, optional
        Free data (what a reader did: ``by``, ``ignored_sets``...).
    """

    root: object
    definitions: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.root, (Assembly, Part)):
            raise TypeError(f"ProductTree.root: Assembly or Part expected, got {type(self.root).__name__}")
        _free_dict("ProductTree.definitions", self.definitions)
        for name, definition in self.definitions.items():
            if not isinstance(definition, PartDefinition) or definition.name != name:
                raise ValueError(f"ProductTree.definitions[{name!r}]: a PartDefinition of the same name is expected")
        _free_dict("ProductTree.metadata", self.metadata)
        self._index()

    def _index(self) -> None:
        self._nodes, self._parent, seen = {}, {}, {}
        stack = [(self.root.name, self.root, None)]
        while stack:
            path, node, parent = stack.pop()
            if id(node) in seen:
                raise ValueError(f"the same {type(node).__name__} object is at {seen[id(node)]!r} and {path!r} "
                                 "(a cycle, or a shared child): copy it with dataclasses.replace")
            seen[id(node)] = path
            if path in self._nodes:
                raise ValueError(f"two nodes at {path!r}: names are unique among the children of an assembly")
            self._nodes[path], self._parent[path] = node, parent
            if isinstance(node, Assembly):
                for child in node.children:
                    if not isinstance(child, (Assembly, Part)):
                        raise TypeError(f"{path!r}: children are Assembly or Part, got {type(child).__name__}")
                for child in reversed(node.children):        # popped in order: prefix order
                    stack.append((path + SEPARATOR + child.name, child, path))
        for path, node in self._nodes.items():
            if isinstance(node, Part) and node.definition is not None and node.definition not in self.definitions:
                raise ValueError(f"part {path!r}: unknown definition {node.definition!r}; "
                                 f"definitions: {sorted(self.definitions)}")
            for kind, name in (node.zone.names() if node.zone is not None else []):
                if name in self._nodes:
                    raise ValueError(f"{path!r}: its zone names {name!r} ({kind}), a path of the tree; "
                                     "a zone names sets of the mesh, never a tree node")

    # -- queries ----------------------------------------------------------------------------------
    def __contains__(self, path) -> bool:
        return isinstance(path, str) and path in self._nodes

    def node(self, path: str) -> Part | Assembly:
        """Return the node at the absolute ``path``.

        Parameters
        ----------
        path : str
            Absolute path. A wrong one raises ``KeyError`` naming the children of the nearest ancestor.

        Returns
        -------
        Part or Assembly
            The node itself, not a copy: to change the tree, use its ``with_`` methods.
        """
        if path in self._nodes:
            return self._nodes[path]
        ancestor = path if isinstance(path, str) else ""
        while ancestor and ancestor not in self._nodes:
            ancestor = ancestor.rpartition(SEPARATOR)[0]
        if not ancestor:
            raise KeyError(f"node {path!r}: paths start at the root {self.root.name!r}")
        raise KeyError(f"node {path!r} unknown; children of {ancestor!r}: {self.children(ancestor)}")

    def walk(self, under: str | None = None) -> list:
        """Return ``[(path, node)]`` of a subtree, in prefix order.

        Parameters
        ----------
        under : str, optional
            Path of the subtree root. Default None: the whole tree.

        Returns
        -------
        list of tuple
            ``(path, node)``, an assembly before its children.
        """
        top = self.root.name if under is None else under
        self.node(top)
        return [(p, n) for p, n in self._nodes.items() if p == top or p.startswith(top + SEPARATOR)]

    def paths(self, kind: str | None = None, under: str | None = None) -> list:
        """Return the paths of the nodes.

        Parameters
        ----------
        kind : {"assembly", "part"}, optional
            Default None: all nodes.
        under : str, optional
            Only the nodes under this path (itself included).

        Returns
        -------
        list of str
            Absolute paths, in prefix order: the names of the regions of `Setup`.
        """
        if kind not in (None, "assembly", "part"):
            raise ValueError(f"kind must be 'assembly', 'part' or None, got {kind!r}")
        return [p for p, n in self.walk(under) if kind is None or n.kind == kind]

    def parent(self, path: str) -> str | None:
        """Return the path of the parent of a node (None for the root).

        Parameters
        ----------
        path : str
            Path of the node.

        Returns
        -------
        str or None
            An absolute path.
        """
        self.node(path)
        return self._parent[path]

    def children(self, path: str) -> list:
        """Return the paths of the children of a node, in order (empty for a part).

        Parameters
        ----------
        path : str
            Path of the node.

        Returns
        -------
        list of str
            Absolute paths.
        """
        node = self.node(path)
        return [path + SEPARATOR + c.name for c in node.children] if isinstance(node, Assembly) else []

    def instances(self, definition: str) -> list:
        """Return the paths of the parts that instantiate ``definition``.

        Parameters
        ----------
        definition : str
            Name of a part definition.

        Returns
        -------
        list of str
            Absolute paths, in prefix order.
        """
        if definition not in self.definitions:
            raise KeyError(f"definition {definition!r} unknown; definitions: {sorted(self.definitions)}")
        return [p for p, n in self._nodes.items() if isinstance(n, Part) and n.definition == definition]

    def material(self, path: str) -> str | None:
        """Return the material of a node: its own, else that of its definition (None if none).

        Parameters
        ----------
        path : str
            Path of the node.

        Returns
        -------
        str or None
            The name of a material.
        """
        node = self.node(path)
        if node.material is None and isinstance(node, Part) and node.definition is not None:
            return self.definitions[node.definition].material
        return node.material

    def properties(self, path: str) -> dict:
        """Return a copy of the properties of a node: those of its definition, overridden by its own.

        Parameters
        ----------
        path : str
            Path of the node.

        Returns
        -------
        dict
            ``{name: value}``.
        """
        node = self.node(path)
        out = {}
        if isinstance(node, Part) and node.definition is not None:
            out.update(self.definitions[node.definition].properties)
        out.update(node.properties)
        return out

    def with_material(self, target: str, material: str | None) -> "ProductTree":
        """Return a copy of the tree where ``target`` has the material ``material``.

        Parameters
        ----------
        target : str
            A node path, or a definition name for all its instances. Both at once is refused as ambiguous.
        material : str or None
            Name of the material. None removes it.

        Returns
        -------
        ProductTree
            A new tree; this one does not change.
        """
        _optional_name("material", material)
        is_definition, is_node = target in self.definitions, target in self._nodes
        if is_definition and is_node:
            raise ValueError(f"with_material: {target!r} is both a node path and a definition name; rename one")
        if not is_definition:
            self.node(target)                                      # KeyError naming the children

        def change(tree):
            (tree.definitions[target] if is_definition else tree._nodes[target]).material = material
        return self._edited(change)

    def with_node(self, parent: str, node: Part | Assembly, take_from: Sequence[str] = ()) -> "ProductTree":
        """Return a copy of the tree where ``node`` is the last child of the assembly ``parent``.

        Parameters
        ----------
        parent : str
            Path of the assembly.
        node : Part or Assembly
            The new node (copied). Its name must be free among the children of ``parent``. Its zone names sets of the
            mesh (`Mesh.with_sets` adds new ones).
        take_from : sequence of str, default ()
            Paths of the nodes that give it its cells (a partition): their zones exclude its element sets, so that a
            cell changes part instead of belonging to two. An assembly takes nothing: add its parts one by one.

        Returns
        -------
        ProductTree
            A new tree; this one does not change.
        """
        if not isinstance(node, (Assembly, Part)):
            raise TypeError(f"with_node: a Part or an Assembly is expected, got {type(node).__name__}")
        self._assembly(parent, "with_node")
        if parent + SEPARATOR + node.name in self._nodes:
            raise ValueError(f"with_node: {parent!r} already has a child named {node.name!r}")
        givers = [take_from] if isinstance(take_from, str) else list(take_from)
        taken = node.zone._element_names() if node.zone is not None else []
        if givers:
            if not taken:
                raise ValueError("with_node: take_from needs the new node's zone to name element sets "
                                 "(Mesh.with_sets makes one)")
            if len(set(givers)) != len(givers):
                raise ValueError(f"with_node: take_from has duplicates: {givers}")
            for path in givers:
                giver = self.node(path)                                    # KeyError naming the children
                if giver.zone is None or giver.zone.elements is None:
                    raise ValueError(f"with_node: {path!r} has no element zone to take cells from")
            named = {n: p for p, other in self._nodes.items() if other.zone is not None
                     for n in other.zone._element_names()}
            shared = {n: named[n] for n in taken if n in named}
            if shared:
                raise ValueError(f"with_node: the sets {shared} are already the zones of these nodes; a part "
                                 "takes cells through a set of its own (Mesh.with_sets makes one)")
        added = copy.deepcopy(node)

        def change(tree):
            tree._nodes[parent].children.append(added)
            for path in givers:
                giver = tree._nodes[path]
                kept = giver.zone.excluded or []
                giver.zone = _with_excluded(giver.zone, kept + [n for n in taken if n not in kept])
        return self._edited(change)

    def with_group(self, parent: str, name: str, members: list) -> "ProductTree":
        """Return a copy of the tree where ``members`` move into a new sub-assembly ``name``.

        Parameters
        ----------
        parent : str
            Path of the assembly that holds them.
        name : str
            Name of the new assembly, which takes the place of the first member.
        members : list of str
            Paths of children of ``parent``. Their paths become ``parent/name/<member>``.

        Returns
        -------
        ProductTree
            A new tree; this one does not change.
        """
        _name("with_group: name", name)
        self._assembly(parent, "with_group")
        members = list(members)
        if not members:
            raise ValueError("with_group: give at least one member")
        children = self.children(parent)
        strangers = [m for m in members if m not in children]
        if strangers or len(set(members)) != len(members):
            raise ValueError(f"with_group: members must be distinct children of {parent!r}; "
                             f"not children: {strangers}; children: {children}")
        if parent + SEPARATOR + name in self._nodes and parent + SEPARATOR + name not in members:
            raise ValueError(f"with_group: {parent!r} already has a child named {name!r}")
        names = [m.rpartition(SEPARATOR)[2] for m in members]

        def change(tree):
            siblings = tree._nodes[parent].children
            moved = [c for c in siblings if c.name in names]
            moved.sort(key=lambda c: names.index(c.name))
            first = next(i for i, c in enumerate(siblings) if c.name in names)
            kept = [c for c in siblings if c.name not in names]
            kept.insert(first, Assembly(name, moved))
            tree._nodes[parent].children = kept
        return self._edited(change)

    def without(self, path: str, keep_children: bool = False) -> "ProductTree":
        """Return a copy of the tree without the node ``path`` and its subtree.

        Parameters
        ----------
        path : str
            Path of the node. The root stays; part definitions stay declared.
        keep_children : bool, default False
            Only the assembly goes; its children take its place in its parent (the inverse of `with_group`).

        Returns
        -------
        ProductTree
            A new tree; this one does not change.

        Notes
        -----
        The cells the node took (``take_from`` of `with_node`) go back to the nodes that gave them.
        """
        parent = self.parent(path)
        if parent is None:
            raise ValueError(f"without: {path!r} is the root; a tree keeps its root")
        gone = path.rpartition(SEPARATOR)[2]
        if keep_children:
            self._assembly(path, "without(keep_children=True)")
            siblings = {c.rpartition(SEPARATOR)[2] for c in self.children(parent)} - {gone}
            clash = sorted(siblings & {c.rpartition(SEPARATOR)[2] for c in self.children(path)})
            if clash:
                raise ValueError(f"without: {parent!r} already has children named {clash}")
        removed = {path} if keep_children else {p for p, _ in self.walk(path)}

        def change(tree):
            nodes = tree._nodes
            held = {n for p, node in nodes.items() if p not in removed and node.zone is not None
                    for n in node.zone._element_names()}
            for taker in sorted(removed):            # each one updates every zone, the removed ones too
                zone = nodes[taker].zone
                back = set() if zone is None else {n for n in zone._element_names() if n not in held}
                if not back:
                    continue
                for other, node in nodes.items():
                    if other == taker or node.zone is None or not back & set(node.zone.excluded or []):
                        continue
                    names = []
                    for n in node.zone.excluded:
                        for m in (zone.excluded or [] if n in back else [n]):
                            if m not in names:
                                names.append(m)
                    node.zone = _with_excluded(node.zone, names)
            kept = []
            for child in nodes[parent].children:
                if child.name != gone:
                    kept.append(child)
                elif keep_children:
                    kept.extend(child.children)
            nodes[parent].children = kept
        return self._edited(change)

    def _assembly(self, path: str, owner: str) -> None:
        if not isinstance(self.node(path), Assembly):
            raise ValueError(f"{owner}: {path!r} is a part; nodes are added under an assembly")

    def _edited(self, change) -> "ProductTree":
        """Deep copy, ``change(copy)`` on its nodes (looked up by path), then a new tree, checked."""
        tree = copy.deepcopy(self)
        change(tree)
        return ProductTree(tree.root, tree.definitions, tree.metadata)

    # -- zones in a mesh --------------------------------------------------------------------------
    def cells(self, path: str, mesh: Mesh) -> np.ndarray:
        """Return the indices of the mesh cells of a node: the element zones of its subtree.

        Parameters
        ----------
        path : str
            Path of the node.
        mesh : Mesh
            The mesh. The indices are in its global cell order, sorted and unique.

        Returns
        -------
        array of int
            Cell indices in the global order; empty for a node without element zone.
        """
        pieces = [_zone_indices(node.zone, "elements", mesh, p) for p, node in self.walk(path)]
        return np.unique(np.concatenate(pieces)) if pieces else np.zeros(0, np.int64)

    def part_index(self, mesh: Mesh) -> tuple:
        """Return ``(paths, index)``: the paths of the parts, and the position of the part of every cell.

        Parameters
        ----------
        mesh : Mesh
            The mesh. A cell in several parts (see `check`) takes the first in the order of the tree.

        Returns
        -------
        tuple
            ``paths``, a list of str, and ``index`` [n_cells], -1 for a cell in no part.
        """
        paths = self.paths("part")
        index = np.full(mesh.n_cells, -1, dtype=np.int64)
        for i in reversed(range(len(paths))):                  # the first part of the tree is written last
            index[self.cells(paths[i], mesh)] = i
        return paths, index

    def material_index(self, mesh: Mesh) -> tuple:
        """Return ``(names, index)``: the materials of the parts, and for every cell the position of its material.

        Parameters
        ----------
        mesh : Mesh
            The mesh. Raises when a cell belongs to two parts with different materials. Index -1: no part or no
            material.

        Returns
        -------
        tuple
            ``names``, a list of str, and ``index`` [n_cells].
        """
        names, index = [], np.full(mesh.n_cells, -1, dtype=np.int64)
        for path in self.paths("part"):
            material = self.material(path)
            cells = self.cells(path, mesh)
            if material is None or cells.size == 0:
                continue
            if material not in names:
                names.append(material)
            m = names.index(material)
            clash = cells[(index[cells] >= 0) & (index[cells] != m)]
            if clash.size:
                raise ValueError(f"part {path!r} ({material!r}) shares {clash.size} cells with another part of "
                                 f"material {names[index[clash[0]]]!r}; ProductTree.check lists overlaps")
            index[cells] = m
        return names, index

    def check(self, mesh: Mesh) -> list:
        """Return what does not fit between the tree and ``mesh``, one sentence each (empty: consistent).

        Parameters
        ----------
        mesh : Mesh
            The mesh to check the tree against.

        Returns
        -------
        list of str
            Unknown set names or ids, cells in two parts, cells in no part, parts without cells. Face zones are resolved
            against the facet sets (`Mesh.facet_sets`) or, given as file ids (element id, face), against the cell ids;
            their problems hide no other check. Link cells (springs, bushes, dampers, gaps) are not counted as cells in
            no part.
        """
        problems, blocking = [], False
        sets = {"nodes": mesh.node_sets, "faces": mesh.facet_sets}
        for path, node in self._nodes.items():
            for kind, name in (node.zone.names() if node.zone is not None else []):
                if name not in sets.get(kind, mesh.element_sets):
                    label = {"excluded": "excluded element", "faces": "facet"}.get(kind, kind[:-1])
                    problems.append(f"{path!r}: {label} set {name!r} is unknown to the mesh")
                    blocking = blocking or kind != "faces"          # the cells do not depend on the faces
            if node.zone is not None and isinstance(node.zone.faces, np.ndarray):
                try:
                    _zone_indices(node.zone, "faces", mesh, path)
                except (KeyError, ValueError) as error:
                    problems.append(str(error.args[0]) if error.args else str(error))
        if blocking:
            return problems
        count = np.zeros(mesh.n_cells, dtype=np.int64)
        for path in self.paths("part"):
            try:
                cells = self.cells(path, mesh)
            except (KeyError, ValueError) as error:
                problems.append(str(error.args[0]) if error.args else str(error))
                continue
            if cells.size == 0:
                problems.append(f"part {path!r} has no cell in the mesh (nothing to compute)")
            count[cells] += 1
        if (count > 1).any():
            problems.append(f"{int((count > 1).sum())} cells belong to several parts, e.g. cells "
                            f"{np.flatnonzero(count > 1)[:5].tolist()}")
        alone = (count == 0) & ~_link_cells(mesh)
        if alone.any():
            problems.append(f"{int(alone.sum())} cells belong to no part, e.g. cells "
                            f"{np.flatnonzero(alone)[:5].tolist()}")
        return problems

    # -- mapping (JSON / YAML) --------------------------------------------------------------------
    def to_mapping(self) -> dict:
        """Return the tree as plain data (lists, strings, numbers).

        Returns
        -------
        dict
            JSON-ready; `from_mapping` reads it back.
        """
        return {"root": _node_mapping(self.root),
                "definitions": {n: {k: copy.deepcopy(getattr(d, k)) for k in ("material", "properties", "metadata")}
                                for n, d in self.definitions.items()},
                "metadata": copy.deepcopy(self.metadata)}

    @classmethod
    def from_mapping(cls, mapping: dict) -> "ProductTree":
        """Rebuild a tree from the data of `to_mapping`.

        Parameters
        ----------
        mapping : dict
            A node is an assembly when it has a ``"children"`` key.

        Returns
        -------
        ProductTree
            The tree, checked as at its construction.
        """
        if not isinstance(mapping, dict) or "root" not in mapping:
            raise ValueError("a mapping with a 'root' key is expected")
        _not_read("tree", mapping)
        definitions = {name: PartDefinition(name, **copy.deepcopy(body or {}))
                       for name, body in (mapping.get("definitions") or {}).items()}
        return cls(_node_from_mapping(mapping["root"]), definitions, copy.deepcopy(mapping.get("metadata") or {}))

    @classmethod
    def from_deck(cls, deck: DeckData, by: str = "auto", root: str | None = None) -> "ProductTree":
        """Build the tree that a mesh file describes.

        Parameters
        ----------
        deck : DeckData
            A file read by ``exchange.read_deck``.
        by : {"auto", "instances", "properties", "sets"}, default "auto"
            What makes the parts: ``"auto"`` takes the Abaqus assembly, else the instances, else the property groups,
            else one part per element set.
        root : str, optional
            Name of a root created above everything.

        Returns
        -------
        ProductTree
            Its zones name the sets of ``Mesh.from_deck(deck)``.

        Notes
        -----
        ``tree.metadata`` records the mode applied (``"by"``), the element sets that made no part, the elements in no
        part and the link elements not read as joints.
        """
        from dyna_jax.model._product_deck import read_tree
        return read_tree(cls, deck, by, root)


# ---------------------------------------------------------------------------------------- helpers
#: Neutral types of link elements: they never make the matter of a part (joints come later).
LINK_ELEMENT_TYPES = frozenset({"spring", "spring1", "bush", "bush1", "damper", "damper1", "gap"})


def _link_cells(mesh) -> np.ndarray:
    """Mask of the mesh cells whose type is a link element, in the global cell order."""
    return np.concatenate([np.full(conn.shape[0], cell_type in LINK_ELEMENT_TYPES)
                           for cell_type, conn in mesh.cells.items()])


def _zone_indices(zone, kind: str, mesh, where: str) -> np.ndarray:
    """Cell (``kind="elements"``, without the excluded sets) or node indices of a zone in ``mesh``, or its facets
    (``kind="faces"``): rows (cell, side) [f, 2] of the facet sets of the mesh, or of the file ids (element id,
    face) of the zone."""
    from dyna_jax.model.mesh import _file_facets, _indices

    value = None if zone is None else getattr(zone, kind)
    if value is None:
        return np.zeros((0, 2) if kind == "faces" else 0, np.int64)
    sets = {"elements": mesh.element_sets, "nodes": mesh.node_sets, "faces": mesh.facet_sets}[kind]
    if isinstance(value, np.ndarray):
        file_ids = mesh.node_ids if kind == "nodes" else mesh.cell_ids
        if file_ids is None:
            label = "node" if kind == "nodes" else "cell"
            raise ValueError(f"{where}: its zone gives file ids, but the mesh has no {label} ids")
        if kind == "faces":
            return _file_facets(mesh.cells, file_ids, value, f"{where} (faces)")
        out = _indices(file_ids, value, f"{where} ({kind})")
    elif kind == "faces":
        return np.unique(np.concatenate([_named_set(sets, name, kind, where)
                                         for name in ([value] if isinstance(value, str) else value)]), axis=0)
    else:
        out = np.unique(np.concatenate([_named_set(sets, name, kind, where)
                                        for name in ([value] if isinstance(value, str) else value)]))
    if kind == "elements" and zone.excluded:
        gone = np.concatenate([_named_set(sets, name, kind, where) for name in zone.excluded])
        out = np.setdiff1d(out, gone)
    return out


def _named_set(sets: dict, name: str, kind: str, where: str) -> np.ndarray:
    if name not in sets:
        label = "facet" if kind == "faces" else kind[:-1]
        raise KeyError(f"{where}: {label} set {name!r} unknown to the mesh")
    return sets[name]


def _with_excluded(zone, names: list):
    """A new zone like ``zone`` that excludes the element sets ``names`` (none: None)."""
    return Zone(elements=zone.elements, nodes=zone.nodes, faces=zone.faces, excluded=names or None)


def _zone_mapping(zone):
    if zone is None:
        return None
    return {k: (v.tolist() if isinstance(v, np.ndarray) else copy.copy(v))
            for k in (*ZONE_KINDS, "excluded") if (v := getattr(zone, k)) is not None}


def _node_mapping(node) -> dict:
    body = {"name": node.name}
    if isinstance(node, Assembly):
        body["children"] = [_node_mapping(c) for c in node.children]
    elif node.definition is not None:
        body["definition"] = node.definition
    for key in ("zone", "material", "properties", "metadata"):
        value = _zone_mapping(node.zone) if key == "zone" else copy.deepcopy(getattr(node, key))
        if value not in (None, {}):
            body[key] = value
    return body


def _node_from_mapping(body):
    if not isinstance(body, dict) or "name" not in body:
        raise ValueError(f"a node mapping with a 'name' key is expected, got {body!r}")
    _not_read(f"node {body.get('name')!r}", body)
    zone = body.get("zone")
    if isinstance(zone, str):
        zone = Zone(elements=zone)
    elif isinstance(zone, dict):
        zone = Zone(**{k: (np.asarray(v, np.int64) if isinstance(v, list) and v and not isinstance(v[0], str)
                           else v) for k, v in zone.items()})
    common = {"zone": zone, "material": body.get("material"),
              "properties": copy.deepcopy(body.get("properties") or {}),
              "metadata": copy.deepcopy(body.get("metadata") or {})}
    if "children" in body:
        return Assembly(body["name"], [_node_from_mapping(c) for c in body["children"]], **common)
    return Part(body["name"], body.get("definition"), **common)


def _not_read(where: str, body: dict) -> None:
    present = [k for k in _NOT_READ if body.get(k) not in (None, [], {})]
    if present:
        raise ValueError(f"{where}: {present} are not read by this version of dyna_jax (joints, parameter "
                         "groups, posteriors and placements come later)")
