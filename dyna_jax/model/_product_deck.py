"""`ProductTree.from_deck`: the product tree a mesh file describes (ported from hytwin's ``read_product``).

Only `dyna_jax.exchange.DeckData` is read, never a file format: each mesh reader already wrote what its
format says of the structure (``assemblies``, ``instances``, ``element_sets``, ``ElementBlock.property``).
Rules, as in hytwin (WP83), without joints, ground part, client rule or placements:

* **mode** ``by="auto"``: the hierarchy of ``deck.assemblies`` if any (Abaqus ``*Assembly``,
  HyperMesh components, Ansys CMGRP), else one part per instance, else one part per property group of
  the non-link blocks (``PID_n``, ``SECNUM_n``), else one part per element set;
* **root**: given ``root`` -> a created root of that name; else the deck's single root assembly; else
  a created root named after the file (``"model"`` without path). Its name is made free among the set
  names of the deck (a zone names sets, never tree paths);
* **assemblies**: a member is an assembly, an instance or an element set; an unknown member, a member
  cited twice, an assembly named like an instance or an element set, and a cycle are refused;
* **instance part** ``I``: ``Part(I, definition=<its *Part>, zone=Zone(elements=I[, nodes=I]))``; one
  `PartDefinition` per ``*Part``; the instance translation and rotation are kept in
  ``metadata["instance"]`` (the mesh is already in global coordinates);
* an element set with no element of the deck (``"empty"``), or only link elements
  (``"link_elements"``), makes no part. Parts never overlap, so among the candidate sets (in
  ``"sets"`` mode, all of them; in ``"assemblies"`` mode, the element sets of the whole tree):
  an ``"aggregate"`` makes no part: a set holding two others or more that cover more than half of its
  elements (a group of bodies, a catch-all such as ``ALL``; a body with small contact zones inside is
  not one); then a set strictly inside another kept one makes none either (``"subset"``: a contact
  zone inside its body, the outer set is the part). Departures from hytwin, where they overlapped.
  ``metadata["ignored_sets"]`` says why; the element sets that a reader added for the cards of the setup of the
  file (``read_deck(..., setup=True)``: ``deck.setup["sets"]["element"]``, the elements of a load) are no candidates
  (``"setup"``: a part is never made of a load; decision ``docs/decisions/2026-12-04-deck-setup.md``);
* names pass through `node_name` within their assembly (the file name stays in
  ``metadata["deck_name"]``); zones always cite the file name;
* ``properties["property"]``: the property group(s) of the part's non-link elements;
* ``metadata``: ``by``, ``ignored_sets``, ``unassigned_elements`` (count and first ids of the elements
  in no part), ``link_elements`` (count of spring, bush, damper and gap elements, not read as joints).
"""
from __future__ import annotations

from pathlib import PurePath

from dyna_jax.model.product import LINK_ELEMENT_TYPES, Assembly, Part, PartDefinition, Zone, node_name

BY_CHOICES = ("auto", "instances", "properties", "sets")
FIRST_IDS = 10


def read_tree(cls, deck, by: str = "auto", root: str | None = None):
    from dyna_jax.exchange.deck import DeckData

    if not isinstance(deck, DeckData):
        raise TypeError(f"ProductTree.from_deck: a DeckData is expected, got {type(deck).__name__}")
    if by not in BY_CHOICES:
        raise ValueError(f"ProductTree.from_deck: by={by!r} unknown; choose among {BY_CHOICES}")
    if root is not None and (not isinstance(root, str) or node_name(root) != root):
        raise ValueError(f"ProductTree.from_deck: root={root!r} is not a permitted name")
    return _Reader(deck, _mode(deck, by), root).read(cls)


def _has_property_groups(deck) -> bool:
    return any(b.property is not None and b.type not in LINK_ELEMENT_TYPES for b in deck.elements)


def _mode(deck, by: str) -> str:
    if by == "auto":
        if deck.assemblies:
            return "assemblies"
        if deck.instances:
            return "instances"
        return "properties" if _has_property_groups(deck) else "sets"
    missing = {"instances": not deck.instances, "properties": not _has_property_groups(deck),
               "sets": not deck.element_sets}[by]
    if missing:
        what = {"instances": "instance", "properties": "property group", "sets": "element set"}[by]
        raise ValueError(f"ProductTree.from_deck: by={by!r}, but the deck has no {what}; choose by='auto'")
    return by


class _Node:
    """A tree node under construction."""

    def __init__(self, deck_name: str, assembly: bool = False):
        self.deck_name, self.name, self.assembly = deck_name, deck_name, assembly
        self.children, self.zone = [], None
        self.definition_deck, self.definition = None, None
        self.metadata, self.properties = {}, {}


class _Reader:
    def __init__(self, deck, mode: str, root: str | None):
        self.deck, self.mode, self.root_option = deck, mode, root
        self.all, self.links, self.property_of = set(), set(), {}
        for b in deck.elements:
            block = b.ids.tolist()
            self.all.update(block)
            if b.type in LINK_ELEMENT_TYPES:
                self.links.update(block)
            elif b.property is not None:
                self.property_of.update(dict.fromkeys(block, b.property))
        self.property_order = list(dict.fromkeys(b.property for b in deck.elements
                                                 if b.property is not None and b.type not in LINK_ELEMENT_TYPES))
        self.ignored, self._roots, self.skipped = {}, None, {}

    # -- sets -------------------------------------------------------------------------------------
    def known(self, name: str) -> set:
        ids = self.deck.element_sets.get(name)
        return set() if ids is None else set(ids.tolist()) & self.all

    def zone_elements(self, zone) -> set:
        if zone is None or zone.elements is None:
            return set()
        names = [zone.elements] if isinstance(zone.elements, str) else zone.elements
        return set().union(*(self.known(n) for n in names))

    def reason(self, name: str):
        elements = self.known(name)
        if not elements:
            return "empty"
        return "link_elements" if elements <= self.links else None

    def overlapping(self, names) -> dict:
        """Why each of the element sets ``names`` makes no part (absent: it makes one): ``"empty"``,
        ``"link_elements"``, then among the others ``"aggregate"`` and ``"subset"`` (see the module)."""
        out, contents = {}, {}
        for name in dict.fromkeys(names):
            elements = self.known(name)
            reason = "empty" if not elements else "link_elements" if elements <= self.links else None
            if reason:
                out[name] = reason
            else:
                contents[name] = elements
        for name, elements in contents.items():
            inside = [c for o, c in contents.items() if o != name and c < elements]
            if len(inside) >= 2 and 2 * len(set().union(*inside)) > len(elements):
                out[name] = "aggregate"
        kept = {n: c for n, c in contents.items() if n not in out}
        out.update({n: "subset" for n, c in kept.items() if any(o != n and c < kept[o] for o in kept)})
        return out

    def add_set(self, node: _Node, name: str, skipped: dict | None = None) -> None:
        """A part for the element set ``name`` under ``node``, unless the set is ignored (and why);
        ``skipped``: the reasons of `overlapping`, when the caller computed them."""
        reason = skipped.get(name) if skipped is not None else self.reason(name)
        if reason is None:
            part = _Node(name)
            part.zone = Zone(elements=name)
            node.children.append(part)
        else:
            self.ignored[name] = reason

    # -- construction -----------------------------------------------------------------------------
    def read(self, cls):
        root = self.make_root()
        self.populate(root)
        self.rename(root)
        definitions = self.make_definitions(root)
        covered = set()
        for part in (n for n in _prefix(root) if not n.assembly):
            elements = self.zone_elements(part.zone)
            covered |= elements
            groups = [p for p in self.property_order if p in {self.property_of.get(e) for e in elements}]
            if groups:
                part.properties["property"] = groups[0] if len(groups) == 1 else groups
        unassigned = sorted(self.all - covered - self.links)
        metadata = {"by": self.mode, "ignored_sets": dict(self.ignored),
                    "unassigned_elements": {"count": len(unassigned), "first": unassigned[:FIRST_IDS]},
                    "link_elements": {"count": len(self.links),
                                      "note": "spring, bush, damper and gap elements are not read as joints yet"}}
        return cls(_build(root), definitions, metadata)

    def deck_stem(self) -> str:
        path = self.deck.source.get("path")
        stem = PurePath(path).stem if isinstance(path, str) else ""
        return stem or "model"

    def root_assemblies(self) -> list:
        """Root assemblies of the deck (members of no other), after the structure checks."""
        if self._roots is not None:
            return self._roots
        assemblies, deck = self.deck.assemblies, self.deck
        clashes = sorted(a for a in assemblies if a in deck.instances or a in deck.element_sets)
        if clashes:
            raise ValueError(f"assemblies named like an instance or an element set: {clashes}; rename them")
        cited = {}
        for members in assemblies.values():
            for member in members:
                cited[member] = cited.get(member, 0) + 1
        doubles = [m for m, k in cited.items() if k > 1]
        if doubles:
            raise ValueError(f"members cited several times in the assemblies of the deck: {doubles}")
        roots = [name for name in assemblies if name not in cited]
        reached, stack = set(), list(roots)
        while stack:
            name = stack.pop()
            if name not in reached:
                reached.add(name)
                stack.extend(m for m in assemblies[name] if m in assemblies)
        cycle = [name for name in assemblies if name not in reached]
        if cycle:
            raise ValueError(f"assemblies in a cycle (no root reaches them): {cycle}")
        self._roots = roots
        return roots

    def make_root(self) -> _Node:
        taken = set(self.deck.node_sets) | set(self.deck.element_sets) | set(self.deck.surfaces)
        name = self.root_option or self.deck_stem()
        self.root_deck = None
        if self.root_option is None and self.mode == "assemblies":
            roots = self.root_assemblies()
            if len(roots) == 1:
                self.root_deck = name = roots[0]
        root = _Node(name, assembly=True)
        root.name = node_name(name, taken)
        if root.name != name:
            root.metadata["deck_name"] = name
        return root

    def populate(self, root: _Node) -> None:
        deck = self.deck
        if self.mode == "assemblies":
            self.skipped = self.overlapping([m for members in deck.assemblies.values() for m in members
                                             if m not in deck.assemblies and m not in deck.instances
                                             and m in deck.element_sets])
            if self.root_deck is not None:
                self.members(root, self.root_deck)
            else:
                for name in self.root_assemblies():
                    child = _Node(name, assembly=True)
                    root.children.append(child)
                    self.members(child, name)
        elif self.mode == "instances":
            root.children += [self.instance_part(name) for name in deck.instances]
        elif self.mode == "properties":
            for name in self.property_order:
                if name not in deck.element_sets:
                    raise ValueError(f"property group {name!r} is missing from the element sets of the deck")
                self.add_set(root, name)
        else:
            added = set(deck.setup["sets"]["element"]) if deck.setup is not None else set()
            candidates = [name for name in deck.element_sets if name not in added]
            self.ignored.update(dict.fromkeys((name for name in deck.element_sets if name in added), "setup"))
            skipped = self.overlapping(candidates)
            for name in candidates:
                self.add_set(root, name, skipped)

    def members(self, node: _Node, deck_name: str) -> None:
        for member in self.deck.assemblies[deck_name]:
            if member in self.deck.assemblies:
                child = _Node(member, assembly=True)
                node.children.append(child)
                self.members(child, member)
            elif member in self.deck.instances:
                node.children.append(self.instance_part(member))
            elif member in self.deck.element_sets:
                self.add_set(node, member, self.skipped)
            else:
                raise ValueError(f"member {member!r} of assembly {deck_name!r} is neither an assembly, an "
                                 "instance nor an element set of the deck")

    def instance_part(self, name: str) -> _Node:
        instance = self.deck.instances.get(name)
        if not isinstance(instance, dict) or not isinstance(instance.get("part"), str):
            raise ValueError(f"instance {name!r}: no 'part' key (the *Part it instantiates)")
        if name not in self.deck.element_sets:
            raise ValueError(f"instance {name!r}: no element set of that name in the deck")
        part = _Node(name)
        part.definition_deck = instance["part"]
        part.zone = Zone(elements=name, nodes=name) if name in self.deck.node_sets else Zone(elements=name)
        placement = {k: list(instance[k]) for k in ("translation", "rotation") if instance.get(k) is not None}
        if placement:
            part.metadata["instance"] = placement
        return part

    def rename(self, node: _Node) -> None:
        taken = set()
        for child in node.children:
            child.name = node_name(child.deck_name, taken)
            if child.name != child.deck_name:
                child.metadata["deck_name"] = child.deck_name
            taken.add(child.name)
            if child.assembly:
                self.rename(child)

    def make_definitions(self, root: _Node) -> dict:
        definitions, by_part = {}, {}
        for node in _prefix(root):
            if node.assembly or node.definition_deck is None:
                continue
            deck_name = node.definition_deck
            if deck_name not in by_part:
                name = node_name(deck_name, definitions)
                by_part[deck_name] = name
                definitions[name] = PartDefinition(name, metadata={} if name == deck_name else {"deck_name": deck_name})
            node.definition = by_part[deck_name]
        return definitions


def _prefix(node: _Node) -> list:
    out = [node]
    for child in node.children:
        out += _prefix(child)
    return out


def _build(node: _Node):
    common = {"zone": node.zone, "properties": node.properties, "metadata": node.metadata}
    if node.assembly:
        return Assembly(node.name, [_build(c) for c in node.children], **common)
    return Part(node.name, node.definition, **common)
