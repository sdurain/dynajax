"""The model setup of an Abaqus ``.inp`` deck, as the plain data of ``DeckData.setup`` (``read_deck(..., setup=True)``).

Private to the Abaqus reader (``exchange/_abaqus.py`` calls `translate` once the mesh, its sets and its surfaces are
read): the keyword names of the format stay here, never in the API nor in a name the reader creates (decision
``docs/decisions/2026-12-04-deck-setup.md``, its rules and its table "Abaqus .inp"; what this module reads, its
conventions and its limits: ``docs/decisions/2026-12-04-abaqus-setup-reader.md``). Each keyword it translates becomes
declarations of ``dyna_jax.model.Setup`` (``kind``, ``name``, the descriptors, ``values``, ``source``) and leaves
``unsupported``; the others stay there, with what dyna_jax does of them and the task that would take them.

What is read (the keyword names of the format, from its public keywords reference):

* ``*MATERIAL`` with ``*ELASTIC`` (isotropic; ``TYPE=ENGINEERING CONSTANTS``: E1, E2, E3, nu12, nu13, nu23, G12,
  G13, G23, the orthotropic law in the global axes), ``*DENSITY`` and ``*DAMPING, ALPHA=, BETA=`` (the
  ``damping_mass`` and ``damping_stiffness`` of the material); its cells are the ``ELSET`` of the ``*SOLID SECTION``
  that name it (in a part: ``<instance>.<ELSET>`` for each instance of the part). A ``*PLASTIC`` is not read
  (dyna_jax has no plasticity): it is reported, and its material is declared with its elastic constants. A section on
  planar continuum elements also declares ``elements_<ELSET>`` with their hypothesis and the thickness of its first
  data line (1 by default).
* ``*BOUNDARY`` (a node, a set or ``<instance>.<n>``; first dof, last dof, magnitude, or a type: ``ENCASTRE``,
  ``PINNED``, ``XSYMM``...; in a planar model the dof 3 held at zero is moot): ``displacement``; ``AMPLITUDE=``: a
  path.
* ``*CLOAD`` (the value on each node of a set): ``force``; ``*DLOAD`` ``P1`` to ``P6`` (the faces by
  ``FACE_LABELS``, ``EDGE_LABELS`` for the planar elements) and ``GRAV`` (the magnitude times the direction):
  ``pressure`` and ``gravity`` (its components that are not zero); ``*DSLOAD`` ``P``: ``pressure``.
* ``*AMPLITUDE`` (tabular, linear between its points), ``*STEP`` with ``*STATIC``, ``*FREQUENCY``, ``*DYNAMIC``:
  ``steps[k]``, its path and its times. Supports and loads propagate from a general step to the next one; in a
  step, ``OP=MOD`` (the default) replaces those of the same keyword on the same dofs (by components when it gives
  some components of every node of an earlier one), its static ramp starting from their value at the end of the
  previous step; ``OP=NEW`` removes those in effect before the step, its loads ramped down to zero over a static
  step. A linear perturbation step (``*FREQUENCY``, ``PERTURBATION``) takes the supports of its base state and its
  own loads, and neither advances the time nor passes its changes to the next step.
* ``*INITIAL CONDITIONS, TYPE=VELOCITY``: ``initial_velocity``; ``*EQUATION``: ``constraint`` (the first term the
  slave, as in the format).
* ``*CONTACT PAIR`` (its first surface the slave, the second the master) with its ``*SURFACE INTERACTION``,
  ``*SURFACE BEHAVIOR`` (hard: ``method="augmented"``) and ``*FRICTION``: ``contact``.

The nodes of a ``*TRANSFORM`` (their dofs are along the axes of a system, `Sets.refuse_turned`): a support, a load or an
equation on one of them is reported, not declared (but a support whose translations are all zero, the same in any
axes); its rectangular system is in ``DeckData.frames``, for ``frame=``. An initial velocity is along the global axes
whatever the transformation (keywords reference, ``*INITIAL CONDITIONS``, TYPE=VELOCITY): declared.

The regions: a set or a surface of the deck by its name (case ignored, as the format; the name as ``DeckData``
stores it); the node or element numbers written in a card, a set added to the deck under the name of the
declaration (``<declaration>_<t>`` for the t-th term of a constraint). The values of one keyword are grouped by
region and value: one declaration per distinct value, so that each value is a number, as a path takes it.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from dyna_jax.exchange.deck import SETUP_SCHEMA

_log = logging.getLogger("dyna_jax.exchange")

#: The components of the translations (dofs 1 to 3 of the format).
_LETTERS = ("x", "y", "z")
#: The types of ``*ELASTIC`` of a material with axes: the orientation of its section, not read, is said at WARNING
#: level (task T03.4: in the global axes otherwise).
_ANISOTROPIC = frozenset({"ENGINEERING CONSTANTS", "ORTHOTROPIC", "ANISOTROPIC", "LAMINA"})
#: The types of support of ``*BOUNDARY``: the dofs that each one holds at zero (the keywords reference of the format).
_BOUNDARY_TYPES = {"ENCASTRE": (1, 2, 3, 4, 5, 6), "PINNED": (1, 2, 3), "XSYMM": (1, 5, 6), "YSYMM": (2, 4, 6),
                   "ZSYMM": (3, 4, 5), "XASYMM": (2, 3, 4), "YASYMM": (1, 3, 5), "ZASYMM": (1, 2, 6)}
#: The continuum element families of the format (the solids and the planar solids): their nodes carry
#: translations only, so that a rotation held on them is moot.
_CONTINUUM = ("C3D", "CPE", "CPS", "CAX")
#: The rigid elements of the format (a meshed rigid surface).
_RIGID_TYPES = ("R3D3", "R3D4")
#: The keywords of a step that define its procedure, and the analysis of dyna_jax of each.
_PROCEDURES = {"STATIC": "static", "FREQUENCY": "modal", "DYNAMIC": "transient"}
#: Other procedures of the format: a step of one of them is not read.
_OTHER_PROCEDURES = frozenset({
    "BUCKLE", "HEAT TRANSFER", "COUPLED TEMPERATURE-DISPLACEMENT", "COUPLED THERMAL-ELECTRICAL", "VISCO",
    "STEADY STATE DYNAMICS", "MODAL DYNAMIC", "RANDOM RESPONSE", "RESPONSE SPECTRUM", "COMPLEX FREQUENCY",
    "SOILS", "GEOSTATIC", "MASS DIFFUSION", "ELECTROMAGNETIC", "DYNAMIC TEMPERATURE-DISPLACEMENT",
    "SUBSTRUCTURE GENERATE", "MATRIX GENERATE", "ANNEAL"})
#: The procedures of linear perturbation of the format: their steps do not advance the time, and the next general step
#: continues the last general one.
_PERTURBATIONS = frozenset({"FREQUENCY", "BUCKLE", "COMPLEX FREQUENCY", "MODAL DYNAMIC", "RANDOM RESPONSE",
                            "RESPONSE SPECTRUM", "STEADY STATE DYNAMICS", "SUBSTRUCTURE GENERATE", "MATRIX GENERATE"})
#: The sub-options of a ``*SURFACE INTERACTION`` (they follow it and belong to it).
_INTERACTION_OPTIONS = frozenset({"SURFACE BEHAVIOR", "FRICTION", "CONTACT DAMPING", "GAP CONDUCTANCE",
                                  "GAP HEAT GENERATION", "GAP RADIATION", "COHESIVE BEHAVIOR", "DAMAGE INITIATION",
                                  "DAMAGE EVOLUTION", "SURFACE INTERACTION"})
#: The keywords of the outputs and the solver options: nothing to declare (as without ``setup=True``).
_OUTPUTS = frozenset({"HEADING", "PREPRINT", "RESTART", "OUTPUT", "NODE OUTPUT", "ELEMENT OUTPUT", "CONTACT OUTPUT",
                      "ENERGY OUTPUT", "NODE PRINT", "EL PRINT", "NODE FILE", "EL FILE", "MONITOR", "CONTACT PRINT",
                      "CONTACT FILE", "CONTROLS", "SOLVER CONTROLS", "PRINT", "FILE FORMAT"})

#: The reasons of the keywords that stay reported (what dyna_jax does of them, and the task that would take them).
_REASONS = {
    "PLASTIC": ("plasticity: not read (dyna_jax has no plasticity: a material is declared with its elastic constants "
                "alone)"),
    "COUPLING": ("coupling of a reference node: not read until T05.2 (Setup.connection); its reference node is in "
                 "no cell, and the supports on it wait for it"),
    "KINEMATIC": "the kind of a coupling: not read until T05.2 (Setup.connection, kind='rigid')",
    "DISTRIBUTING": "the kind of a coupling: not read until T05.2 (Setup.connection, kind='mean')",
    "RIGID BODY": "rigid body: not read until T05.2 (Setup.connection) on cells that dyna_jax computes",
    "TIE": "tie of two surfaces: not read until T05.3 (Setup.bond)",
    "SURFACE SMOOTHING": ("the smoothing of a contact surface: not read (dyna_jax pairs the nodes with the facets of "
                          "the mesh; no task)"),
    "ORIENTATION": ("the axes of a material: not read (the frames of a deck are the tasks T12.2 to T12.4; give them "
                    "by Setup.frame and Setup.assign(material, cells, frame=))"),
    "SPRING": "spring values: not read until T04.2", "DASHPOT": "dashpot values: not read until T04.2",
    "MASS": "point masses: not read until T04.2", "ROTARY INERTIA": "inertias: not read until T04.2 and T04.3",
    "SHELL SECTION": "shell section: not read until T04.4 (shells)",
    "SHELL GENERAL SECTION": "shell section: not read until T04.4 (shells)",
    "MEMBRANE SECTION": "membrane section: not read until T04.4",
    "BEAM SECTION": "beam section: not read until T04.6 (beams)",
    "BEAM GENERAL SECTION": "beam section: not read until T04.6 (beams)",
    "DAMAGE INITIATION": "damage: not read (no task)", "DAMAGE EVOLUTION": "damage: not read (no task)",
    "EXPANSION": "thermal expansion: not read until T06.2",
    "CONDUCTIVITY": "conductivity: not read until T10.1", "SPECIFIC HEAT": "specific heat: not read until T10.1",
    "MPC": "multi-point constraint: not read (Setup.constraint takes linear relations: *EQUATION)",
}
_OUTPUT_REASON = "output request or solver option: nothing to declare"
_DEFAULT = "card not read by the setup reader of dyna_jax: declare it with dyna_jax.model.Setup if it matters"


@dataclass
class _Card:
    """A keyword handed to the translator: the `Keyword`, its scope (None: the model, a flat deck or the
    assembly; ``("part", part key)``; ``("instance", name)``), and the key (upper case) of the material it belongs
    to (a material option), as the first pass of the reader found it."""

    kw: object
    scope: object
    material: str | None = None


@dataclass
class _Entry:
    """A declaration under construction: its body (``kind``, ``name``, descriptors, ``values``, ``source``), the keyword
    that made it, and what the resolution of the steps needs: its dofs ``{(node, component): value}`` (a pressure:
    ``{(element, face): value}``; a gravity: ``{(element, component): value}``), its amplitude (None: the default of
    the step), the factor of its values at the end of the last general step where it was in effect (its amplitude
    there), and the value of each component at the start of the step that declares it (the ramp of a static step
    starts there; None: not the same on all its dofs)."""

    body: dict
    keyword: str
    card: object
    dofs: dict = field(default_factory=dict)
    amplitude: str | None = None
    source_name: str | None = None
    end_factor: float = 1.0
    start: dict = field(default_factory=dict)


class _Translator:
    def __init__(self, cards, sets, report, planar):
        self.cards, self.sets, self.report, self.planar = cards, sets, report, planar
        self.names: set = set()                   # the names of the declarations
        self.counters: dict = {}
        self.owner = None                         # the file of the material whose options are read (their places)
        self.amplitudes: dict = {}                # upper name -> (name, times, values, total time)
        self.equation_nodes: set = set()

    # -- the names --------------------------------------------------------------------------------------------
    def name(self, kind: str, wanted: str | None = None, *, sets: bool = False, suffixes=("",)) -> str:
        """The name of a new declaration: ``wanted`` (a name of the file) when `Setup` takes it and it is free, else
        the next free ``<kind>_<k>`` (free among the sets of the deck too when ``sets``: the reader adds the sets
        ``<name><suffix>`` for each of ``suffixes``)."""
        if wanted is not None:
            if wanted and "/" not in wanted and "\\" not in wanted and not wanted.startswith(".") \
                    and wanted not in self.names:
                self.names.add(wanted)
                return wanted
        while True:
            k = self.counters.get(kind, 0) + 1
            self.counters[kind] = k
            candidate = f"{kind}_{k}"
            if candidate not in self.names and not (sets and any(self.sets.taken(candidate + x) for x in suffixes)):
                break
        if wanted is not None:
            _log.info("setup: the name %r of the file is refused or taken: the declaration is %r", wanted, candidate)
        self.names.add(candidate)
        return candidate

    # -- the places -------------------------------------------------------------------------------------------
    def place(self, kw, row: int, column: int):
        """The place ``[line, field]`` of the field ``column`` of the data line ``row`` of ``kw``, when that line is
        in the file of the declaration (None otherwise, or for an empty field): the file of the ``*MATERIAL`` for the
        options of a material, so that a ``*ELASTIC`` read from an included file has no place."""
        if row >= len(kw.lines) or row >= len(kw.data):
            return None
        file, line = kw.lines[row]
        if file != (self.owner or kw.file) or column >= len(kw.data[row]) or not kw.data[row][column]:
            return None
        return [line, column]

    def parameter_place(self, kw, parameter: str):
        """The place ``[line, field]`` of the parameter ``NAME=value`` on the keyword line of ``kw`` (written on one
        line, in the file of the declaration; None otherwise)."""
        if kw.file != (self.owner or kw.file):
            return None
        from dyna_jax.exchange._abaqus import _split_fields       # the reader's cut, the quotes kept
        text = kw.raw
        if text.strip().endswith(","):
            return None
        line = int(kw.location.rsplit(":", 1)[1])
        for k, item in enumerate(_split_fields(text, keep_quotes=True)):
            key, separator, _ = item.partition("=")
            if separator and " ".join(key.split()).upper() == parameter:
                return [line, k]
        return None

    @staticmethod
    def places(found):
        """The place of a value written in several places: one place, the list of them, or None when one of them is
        not written (an empty field: the default of the format)."""
        if not found or any(p is None for p in found):
            return None
        return found[0] if len(found) == 1 else found

    def source(self, kw, values: dict) -> dict:
        return {"file": kw.file, "line": int(kw.location.rsplit(":", 1)[1]),
                "values": {key: place for key, place in values.items() if place is not None}}

    # -- the translation --------------------------------------------------------------------------------------
    def run(self):
        cards = self.cards
        self.read_amplitudes()
        self.read_equation_nodes()
        model, steps = [], []
        materials, interactions = self.read_materials(), self.read_interactions()
        model += materials
        step = None
        for card in cards:
            kw, name = card.kw, card.kw.name
            if name == "STEP":
                if step is not None:
                    self.report(kw, "a *STEP inside a step: not read (close the step by *END STEP)")
                    continue
                step = self.open_step(card)
                continue
            if name == "END STEP":
                if step is None:
                    self.report(kw, "*END STEP without an open *STEP: not read")
                else:
                    steps.append(step)
                    step = None
                continue
            if card.material is not None or name in ("MATERIAL", "SOLID SECTION") or name in _INTERACTION_OPTIONS \
                    or name == "AMPLITUDE":
                continue                                        # read above
            target = step["entries"] if step is not None else model
            try:
                if step is not None and name in ("BOUNDARY", "CLOAD", "DLOAD", "DSLOAD") \
                        and str(kw.params.get("OP", "MOD")).upper() == "NEW":
                    step["new"].add(name)                   # whether its lines are read or not
                if step is not None and name in _PROCEDURES:
                    self.procedure(step, card)
                elif step is not None and name in _OTHER_PROCEDURES:
                    step["perturbation"] = step["perturbation"] or name in _PERTURBATIONS
                    step["refused"] = f"the procedure *{name}: dyna_jax runs static, modal and transient steps"
                    self.report(kw, f"procedure *{name}: not read (dyna_jax reads static, modal and transient steps); "
                                    "its step is not read")
                elif name == "BOUNDARY":
                    target += self.boundary(card, step)
                elif name == "CLOAD":
                    target += self.cload(card, step)
                elif name == "DLOAD":
                    target += self.dload(card, step)
                elif name == "DSLOAD":
                    target += self.dsload(card, step)
                elif name == "INITIAL CONDITIONS":
                    target += self.initial_conditions(card, step)
                elif name == "EQUATION":
                    target += self.equation(card, step)
                elif name == "CONTACT PAIR":
                    target += self.contact_pair(card, interactions)
                elif name in _OUTPUTS:
                    self.report(kw, _OUTPUT_REASON)
                elif name == "RIGID BODY":
                    elset = kw.params.get("ELSET")
                    names = self.sets.element_names(elset, card.scope) if isinstance(elset, str) else []
                    if not names or not all(self.sets.element_types(names)) or \
                            self.sets.element_types(names) & set(_RIGID_TYPES):
                        self.report(kw, "rigid body of rigid elements (R3D3, R3D4) or of elements not read: not read "
                                        "(no meshed rigid surface in dyna_jax: declare an analytic one, a plane, a "
                                        "sphere or a cylinder, with Setup.rigid; its reading from a deck: no task)")
                    else:
                        self.report(kw, _REASONS["RIGID BODY"])
                else:
                    self.report(kw, _REASONS.get(name, _DEFAULT))
            except _NotRead as error:                # a field that is not a number: the card is not read
                self.report(kw, str(error))
                if step is not None and name in _PROCEDURES:
                    step["refused"] = "its procedure is not read"
        if step is not None:
            self.report(step["card"].kw, "*STEP not closed by *END STEP: not read")
        for interaction in interactions.values():
            if not interaction["used"]:
                for card in [interaction["card"]] + interaction.get("options", []):
                    self.report(card.kw, "interaction of no contact pair read: not declared")
        return model, steps

    # -- amplitudes, relations ------------------------------------------------------------------------------
    def read_amplitudes(self) -> None:
        for card in self.cards:
            kw = card.kw
            if kw.name != "AMPLITUDE":
                continue
            name = kw.params.get("NAME")
            definition = str(kw.params.get("DEFINITION", "TABULAR")).upper()
            unread = [p for p in kw.params if p not in ("NAME", "DEFINITION", "TIME", "VALUE", "SMOOTH")]
            if not isinstance(name, str) or definition != "TABULAR" or unread or \
                    str(kw.params.get("VALUE", "RELATIVE")).upper() != "RELATIVE":
                self.report(kw, "amplitude: only the tabular ones of relative values are read (DEFINITION=TABULAR, "
                                "VALUE=RELATIVE): the steps that name it are not read")
                continue
            try:
                numbers = [float(_number(v, kw)) for line in kw.data for v in line if v]
            except _NotRead as error:
                self.report(kw, str(error) + "; the steps that name it are not read")
                continue
            if len(numbers) % 2 or not numbers:
                self.report(kw, "amplitude: its table is pairs (time, value): not read")
                continue
            times, values = np.asarray(numbers[0::2]), np.asarray(numbers[1::2])
            if (np.diff(times) < 0).any():
                self.report(kw, "amplitude: its times decrease: not read")
                continue
            total = str(kw.params.get("TIME", "STEP TIME")).upper() == "TOTAL TIME"
            self.amplitudes[name.upper()] = (name, times, values, total)
            if "SMOOTH" in kw.params:
                self.report(kw, "amplitude: read linear between its points; its smoothing (SMOOTH=) is not read")

    def read_equation_nodes(self) -> None:
        """The nodes that an ``*EQUATION`` names: a support on them stays (a node of a relation keeps its dofs)."""
        for card in self.cards:
            if card.kw.name == "EQUATION":
                for row in card.kw.data:
                    for k in range(0, len(row) - 2, 3):
                        try:
                            self.equation_nodes |= set(self.sets.node_region(row[k], card.scope, card.kw)[1].tolist())
                        except _NotRead:
                            pass

    # -- materials and sections ------------------------------------------------------------------------------
    def read_materials(self) -> list:
        by_key, options = {}, {}
        for card in self.cards:
            kw = card.kw
            if kw.name == "MATERIAL" and isinstance(kw.params.get("NAME"), str):
                by_key.setdefault(kw.params["NAME"].upper(), card)
            elif kw.name == "MATERIAL":
                self.report(kw, "material without NAME=: not read")
            elif card.material is not None:
                options.setdefault(card.material, []).append(card)
        cells, planar = {}, []
        for card in self.cards:
            kw = card.kw
            if kw.name != "SOLID SECTION":
                continue
            elset, material = kw.params.get("ELSET"), kw.params.get("MATERIAL")
            if not isinstance(elset, str) or not isinstance(material, str):
                self.report(kw, "solid section without ELSET= and MATERIAL=: not read")
                continue
            names = self.sets.element_names(elset, card.scope)
            if not names:
                self.report(kw, f"solid section on the element set {elset!r}, unknown or without element: not read")
                continue
            unread = [p for p in kw.params if p not in ("ELSET", "MATERIAL")]
            cells.setdefault(material.upper(), []).extend(n for n in names if n not in cells.get(material.upper(), []))
            planar.append((card, elset, names))
            if unread:
                self.report(kw, f"solid section: its parameters {unread} are not read"
                            + (" (the axes of a material: Setup.assign(material, cells, frame=))"
                               if "ORIENTATION" in unread else ""))
            elastic = [str(c.kw.params.get("TYPE", "ISOTROPIC")).upper() for c in options.get(material.upper(), [])
                       if c.kw.name == "ELASTIC"]
            if "ORIENTATION" in unread and set(elastic) & _ANISOTROPIC:
                _log.warning("setup: %s: the solid section of the element set %r gives its material %r (*ELASTIC, "
                             "TYPE=%s) the axes of the orientation %r, which are not read: the material is in the "
                             "global axes of the mesh; declare its axes, setup.frame(name, axes=...) (or "
                             "shape='cylindrical'), then setup.assign(material, cells, frame=name) on these cells",
                             kw.location, elset, material, elastic[0], kw.params["ORIENTATION"])
        out = []
        for key, card in by_key.items():
            mine = options.pop(key, [])
            try:
                out += self.material(card, mine, cells.get(key))
            except _NotRead as error:
                for item in [card] + mine:
                    self.report(item.kw, f"{error} (its material is not declared)")
        for key, orphans in options.items():
            for card in orphans:
                self.report(card.kw, "material option of no *MATERIAL read: not read")
        declared = {e.source_name for e in out if e.body["kind"] == "material"}
        for card, elset, names in planar:
            if card.kw.params["MATERIAL"].upper() not in declared:
                self.report(card.kw, f"solid section of the material {card.kw.params['MATERIAL']!r}, which is not "
                                     "declared")
            try:
                out += self.section_elements(card, elset, names)
            except _NotRead as error:
                self.report(card.kw, str(error))
        return out

    def material(self, card, options, cells) -> list:
        """`_material` with the places of its options taken in the file of the ``*MATERIAL``."""
        self.owner = card.kw.file
        try:
            return self._material(card, options, cells)
        finally:
            self.owner = None

    def _material(self, card, options, cells) -> list:
        """The declarations of a ``*MATERIAL`` and its options on ``cells``, the names of its sections (its
        ``*PLASTIC`` reported, `_REASONS`)."""
        kw = card.kw
        name = kw.params["NAME"]
        by_name = {}
        for option in options:
            by_name.setdefault(option.kw.name, []).append(option)
        values, places, law, taken = {}, {}, None, set()
        elastic = by_name.get("ELASTIC", [])
        if len(elastic) == 1:
            law = self.elastic(elastic[0], values, places)
            if law is not False:
                taken.add(id(elastic[0]))
        elif elastic:
            for option in elastic:
                self.report(option.kw, "two *ELASTIC in one material: not read")
        handled = set()                          # the options reported by their own reader
        density = by_name.get("DENSITY", [])
        if len(density) == 1 and not density[0].kw.params and len([r for r in density[0].kw.data if r]) == 1 \
                and density[0].kw.data[0]:
            values["rho"] = _number(density[0].kw.data[0][0], density[0].kw)
            places["rho"] = self.place(density[0].kw, 0, 0)
            taken.add(id(density[0]))
        for option in density:
            if id(option) not in taken:
                self.report(option.kw, "density: one value at one temperature is read (a table of temperatures: "
                                       "T03.6)")
        damping = by_name.get("DAMPING", [])
        if len(damping) == 1 and self.damping(damping[0], values, places):
            taken.add(id(damping[0]))
        elif len(damping) > 1:
            for option in damping:
                self.report(option.kw, "several *DAMPING in one material: none read (one Rayleigh damping per "
                                       "material)")
        handled.update(id(option) for option in damping if id(option) not in taken)     # reported by their reader
        out = []
        if law is False or law is None:
            reason = "material without elastic constants read (*ELASTIC): not declared" if law is None else \
                "material whose *ELASTIC is not read: not declared"
            self.report(kw, reason)
            for option in options:
                if id(option) in taken:
                    self.report(option.kw, "its material is not declared")
        elif not cells:
            self.report(kw, "material that no *SOLID SECTION names: not declared (declare it with "
                            "dyna_jax.model.Setup.material on its cells)")
            for option in options:
                if id(option) in taken:
                    self.report(option.kw, "its material is not declared")
        else:
            region = cells[0] if len(cells) == 1 else list(cells)
            declared = self.name("material", name)
            body = {"kind": "material", "name": declared, "cells": region}
            if law is not None and law is not True:
                body["law"] = law
            body["values"] = values
            body["source"] = self.source(kw, places)
            if declared != name:
                body["source"]["name"] = name
            out.append(_Entry(body, "MATERIAL", card, source_name=name.upper()))
        for option in options:
            if id(option) not in taken and id(option) not in handled and option.kw.name not in ("ELASTIC", "DENSITY"):
                self.report(option.kw, _REASONS.get(option.kw.name, f"material option *{option.kw.name}: not read"))
        return out

    def elastic(self, card, values, places):
        """The constants of an ``*ELASTIC`` into ``values`` and ``places``: True for the isotropic law, its name for
        another one, False when it is not read (reported)."""
        kw = card.kw
        kind = str(kw.params.get("TYPE", "ISOTROPIC")).upper()
        rows = [row for row in kw.data if row]
        unread = [p for p in kw.params if p != "TYPE"]
        if unread:
            self.report(kw, f"elastic constants with {unread}: not read (one table at one temperature is read)")
            return False
        if kind == "ISOTROPIC":
            if len(rows) != 1 or len(rows[0]) not in (2, 3):
                self.report(kw, "isotropic elastic constants: one line E, nu is read (a table of temperatures: T03.6)")
                return False
            for k, key in enumerate(("E", "nu")):
                values[key] = _number(rows[0][k], kw)
                places[key] = self.place(kw, 0, k)
            return True
        if kind == "ENGINEERING CONSTANTS":
            fields = [(r, c) for r, row in enumerate(kw.data) for c in range(len(row))]
            if len(fields) not in (9, 10) or len(kw.data) > 2:
                self.report(kw, "engineering constants: the nine constants at one temperature are read")
                return False
            # the order of the format: E1, E2, E3, nu12, nu13, nu23, G12, G13, G23; the axes 1, 2, 3 the global
            # ones (the frames of a deck are not read: T12.2 to T12.4); its Poisson ratios are those of dyna_jax
            # (-eps_j / eps_i under sigma_i)
            keys = ("Ex", "Ey", "Ez", "nu_xy", "nu_xz", "nu_yz", "G_xy", "G_xz", "G_yz")
            for key, (r, c) in zip(keys, fields):
                values[key] = _number(kw.data[r][c], kw)
                places[key] = self.place(kw, r, c)
            return "orthotropic_elastic"
        self.report(kw, f"elastic constants TYPE={kind}: not read (the isotropic ones and the engineering constants "
                        "are read)")
        return False

    def damping(self, card, values, places) -> bool:
        """The Rayleigh damping of a ``*DAMPING`` into the ``values`` and ``places`` of its material
        (``damping_mass``, ``damping_stiffness``: ``Setup.material``): True when read; False when not (reported)."""
        kw = card.kw
        unread = [p for p in kw.params if p not in ("ALPHA", "BETA")]
        if unread or not kw.params:
            self.report(kw, "damping of a material: ALPHA= and BETA= are read (Rayleigh's damping); "
                            f"{unread or 'none given'} not read")
            return False
        for parameter, key in (("ALPHA", "damping_mass"), ("BETA", "damping_stiffness")):
            if parameter in kw.params:
                values[key] = _number(kw.params[parameter], kw)
                places[key] = self.parameter_place(kw, parameter)
        return True

    def section_elements(self, card, elset: str, names) -> list:
        """The ``elements`` of a section on planar continuum elements: their hypothesis and the thickness."""
        kw = card.kw
        types = self.sets.element_types(names)
        hypotheses = {self.planar.get(t) for t in types}
        if hypotheses == {None}:
            return []
        if len(hypotheses) > 1:
            self.report(kw, f"solid section on elements of several hypotheses {sorted(types)}: its elements are not "
                            "declared (declare them with Setup.elements)")
            return []
        (hypothesis,) = hypotheses
        values, places = {}, {}
        if hypothesis != "axisymmetric":
            row = kw.data[0] if kw.data else []
            values["thickness"] = _number(row[0], kw) if row and row[0] else 1.0      # 1: the default of the format
            places["thickness"] = self.place(kw, 0, 0)
        body = {"kind": "elements", "name": self.name("elements", f"elements_{elset}"),
                "cells": names[0] if len(names) == 1 else list(names), "formulation": hypothesis, "values": values,
                "source": self.source(kw, places)}
        return [_Entry(body, "SOLID SECTION", card)]

    # -- contacts ---------------------------------------------------------------------------------------------
    def read_interactions(self) -> dict:
        out, current = {}, None
        for card in self.cards:
            kw = card.kw
            if kw.name == "SURFACE INTERACTION":
                name = kw.params.get("NAME")
                current = {"name": name, "card": card, "friction": None, "hard": True, "unread": [], "used": False} \
                    if isinstance(name, str) else None
                if current is not None:
                    out[name.upper()] = current
                    unread = [p for p in kw.params if p != "NAME"]
                    if unread:
                        current["unread"].append(f"*SURFACE INTERACTION {unread}")
                continue
            if kw.name not in _INTERACTION_OPTIONS or card.material is not None:     # damage: of a material too
                current = None
                continue
            if current is None:
                self.report(kw, f"*{kw.name} of no *SURFACE INTERACTION read: not read")
                continue
            current.setdefault("options", []).append(card)
            if kw.name == "SURFACE BEHAVIOR":
                law = str(kw.params.get("PRESSURE-OVERCLOSURE", "HARD")).upper()
                unread = [p for p in kw.params if p != "PRESSURE-OVERCLOSURE"]
                if law != "HARD" or unread or any(kw.data):
                    current["hard"] = False
            elif kw.name == "FRICTION":
                rows = [row for row in kw.data if row]
                unread = [p for p in kw.params if p not in ("SLIP TOLERANCE", "ELASTIC SLIP")]
                try:
                    coefficient = _number(rows[0][0], kw) if len(rows) == 1 and rows[0] else None
                except _NotRead:
                    coefficient = None
                if coefficient is not None and not unread:
                    current["friction"] = (coefficient, self.place(kw, kw.data.index(rows[0]), 0))
                    if kw.params:
                        _log.info("setup: %s: the slip tolerance of the friction is not read (dyna_jax keeps its "
                                  "own)", kw.location)
                else:
                    current["unread"].append("*FRICTION (one coefficient is read)")
            else:
                current["unread"].append(f"*{kw.name}")
        return out

    def contact_pair(self, card, interactions) -> list:
        kw = card.kw
        name = kw.params.get("INTERACTION")
        interaction = interactions.get(name.upper()) if isinstance(name, str) else None
        if interaction is None:
            self.report(kw, f"contact pair of an interaction {name!r} that is not read: not read")
            return []
        if not interaction["hard"]:
            self.report(kw, "contact pair whose *SURFACE BEHAVIOR is not hard: not read (a hard contact is read, "
                            "the method 'augmented' of dyna_jax; another law of pressure: no task)")
            return []
        unread = [p for p in kw.params if p not in ("INTERACTION", "SMALL SLIDING", "TYPE")]
        notes = []
        if str(kw.params.get("TYPE", "NODE TO SURFACE")).upper() != "NODE TO SURFACE":
            notes.append(f"its discretization TYPE={kw.params['TYPE']} (dyna_jax pairs the slave nodes with the "
                         "master facets)")
        if unread:
            notes.append(f"its parameters {unread}")
        notes += [f"{item} of its interaction" for item in interaction["unread"]]
        out = []
        for row, line in enumerate(kw.data):
            if not line:
                continue
            if len(line) < 2 or not line[0] or not line[1]:
                self.report(kw, "contact pair: a line is 'slave surface, master surface': not read")
                continue
            slave, master = (self.sets.surface(token, card.scope) for token in line[:2])
            missing = [token for token, found in zip(line[:2], (slave, master)) if found is None]
            if missing:
                self.report(kw, f"contact pair on {missing}, no surface of faces of the deck (a surface of nodes is "
                                "no slave of dyna_jax): not read")
                continue
            rigid = [token for token, found in zip(line[:2], (slave, master)) if not self.sets.computed(found)]
            if rigid:
                self.report(kw, f"contact pair against the surface {rigid} of rigid elements (R3D3, R3D4) or of "
                                "elements not read: not read (declare the contact against an analytic rigid, a "
                                "plane, a sphere or a cylinder: Setup.rigid and Setup.contact)")
                continue
            values, places = {}, {}
            friction = interaction["friction"]
            if friction is not None and friction[0] > 0.0:
                values["friction"] = friction[0]
                if interaction["card"].kw.file == kw.file:
                    places["friction"] = friction[1]
            body = {"kind": "contact", "name": self.name("contact"), "slave": slave, "master": master,
                    "method": "augmented"}
            if "SMALL SLIDING" not in kw.params:
                body["sliding"] = "large"              # the finite sliding of the format, between two meshes
            body["values"] = values
            body["source"] = self.source(kw, places)
            out.append(_Entry(body, "CONTACT PAIR", card))
            interaction["used"] = True
            _log.info("setup: %s: contact %r, a hard contact with the penalty of dyna_jax (method 'augmented')",
                      kw.location, body["name"])
        if out and notes:
            self.report(kw, "contact pair read; not read: " + "; ".join(notes))
        return out

    # -- relations ------------------------------------------------------------------------------------------
    def equation(self, card, step) -> list:
        kw = card.kw
        if step is not None:
            self.report(kw, "an *EQUATION in a step: not read (the relations of dyna_jax hold in every step)")
            return []
        fields = [(r, c, value) for r, row in enumerate(kw.data) for c, value in enumerate(row)]
        out, k = [], 0
        while k < len(fields):
            count = _integer(fields[k][2])
            terms = fields[k + 1:k + 1 + 3 * count] if count else []
            k += 1 + 3 * (count or 0)
            if not count or count < 2 or len(terms) != 3 * count:
                self.report(kw, "equation: a number of terms (at least 2), then node, dof, coefficient per term: not "
                                "read")
                break
            terms_read, ok = [], True
            for t in range(count):
                token, dof, coefficient = (terms[3 * t + j][2] for j in range(3))
                dof = _integer(dof)
                if dof not in (1, 2, 3) or dof > self.sets.dim:
                    self.report(kw, f"equation on the dof {dof}: the translations of the model are read (1 to "
                                    f"{self.sets.dim}; rotations: T04.3)")
                    ok = False
                    break
                try:
                    region, ids = self.sets.node_region(token, card.scope, kw)
                    self.sets.refuse_turned(f"equation on {token!r}", ids)
                    terms_read.append((region, np.unique(ids), _LETTERS[dof - 1], _number(coefficient, kw)))
                except _NotRead as error:
                    self.report(kw, str(error))
                    ok = False
                    break
            nodes = [term[1] for term in terms_read]
            several = [n for n in nodes if n.size > 1]
            if ok and (any(not np.array_equal(n, several[0]) for n in several)
                       or (several and nodes[0].size == 1)):
                self.report(kw, "equation between sets of different nodes: not read (dyna_jax writes an equation at "
                                "each node of one set; the pairing of two sets is not read)")
                ok = False
            if not ok:
                continue
            name = self.name("constraint", sets=any(region is None for region, *_ in terms_read),
                             suffixes=[f"_{t + 1}" for t, term in enumerate(terms_read) if term[0] is None])
            regions = [{"nodes": region if region is not None else self.sets.add("node", f"{name}_{t + 1}", ids),
                        "component": component, "coefficient": coefficient}
                       for t, (region, ids, component, coefficient) in enumerate(terms_read)]
            body = {"kind": "constraint", "name": name, "terms": regions, "values": {},
                    "source": self.source(kw, {})}
            out.append(_Entry(body, "EQUATION", card))
        return out

    # -- supports and loads -----------------------------------------------------------------------------------
    def nodal(self, card, step, kind: str, keyword: str, parse) -> list:
        """The declarations of a keyword whose lines give values on nodes (``*BOUNDARY``, ``*CLOAD``, ``*INITIAL
        CONDITIONS``): ``parse(row, line)`` gives ``{component: (value, place)}`` or None (reported), the lines merged
        by region, then one declaration per set of (component, value)."""
        kw = card.kw
        by_region, order = {}, []
        for row, line in enumerate(kw.data):
            if not line:
                continue
            values = parse(row, line)
            if not values:
                continue
            try:
                region, ids = self.sets.node_region(line[0], card.scope, kw)
                if kind != "initial_velocity" and (               # given along the global axes in every deck
                        len(values) < self.sets.dim or any(v != 0.0 for v, _ in values.values())):
                    self.sets.refuse_turned(f"{kind} on {line[0]!r}", ids)           # (0, 0, 0): the same in any axes
            except _NotRead as error:
                self.report(kw, str(error))
                continue
            if not self.sets.in_cells(ids) and not (set(ids.tolist()) & self.equation_nodes):
                if set(ids.tolist()) & self.sets.element_nodes:
                    self.report(kw, f"{kind} on {line[0]!r}, nodes of structural or rigid elements that dyna_jax does "
                                    "not compute: not read until T04.4 (shells), T04.6 (beams); a rigid surface: "
                                    "Setup.rigid")
                else:
                    self.report(kw, f"{kind} on {line[0]!r}, nodes in no cell (a reference node, as of a coupling or "
                                    "a rigid body): not read until T05.2 (Setup.connection)")
                continue
            key = region if region is not None else ("ids", tuple(ids.tolist()))
            known = by_region.setdefault(key, {"region": region, "ids": [], "values": {}})
            if key not in order:
                order.append(key)
            if region is None:
                known["ids"].extend(ids.tolist())
            clash = [c for c in values if c in known["values"] and known["values"][c][0] != values[c][0]]
            if clash:
                self.report(kw, f"{kind}: the components {clash} of {line[0]!r} given twice with two values in one "
                                "keyword: the later line not read")
                continue
            for c, (value, place) in values.items():
                known["values"].setdefault(c, [value, []])[1].append(place)
        groups = {}
        for key in order:
            known = by_region[key]
            signature = tuple(sorted((c, v[0]) for c, v in known["values"].items()))
            groups.setdefault(signature, []).append(known)
        out = []
        for signature, members in groups.items():
            ids = [i for m in members for i in m["ids"]]
            name = self.name(kind, sets=bool(ids))
            regions = [m["region"] for m in members if m["region"] is not None]
            if ids:
                regions.append(self.sets.add("node", name, np.unique(np.asarray(ids, np.int64))))
            places = {c: self.places([p for m in members for p in m["values"][c][1]]) for c, _ in signature}
            # a force on each node of its region (total=False, the default of Setup.force): the sense of the format
            body = {"kind": kind, "name": name, "nodes": regions[0] if len(regions) == 1 else regions}
            body["values"] = {c: v for c, v in signature}
            body["source"] = self.source(kw, places)
            dofs = {}
            for m in members:
                node_ids = self.sets.node_ids_of(m["region"]) if m["region"] is not None else m["ids"]
                for c, v in signature:
                    dofs.update({(int(i), c): v for i in np.asarray(node_ids).tolist()})
            out.append(_Entry(body, keyword, card, dofs=dofs,
                              amplitude=kw.params.get("AMPLITUDE") if step is not None else None))
        return out

    def boundary(self, card, step) -> list:
        kw = card.kw
        unread = [p for p in kw.params if p not in ("OP", "AMPLITUDE")]
        if unread:
            self.report(kw, f"boundary condition with {unread}: not read (the displacements of the dofs are read: "
                            "OP=, AMPLITUDE=)")
            return []
        if not self.amplitude_known(card, step):
            return []

        def parse(row, line):
            if len(line) < 2:
                self.report(kw, "boundary condition: a line is 'node or set, first dof[, last dof[, value]]': not read")
                return None
            kind = line[1].upper()
            if kind in _BOUNDARY_TYPES:
                dofs, value, place = _BOUNDARY_TYPES[kind], 0.0, None
            else:
                first = _integer(line[1])
                last = _integer(line[2]) if len(line) > 2 and line[2] else first
                if first is None or last is None or not 1 <= first <= last:
                    self.report(kw, f"boundary condition of the type {line[1]!r}: not read (the types of the format "
                                    f"{sorted(_BOUNDARY_TYPES)} and dofs are read)")
                    return None
                dofs = tuple(range(first, last + 1))
                value = _number(line[3], kw) if len(line) > 3 and line[3] else 0.0     # empty: 0 (the format)
                place = self.place(kw, row, 3)
            if [d for d in dofs if d > 6]:
                self.report(kw, f"boundary condition on the dofs {[d for d in dofs if d > 6]} (not displacements): "
                                "not read")
                return None
            rotations = [d for d in dofs if d > 3]
            if rotations:
                try:
                    _, ids = self.sets.node_region(line[0], card.scope, kw)
                except _NotRead:
                    ids = np.zeros(0, np.int64)
                if not self.sets.in_cells(ids):
                    pass                                # the line is reported by `nodal`
                elif not self.sets.continuum(ids):
                    self.report(kw, f"boundary condition on the rotations {rotations} of {line[0]!r}, nodes that "
                                    "carry rotations: not read until T04.3")
                else:
                    _log.debug("setup: %s: the rotations %s of %r, nodes of solids: moot", kw.location, rotations,
                               line[0])
            if self.sets.dim == 2 and 3 in dofs:
                if value != 0.0:
                    self.report(kw, f"boundary condition on the dof 3 of {line[0]!r} in a planar model (no z): not "
                                    "read")
                    return None
                _log.debug("setup: %s: the dof 3 of %r in a planar model: moot", kw.location, line[0])
            return {_LETTERS[d - 1]: (value, place) for d in dofs if d <= self.sets.dim}

        return self.nodal(card, step, "displacement", "BOUNDARY", parse)

    def cload(self, card, step) -> list:
        kw = card.kw
        if step is None:
            self.report(kw, "a load outside a step (the format reads loads in a *STEP): not read")
            return []
        unread = [p for p in kw.params if p not in ("OP", "AMPLITUDE")]
        if unread:
            self.report(kw, f"concentrated load with {unread}: not read")
            return []
        if not self.amplitude_known(card, step):
            return []

        def parse(row, line):
            dof = _integer(line[1]) if len(line) > 1 else None
            if dof not in (1, 2, 3, 4, 5, 6) or len(line) < 3:
                self.report(kw, "concentrated load: a line is 'node or set, dof, value' on the dofs 1 to 3: not read")
                return None
            if dof > 3:
                self.report(kw, f"concentrated moment (dof {dof}): not read until T04.3")
                return None
            if dof > self.sets.dim:
                self.report(kw, f"concentrated load along z on {line[0]!r} in a planar model: not read")
                return None
            return {_LETTERS[dof - 1]: (_number(line[2], kw), self.place(kw, row, 2))}

        return self.nodal(card, step, "force", "CLOAD", parse)

    def initial_conditions(self, card, step) -> list:
        kw = card.kw
        kind = str(kw.params.get("TYPE", "")).upper()
        unread = [p for p in kw.params if p != "TYPE"]
        if kind != "VELOCITY" or unread or step is not None:
            self.report(kw, f"initial conditions TYPE={kind or None}: not read (the velocities of the model data "
                            "are read)")
            return []

        def parse(row, line):
            dof = _integer(line[1]) if len(line) > 1 else None
            if dof not in (1, 2, 3) or len(line) < 3 or dof > self.sets.dim:
                self.report(kw, "initial velocity: a line is 'node or set, dof, value' on the translations of the "
                                f"model (1 to {self.sets.dim}): not read")
                return None
            return {_LETTERS[dof - 1]: (_number(line[2], kw), self.place(kw, row, 2))}

        return self.nodal(card, step, "initial_velocity", "INITIAL CONDITIONS", parse)

    def dload(self, card, step) -> list:
        kw = card.kw
        if step is None:
            self.report(kw, "a load outside a step (the format reads loads in a *STEP): not read")
            return []
        unread = [p for p in kw.params if p not in ("OP", "AMPLITUDE")]
        if unread:
            self.report(kw, f"distributed load with {unread}: not read")
            return []
        if not self.amplitude_known(card, step):
            return []
        faces, gravities = [], {}
        for row, line in enumerate(kw.data):
            if not line:
                continue
            label = line[1].upper() if len(line) > 1 else ""
            if label == "GRAV" and len(line) >= 6:
                g = _number(line[2], kw)
                direction = tuple(_number(v, kw) if v else 0.0 for v in line[3:6])
                if line[0]:
                    try:
                        region, ids = self.sets.element_region(line[0], card.scope, kw)
                    except _NotRead as error:
                        self.report(kw, str(error))
                        continue
                else:
                    region, ids = None, None                                     # every element
                vector = tuple(g * d for d in direction)
                known = gravities.setdefault(vector, {"regions": [], "ids": [], "all": False})
                if region is None and ids is None:
                    known["all"] = True
                elif region is None:
                    known["ids"].extend(ids.tolist())
                else:
                    known["regions"].append(region)
            elif len(label) == 2 and label[0] == "P" and label[1] in "123456" and len(line) >= 3:
                try:
                    region, ids = self.sets.element_region(line[0], card.scope, kw)
                except _NotRead as error:
                    self.report(kw, str(error))
                    continue
                rows = self.sets.faces(ids, "S" + label[1])
                if rows is None:
                    self.report(kw, f"pressure {label} on {line[0]!r}: a face that its elements do not have: not read")
                    continue
                faces.append((rows, _number(line[2], kw), self.place(kw, row, 2)))
            else:
                self.report(kw, f"distributed load {label or None}: not read (the pressures P1 to P6 on the faces of "
                                "solids and the gravity GRAV are read; body forces BX, BY, BZ: no task)")
        out = []
        for vector, known in gravities.items():
            name = self.name("gravity", sets=bool(known["ids"]))
            regions = list(known["regions"])
            if known["ids"]:
                regions.append(self.sets.add("element", name, np.unique(np.asarray(known["ids"], np.int64))))
            body = {"kind": "gravity", "name": name}
            if not known["all"]:
                body["cells"] = regions[0] if len(regions) == 1 else regions
            # its components that are not zero (in axisymmetry x is the radius: a gravity along y only)
            components = {c: v for c, v in zip(_LETTERS[:self.sets.dim], vector) if v != 0.0}
            body["values"] = components or {_LETTERS[self.sets.dim - 1]: 0.0}
            body["source"] = self.source(kw, {})                     # g d: a product, no single place
            cells = set(self.sets.types) if known["all"] else self.sets.cells_of(regions)
            out.append(_Entry(body, "DLOAD", card,
                              dofs={(int(e), c): v for e in cells for c, v in body["values"].items()},
                              amplitude=kw.params.get("AMPLITUDE")))
        out += self.pressures(card, faces, added=True)
        return out

    def dsload(self, card, step) -> list:
        kw = card.kw
        if step is None:
            self.report(kw, "a load outside a step (the format reads loads in a *STEP): not read")
            return []
        unread = [p for p in kw.params if p not in ("OP", "AMPLITUDE")]
        if unread:
            self.report(kw, f"distributed surface load with {unread}: not read")
            return []
        if not self.amplitude_known(card, step):
            return []
        faces = []
        for row, line in enumerate(kw.data):
            if not line:
                continue
            label = line[1].upper() if len(line) > 1 else ""
            surface = self.sets.surface(line[0], card.scope) if line[0] else None
            if label != "P" or len(line) < 3 or surface is None:
                self.report(kw, f"surface load {label or None} on {line[0]!r}: not read (a pressure P on a surface of "
                                "faces is read)")
                continue
            faces.append((surface, _number(line[2], kw), self.place(kw, row, 2)))
        return self.pressures(card, faces, added=False)

    def pressures(self, card, faces, *, added: bool) -> list:
        """One pressure per value of ``faces`` (``(rows or a surface name, value, place)``): an added surface of the
        faces (``*DLOAD``) or the surfaces named (``*DSLOAD``)."""
        kw = card.kw
        by_value = {}
        for where, value, place in faces:
            known = by_value.setdefault(value, {"items": [], "places": []})
            known["items"].append(where)
            known["places"].append(place)
        out = []
        for value, known in by_value.items():
            name = self.name("pressure", sets=added)
            if added:
                rows = np.unique(np.concatenate(known["items"]), axis=0)
                region = self.sets.add("surface", name, rows)
                rows_of = rows
            else:
                names = list(dict.fromkeys(known["items"]))
                region = names[0] if len(names) == 1 else names
                rows_of = np.concatenate([self.sets.surfaces[n] for n in names])
            body = {"kind": "pressure", "name": name, "facets": region, "values": {"p": value},
                    "source": self.source(kw, {"p": self.places(known["places"])})}
            out.append(_Entry(body, kw.name, card,
                              dofs={(int(e), int(f)): value for e, f in np.asarray(rows_of).tolist()},
                              amplitude=kw.params.get("AMPLITUDE")))
        return out

    def amplitude_known(self, card, step) -> bool:
        name = card.kw.params.get("AMPLITUDE")
        if name is None:
            return True
        if step is None:
            self.report(card.kw, "an amplitude in the model data: not read")
            return False
        if not isinstance(name, str) or name.upper() not in self.amplitudes:
            self.report(card.kw, f"its amplitude {name!r} is not read: not read")
            return False
        return True

    # -- steps ------------------------------------------------------------------------------------------------
    def open_step(self, card) -> dict:
        kw = card.kw
        notes = []
        if str(kw.params.get("NLGEOM", "NO")).upper() == "YES":
            notes.append("large transformations (NLGEOM=YES): not read, dyna_jax computes in small ones")
        if "PERTURBATION" in kw.params:
            notes.append("a linear perturbation step (PERTURBATION): read as the response to its own loads on the "
                         "supports of its base state, from rest (the state of the base is not read)")
        known = ("NAME", "NLGEOM", "INC", "AMPLITUDE", "UNSYMM", "EXTRAPOLATION", "PERTURBATION")
        unread = [p for p in kw.params if p not in known]
        if unread:
            notes.append(f"its parameters {unread} are not read")
        ignored = [p for p in ("INC", "UNSYMM", "EXTRAPOLATION") if p in kw.params]
        if ignored:
            _log.info("setup: %s: %s of the step: settings of the increments and the solver of the other code, not "
                      "read (dyna_jax takes the increments of the path)", kw.location, ignored)
        amplitude = str(kw.params.get("AMPLITUDE", "")).upper() or None
        return {"card": card, "notes": notes, "entries": [], "analysis": None, "settings": {}, "period": 1.0,
                "increment": None, "default": amplitude, "refused": None, "new": set(),
                "perturbation": "PERTURBATION" in kw.params}

    def procedure(self, step, card) -> None:
        kw = card.kw
        if step["analysis"] is not None:
            step["refused"] = "two procedures in one step"
            self.report(kw, "a second procedure in one step: the step is not read")
            return
        analysis = _PROCEDURES[kw.name]
        step["analysis"] = analysis
        step["perturbation"] = step["perturbation"] or kw.name in _PERTURBATIONS
        row = kw.data[0] if kw.data else []
        notes = []
        if analysis == "modal":
            count = _integer(row[0]) if row and row[0] else None
            if count is None or count < 1:
                step["refused"] = "a frequency step without a number of modes"
                self.report(kw, "frequency step without a number of eigenvalues: the step is not read")
                return
            step["settings"] = {"n_modes": count}
            if len(row) > 1 or [p for p in kw.params if p != "EIGENSOLVER"]:
                notes.append("its shift, its band and its parameters (dyna_jax computes the lowest modes)")
            if "EIGENSOLVER" in kw.params:
                _log.info("setup: %s: the eigensolver of the other code is not read", kw.location)
        else:
            period = _number(row[1], kw) if len(row) > 1 and row[1] else 1.0
            increment = _number(row[3], kw) if len(row) > 3 and row[3] else None
            if "DIRECT" in kw.params and row and row[0]:
                increment = _number(row[0], kw)
            if period <= 0.0:
                step["refused"] = "a step of no time"
                self.report(kw, "a step of a time period <= 0: the step is not read")
                return
            step["period"], step["increment"] = period, increment
            known = ("DIRECT",) if analysis == "static" else ("APPLICATION",)
            unread = [p for p in kw.params if p not in known]
            if analysis == "transient" and "EXPLICIT" in kw.params:
                notes.append("its explicit scheme (choose the scheme by transient_settings)")
                unread = [p for p in unread if p != "EXPLICIT"]
            if unread:
                notes.append(f"its parameters {unread}")
            if "APPLICATION" in kw.params:
                _log.info("setup: %s: the application of the dynamic step is a setting of the other code, not read",
                          kw.location)
        if notes:
            self.report(kw, "procedure read; not read: " + "; ".join(notes))

    def finish(self, model, steps):
        """The steps: their declarations as active in each (the propagation of the format resolved), the model
        declarations they make inactive, their paths. A general step continues the last general step; a linear
        perturbation step (``*FREQUENCY``, ``PERTURBATION``) takes the supports of that base state and its own
        loads, and neither advances the time nor passes anything to the next step."""
        model_entries = [e for e in model if e.body["kind"] != "material"]
        out, previous, elapsed = [], None, 0.0
        for k, step in enumerate(steps):
            card = step["card"]
            name = card.kw.params.get("NAME") if isinstance(card.kw.params.get("NAME"), str) else f"Step-{k + 1}"
            perturbation = step["perturbation"]
            if step["refused"] is not None or step["analysis"] is None:
                reason = step["refused"] or "a step without a procedure (*STATIC, *FREQUENCY, *DYNAMIC)"
                self.report(card.kw, f"step {name!r}: not read ({reason})")
                for entry in step["entries"]:
                    self.report(entry.card.kw, f"in the step {name!r}, which is not read")
                elapsed += 0.0 if perturbation else step["period"]
                continue
            inactive = set(previous["inactive"]) if previous is not None else set()
            inherited = list(previous["entries"]) if previous is not None else []
            if perturbation:                           # the response to its own loads, on the supports of the base
                inherited = [e for e in inherited if e.keyword == "BOUNDARY"]
            active = [(e, "model") for e in model_entries if e.body["name"] not in inactive]
            active += [(e, "inherited") for e in inherited]
            # the values at the end of the previous step, where the ramp of a static step starts (a support from
            # its prescribed value even when OP=NEW removes it: the displacement is continuous)
            starts = {"BOUNDARY": self.values_of([e for e, _ in active if e.keyword == "BOUNDARY"])}
            removed = []
            for keyword in step["new"]:                # OP=NEW: those in effect before the step, not its own
                removed += [a for a in active if a[0].keyword == keyword]
                active = [a for a in active if a[0].keyword != keyword]
            for keyword in ("CLOAD", "DLOAD", "DSLOAD"):
                starts[keyword] = self.values_of([e for e, _ in active if e.keyword == keyword])
            for entry, origin in removed:
                if origin == "model":
                    inactive.add(entry.body["name"])
            # in a static step the format ramps the loads that OP=NEW removes down to zero (a dynamic one removes
            # them at once): they stay in this step, by their path, and leave the next ones
            ramped = [e for e, _ in removed if e.keyword != "BOUNDARY" and step["analysis"] == "static"
                      and not perturbation and any(v * e.end_factor != 0.0 for v in e.dofs.values())]
            freed = set().union(*[e.dofs for e, _ in removed if e.keyword == "BOUNDARY"]) if removed else set()
            own = []
            for entry in step["entries"]:
                problem = self.replace(entry, active, own, inactive)
                if problem is not None:
                    self.report(entry.card.kw, f"in the step {name!r}: {problem}: the later card not read")
                    continue
                values = starts.get(entry.keyword, {})
                entry.start = {}
                for component in entry.body["values"]:
                    found = {values.get(d, 0.0) for d in entry.dofs if self.component(entry, d) == component}
                    entry.start[component] = found.pop() if len(found) == 1 else None
                if None in entry.start.values() and step["analysis"] == "static" and entry.amplitude is None:
                    self.report(entry.card.kw, f"in the step {name!r}: its dofs held different values at the end of "
                                               "the previous step: its path ramps them all from zero")
                own.append(entry)
            freed -= set().union(*[e.dofs for e in own if e.keyword == "BOUNDARY"]) if own else set()
            if freed and step["analysis"] == "static":
                self.report(card.kw, f"step {name!r}: OP=NEW frees {len(freed)} supported dofs, whose reactions the "
                                     "format releases over a static step: dyna_jax frees them at its start")
            if k > 0 and any(e.body["kind"] == "contact" for e in model_entries):
                self.report(card.kw, f"step {name!r}: dyna_jax starts each step from rest; this one continues the "
                                     "previous step of the file (its contact state; deferred: an analysis given a "
                                     "starting state)")
            kept = [a[0] for a in active if a[1] == "inherited"]
            entries = kept + ramped + own
            times, path = self.path(step, entries, own, ramped, elapsed)
            ramped_names = {e.body["name"] for e in ramped}
            out.append({"name": name, "analysis": step["analysis"], "declarations": [e.body for e in entries],
                        "inactive": sorted(inactive - ramped_names, key=self.order(model_entries)),
                        "path": path, "times": times, "settings": step["settings"],
                        "source": {"file": card.kw.file, "line": int(card.kw.location.rsplit(":", 1)[1])}})
            if step["notes"]:
                self.report(card.kw, f"step {name!r} read; not read: " + "; ".join(step["notes"]))
            if not perturbation:
                previous = {"entries": kept + own, "inactive": inactive}
                elapsed += step["period"]
        return out

    @staticmethod
    def order(entries):
        index = {e.body["name"]: k for k, e in enumerate(entries)}
        return lambda name: index.get(name, len(index))

    @staticmethod
    def component(entry, dof) -> str:
        return "p" if entry.body["kind"] == "pressure" else dof[1]

    def values_of(self, entries) -> dict:
        """The value of each dof of ``entries`` at the end of the last general step (its amplitude there)."""
        return {dof: v * e.end_factor for e in entries for dof, v in e.dofs.items()}

    def replace(self, entry, active: list, own: list, inactive: set) -> str | None:
        """Resolve ``entry`` against the declarations of its keyword in effect (``active``, those of the previous step
        and the model; ``own``, the earlier ones of its step; both changed in place, and ``inactive`` the model
        declarations it replaces): ``OP=MOD`` replaces a
        declaration whose dofs it all gives, and the components it gives of one whose every node it gives (the others
        stay, a declaration of their own); supports of the same motion on shared dofs both stay (`Setup` holds the
        first). Another overlap is a problem (returned, the card not read), as a load on the dofs of a load of the
        same kind by another keyword (the format would replace it, dyna_jax would add them)."""
        replaced, splits = [], []
        for old, origin in active + [(e, "own") for e in own]:
            shared = set(old.dofs) & set(entry.dofs)
            if not shared or old.body["kind"] != entry.body["kind"]:
                continue
            if old.keyword != entry.keyword:
                return (f"{entry.body['kind']} on {len(shared)} dofs that the {old.body['kind']} "
                        f"{old.body['name']!r} loads too (the format would replace it)")
            if set(old.dofs) <= set(entry.dofs):
                replaced.append((old, origin))
                continue
            if entry.keyword == "BOUNDARY" and all(old.dofs[d] == entry.dofs[d] for d in shared) and \
                    (all(old.dofs[d] == 0.0 for d in shared) or (origin == "own" and old.amplitude == entry.amplitude)):
                continue                                # the same motion: Setup holds it once
            remainder = self.remainder(old, shared)
            if remainder is None:
                return (f"it changes {len(shared)} dofs of the {old.body['kind']} {old.body['name']!r}, not all of its "
                        "region (a declaration of its own for those nodes: declare the step with Setup)")
            splits.append((old, origin, remainder))
        for old, origin in replaced + [(o, g) for o, g, _ in splits]:
            active[:] = [a for a in active if a[0] is not old]
            own[:] = [e for e in own if e is not old]
        for old, origin, remainder in splits:
            if origin == "own":
                own.append(remainder)
            else:
                active.append((remainder, "inherited"))
        for old, origin in replaced + [(o, g) for o, g, _ in splits]:
            if origin == "model":
                inactive.add(old.body["name"])
        return None

    def remainder(self, old, shared: set):
        """The declaration of the components of ``old`` that ``shared`` leaves, when ``shared`` is the same components
        on every node (or cell) of ``old``: a new declaration of those components on its region (None otherwise)."""
        if old.body["kind"] == "pressure":
            return None
        places = {}
        for dof in shared:
            places.setdefault(dof[0], set()).add(dof[1])
        removed = {frozenset(c) for c in places.values()}
        if set(places) != {dof[0] for dof in old.dofs} or len(removed) != 1:
            return None
        (components,) = removed
        body = {key: value for key, value in old.body.items() if key not in ("name", "values", "source")}
        body = {"kind": old.body["kind"], "name": self.name(old.body["kind"]), **body}
        body["values"] = {c: v for c, v in old.body["values"].items() if c not in components}
        body["source"] = dict(old.body["source"], values={c: p for c, p in old.body["source"]["values"].items()
                                                          if c not in components})
        _log.info("setup: %s: the components %s of %r change in a later step: the others are the declaration %r",
                  old.card.kw.location, sorted(components), old.body["name"], body["name"])
        return _Entry(body, old.keyword, old.card, dofs={d: v for d, v in old.dofs.items() if d not in shared},
                      amplitude=old.amplitude, end_factor=old.end_factor)

    def path(self, step, entries, own: list, ramped: list, elapsed: float):
        """The times of the step and the path of its values that vary: those of its own declarations, under their
        amplitude, or from their value at the start of the step by the ramp of a static step (held in a dynamic one);
        those of the declarations of the previous steps at the value they had there (their amplitude when it is in
        total time); those that OP=NEW removes in a static step, ramped down to zero. The factor of each at the end of
        a general step is kept (``end_factor``)."""
        analysis = step["analysis"]
        if analysis == "modal":
            return [], {}
        period, increment = step["period"], step["increment"]
        ramp = (step["default"] or ("RAMP" if analysis == "static" else "STEP")) == "RAMP"
        own_ids, ramped_ids = set(map(id, own)), set(map(id, ramped))

        def table(entry):
            """The amplitude of ``entry`` read in this step: its own one, or one in total time that it carries."""
            if entry.amplitude is None:
                return None
            amplitude = self.amplitudes[entry.amplitude.upper()]
            return amplitude if id(entry) in own_ids or (id(entry) not in ramped_ids and amplitude[3]) else None

        breaks = {0.0, period}
        for entry in entries:
            amplitude = table(entry)
            if amplitude is not None:
                local = amplitude[1] - elapsed if amplitude[3] else amplitude[1]
                breaks |= {float(t) for t in local if 0.0 < t < period}
        points = sorted(breaks)
        times = [0.0]
        for a, b in zip(points[:-1], points[1:]):
            count = max(1, math.ceil((b - a) / increment - 1e-9)) if increment else 1
            times += [a + (b - a) * (j + 1) / count for j in range(count)]
        times[-1] = period
        sampled = np.asarray(times if analysis == "transient" else times[1:])
        path = {"time": sampled.tolist()} if analysis == "transient" else {}
        ends = {}
        for entry in entries:
            amplitude, values = table(entry), entry.body["values"]
            curves = {}
            if id(entry) in ramped_ids:
                curves = {c: v * entry.end_factor * (1.0 - sampled / period) for c, v in values.items()}
                ends[id(entry)] = 0.0
            elif amplitude is not None:
                factor = np.interp(sampled + (elapsed if amplitude[3] else 0.0), amplitude[1], amplitude[2])
                curves = {c: v * factor for c, v in values.items()}
                ends[id(entry)] = float(factor[-1])
            elif id(entry) in own_ids:
                ends[id(entry)] = 1.0
                if ramp:
                    curves = {c: (entry.start.get(c) or 0.0) + (v - (entry.start.get(c) or 0.0)) * sampled / period
                              for c, v in values.items()}
            elif entry.end_factor != 1.0:                 # held at its value at the end of the previous step
                curves = {c: np.full(sampled.shape, v * entry.end_factor) for c, v in values.items()}
            for c, curve in curves.items():
                if isinstance(values[c], float) and (values[c] != 0.0 or np.any(curve != 0.0)):
                    path[f"{entry.body['name']}.{c}"] = curve.tolist()
        if not step["perturbation"]:
            for entry in entries:
                entry.end_factor = ends.get(id(entry), entry.end_factor)
        return sampled.tolist(), path

class _NotRead(Exception):
    """A token of a card that the setup reader cannot resolve: the card (or its line) stays reported."""


@dataclass
class Sets:
    """The names of the deck and their resolution, case ignored as the format does: ``node_sets``, ``element_sets``,
    ``surfaces`` (those of ``DeckData``, completed by the sets the reader adds), the instances ``{upper name: (name,
    part key, node offset, element offset)}``, the offsets of the assembly, the ids of the nodes, the types of the
    elements ``{id: (type of the file, neutral type)}``, the faces of each type and label, the nodes of the continuum
    elements and those of the elements read, the dimension of the model; ``turned``, the nodes of a ``*TRANSFORM``
    and its set (`refuse_turned`)."""

    node_sets: dict
    element_sets: dict
    surfaces: dict
    instances: dict
    assembly_offsets: tuple
    part_deck: bool
    node_ids: set
    types: dict
    face_of: object
    continuum_nodes: set
    dim: int
    element_nodes: set = field(default_factory=set)
    turned: dict = field(default_factory=dict)
    added: dict = field(default_factory=lambda: {"node": [], "element": [], "surface": []})

    def __post_init__(self):
        self.upper = {kind: {name.upper(): name for name in sets}
                      for kind, sets in (("node", self.node_sets), ("element", self.element_sets),
                                         ("surface", self.surfaces))}
        self.part_instances = {}
        for name, part, _, _ in self.instances.values():
            self.part_instances.setdefault(part, []).append(name)

    def taken(self, name: str) -> bool:
        return any(name.upper() in names for names in self.upper.values())

    def add(self, kind: str, name: str, ids) -> str:
        target = {"node": self.node_sets, "element": self.element_sets, "surface": self.surfaces}[kind]
        target[name] = np.asarray(ids, dtype=np.int64)
        self.upper[kind][name.upper()] = name
        self.added[kind].append(name)
        return name

    def scoped(self, token: str, scope) -> list:
        """The names that a set name of a card means in its scope: the name in the model or the assembly; ``<I>.<name>``
        for each instance of a part, or for the instance of an instance block."""
        if scope is None:
            return [token]
        if scope[0] == "instance":
            return [f"{scope[1]}.{token}"]
        return [f"{instance}.{token}" for instance in self.part_instances.get(scope[1], [])]

    def node_offsets(self, scope) -> list:
        if scope is None:
            return [self.assembly_offsets[0]] if self.part_deck else [0]
        if scope[0] == "instance":
            return [self.instances[scope[1].upper()][2]]
        return [self.instances[i.upper()][2] for i in self.part_instances.get(scope[1], [])]

    def refuse_turned(self, what: str, ids) -> None:
        """Refuse ``what`` (a support, a load, an equation) on nodes whose dofs are along the axes of a
        ``*TRANSFORM``: its components are not those of the global axes."""
        node = next((i for i in np.asarray(ids).tolist() if i in self.turned), None)
        if node is not None:
            raise _NotRead(f"{what}, whose dofs are in the system of the *TRANSFORM of {self.turned[node]!r} (e.g. "
                           f"node {node}): not read (its components are not along the global axes; the rectangular "
                           "systems are in DeckData.frames); declare it with setup.frame and frame=")

    def node_region(self, token: str, scope, kw):
        """``(region, ids)``: a set of the deck by its name (``region`` its stored name, ``ids`` its nodes), or node
        numbers (``region`` None)."""
        number = _integer(token)
        ids = None
        if number is not None:
            ids = [number + offset for offset in self.node_offsets(scope)]
        elif "." in token and scope is None and token.partition(".")[0].upper() in self.instances \
                and _integer(token.partition(".")[2]) is not None:
            instance = self.instances[token.partition(".")[0].upper()]
            ids = [_integer(token.partition(".")[2]) + instance[2]]
        if ids is not None:
            missing = [i for i in ids if i not in self.node_ids]
            if missing or not ids:
                raise _NotRead(f"{kw.location}: the node {token!r} is not in the deck: the card is not read")
            return None, np.asarray(ids, dtype=np.int64)
        names = [self.upper["node"].get(n.upper()) for n in self.scoped(token, scope)]
        if not names or None in names:
            raise _NotRead(f"{kw.location}: the node set {token!r} is not in the deck: the card is not read")
        if len(names) > 1:
            raise _NotRead(f"{kw.location}: the node set {token!r} of a part of several instances: not read")
        return names[0], np.asarray(self.node_sets[names[0]], dtype=np.int64)

    def node_ids_of(self, region):
        return self.node_sets[region]

    def element_names(self, token: str, scope) -> list:
        names = [self.upper["element"].get(n.upper()) for n in self.scoped(token, scope)]
        return [n for n in names if n is not None and self.element_sets[n].size]

    def element_region(self, token: str, scope, kw):
        """``(region, ids)`` of the elements of a card: a set by its name, or element numbers (region None)."""
        number = _integer(token)
        if number is not None:
            offset = self.assembly_offsets[1] if self.part_deck and scope is None else 0
            if scope is not None and scope[0] != "model":
                offsets = ([self.instances[scope[1].upper()][3]] if scope[0] == "instance" else
                           [self.instances[i.upper()][3] for i in self.part_instances.get(scope[1], [])])
            else:
                offsets = [offset]
            ids = np.asarray([number + o for o in offsets], dtype=np.int64)
            if not all(int(i) in self.types for i in ids):
                raise _NotRead(f"{kw.location}: the element {token!r} is not read: the line is not read")
            return None, ids
        names = self.element_names(token, scope)
        if len(names) != 1:
            raise _NotRead(f"{kw.location}: the element set {token!r} is unknown, empty, or of a part of several "
                           "instances: the line is not read")
        return names[0], np.asarray(self.element_sets[names[0]], dtype=np.int64)

    def element_types(self, names) -> set:
        """The types of the file of the elements of the sets ``names``."""
        return {self.types[int(e)][0] for n in names for e in self.element_sets[n] if int(e) in self.types}

    def cells_of(self, regions) -> set:
        return {int(e) for r in regions for e in self.element_sets[r]}

    def faces(self, ids, label: str):
        """Rows (element id, face) of the face ``label`` (``S1``...) of the elements ``ids``, None when one of them
        has no such face."""
        rows = []
        for e in np.asarray(ids).tolist():
            face = self.face_of(int(e), label)
            if face is None:
                return None
            rows.append((int(e), face))
        return np.asarray(rows, dtype=np.int64).reshape(-1, 2)

    def surface(self, token: str, scope):
        names = [self.upper["surface"].get(n.upper()) for n in self.scoped(token, scope)]
        return names[0] if len(names) == 1 and names[0] is not None else None

    def computed(self, surface: str) -> bool:
        """Whether the surface has faces of elements that dyna_jax computes (none of a rigid element)."""
        rows = self.surfaces[surface]
        return bool(rows.shape[0]) and all(self.types.get(int(e), ("R3D4",))[0] not in _RIGID_TYPES
                                           for e in rows[:, 0])

    def in_cells(self, ids) -> bool:
        return bool(set(np.asarray(ids).tolist()) & self.continuum_nodes)

    def continuum(self, ids) -> bool:
        return bool(len(ids)) and set(np.asarray(ids).tolist()) <= self.continuum_nodes


def _integer(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _number(text, kw) -> float:
    """A number of a card; a field that is not one (a parameter of the file, ``<name>``) makes its card not read."""
    try:
        return float(str(text).replace("D", "E").replace("d", "e"))
    except ValueError:
        raise _NotRead(f"{kw.location}: {text!r} is not a number (the parameters of a file are not read): the card "
                       "is not read") from None


def translate(cards, sets: Sets, planar: dict, report) -> dict:
    """The setup of the deck, the dict of ``DeckData.setup``; ``report(kw, text)`` is called for each keyword (or
    line) not taken, with its reason. ``cards``: the `_Card` of the keywords that the
    mesh reader did not take, in the order of the file; ``sets`` the names of the deck (`Sets`), completed by the
    sets that the setup adds; ``planar`` the hypothesis of each planar continuum type."""
    translator = _Translator(cards, sets, report, planar)
    model, steps = translator.run()
    steps = translator.finish(model, steps)
    setup = {"schema": SETUP_SCHEMA, "declarations": [e.body for e in model], "steps": steps,
             "sets": {kind: list(names) for kind, names in sets.added.items()}}
    return setup
