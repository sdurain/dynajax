"""The formulation that a deck gives its hexahedra, and the integration of dyna_jax that gives the same stiffness.

A reader keeps the element type of the file (``ElementBlock.source_type``) and, for Ansys, the options of its element
type (``ElementBlock.options``, the nonzero KEYOPT); it never applies them (D-018: the mesh only).
``dyna_jax.model.Mesh.from_deck`` asks `formulation` what they mean for each block, and ``Setup.build`` says at INFO
level the cells whose declared ``integration=`` is not the one of the file (decision
``docs/decisions/2026-12-02-deck-hints.md``). Nothing changes in a computation.

The table holds the solid types whose formulation the default of dyna_jax (full integration) does not reproduce, or
reproduces under one keyword only: the linear and quadratic hexahedra. The tetrahedra of the decks (Ansys SOLID187,
Abaqus C3D4 and C3D10) are integrated as in dyna_jax and are not listed; a type absent from the table says nothing.

==========  =====  ===========================================================  ===================
type        cells  formulation of the file                                       ``integration=``
==========  =====  ===========================================================  ===================
SOLID185    hex8   KEYOPT(2) = 0 (default): full rule, mean dilatation (B-bar)   ``"bbar"``
                   KEYOPT(2) = 1: one point, hourglass control                   none
                   KEYOPT(2) = 2, 3: enhanced strain                             none
SOLID186    hex20  KEYOPT(2) = 0 (default): reduced rule, 2x2x2                  ``"reduced"``
                   KEYOPT(2) = 1: full rule, 3x3x3                               ``"full"``
C3D8        hex8   selectively reduced: the dilatation by a lower rule (B-bar)  ``"bbar"``
C3D8R       hex8   one point, hourglass control                                  none
C3D8I       hex8   incompatible modes                                            none
C3D20       hex20  full rule, 3x3x3                                              ``"full"``
C3D20R      hex20  reduced rule, 2x2x2                                           ``"reduced"``
C3D8H ...   hex8   hybrid (mixed u-P): C3D8H, C3D8RH, C3D8IH                     none
C3D20H ...  hex20  hybrid (mixed u-P): C3D20H, C3D20RH                           none
CHEXA       hex8   probably reduced shear integration with bubble functions      none
                   (the default of a PSOLID without IN and ISOP; PSOLID not read)
==========  =====  ===========================================================  ===================

SOLID185 and SOLID186 with KEYOPT(6) nonzero (mixed u-P) have no equivalent either, as the hybrid types of Abaqus
(the pressure an unknown of its own). Sources: the element and theory references of the codes (SOLID185, SOLID186;
Abaqus solid continuum elements and their selectively reduced integration), the Nastran PSOLID entry for CHEXA
(secondary sources: the default is said "probable"); the mean dilatation is that of Hughes, *The Finite Element
Method*, §4.4 (``elements/solid.py``). Measured on the SOLID185 hex8 of the pin-disc deck (KEYOPT(2) = 0): the mean
dilatation gives the stiffness of Ansys to 1.1e-13, the full rule differs by 20 % and raises the frequencies of the
disc by up to 5.4 % (decision ``2026-11-27-pin-disc.md``).
"""
from __future__ import annotations

#: The source type of the file -> (software, cell type, option of the formulation or None, formulation by option value).
#: An option value outside the table: unknown, nothing said. A formulation is (its words, the ``integration=`` of
#: ``Setup.elements`` that reproduces it, or None: dyna_jax has none).
_TABLE = {
    "SOLID185": ("Ansys", "hex8", "KEYOPT(2)", {
        0: ("full integration with the mean dilatation, B-bar", "bbar"),
        1: ("uniform reduced integration, one point, with hourglass control", None),
        2: ("the enhanced strain formulation", None),
        3: ("the simplified enhanced strain formulation", None)}),
    "SOLID186": ("Ansys", "hex20", "KEYOPT(2)", {
        0: ("uniform reduced integration, 2x2x2", "reduced"),
        1: ("full integration, 3x3x3", "full")}),
    "C3D8": ("Abaqus", "hex8", None, {
        None: ("selectively reduced integration, the dilatation by its mean over the cell: B-bar", "bbar")}),
    "C3D8R": ("Abaqus", "hex8", None, {None: ("reduced integration, one point, with hourglass control", None)}),
    "C3D8I": ("Abaqus", "hex8", None, {None: ("incompatible modes", None)}),
    "C3D20": ("Abaqus", "hex20", None, {None: ("full integration, 3x3x3", "full")}),
    "C3D20R": ("Abaqus", "hex20", None, {None: ("reduced integration, 2x2x2", "reduced")}),
    "C3D8H": ("Abaqus", "hex8", None, {None: ("the hybrid formulation, mixed u-P", None)}),
    "C3D8RH": ("Abaqus", "hex8", None, {None: ("the hybrid formulation, mixed u-P, with reduced integration, one "
                                               "point, and hourglass control", None)}),
    "C3D8IH": ("Abaqus", "hex8", None, {None: ("the hybrid formulation, mixed u-P, with incompatible modes", None)}),
    "C3D20H": ("Abaqus", "hex20", None, {None: ("the hybrid formulation, mixed u-P, with full integration, 3x3x3",
                                                None)}),
    "C3D20RH": ("Abaqus", "hex20", None, {None: ("the hybrid formulation, mixed u-P, with reduced integration, "
                                                 "2x2x2", None)}),
    "CHEXA": ("Nastran", "hex8", None, {
        None: ("probably reduced shear integration with bubble functions, the default of a PSOLID without IN and "
               "ISOP; the PSOLID is not read", None)}),
}
#: The option of the Ansys solids that turns them into a mixed u-P formulation (0, the default: pure displacement).
_MIXED = "KEYOPT(6)"


def formulation(source_type: str, cell_type: str, options: dict) -> tuple | None:
    """What the file gives cells of type ``cell_type`` read from elements ``source_type`` with the element options
    ``options`` (``ElementBlock.options``: the nonzero KEYOPT of an Ansys type; a missing option is 0, its default).

    Returns
    -------
    ``(source, words, integration)`` or None (a type, a cell type or an option value outside the table: nothing to
    say). ``source`` names the software and the element (``"Ansys SOLID185"``), ``words`` the option and the
    formulation (``"KEYOPT(2)=0, the default: full integration with the mean dilatation, B-bar"``), ``integration``
    the ``integration=`` of ``Setup.elements`` that gives the cells the same stiffness (``"full"``, ``"reduced"``,
    ``"bbar"``), or None when dyna_jax has no such formulation.
    """
    entry = _TABLE.get(source_type)
    if entry is None or entry[1] != cell_type:
        return None
    software, _, option, by_value = entry
    if option is None:
        words, integration = by_value[None]
        return f"{software} {source_type}", words, integration
    value = int(options.get(option, 0))
    if value not in by_value:
        return None
    words, integration = by_value[value]
    chosen = f"{option}={value}" + (", the default" if option not in options else "")
    mixed = int(options.get(_MIXED, 0))
    if mixed:
        chosen += f", and {_MIXED}={mixed}"
        words, integration = f"{words}, in the mixed u-P formulation", None
    return f"{software} {source_type}", f"{chosen}: {words}", integration
