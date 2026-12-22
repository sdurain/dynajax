"""`Setup`: the declarations of a model on a mesh and its product tree, one call per line.

    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=3000.0, nu=0.3)             # one material: every cell
    setup.elements("disc", formulation="plane_strain")      # planar cells need a formulation
    setup.displacement("symmetry", nodes="AXIS", x=0.0)     # 0: a support
    setup.displacement("press", nodes="TOP", y=-0.05)       # an imposed displacement
    setup.rigid("floor", point=(0.0, -R), normal=(0.0, 1.0))
    setup.contact("touch", slave="ARC", master="floor", penalty=100.0)
    structure = setup.build()                               # a model.Structure, its values named

The mesh holds the geometry and the degree of the cells (`Mesh.with_degree`); the setup says what the cells compute
(`elements`) and with which material (`material`). Solid cells are solids by default: a 3D model needs no
``elements`` line (decision ``docs/decisions/2026-11-22-elements-and-degree.md``).

One rule for every declaration (decision ``docs/decisions/2026-11-21-setup-api.md``): the **descriptors are
strings** (the name of the declaration, a region, a law, a formulation, the master of a contact), and **every
number is a keyword**, which becomes the named value ``"<declaration>.<keyword>"``: ``"polymer.E"``, ``"press.y"``,
``"floor.point"``, ``"touch.penalty"``. Each descriptor says which keywords it takes: a law the parameters of its
energy density (`elements.materials`), a formulation its own (the thickness of a plane model).

=============================================================  =========================================================
declaration                                                    what it declares, and its values
=============================================================  =========================================================
``material(name, *, law=None, rho=None,                       defines a material: ``law=None`` is isotropic
damping_mass=None, damping_stiffness=None, **parameters)``     linear elasticity (``E``, ``nu``),
                                                               ``"orthotropic_elastic"`` an orthotropic one in its
                                                               own axes (``Ex``, ``Ey``, ``Ez``, ``nu_xy``,
                                                               ``nu_yz``, ``nu_xz``, ``G_xy``, ``G_yz``, ``G_xz``:
                                                               the global ones, or those of the ``frame=`` of its
                                                               assignment); ``rho`` the density; ``damping_mass``
                                                               and ``damping_stiffness`` the Rayleigh damping of its
                                                               cells, added to that of the structure
``assign(material, cells, *, name=None, frame=None)``          gives a material to cells, a region or a list of
                                                               them (see below); the axes of a frame for an
                                                               orthotropic material
``elements(name, cells=None, *, formulation=None,              what cells compute (all of them by default):
integration=None, **parameters)``                              ``"solid"`` (the default of solid cells),
                                                               ``"plane_strain"``, ``"plane_stress"`` (``thickness``,
                                                               1.0 by default), ``"axisymmetric"``; ``"shell"``
                                                               (``thickness``, ``drilling``) for the surfaces of a 3D
                                                               model; the rule of their stiffness, ``"full"`` (None),
                                                               ``"reduced"`` or ``"bbar"`` (the mean dilatation of the
                                                               hex8)
``displacement(name, nodes, *, x=None, y=None, z=None,        a prescribed displacement: 0 a support, otherwise
x_force=None, y_force=None, z_force=None, phase=None,          imposed; ``<c>_force``, a support driven by a force:
frame=None)``                                                  the nodes move together along c (one unknown), pushed
                                                               by that total force; ``frame``, the name of the frame
                                                               of its components (None: the global axes)
``force(name, nodes, *, x=None, y=None, z=None, total=False,   forces on nodes, on each one, or ``total=True`` split
phase=None, frame=None)``                                      equally over them; ``frame`` as above
``pressure(name, facets, *, p, phase=None)``                  a normal pressure on facets (positive: towards the
                                                               matter; the load -p int N_a n dS), the shells
                                                               themselves on their positive face
``gravity(name, cells=None, *, x=None, y=None, z=None,         an acceleration of the cells, which uses their rho
phase=None)``                                                  (the load rho g int N_a dV)
``spin(name, cells=None, *, speed, axis=None,                 cells that turn steadily at ``speed`` (rad/s) about
point=None)``                                                  ``axis`` through ``point``: the model in their rotating
                                                               frame (the centrifugal load, the spin softening of K,
                                                               the Coriolis forces of `Structure.gyroscopic`)
``rigid(name, *, point, normal=None, radius=None,             a rigid body, the master of a contact: a plane
axis=None, shape="plane", angle=None, rotation_axis=None)``    (``point``, ``normal``), a sphere (``shape=
                                                               "sphere"``: its centre ``point``, ``radius``) or in
                                                               3D an infinite cylinder (``shape="cylinder"``:
                                                               ``point``, ``axis``, ``radius``); turned by ``angle``
                                                               (radians; None: it does not turn) about
                                                               ``rotation_axis`` through its ``point``
``contact(name, slave, master, *, penalty=None,                a contact of the slave facets against a rigid (its
method="penalty", friction=None, sliding="small", gap=None,    name) or a region; ``method``, ``"penalty"``,
drive=None, omega=None, axis=None, centre=None)``              ``"augmented"`` (its multipliers updated to
                                                               ``contact_tol``) or ``"lagrange"`` (multipliers
                                                               unknowns of the equilibrium); ``penalty``, 10 by
                                                               default (1 for ``"lagrange"``); ``friction``, Coulomb's
                                                               coefficient (None: without friction); ``sliding``,
                                                               ``"small"`` or ``"large"`` (two meshed surfaces);
                                                               ``gap``, the initial gap given (None: the geometry's),
                                                               also per slave node or a function of their
                                                               coordinates; ``drive``, the velocity of the master
                                                               matter along its mesh (None: none; with friction, small
                                                               sliding), or ``"rotation"``: the master turns at
                                                               ``omega`` (rad/s) about ``axis`` through ``centre``
``initial_velocity(name, nodes, *, x=None, y=None, z=None,     the velocity of nodes at the start of a transient
frame=None)``                                                  analysis (the other dofs at rest); ``frame`` as above
``damping(*, mass=0.0, stiffness=0.0, ratio=0.0)``             the damping of the whole structure (no name, no
                                                               region), C = mass M + stiffness K on every cell, added
                                                               to those of the materials (``material(...,
                                                               damping_mass=, damping_stiffness=)``); ``ratio``, the
                                                               modal damping ratio of every mode (the transient on
                                                               the modes)
``constraint(name, terms, *, value=0.0)``                      a linear relation between dofs, sum_i c_i u_i = v, at
                                                               each node of its regions: ``terms`` the list of
                                                               ``(nodes, component, coefficient)``, the first term its
                                                               slave (eliminated master-slave); ``value`` v
``connection(name, nodes, reference, *, kind="rigid",          the nodes of a region tied to one reference node: they
components=None, weights=None)``                               follow its rigid motion (``"rigid"``, small rotations),
                                                               or it follows their weighted mean motion and spreads
                                                               its force and moment over them (``"mean"``; ``weights``
                                                               equal, ``"area"`` or one per node); no value
``bond(name, slave, master, *, components=None)``              two surfaces meshed apart tied: each node of the slave
                                                               facets follows the point of the master facets that it
                                                               projects on, along ``components`` (``"xyz"``: all); no
                                                               value
``frame(name, *, axes=None, origin=None, axis=None,            the axes of a displacement, a force or an initial
shape="rectangular")``                                         velocity (their ``frame=``): the rows of ``axes``, the
                                                               same at every node or one set per node, or
                                                               ``"cylindrical"``, the radial, tangential and axial
                                                               directions about ``axis`` through ``origin``; no
                                                               value, but for the axes of a material (``assign(...,
                                                               frame=)``): ``axes``, or ``origin`` and ``axis``
=============================================================  =========================================================

A value is a number, or a field of the size of the mesh: one per cell [n_cells] (material, elements, pressure: the cell
of each facet; gravity) or one per node [n_nodes] (displacement, force, the penalty, the friction and the gap of each
slave node, initial velocity, the value of a constraint: that of the node of the slave of each equation); only the
entries of the region count. The ``<c>_force`` of a displacement is a number (a total force). ``point`` and ``normal``
are vectors [d], d = 2 for a planar mesh (x, y; in axisymmetry x is the radius), 3 otherwise, the ``drive`` of a contact
a vector [d] or one vector per node [n_nodes, d], its ``axis`` and ``centre`` vectors [d] (``drive="rotation"``), the
``axis`` and the ``rotation_axis`` of a rigid vectors [3], and ``radius``, the ``angle`` of a rigid, the ``omega`` of a
contact and the values of the damping numbers; ``z=`` is refused in 2D. The place of each value is `PLACES`
(`_place`). The ``gap`` of a contact may also be given per slave node or as a function of their
coordinates (`Setup.contact`): its value stays a number or one per node.

**The phase of a load** (``phase=`` of ``displacement``, ``force``, ``pressure`` and ``gravity``, in radians): the
load of a harmonic analysis (`analysis.harmonic_analysis`) is A cos(omega t + phase) = Re(A e^{i phase}
e^{i omega t}), A its amplitudes. None (the default): in phase, without a named value (the values of a model without
phases do not change); a number (0.0 included), or a field at the place of the amplitudes (one per node for a force
and a displacement, a number for a ``total=True`` force; one per cell for a pressure and a gravity): the value
``"<name>.phase"``, which ``jax.vmap`` and ``jax.grad`` sweep. A static and a transient analysis take the amplitudes
and **ignore the phase** (as a static analysis ignores the damping), so that one setup serves a preload and a
harmonic response; on their paths a phase is refused. A phase in degrees is ``jnp.deg2rad(...)``: one unit.

**Every cell of the mesh enters the model**, so the mesh is checked by ``Setup(mesh)``, in this order: every cell
type has an element (hex8, tet4, hex20, tet10, quad4, tri3, quad8, tri6, the springs, masses, trusses and beams), and
no linear cell shares an edge with a quadratic one (``mesh.with_degree(2)`` makes them all quadratic).

**The dimension of the model** (task T04.4): a mesh with solid cells, with trusses or beams, with planar cells out of z
= 0, or without any continuous cell is 3D, and its planar cells are shells to declare (``formulation="shell"``). Planar
cells alone in z = 0 are a planar model, until a first ``elements(..., formulation="shell")`` makes it 3D: refused once
a declaration that depends on the dimension exists (a displacement, a force, a pressure, a gravity, a rigid, a contact,
an initial velocity, a constraint, a connection, a bond, a frame): **declare the shells before the other declarations**.

**The elements**: a solid cell that no ``elements`` declaration covers is a solid, in full integration; a planar cell
needs one, with its formulation, and a shell its own (refused by the build otherwise). The declarations do not overlap.
``integration="reduced"`` integrates the stiffness of the hex20 by the 2x2x2 Gauss rule and that of the quad8 by the
2x2 one (the mass, the gravity and ``cell_volume`` keep the full rule): it is refused on hex8 and quad4, whose reduced
rule has spurious modes without a stabilization, and on a declaration without hex20 nor quad8; the simplices keep their
one rule (said at INFO level). ``integration="bbar"`` gives the hex8 the mean dilatation (B-bar: the dilatation of each
point replaced by its mean over the cell, `elements.solid`), which lifts their volumetric locking as nu tends to 0.5; it
is refused on a declaration that holds other cells.

**The material of a cell**, in this order: that of the ``assign`` that holds it (two assignments do not overlap); else
that of its part in the product tree (``Part``, ``PartDefinition``, ``ProductTree.with_material``; an assignment wins
over it, said at INFO level); else that of the assignment of a deck (`Setup.from_deck`); else, **in a model without
``assign``**, for the cells that remain, **the** material assigned to nothing when there is exactly one (the materials
that the tree names aside), said at INFO level when a tree or another material is there. **Once there is an
``assign``, no material takes the cells that remain**: the build lists the cells without material, by part. A material
defined and given to no cell is said at WARNING level (its values change nothing: their derivatives are zero).

The regions are those of `model._regions` (one rule for the library): a name (a part path, an element set, a node
set, a facet set), ``(kind, name)``, a list of them, or numbers (``mesh.nodes_where(...)``). A region that is
unknown, empty, or that the argument does not take fails at the line that declares it, with the close names.

The names of the declarations are unique: declaring a name again replaces the declaration, at its place, and says so
at INFO level on the logger ``dyna_jax.model.setup`` (a notebook cell runs again without error); a name already
given to another kind of declaration is refused. The order of the declarations changes nothing, except for a dof
that two displacements prescribe (the first one holds it) and the order of the contacts. A setup is on the host:
JAX never sees it. `copy` gives an independent variant; `to_mapping` and `from_mapping` write it to plain data and
read it back, on the same mesh or another one (the schema `SCHEMA`: the current form only, decision
``docs/decisions/2026-12-15-no-backward-compatibility.md``).
`from_deck` declares the model setup that ``exchange.read_deck(path, setup=True)`` read from a file (its model data and
the declarations of one of its steps; decision ``docs/decisions/2026-12-04-deck-setup.md``).

`build` checks the whole model and gives a `model.Structure`, once: a frozen copy of the declarations, whose named
values ``structure.values`` every computation takes, optional and partial (``structure.stiffness({"polymer.E":
2500.0})``, ``analysis.static_analysis(structure, {"press.y": -0.1})``); a new value never compiles again. Declaring
in the setup after the build changes nothing in the structure.
"""
from __future__ import annotations

import copy as _copy
import functools
import logging
from dataclasses import dataclass
from pathlib import Path as _Path
from collections.abc import Sequence
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

from dyna_jax.elements import beam, discrete, materials, reference_element, shell, solid
from dyna_jax.exchange.deck import SETUP_SCHEMA
from dyna_jax.model import _bond
from dyna_jax.model import structure as _structure
from dyna_jax.model._regions import close_names, regions_of
from dyna_jax.model._values import _parallel
from dyna_jax.model import contact as _contact
from dyna_jax.model import _connections, _frames
from dyna_jax.model.contact import LAGRANGE_PENALTY, PENALTY
from dyna_jax.model.mesh import Mesh, _facet_nodes, _indices, _refuse_mixed_degrees
from dyna_jax.model.product import ProductTree

if TYPE_CHECKING:
    from dyna_jax.exchange import DeckData


#: The schema of `Setup.to_mapping`.
SCHEMA = "dyna_jax-setup/11"
#: The kinds of declaration, in the order of the module table: the methods of `Setup`.
DECLARATIONS = ("material", "elements", "displacement", "force", "pressure", "gravity", "rigid", "contact",
                "initial_velocity", "damping", "constraint", "connection", "bond", "frame", "assign", "spin")
#: The laws of `Setup.material`: name -> energy density psi(eps, **parameters); its parameters are those of its
#: signature after eps. ``law=None`` is the first.
_LAWS = {"isotropic_elastic": materials.isotropic_elastic, "orthotropic_elastic": materials.orthotropic_elastic}
#: The formulations of `Setup.elements` and their parameters, with their default values: "solid" for the solid
#: cells (their default), the planar ones (`elements.solid.HYPOTHESES`) for the planar cells.
_FORMULATIONS = {"solid": {}, "plane_strain": {"thickness": 1.0}, "plane_stress": {"thickness": 1.0},
                 "axisymmetric": {}}
#: The formulation of the surfaces of a 3D model (`elements.shell`, tasks T04.4 and T04.5), and the planar cell types,
#: its cells there (`elements.shell.TYPES`).
_SHELL = "shell"
_SURFACES = ("quad4", "tri3", "quad8", "tri6")
#: The declarations that depend on the dimension of the model: none may come before the first shell of a mesh in z = 0.
_DIMENSIONAL = ("displacement", "force", "pressure", "gravity", "rigid", "contact", "initial_velocity", "constraint",
                "connection", "bond", "frame", "spin")
#: The cell types that have an element: `elements.reference_element` of a dimension 2 or 3, the discrete cells
#: (springs, point masses: `elements.discrete`) and the trusses and beams (`elements.beam`, task T04.6), which have no
#: reference element.
_CONTINUOUS = ("hex8", "tet4", "hex20", "tet10", "quad4", "tri3", "quad8", "tri6")
_CELLS = _CONTINUOUS + discrete.TYPES + beam.TYPES
#: The formulations of the trusses and beams, and the kinds of their cells (`elements.beam`).
_LINES = beam.CELLS
#: The rules of `Setup.elements` (``integration=``), the full one first (the default, None). The types of a reduced
#: rule are those of `model.structure._REDUCED` (hex20, quad8); the linear hypercubes, whose reduced rule would have one
#: point, are refused. The mean dilatation (``"bbar"``) is that of the types of `_MEAN_DILATATION`.
_INTEGRATIONS = ("full", "reduced", "bbar")
_ONE_POINT = ("hex8", "quad4")
_MEAN_DILATATION = ("hex8",)
#: The components of a displacement, a force, an acceleration and a velocity (the first three: the axes of a rotation
#: of a contact, a constraint), then the small rotations about the global axes and their moments (task T04.3).
_COMPONENTS = ("x", "y", "z", "rx", "ry", "rz")
#: The three translations, the components of a gravity, a constraint and the axes of a rotation.
_TRANSLATIONS = _COMPONENTS[:3]
#: The three rotations: the components that only a model with rotational dofs has (the keywords of a spring or an
#: inertia give them, `elements.discrete.ROTATIONS`).
_ROTATIONS = _COMPONENTS[3:]
#: The drives of a contact named by a string (``Setup.contact(..., drive=)``; otherwise a velocity, a value): the
#: rotation of the master about an axis (``omega``, ``axis``, ``centre``).
_DRIVES = ("rotation",)
#: The place of the values of each declaration (`model._values`): one per cell [n_cells] or a number ("cell"), one
#: per node [n_nodes] or a number ("node"), a vector [d] ("vector"); a total force, the radius of a rigid sphere or
#: cylinder and the angle of a rigid take a number only ("number"), the drive of a contact a vector [d] or one per node
#: [n_nodes, d] ("node_vector"), and the omega, axis and centre of a contact driven by a rotation a number, then vectors
#: [d], the force of a support driven by a force (``Setup.displacement(..., z_force=)``) a number (`_place`). A bond
#: has no value, a frame none but where it gives the axes of a material (task T03.4, `Setup.build`): its ``axes`` [d,
#: d] ("axes"), its ``origin`` [d] and ``axis`` [3] ("vector").
PLACES = {"material": "cell", "elements": "cell", "displacement": "node", "force": "node", "pressure": "cell",
          "gravity": "cell", "rigid": "vector", "contact": "node", "initial_velocity": "node", "damping": "number",
          "constraint": "node", "connection": "node", "bond": "node", "frame": "vector", "assign": "number",
          "spin": "number"}
#: The arguments that hold a region, per declaration (in the order of the signature); the regions of a constraint
#: are in its ``terms`` (`_encode_terms`).
_REGIONS = {"material": ("cells",), "elements": ("cells",), "displacement": ("nodes",), "force": ("nodes",),
            "pressure": ("facets",), "gravity": ("cells",), "rigid": (), "contact": ("slave", "master"),
            "initial_velocity": ("nodes",), "damping": (), "constraint": (),
            "connection": ("nodes", "reference"), "bond": ("slave", "master"), "frame": (), "assign": ("cells",),
            "spin": ("cells",)}
#: The declarations whose components may be those of a frame (``frame=``).
_FRAMED = ("displacement", "force", "initial_velocity")
#: The kinds of `Setup.connection`.
_CONNECTIONS = ("rigid", "mean")
#: The forces of a support driven by a force (``Setup.displacement``), by component.
_DRIVEN = {f"{c}_force": c for c in ("x", "y", "z")}

#: The end of the messages of a third direction or a rotation in a planar model: the mesh of a flat shell is in z = 0.
_SHELLS_FIRST = ("; the shells of a mesh in z = 0 make it 3D: declare them first, setup.elements(name, "
                 "formulation='shell', thickness=...)")

_log = logging.getLogger(__name__)

#: The end of the name of an assignment read from a deck (``"<material>@deck"``, `Setup.from_deck`): an explicit
#: `Setup.assign` of the same cells wins over it, the product tree too (the order is explicit, tree, deck), where two
#: explicit ones may not overlap. A model of these alone keeps the rule of the cells that remain (the one material
#: assigned to nothing takes them); one explicit `assign` ends it. The ending is reserved.
_DECK = "@deck"
#: The default name of an assignment: ``"<material>@cells"``, so that a second `assign` replaces the first.
_ASSIGNED = "@cells"
#: The name of the damping of the whole structure (`Setup.damping`, no name; the values ``"damping.mass"``,
#: ``"damping.stiffness"``, ``"damping.ratio"``): no other declaration has it.
_GLOBAL = _structure._GLOBAL
#: The keywords of the Rayleigh damping of a material (`Setup.material`), numbers: ``"<material>.damping_mass"``.
_DAMPED = _structure._DAMPED

#: A value of a material: a number, or one per cell [n_cells] (the type that the editor shows of `Setup.material`).
_Value = float | np.ndarray | Sequence[float]


@dataclass(frozen=True, eq=False)
class _Declaration:
    """One declaration: its kind (`DECLARATIONS`) and name, its descriptors as given (``given``: the regions, the
    law, the formulation, ``total``), what its regions give (``found``: ``cells``, ``nodes`` or ``facets`` [f, 2];
    ``slave`` and ``master`` facets of a contact or a bond, ``master`` None and ``rigid`` the name of the rigid for a
    rigid master; nothing for a material, a damping) and its values ``{keyword: float64 array}`` (read-only)."""

    kind: str
    name: str
    given: dict
    found: dict
    values: dict


class Setup:
    """The declarations of a model on a mesh, one call per line: each method adds its declaration and returns nothing.

    Every cell of the mesh enters the model. Planar cells alone in z = 0 are a planar model until a
    ``formulation="shell"``; any other mesh is 3D.

    Parameters
    ----------
    mesh : Mesh
        Every cell type must have an element, and no linear cell may share an edge with a quadratic one
        (``mesh.with_degree(2)`` makes them all quadratic).
    tree : ProductTree, optional
        The product tree: its part paths become regions of the declarations. Refused when a zone names a set unknown to
        the mesh, or when two parts of different materials overlap (``tree.check(mesh)`` lists every problem).

    Examples
    --------
    >>> setup = dj.model.Setup(mesh)
    >>> setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    >>> setup.displacement("clamp", nodes="clamp", x=0.0, y=0.0, z=0.0)
    >>> structure = setup.build()
    """

    def __init__(self, mesh: Mesh, tree: ProductTree | None = None):
        if not isinstance(mesh, Mesh):
            raise TypeError(f"Setup: mesh is a model.Mesh, got {type(mesh).__name__}")
        if tree is not None and not isinstance(tree, ProductTree):
            raise TypeError(f"Setup: tree is a model.ProductTree or None, got {type(tree).__name__}")
        self._mesh, self._tree = mesh, tree
        self._declarations: dict[str, _Declaration] = {}
        self._derive()

    def _derive(self) -> None:
        """The attributes that the mesh and the tree give, after their checks."""
        mesh, tree = self._mesh, self._tree
        self._mesh_dim, self._why_3d = _checked_mesh(mesh)
        self._discrete = np.concatenate([np.full(conn.shape[0], t in discrete.TYPES)
                                         for t, conn in mesh.cells.items()])       # the springs and point masses
        self._lines = np.concatenate([np.full(conn.shape[0], t in beam.TYPES)
                                      for t, conn in mesh.cells.items()])          # the trusses and beams
        self._surfaces = np.concatenate([np.full(conn.shape[0], t in _SURFACES)
                                         for t, conn in mesh.cells.items()])       # planar cells, shells in 3D
        regions = regions_of(mesh, tree)
        self._regions_of = {2: regions, 3: regions.in_3d()}
        self._tree_materials = tree.material_index(mesh) if tree is not None else ([], None)

    @property
    def mesh(self) -> Mesh:
        """The mesh the setup is declared on."""
        return self._mesh

    @property
    def tree(self) -> ProductTree | None:
        """The product tree of the setup (None when it has none)."""
        return self._tree

    # -- the dimension of the model ---------------------------------------------------------------------------
    def _dimension(self, without: str | None = None) -> int:
        """The dimension of the model: 3 for a 3D mesh (`_checked_mesh`) or with a shell declared (but ``without``, a
        declaration about to be replaced), else 2."""
        shells = any(d.kind == "elements" and d.given["formulation"] == _SHELL and d.name != without
                     for d in self._declarations.values())
        return 3 if shells else self._mesh_dim

    @property
    def _dim(self) -> int:
        return self._dimension()

    @property
    def _regions(self):
        return self._regions_of[self._dim]

    def _reason_3d(self) -> str:
        """Why the model is 3D, for a message on its planar cells."""
        shells = [d.name for d in self._declarations.values()
                  if d.kind == "elements" and d.given["formulation"] == _SHELL]
        return self._why_3d or f"the elements {shells} are shells"

    def _refuse_change(self, new: _Declaration) -> None:
        """Refuse the elements declaration ``new`` when, with it, the model changes of dimension after declarations
        made in the other one: those of `_DIMENSIONAL`, and from 3D to planar the springs and masses with a component
        that a planar model has not (``z=``, a rotation), ``new`` itself among them."""
        owner = f"elements {new.name!r}"
        dim = 3 if new.given["formulation"] == _SHELL else self._dimension(without=new.name)
        if dim == self._dim:
            return
        after = {**self._declarations, new.name: new}.values()
        made = [d.name for d in after if d.kind in _DIMENSIONAL or (
            dim == 2 and d.kind == "elements" and d.given["formulation"] in discrete.CELLS
            and any(k == "z" or k in discrete.ROTATIONS for k in d.values))]
        if made and dim == 3:
            raise ValueError(f"{owner}: formulation='shell' makes the model 3D (its cells lie in z = 0: it was planar) "
                             f"and the declarations {made} are those of a planar model: declare the shells before the "
                             "other declarations")
        if made:
            raise ValueError(f"{owner}: the shells it replaces made the model 3D (its cells lie in z = 0), and the "
                             f"declarations {made} are those of a 3D model (springs with z= or a rotation among "
                             "them); declare the planar model in another Setup(mesh)")

    # -- the declarations -------------------------------------------------------------------------------------
    # the parameters of each law, seen when the cursor is on the call (`typing.overload`: one signature per law)
    @overload
    def material(self, name: str, *, E: _Value, nu: _Value, rho: _Value | None = None,
                 damping_mass: float | None = None, damping_stiffness: float | None = None,
                 law: Literal["isotropic_elastic"] | None = None) -> None: ...

    @overload
    def material(self, name: str, *, law: Literal["orthotropic_elastic"], Ex: _Value, Ey: _Value, Ez: _Value,
                 nu_xy: _Value, nu_yz: _Value, nu_xz: _Value, G_xy: _Value, G_yz: _Value, G_xz: _Value,
                 rho: _Value | None = None, damping_mass: float | None = None,
                 damping_stiffness: float | None = None) -> None: ...

    def material(self, name: str, *, law: str | None = None, rho: _Value | None = None,
                 damping_mass: float | None = None, damping_stiffness: float | None = None,
                 **parameters: _Value) -> None:
        """Define the material ``name``: the parameters of its law and its density and damping.

        The material goes to no cell until `assign` gives it some.

        Parameters
        ----------
        name : str
            Name of the material. Each parameter is the named value ``"<name>.<parameter>"``.
        law : str, optional
            Constitutive law. One of ``None`` or ``"isotropic_elastic"`` (default), ``"orthotropic_elastic"``.
        rho : float or array [n_cells], optional
            Density (kg/m3 in SI). Needed by the mass and the gravity.
        damping_mass : float, optional
            Rayleigh mass coefficient alpha (1/s), >= 0. Added to the damping of the structure (`damping`).
        damping_stiffness : float, optional
            Rayleigh stiffness coefficient beta (s), >= 0. Added to the damping of the structure (`damping`).
        **parameters : float or array [n_cells]
            The parameters of ``law``, each a number or one value per cell:

            - ``"isotropic_elastic"``: ``E`` (Pa, > 0), ``nu`` (-1 < nu < 1/2).
            - ``"orthotropic_elastic"``: ``Ex``, ``Ey``, ``Ez``, ``G_xy``, ``G_yz``, ``G_xz`` (Pa), ``nu_xy``,
              ``nu_yz``, ``nu_xz``, in the axes of the material (those of its `frame`, if `assign` gives one).

        Notes
        -----
        A parameter missing or unknown for the law raises ``TypeError``. The full text:
        ``docs/guide/setup.md#setupmaterial``.

        Examples
        --------
        >>> setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
        """
        owner = _owner("material", name)
        if law is not None and law not in _LAWS:
            raise ValueError(f"{owner}: law={law!r} unknown; the laws are {list(_LAWS)} (None: {next(iter(_LAWS))})")
        expected = _law_parameters(law)
        missing = [p for p in expected if p not in parameters]
        unknown = [p for p in parameters if p not in expected]
        if unknown:
            raise TypeError(f"{owner}: the law {law or next(iter(_LAWS))!r} takes {expected}, rho, damping_mass and "
                            f"damping_stiffness, not {unknown}{close_names(unknown[0], expected + ['rho', *_DAMPED])}")
        if missing:
            raise TypeError(f"{owner}: the law {law or next(iter(_LAWS))!r} needs {expected}; missing {missing}")
        values = {p: self._value(owner, p, parameters[p], PLACES["material"]) for p in expected}
        if all(values[p].ndim == 0 for p in expected):   # a field: on the cells of its assignments
            _refuse_law(owner, law, values)
        if rho is not None:
            values["rho"] = self._value(owner, "rho", rho, PLACES["material"], minimum=0.0)
        for keyword, value in zip(_DAMPED, (damping_mass, damping_stiffness)):
            if value is not None:
                values[keyword] = self._value(owner, keyword, value, "number", minimum=0.0)
        self._declare("material", name, {"law": law}, {}, values)

    def assign(self, material: str, cells: str | Sequence, *, name: str | None = None,
               frame: str | None = None) -> None:
        """Give the material ``material`` to ``cells``.

        Parameters
        ----------
        material : str
            Name of a material already defined by `material`.
        cells : str or list
            Cell region(s) that take the material: a part path, an element set, ``(kind, name)`` or numbers.
        name : str, optional
            Name of this assignment. Default ``"<material>@cells"``: a second ``assign`` of the material without
            ``name`` replaces the first.
        frame : str, optional
            Name of a `frame` whose axes are those of the material on these cells. Anisotropic laws only. Its numbers
            become the named values ``"<frame>.axes"`` (or ``"<frame>.origin"`` and ``"<frame>.axis"``).

        Notes
        -----
        Once a model has an ``assign``, cells without material are refused; a model of one material and no ``assign``
        gives it to every cell. Two assignments never overlap. The full text: ``docs/guide/setup.md#setupassign``.

        Examples
        --------
        >>> setup.assign("steel", cells=["MASS", "BASE"])
        >>> setup.assign("carbon", cells="SKIN", frame="fibres", name="skin")
        """
        if not isinstance(material, str):
            raise TypeError(f"assign: the material is the name of a material defined by setup.material, got "
                            f"{type(material).__name__}")
        if isinstance(name, str) and name.endswith((_DECK, _ASSIGNED)):
            raise ValueError(f"assign {name!r}: a name that ends with {_DECK!r} or {_ASSIGNED!r} is that of the "
                             "assignments of a deck or by default (the first one of a material, which a second "
                             "replaces); give name= another one")
        name = f"{material}{_ASSIGNED}" if name is None else name
        self._assign(material, cells, name, frame)

    def _assign(self, material: str, cells, name: str, frame: str | None = None) -> None:
        """`assign` with its name, whatever it ends with (the assignments of a deck are named ``"<material>@deck"``,
        and `from_mapping` reads them back), and its frame."""
        defined = self._declarations.get(material)
        if defined is None or defined.kind != "material":
            known = [d.name for d in self._declarations.values() if d.kind == "material"]
            raise ValueError(f"assign({material!r}, ...): no material of this name; define it first, "
                             f"setup.material({material!r}, ...); defined: {known}{close_names(material, known)}")
        owner = _owner("assign", name)
        _checked_frame(owner, frame)
        if frame is not None and _law(defined) not in materials._ANISOTROPIC:
            raise ValueError(_isotropic_frame(owner, frame, material, defined.given["law"]))
        found = self._assigned(owner, cells, name)
        if any(defined.values[p].ndim for p in materials._parameters(_law(defined))):  # a field
            _refuse_law(f"material {material!r}", defined.given["law"], defined.values, found)   # on these cells
        given = {"material": material, "cells": cells} | ({} if frame is None else {"frame": frame})
        self._declare("assign", name, given, {"cells": found}, {})

    def _assigned(self, owner: str, cells, name: str) -> np.ndarray:
        """The cells of an assignment named ``name``, checked: found, not empty, no spring nor point mass, none in
        another assignment; the cells that take the material of their part in the tree are said at INFO level."""
        found = self._regions.cells(cells, f"{owner}: cells")
        self._not_empty(owner, "cells", cells, found, "cell")
        loose = found[self._discrete[found]]
        if loose.size:
            raise ValueError(f"{owner}: {loose.size} of its cells are springs or point masses "
                             f"({self._types(loose)}), e.g. {loose[:5].tolist()}: they take no material (their "
                             "values are those of setup.elements(..., formulation='spring' | 'point_mass')); give "
                             "cells= the continuous cells only")
        for other in self._declarations.values():
            if other.kind != "assign" or other.name == name:
                continue
            shared = np.intersect1d(found, other.found["cells"])
            if shared.size and other.name.endswith(_DECK) != name.endswith(_DECK):    # the explicit one wins
                _log.info("%s: %d of its cells are in the assignment %r (material %r); the explicit assignment, not "
                          "the one of the deck, takes them", owner, shared.size, other.name, other.given["material"])
            elif shared.size:
                raise ValueError(f"{owner}: {shared.size} of its cells are in the assignment {other.name!r} (material "
                                 f"{other.given['material']!r}), e.g. {shared[:5].tolist()}; a cell has one material: "
                                 "assign each cell once")
        names, index = self._tree_materials
        if index is not None and not name.endswith(_DECK):      # the deck gives way to the tree: nothing to say
            taken = index[found]
            tree = sorted({names[i] for i in taken[taken >= 0]})
            if tree:
                _log.info("%s: %d of its cells are in parts of the tree that give them the material %s; the "
                          "assignment wins", owner, int((taken >= 0).sum()), tree)
        return found

    def elements(self, name: str, cells: str | Sequence | None = None, *, formulation: str | None = None,
                 integration: str | None = None, **parameters: float | np.ndarray) -> None:
        """What ``cells`` compute: their formulation and integration rule.

        Parameters
        ----------
        name : str
            Name of the declaration. The declarations do not overlap.
        cells : str or list of str, optional
            Cell region(s). Default None: every cell.
        formulation : str, optional
            ``"solid"`` (the default of a solid cell), ``"plane_strain"``, ``"plane_stress"`` or ``"axisymmetric"``
            (planar cells, which need one), ``"shell"`` (planar cells of a 3D model), ``"truss"``, ``"beam"``,
            ``"spring"`` or ``"point_mass"``.
        integration : {"full", "bbar", "reduced"}, optional
            Quadrature of the stiffness. Default ``"full"``. ``"bbar"``: hex8 only. ``"reduced"``: hex20 and quad8 only.
        **parameters : float or array [n_cells]
            The numbers of the formulation, each a number or one value per cell: ``thickness`` (planar, shell; default
            1.0 in plane, required for a shell), ``drilling`` (shell, default 1e-2), ``area``, ``inertia_y``,
            ``inertia_z``, ``torsion``, ``shear_y``, ``shear_z``, ``orientation`` [3] (beam), ``axial``, ``x``, ``y``,
            ``z`` (spring), ``mass`` (point mass). Each is the named value ``"<name>.<keyword>"``.

        Notes
        -----
        The material of the cells is declared by `material`. The formulations, their limits and the choice of the cell:
        ``docs/guide/setup.md#setupelements``.

        Examples
        --------
        >>> setup.elements("skin", cells="SKIN", formulation="shell", thickness=1.5)
        """
        owner = _owner("elements", name)
        if "material" in parameters or "hypothesis" in parameters:
            raise TypeError(f"{owner}: the elements take no material= nor hypothesis=; the material of cells is "
                            "declared by setup.assign(name, cells=...), and what they compute by "
                            "formulation=")
        found = self._regions.cells(cells, f"{owner}: cells") if cells is not None else \
            np.arange(self._mesh.n_cells)
        self._not_empty(owner, "cells", cells, found, "cell")
        types = self._types(found)
        if isinstance(formulation, str) and formulation == _SHELL:
            return self._shell_elements(owner, name, cells, found, types, integration, parameters)
        if (isinstance(formulation, str) and formulation in _LINES) or any(t in beam.TYPES for t in types):
            return self._line_elements(owner, name, cells, found, types, formulation, integration, parameters)
        if (isinstance(formulation, str) and formulation in discrete.CELLS) or any(t in discrete.TYPES for t in types):
            return self._discrete_elements(owner, name, cells, found, types, formulation, integration, parameters)
        dim = self._dimension(without=name)
        surfaces = [t for t in types if t in _SURFACES]
        if dim == 3 and surfaces:
            raise ValueError(f"{owner}: the {'/'.join(surfaces)} cells of a 3D model are shells ({self._reason_3d()}): "
                             "declare them by themselves, setup.elements(name, cells=..., formulation='shell', "
                             f"thickness=...), got formulation={formulation!r}")
        if dim == 3:
            if formulation not in (None, "solid"):
                raise ValueError(f"{owner}: solid cells {types} take formulation='solid' (their default), got "
                                 f"{formulation!r}")
            formulation = "solid"
        elif not isinstance(formulation, str) or formulation not in solid.HYPOTHESES:
            raise ValueError(f"{owner}: planar cells {types} need formulation= one of {solid.HYPOTHESES}, got "
                             f"{formulation!r} ('shell', with thickness=, makes them the shells of a 3D model)")
        if formulation == "axisymmetric":
            x = self._mesh.nodes[self._mesh.nodes_of(found), 0]
            if (x < 0.0).any():
                raise ValueError(f"{owner}: axisymmetric: x is the radius, >= 0; {int((x < 0.0).sum())} nodes of its "
                                 "cells have x < 0")
        defaults = _FORMULATIONS[formulation]
        unknown = [p for p in parameters if p not in defaults]
        if unknown:
            takes = f"takes {list(defaults)}" if defaults else "takes no parameter"
            raise TypeError(f"{owner}: the formulation {formulation!r} {takes}, not {unknown}")
        self._refuse_overlap(owner, name, found)
        integration = self._integration(owner, integration, found, types)
        values = {p: self._value(owner, p, parameters.get(p, default), PLACES["elements"], positive=found)
                  for p, default in defaults.items()}
        self._declare("elements", name, {"cells": cells, "formulation": formulation, "integration": integration},
                      {"cells": found}, values)

    def _shell_elements(self, owner: str, name: str, cells, found: np.ndarray, types: list, integration,
                        parameters: dict) -> None:
        """`elements` of shells (`elements.shell`): ``formulation="shell"`` with ``thickness=`` and ``drilling=`` on the
        planar cells of a 3D model, which it makes 3D when the mesh is in z = 0 (see `elements`)."""
        other = [t for t in types if t not in _SURFACES]
        if other:
            raise ValueError(f"{owner}: formulation='shell' takes the surface cells {list(shell.TYPES)}, not {other}: "
                             "give cells= the shells only")
        planar = [d.name for d in self._declarations.values() if d.kind == "elements" and d.name != name
                  and d.given["formulation"] in solid.HYPOTHESES]
        if planar:
            raise ValueError(f"{owner}: formulation='shell' makes the model 3D, and the elements {planar} are planar "
                             f"{solid.HYPOTHESES}: a model is planar or 3D; give all its cells formulation='shell', or "
                             "none")
        if integration not in (None, "full"):
            raise ValueError(f"{owner}: integration= {integration!r}: a shell has its own rules, free of locking (its "
                             "transverse shear is sampled on the edges), it takes None or 'full'")
        unknown = [p for p in parameters if p not in shell.KEYWORDS]
        if unknown:
            raise TypeError(f"{owner}: the formulation 'shell' takes {list(shell.KEYWORDS)}, not {unknown}"
                            f"{close_names(unknown[0], list(shell.KEYWORDS))}")
        if parameters.get("thickness") is None:
            raise TypeError(f"{owner}: the formulation 'shell' needs thickness=, a number or one value per cell (no "
                            "default: the thickness of the decks is not read yet)")
        self._refuse_overlap(owner, name, found)
        drilling = parameters.get("drilling")
        values = {"thickness": self._value(owner, "thickness", parameters["thickness"], PLACES["elements"],
                                           positive=found),
                  "drilling": self._value(owner, "drilling", shell.DRILLING if drilling is None else drilling,
                                          PLACES["elements"])}
        least = values["drilling"].min() if values["drilling"].ndim == 0 else values["drilling"][found].min()
        if not least > 0.0:
            raise ValueError(f"{owner}: drilling= is positive, got {least:g}: without this penalty nothing holds the "
                             "rotation of a node about the normal of a flat shell (K is singular); None takes "
                             f"{shell.DRILLING:g}")
        self._declare("elements", name, {"cells": cells, "formulation": _SHELL, "integration": "full"},
                      {"cells": found}, values)

    def _line_elements(self, owner: str, name: str, cells, found: np.ndarray, types: list, formulation,
                       integration, parameters: dict) -> None:
        """`elements` of trusses and beams (`elements.beam`, task T04.6): ``formulation="truss"`` (``area=``) or
        ``"beam"`` (``area=``, ``inertia_y=``, ``inertia_z=``, ``torsion=``, ``orientation=``, and the optional
        ``shear_y=``, ``shear_z=``) on ``bar2`` and ``beam2`` cells (see `elements`)."""
        mixed = [t for t in types if t not in beam.TYPES]
        known = isinstance(formulation, str) and formulation in _LINES
        if mixed:
            kinds = [t for t in types if t in beam.TYPES]
            if kinds:
                raise ValueError(f"{owner}: its cells mix trusses or beams {kinds} with other cells {mixed}: declare "
                                 "them apart (cells= the bar2 and beam2 cells only, formulation='truss' | 'beam')")
            raise ValueError(f"{owner}: formulation={formulation!r} takes the cells {list(beam.TYPES)} (trusses and "
                             f"beams), not {mixed}")
        if not known:
            raise ValueError(f"{owner}: the cells {types} are trusses or beams; formulation='truss' (area=) or 'beam' "
                             "(area=, inertia_y=, inertia_z=, torsion=, orientation=, and shear_y=, shear_z=), got "
                             f"{formulation!r}")
        if integration not in (None, "full"):
            raise ValueError(f"{owner}: integration= is for the continuous cells; trusses and beams take None or "
                             f"'full' (their matrices are exact), got {integration!r}")
        takes = beam.KEYWORDS[formulation]
        unknown = [p for p in parameters if p not in takes]
        if unknown:
            raise TypeError(f"{owner}: the formulation {formulation!r} takes {list(takes)}, not {unknown}"
                            f"{close_names(unknown[0], list(takes))}")
        missing = [p for p in beam.REQUIRED[formulation] if p not in parameters]
        if missing:
            why = (" (it sets the local plane (x, y) of the beams: no default, which would hide a wrong plane)"
                   if "orientation" in missing else "")
            raise TypeError(f"{owner}: the formulation {formulation!r} needs "
                            f"{', '.join(p + '=' for p in beam.REQUIRED[formulation])}; missing "
                            f"{', '.join(p + '=' for p in missing)}{why}")
        self._refuse_overlap(owner, name, found)
        ordered, delta, short = self._segments(found)
        if short.size:
            raise ValueError(f"{owner}: {short.size} of its cells have a length of zero (<= 1e-12 of the size of the "
                             f"mesh), e.g. cell {int(ordered[short[0]])}: the axis of a truss or a beam is undefined "
                             "(its two nodes at one place); a spring of zero length is formulation='spring' with x=, "
                             "y=, z=")
        values = {p: self._value(owner, p, v, "vector" if p == "orientation" else PLACES["elements"],
                                 positive=None if p == "orientation" else found)
                  for p, v in parameters.items()}
        if "orientation" in values:
            parallel = _parallel(values["orientation"], delta / np.linalg.norm(delta, axis=1)[:, None])
            if parallel.size:
                raise ValueError(f"{owner}: orientation= {values['orientation'].tolist()} is parallel to the axis of "
                                 f"{parallel.size} of its cells (its part orthogonal to the axis below "
                                 f"{beam.PARALLEL:g} of it), e.g. cell {int(ordered[parallel[0]])}: it sets the local "
                                 "plane (x, y) of the beam, and must leave the axis; give another vector, or declare "
                                 "these cells apart with their own orientation")
        self._declare("elements", name, {"cells": cells, "formulation": formulation, "integration": "full"},
                      {"cells": found}, values)

    def _discrete_elements(self, owner: str, name: str, cells, found: np.ndarray, types: list, formulation,
                           integration, parameters: dict) -> None:
        """`elements` of springs and point masses (`elements.discrete`): ``formulation="spring"`` on ``spring``,
        ``bush``, ``spring1`` and ``bush1`` cells with ``axial=``, ``x=``, ``y=``, ``z=`` (stiffnesses >= 0, a number or
        one per cell; only those given are values) and ``rx=``, ``ry=``, ``rz=`` (rotational stiffnesses, N m/rad, about
        the global axes), ``formulation="point_mass"`` on ``mass`` cells with ``mass=`` and ``inertia_x=``,
        ``inertia_y=``, ``inertia_z=`` (kg m^2, about the global axes through the node). A spring of two nodes acts on
        the relative translation (and rotation) of its nodes, ``axial`` along the line of its two nodes (distinct
        nodes), ``x``, ``y``, ``z`` along the global axes (any spring, nodes at the same place too); a spring of one
        node ties it to the ground. A spring with a rotational stiffness and a mass with an inertia give their nodes
        the three rotations (task T04.3: ``Setup.displacement(..., rx=)``). The local frame of a bush of a file is not
        read (T05.4)."""
        mixed = [t for t in types if t not in discrete.TYPES]
        if mixed and len(mixed) < len(types):
            kinds = [t for t in types if t in discrete.TYPES]
            raise ValueError(f"{owner}: its cells mix springs or point masses {kinds} with continuous cells {mixed}: "
                             "declare them apart (cells= the one kind, formulation='spring' | 'point_mass' for the "
                             "discrete cells)")
        known = isinstance(formulation, str) and formulation in discrete.CELLS
        if mixed or not known:
            if not known:
                hint = f"formulation='spring' (axial=, x=, y=, z=) or 'point_mass' (mass=), got {formulation!r}"
            else:
                hint = f"formulation={formulation!r} takes {list(discrete.CELLS[formulation])} cells only"
            raise ValueError(f"{owner}: the cells {types} are "
                             f"{'continuous cells' if mixed else 'springs or point masses'}; {hint}")
        wrong = [t for t in types if t not in discrete.CELLS[formulation]]
        if wrong:
            other = "point_mass" if formulation == "spring" else "spring"
            raise ValueError(f"{owner}: formulation={formulation!r} takes {list(discrete.CELLS[formulation])} cells, "
                             f"not {wrong} (their formulation is {other!r})")
        if integration not in (None, "full"):
            raise ValueError(f"{owner}: integration= is for the continuous cells; springs and point masses take "
                             f"None or 'full', got {integration!r}")
        takes = discrete.KEYWORDS[formulation]
        unknown = [p for p in parameters if p not in takes]
        if unknown:
            raise TypeError(f"{owner}: the formulation {formulation!r} takes {list(takes)}, not {unknown}"
                            f"{close_names(unknown[0], list(takes))}")
        if not parameters:
            raise TypeError(f"{owner}: give at least one of {', '.join(k + '=' for k in takes)}")
        if "z" in parameters and self._dim == 2:
            raise ValueError(f"{owner}: z= in a planar model, whose components are x and y{_SHELLS_FIRST}")
        turning = [p for p in parameters if p in discrete.ROTATIONS]
        if turning and self._dim == 2:
            raise ValueError(f"{owner}: {turning[0]}= in a planar model: a planar model has no rotations (use a 3D "
                             f"model: a beam in the plane z = 0 is a 3D beam){_SHELLS_FIRST}")
        if "axial" in parameters:
            ones = [t for t in types if t.endswith("1")]
            if ones:
                raise ValueError(f"{owner}: axial= needs two nodes, and the cells {ones} have one (tied to the "
                                 "ground): give x=, y=, z=")
            ordered, _, short = self._segments(found)
            if short.size:
                raise ValueError(f"{owner}: axial= needs two nodes at distinct places, and {short.size} of its cells "
                                 f"have a length of zero (<= 1e-12 of the size of the mesh), e.g. cell "
                                 f"{int(ordered[short[0]])}: the direction is undefined; give x=, y=, z= (the "
                                 "stiffness of a spring of zero length along the axes)")
        self._refuse_overlap(owner, name, found)
        values = {p: self._value(owner, p, v, PLACES["elements"], minimum=0.0) for p, v in parameters.items()}
        self._declare("elements", name, {"cells": cells, "formulation": formulation, "integration": "full"},
                      {"cells": found}, values)

    def displacement(self, name: str, nodes: str | Sequence, *, x: _Value | None = None, y: _Value | None = None,
                     z: _Value | None = None, rx: _Value | None = None, ry: _Value | None = None,
                     rz: _Value | None = None, x_force: float | None = None, y_force: float | None = None,
                     z_force: float | None = None, phase: _Value | None = None, frame: str | None = None) -> None:
        """Prescribe a displacement on the dofs of ``nodes``: 0 is a support.

        Parameters
        ----------
        name : str
            Name of the declaration. Its values are ``"<name>.x"``, ...
        nodes : str or list
            Node region(s).
        x, y, z : float or array [n_nodes], optional
            Imposed displacement along each axis (m in SI). Default None: free. A dof that an earlier displacement
            prescribes stays with it.
        rx, ry, rz : float or array [n_nodes], optional
            Imposed small rotation about each axis (rad). Nodes that have rotations only.
        x_force, y_force, z_force : float, optional
            A support driven by a force (N): the nodes move together along that axis, pushed by that total force.
            Instead of ``x``, ``y``, ``z``.
        phase : float or array [n_nodes], optional
            Phase (rad) of the displacement in a harmonic analysis. Default None: in phase. Other analyses ignore it.
        frame : str, optional
            Name of a `frame`: the components are then along its axes at each node.

        Notes
        -----
        The reactions are in global components. See ``docs/guide/setup.md#setupdisplacement``.

        Examples
        --------
        >>> setup.displacement("clamp", nodes="BASE", x=0.0, y=0.0, z=0.0)
        >>> setup.displacement("press", nodes="TOP", z_force=-202.07)
        """
        owner = _owner("displacement", name)
        found = self._regions.nodes(nodes, f"{owner}: nodes")
        self._not_empty(owner, "nodes", nodes, found, "node")
        _checked_frame(owner, frame)
        driven = {key: v for key, v in (("x_force", x_force), ("y_force", y_force), ("z_force", z_force))
                  if v is not None}
        given = {c: v for c, v in (("x", x), ("y", y), ("z", z), ("rx", rx), ("ry", ry), ("rz", rz))
                 if v is not None}
        if driven and frame is not None:
            raise ValueError(f"{owner}: {next(iter(driven))}= with frame={frame!r}: a support driven by a force moves "
                             "its nodes together along a global axis; in a frame, tie each node of the region to one "
                             "of them, ref, along the axis e of the frame, and push that one: setup.constraint(name, "
                             "[(rest, 'x', e[0]), (rest, 'y', e[1]), ..., (ref, 'x', -e[0]), ...]) and "
                             "setup.force(name, ref, ..., frame=...)")
        if not driven:
            given = self._components(owner, x=x, y=y, z=z, rx=rx, ry=ry, rz=rz)
        elif ("z" in given or any(c in given for c in _ROTATIONS)) and self._dim == 2:
            self._components(owner, x=x, y=y, z=z, rx=rx, ry=ry, rz=rz)         # the message of z= in plane
        both = [c for c in given if f"{c}_force" in driven]
        if both:
            raise ValueError(f"{owner}: {both[0]}= and {both[0]}_force= both given: a component is prescribed (a "
                             "displacement) or driven by a force, not both")
        if "z_force" in driven and self._dim == 2:
            raise ValueError(f"{owner}: z_force= in a planar model, whose components are x and y (in axisymmetry, x "
                             "is the radius and y the axis)")
        values = {c: self._value(owner, c, v, PLACES["displacement"]) for c, v in given.items()}
        values.update({key: self._value(owner, key, v, "number") for key, v in driven.items()})
        self._phase(owner, phase, "number" if driven else PLACES["displacement"], values)
        self._declare("displacement", name, {"nodes": nodes, "frame": frame}, {"nodes": found}, values)

    def force(self, name: str, nodes: str | Sequence, *, x: _Value | None = None, y: _Value | None = None,
              z: _Value | None = None, rx: _Value | None = None, ry: _Value | None = None, rz: _Value | None = None,
              total: bool = False, phase: _Value | None = None, frame: str | None = None) -> None:
        """Apply forces and moments on ``nodes``.

        Parameters
        ----------
        name : str
            Name of the declaration. Its values are ``"<name>.x"``, ...
        nodes : str or list
            Node region(s).
        x, y, z : float or array [n_nodes], optional
            Force along each axis (N in SI), on each node. Default None: none.
        rx, ry, rz : float or array [n_nodes], optional
            Moment about each axis (N m). Nodes that have rotations only.
        total : bool, default False
            The number given is the total, split equally over the nodes.
        phase : float or array [n_nodes], optional
            Phase (rad) of the force in a harmonic analysis. Default None: in phase. Other analyses ignore it.
        frame : str, optional
            Name of a `frame`: the components are then along its axes at each node.

        Notes
        -----
        See ``docs/guide/setup.md#setupforce``.

        Examples
        --------
        >>> setup.force("side", nodes="TIP", y=0.5, total=True)
        >>> setup.force("torque", nodes="RIM", y=3.0, total=True, frame="shaft")
        """
        owner = _owner("force", name)
        if not isinstance(total, (bool, np.bool_)):
            raise TypeError(f"{owner}: total is True or False, got {total!r}")
        _checked_frame(owner, frame)
        found = self._regions.nodes(nodes, f"{owner}: nodes")
        self._not_empty(owner, "nodes", nodes, found, "node")
        values = {c: self._value(owner, c, v, "number" if total else PLACES["force"])
                  for c, v in self._components(owner, x=x, y=y, z=z, rx=rx, ry=ry, rz=rz).items()}
        self._phase(owner, phase, "number" if total else PLACES["force"], values)
        self._declare("force", name, {"nodes": nodes, "total": bool(total), "frame": frame}, {"nodes": found}, values)

    def pressure(self, name: str, facets: str | Sequence, *, p: _Value, phase: _Value | None = None) -> None:
        """Apply a pressure normal to ``facets``.

        Parameters
        ----------
        name : str
            Name of the declaration. Its value is ``"<name>.p"``.
        facets : str or list
            Facet region(s) that carry the pressure.
        p : float or array [n_cells]
            Pressure (Pa in SI), positive toward the matter (negative: a suction). One value per cell of the facets.
        phase : float or array [n_cells], optional
            Phase (rad) in a harmonic analysis. Default None: in phase. Other analyses ignore it.

        Notes
        -----
        On shells the facets are the cells, and ``p > 0`` pushes along the negative normal of the positive face. See
        ``docs/guide/setup.md#setuppressure``.

        Examples
        --------
        >>> setup.pressure("brake", facets="PAD_BACK", p=2e6)
        """
        owner = _owner("pressure", name)
        found = self._facets(owner, "facets", facets)
        self._not_empty(owner, "facets", facets, found, "facet")
        values = {"p": self._value(owner, "p", p, PLACES["pressure"])}
        self._phase(owner, phase, PLACES["pressure"], values)
        self._declare("pressure", name, {"facets": facets}, {"facets": found}, values)

    def gravity(self, name: str, cells: str | Sequence | None = None, *, x: _Value | None = None,
                y: _Value | None = None, z: _Value | None = None, phase: _Value | None = None) -> None:
        """Apply an acceleration to ``cells``: the load rho g.

        Parameters
        ----------
        name : str
            Name of the declaration. Its values are ``"<name>.x"``, ...
        cells : str or list, optional
            Cell region(s). Default None: every cell. Their materials need ``rho``.
        x, y, z : float or array [n_cells], optional
            Acceleration along each axis (m/s2 in SI). In axisymmetry along y only.
        phase : float or array [n_cells], optional
            Phase (rad) in a harmonic analysis. Default None: in phase. Other analyses ignore it.

        Examples
        --------
        >>> setup.gravity("weight", z=-9.81)
        """
        owner = _owner("gravity", name)
        found = self._regions.cells(cells, f"{owner}: cells") if cells is not None else \
            np.arange(self._mesh.n_cells)
        self._not_empty(owner, "cells", cells, found, "cell")
        values = {c: self._value(owner, c, v, PLACES["gravity"])
                  for c, v in self._components(owner, x=x, y=y, z=z).items()}
        self._phase(owner, phase, PLACES["gravity"], values)
        self._declare("gravity", name, {"cells": cells}, {"cells": found}, values)

    def spin(self, name: str, cells: str | Sequence | None = None, *, speed: float, axis: str | _Value | None = None,
             point: _Value | None = None) -> None:
        """Make ``cells`` turn steadily, and compute the model in their rotating frame.

        Adds the centrifugal load, the spin softening and the Coriolis forces.

        Parameters
        ----------
        name : str
            Name of the declaration. Its values are ``"<name>.speed"``, ``"<name>.axis"`` and ``"<name>.point"``.
        cells : str or list, optional
            Solid or planar cell region(s). Default None: every cell.
        speed : float
            Angular velocity (rad/s), signed by the right-hand rule about ``axis``.
        axis : {"x", "y", "z"} or array [3], optional
            Axis of rotation. Required in 3D; left out in plane (z) and in axisymmetry (the axis of the model).
        point : array [d], optional
            A point of the axis. Default: the origin.

        Notes
        -----
        The materials need ``rho``. The loads given on the cells turn with them. Not computed: the centrifugal prestress
        stiffening, a varying speed. See ``docs/guide/setup.md#setupspin``.

        Examples
        --------
        >>> setup.spin("disc", speed=2 * np.pi * 50.0, axis="z")
        """
        owner = _owner("spin", name)
        found = self._regions.cells(cells, f"{owner}: cells") if cells is not None else \
            np.arange(self._mesh.n_cells)
        self._not_empty(owner, "cells", cells, found, "cell")
        values = {"speed": self._value(owner, "speed", speed, "number")}
        if self._dim == 2:
            if axis is not None and not (isinstance(axis, str) and axis == "z"):
                raise ValueError(f"{owner}: in a plane model the cells turn about z, the normal of the plane (in "
                                 f"axisymmetry about the axis of the model, y at x = 0): leave axis= out (in plane, "
                                 f"'z' is accepted too), got {axis!r}")
        else:
            if axis is None:
                raise TypeError(f"{owner}: a spin in 3D needs axis=, one of {list(_TRANSLATIONS)} or a vector [3] "
                                "(the right-hand rule: speed > 0 turns counterclockwise seen from its tip)")
            values["axis"] = self._axis(owner, axis)
        values["point"] = self._value(owner, "point", np.zeros(self._dim) if point is None else point, "vector")
        for other in self._declarations.values():
            if other.kind == "spin" and other.name != name:
                shared = np.intersect1d(found, other.found["cells"])
                if shared.size:
                    raise ValueError(f"{owner}: {shared.size} of its cells turn in the spin {other.name!r}, e.g. "
                                     f"{shared[:5].tolist()}; a cell has one spin at most (the spins are disjoint)")
        given = {"cells": cells, "axis": "z" if self._dim == 2 and axis is not None else None}  # axisymmetry: refused
        self._declare("spin", name, given, {"cells": found}, values)

    def rigid(self, name: str, *, point: _Value, normal: _Value | None = None, radius: float | None = None,
              axis: str | _Value | None = None, shape: str = "plane", angle: float | None = None,
              rotation_axis: str | _Value | None = None) -> None:
        """Declare a rigid body, the master of a `contact` by its name.

        Parameters
        ----------
        name : str
            Name of the rigid. Its values are ``"<name>.point"``, ``"<name>.normal"``, ``"<name>.radius"``,
            ``"<name>.axis"`` and ``"<name>.angle"``.
        point : array [d]
            A point of the rigid: on the plane, the centre of the sphere, on the axis of the cylinder (m in SI).
        normal : array [d], optional
            Normal of ``shape="plane"``, pointing out of the rigid side, toward the slave.
        radius : float, optional
            Radius of ``"sphere"`` and ``"cylinder"`` (> 0).
        axis : {"x", "y", "z"} or array [3], optional
            Axis of ``shape="cylinder"`` (3D only).
        shape : {"plane", "sphere", "cylinder"}, default "plane"
            A plane (a line in plane), a sphere (a circle in plane), or an infinite cylinder. The slave stays outside.
        angle : float, optional
            Rotation (rad) of the rigid about ``rotation_axis`` through ``point``, from its orientation at 0. Default
            None: it does not turn. Keep the increments of a path small.
        rotation_axis : {"x", "y", "z"} or array [3], optional
            Axis of ``angle`` (3D only; z in plane).

        Notes
        -----
        A rigid moves exactly by its values. A body fed by friction from a turning roller wants ``contact(...,
        drive=)``, not an angle. See ``docs/guide/setup.md#setuprigid``.

        Examples
        --------
        >>> setup.rigid("table", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
        >>> setup.rigid("bolt", shape="cylinder", point=(0.0, -1.3, 0.0), axis="z", radius=15.0)
        """
        owner = _owner("rigid", name)
        if not isinstance(shape, str) or shape not in _contact.SHAPES:
            raise ValueError(f"{owner}: shape= is one of {list(_contact.SHAPES)}, got {shape!r}")
        if shape == "cylinder" and self._dim == 2:
            raise ValueError(f"{owner}: shape='cylinder' is in 3D; in a planar model the circle of shape='sphere' is a "
                             "rigid cylinder (its axis the normal of the plane)")
        if any(self._regions.has(kind, name) for kind in ("part", "cell", "node", "facet")):
            raise ValueError(f"{owner}: a region of the mesh has this name; the master of a contact names a rigid or "
                             "a region: give the rigid another name")
        given = {"normal": normal, "radius": radius, "axis": axis}
        needed = _contact.SHAPES[shape]
        words = lambda keys: " and ".join(filter(None, [", ".join(f"{k}=" for k in keys[:-1]), f"{keys[-1]}="]))
        wrong = [k for k, v in given.items() if k not in needed and v is not None]
        if wrong:
            raise TypeError(f"{owner}: a {shape} takes {words(('point', *needed))}, not {wrong[0]}=")
        missing = [k for k in needed if given[k] is None]
        if missing:
            raise TypeError(f"{owner}: a {shape} needs {words(missing)}")
        values = {"point": self._value(owner, "point", point, PLACES["rigid"])}
        if shape == "plane":
            values["normal"] = self._value(owner, "normal", normal, PLACES["rigid"])
            if not np.linalg.norm(values["normal"]) > 0.0:
                raise ValueError(f"{owner}: normal is a nonzero vector, got {values['normal'].tolist()}")
        if shape == "cylinder":
            values["axis"] = self._axis(owner, axis)
        if "radius" in needed:
            values["radius"] = self._value(owner, "radius", radius, "number", positive=np.zeros(0, np.int64))
        if angle is None:
            if rotation_axis is not None:
                raise TypeError(f"{owner}: rotation_axis= is the axis of the rotation of angle=: give angle= with it, "
                                "in radians (0.0 at the orientation declared, then its value on a path)")
        else:
            values["angle"] = self._value(owner, "angle", angle, "number")
            if self._dim == 2:
                if rotation_axis is not None and not (isinstance(rotation_axis, str) and rotation_axis == "z"):
                    raise ValueError(f"{owner}: in a planar model a rigid turns about z, the normal of the plane: "
                                     f"leave rotation_axis= out (or 'z'), got {rotation_axis!r}")
            elif rotation_axis is None:
                raise TypeError(f"{owner}: angle= in 3D needs rotation_axis=, one of {list(_TRANSLATIONS)} or a "
                                "vector [3]: the axis through point= about which the rigid turns")
            else:
                values["rotation_axis"] = self._axis(owner, rotation_axis, "rotation_axis")
        self._declare("rigid", name, {"shape": shape}, {}, values)

    def contact(self, name: str, slave: str | Sequence, master: str | Sequence, *, penalty: _Value | None = None,
                method: str = "penalty", friction: _Value | None = None, sliding: str = "small",
                gap: _Value | Callable | None = None, drive: str | _Value | None = None, omega: float | None = None,
                axis: str | _Value | None = None, centre: _Value | None = None) -> None:
        """Declare a contact of the ``slave`` facets against ``master``.

        Parameters
        ----------
        name : str
            Name of the contact.
        slave : str or list of str
            Facet region(s) of the slave surface.
        master : str
            A `rigid` (declared before or after), or a facet region that shares no node with ``slave``.
        penalty : float or array [n_nodes], optional
            Dimensionless stiffness of a pair, ``penalty * E / h`` (E of the master, h the size of the slave facets).
            Default: 10 for ``"penalty"`` and ``"augmented"``, 1 for ``"lagrange"``.
        method : {"penalty", "augmented", "lagrange"}, default "penalty"
            Law of the pairs: penalty alone, augmented Lagrangian (exact to ``contact_tol`` of the analysis), or
            Lagrange multipliers (exact to the round-off; small sliding only).
        friction : float or array [n_nodes], optional
            Coulomb coefficient (>= 0). Default None: no friction.
        sliding : {"small", "large"}, default "small"
            Pairs fixed at the build, or searched again at each increment (between two meshed surfaces only).
        gap : float, array [n_nodes] or [n_slave], or callable, optional
            Initial gap of each slave node (m, negative for an interference). Default None: the gap of the geometry. A
            callable takes the slave coordinates [n_slave, d] and returns [n_slave].
        drive : "rotation", float array [d] or [n_nodes, d], optional
            Velocity of the matter of the master along its mesh (m/s), or ``"rotation"``: the master turns about
            ``axis``. Needs ``friction`` and small sliding.
        omega : float, optional
            Angular velocity (rad/s) of ``drive="rotation"``, positive counterclockwise about ``axis``.
        axis : {"x", "y", "z"} or array [3], optional
            Axis of ``drive="rotation"``. Left out in plane (z).
        centre : array [d], optional
            A point of that axis. Default: the origin.

        Notes
        -----
        ``omega``, ``axis`` and ``centre`` are refused without ``drive="rotation"``. The full text, with the choice of
        the penalty, the gap forms and the sign of the drive: ``docs/guide/setup.md#setupcontact``.

        Examples
        --------
        >>> setup.contact("brake", slave="PAD_FACE", master="DISC_FACE", friction=0.4, method="augmented")
        """
        owner = _owner("contact", name)
        if not isinstance(method, str) or method not in _contact.METHODS:
            raise ValueError(f"{owner}: method= is one of {list(_contact.METHODS)}, got {method!r}")
        if not isinstance(sliding, str) or sliding not in _contact.SLIDINGS:
            raise ValueError(f"{owner}: sliding= is one of {list(_contact.SLIDINGS)}, got {sliding!r}")
        if method == "lagrange" and sliding == "large":
            raise ValueError(f"{owner}: method='lagrange' is in small sliding (its bordered system on the pairs of the "
                             "build); the Lagrange multipliers in large sliding are the task T08.1: take "
                             "method='augmented', the exact contact to contact_tol")
        slave_facets = self._facets(owner, "slave", slave)
        self._not_empty(owner, "slave", slave, slave_facets, "facet")
        found = {"slave": slave_facets, "master": None, "rigid": None}
        other = self._declarations.get(master) if isinstance(master, str) else None
        if other is not None and other.kind != "rigid":
            raise ValueError(f"{owner}: master {master!r} is the {other.kind} {master!r}; a master is a rigid or a "
                             "region of facets")
        if isinstance(master, str) and (other is not None or
                                        not any(self._regions.has(k, master)
                                                for k in ("part", "cell", "node", "facet"))):
            found["rigid"] = master                       # a rigid, maybe declared later: checked by the build
            if sliding == "large":
                raise ValueError(f"{owner}: sliding='large' is for two meshed surfaces, and {master!r} names a rigid "
                                 "(no region of the mesh has this name): a "
                                 "rigid master is followed by its values whatever the sliding (a plane exactly; "
                                 "against a sphere or a cylinder the slave nodes in small sliding, linearized at "
                                 "their initial position): keep sliding='small', or mesh the body as a region of "
                                 "facets for a slave that slides far along a curved one")
        else:
            facets = self._facets(owner, "master", master)
            self._not_empty(owner, "master", master, facets, "facet")
            shared = np.intersect1d(_facet_nodes(self._mesh.cells, slave_facets),
                                    _facet_nodes(self._mesh.cells, facets))
            if shared.size:
                raise ValueError(f"{owner}: the slave and master facets share {shared.size} nodes, e.g. "
                                 f"{shared[:5].tolist()}: they are two surfaces facing each other")
            found["master"] = facets
        rotation = isinstance(drive, str)
        if rotation and drive not in _DRIVES:
            raise ValueError(f"{owner}: drive= is a velocity (a vector [{self._dim}] or one vector per node "
                             f"[{self._mesh.n_nodes}, {self._dim}]) or one of {list(_DRIVES)}, got {drive!r}")
        spin = [k for k, v in (("omega", omega), ("axis", axis), ("centre", centre)) if v is not None]
        if spin and not rotation:
            raise ValueError(f"{owner}: {', '.join(k + '=' for k in spin)} describe the rotation of the master, "
                             "drive='rotation'; give drive='rotation' with them (a drive given as a velocity takes "
                             "none)")
        slave_nodes = _facet_nodes(self._mesh.cells, slave_facets)
        if penalty is None:
            penalty = LAGRANGE_PENALTY if method == "lagrange" else PENALTY
        values = {"penalty": self._value(owner, "penalty", penalty, PLACES["contact"], positive=slave_nodes)}
        if friction is not None:
            values["friction"] = self._value(owner, "friction", friction, PLACES["contact"])
            mu = values["friction"] if values["friction"].ndim == 0 else values["friction"][slave_nodes]
            if (mu < 0.0).any():
                raise ValueError(f"{owner}: friction= is >= 0 on the slave nodes, got {mu.min():g}")
        if gap is not None:
            values["gap"] = self._value(owner, "gap", self._slave_field(owner, "gap", gap, slave_nodes),
                                        PLACES["contact"])
        if drive is not None:
            if friction is None:
                raise ValueError(f"{owner}: drive= needs friction=: the matter of the master drags the slave through "
                                 "Coulomb's friction alone (give friction=, 0.0 for none)")
            if sliding == "large":
                raise ValueError(f"{owner}: drive= in large sliding is not in dyna_jax (the decision "
                                 "docs/decisions/2026-11-27-pin-disc.md defers it): keep sliding='small', where the "
                                 "pairs and the closest points of the master are those of the build")
            if rotation:
                values.update(self._rotation(owner, omega, axis, centre))
            else:
                values["drive"] = self._value(owner, "drive", drive, "node_vector")
        given = {"slave": slave, "master": master}
        if method != "penalty":                        # the defaults unwritten (mapping)
            given["method"] = method
        if sliding != "small":
            given["sliding"] = sliding
        if rotation:                                   # a drive given as a velocity is a value
            given["drive"] = drive
        self._declare("contact", name, given, found, values)

    def initial_velocity(self, name: str, nodes: str | Sequence, *, x: _Value | None = None, y: _Value | None = None,
                         z: _Value | None = None, rx: _Value | None = None, ry: _Value | None = None,
                         rz: _Value | None = None, frame: str | None = None) -> None:
        """Give ``nodes`` a velocity at the start of a transient analysis.

        Parameters
        ----------
        name : str
            Name of the declaration. Its values are ``"<name>.x"``, ...
        nodes : str or list
            Node region(s).
        x, y, z : float or array [n_nodes], optional
            Velocity along each axis (m/s in SI). Dofs that no initial velocity gives start at rest. In axisymmetry x is
            radial.
        rx, ry, rz : float or array [n_nodes], optional
            Angular velocity about each axis (rad/s). Nodes that have rotations only.
        frame : str, optional
            Name of a `frame`: the components are then along its axes at each node.

        Notes
        -----
        The nodes of a rigid `connection` follow its reference node: give that node the velocity. See
        ``docs/guide/setup.md#setupinitial_velocity``.

        Examples
        --------
        >>> setup.initial_velocity("impact", nodes="HEAD", z=-5.0)
        """
        owner = _owner("initial_velocity", name)
        _checked_frame(owner, frame)
        found = self._regions.nodes(nodes, f"{owner}: nodes")
        self._not_empty(owner, "nodes", nodes, found, "node")
        values = {c: self._value(owner, c, v, PLACES["initial_velocity"])
                  for c, v in self._components(owner, x=x, y=y, z=z, rx=rx, ry=ry, rz=rz).items()}
        self._declare("initial_velocity", name, {"nodes": nodes, "frame": frame}, {"nodes": found}, values)

    def damping(self, *, mass: float = 0.0, stiffness: float = 0.0, ratio: float = 0.0) -> None:
        """Declare the damping of the whole structure.

        Rayleigh damping ``C = mass * M + stiffness * K`` on every cell, and a modal damping ratio.

        Parameters
        ----------
        mass : float, default 0.0
            Rayleigh mass coefficient (1/s), >= 0. The named value is ``"damping.mass"``.
        stiffness : float, default 0.0
            Rayleigh stiffness coefficient (s), >= 0. The named value is ``"damping.stiffness"``.
        ratio : float, default 0.0
            Modal damping ratio of every mode (no unit), >= 0. Only the modal transient
            (``transient_settings(modes=n)``) takes it. The named value is ``"damping.ratio"``.

        Notes
        -----
        It adds to the damping of the materials (`material`). A second call replaces the first. A static analysis takes
        none. See ``docs/guide/setup.md#setupdamping``.

        Examples
        --------
        >>> setup.damping(mass=1.5, stiffness=1e-7)
        >>> setup.damping(ratio=0.02)
        """
        owner = _owner("damping", _GLOBAL)
        values = {keyword: self._value(owner, keyword, value, "number", minimum=0.0)
                  for keyword, value in (("mass", mass), ("stiffness", stiffness), ("ratio", ratio))}
        self._declare("damping", _GLOBAL, {}, {}, values)

    def constraint(self, name: str, terms: Sequence, *, value: _Value = 0.0) -> None:
        """Declare a linear relation between dofs, ``sum_i c_i u_i = value``, exact in every analysis.

        Parameters
        ----------
        name : str
            Name of the relation. Its value is ``"<name>.value"``.
        terms : list of tuple
            At least two terms ``(nodes, component, coefficient)``: ``nodes`` a node region, ``component`` one of
            ``"x"``, ``"y"``, ``"z"`` (no ``"z"`` in plane), ``coefficient`` a finite nonzero number. The first term is
            the dof the equation determines (its slave).
        value : float or array [n_nodes], default 0.0
            Right-hand side (in the unit of the dof).

        Notes
        -----
        Regions of several nodes must give the same nodes: the equation is written at each of them. Two surfaces are
        tied by `bond`. See ``docs/guide/setup.md#setupconstraint``.

        Examples
        --------
        >>> setup.constraint("skew", [("EDGE", "x", 1.0), ("EDGE", "y", -1.0)])
        """
        owner = _owner("constraint", name)
        if not isinstance(terms, (list, tuple)) or len(terms) < 2:
            raise ValueError(f"{owner}: terms is a list of at least two (nodes, component, coefficient), got "
                             f"{_short(terms)}")
        found, kept = [], []
        letters = _TRANSLATIONS[:self._dim]
        for k, term in enumerate(terms):
            if not isinstance(term, (list, tuple)) or len(term) != 3:
                raise TypeError(f"{owner}: the term {k} is (nodes, component, coefficient), got {_short(term)}")
            region, component, coefficient = term
            nodes = self._regions.nodes(region, f"{owner}: the nodes of the term {k}")
            self._not_empty(owner, f"the nodes of the term {k}", region, nodes, "node")
            if not isinstance(component, str) or component not in letters:
                planar = " (a planar model: x, y; in axisymmetry x the radius)" if self._dim == 2 else ""
                raise ValueError(f"{owner}: the component of the term {k} is one of {list(letters)}{planar}, got "
                                 f"{component!r}")
            if isinstance(coefficient, (bool, np.bool_)) or not isinstance(coefficient, (int, float, np.number)) or \
                    not np.isfinite(coefficient) or coefficient == 0.0:
                raise ValueError(f"{owner}: the coefficient of the term {k} is a finite nonzero number, got "
                                 f"{coefficient!r}")
            found.append(nodes)
            kept.append((region, component, float(coefficient)))
        several = [nodes for nodes in found if nodes.size > 1]
        if any(not np.array_equal(nodes, several[0]) for nodes in several):
            sizes = [int(nodes.size) for nodes in found]
            raise ValueError(f"{owner}: its regions of several nodes give different nodes (sizes {sizes}): an equation "
                             "is written at each node of them, the same nodes; the pairing of the nodes of two sets is "
                             "not a relation: write one equation per pair of nodes, or tie two surfaces by setup.bond")
        count = several[0].size if several else 1
        if count > 1 and found[0].size == 1:
            raise ValueError(f"{owner}: its first term (the slave) has one node and another term {count}: the equation "
                             f"is written at each of them, and node {int(found[0][0])} would be the slave of {count} "
                             "equations (a dof is the slave of one); make the region of several nodes the first term")
        table = np.stack([np.broadcast_to(nodes, (count,)) for nodes in found], axis=1)       # [equations, terms]
        dofs = table * len(letters) + np.asarray([letters.index(c) for _, c, _ in kept])
        repeated = np.flatnonzero([np.unique(row).size < row.size for row in dofs])
        if repeated.size:
            row = table[repeated[0]]
            raise ValueError(f"{owner}: a dof appears twice in its equation at node {int(row[0])} (the nodes "
                             f"{row.tolist()} of its terms): e.g. the node of a one-node term among the nodes of a "
                             "region; leave it out of the region (np.setdiff1d)")
        values = {"value": self._value(owner, "value", value, PLACES["constraint"])}
        self._declare("constraint", name, {"terms": kept}, {"nodes": table}, values)

    def connection(self, name: str, nodes: str | Sequence, reference: str | Sequence, *, kind: str = "rigid",
                   components: str | Sequence[str] | None = None, weights: str | _Value | None = None) -> None:
        """Tie the ``nodes`` of a region to one reference node.

        Parameters
        ----------
        name : str
            Name of the connection. It has no value of its own: load the ``reference`` node.
        nodes : str or list
            Node region(s) to tie.
        reference : str
            Region of one node, not among ``nodes`` (it may be in no cell: `Mesh.with_points`).
        kind : {"rigid", "mean"}, default "rigid"
            ``"rigid"``: the nodes follow the rigid motion of the reference node. ``"mean"``: the reference node follows
            their weighted mean motion, and its loads spread over them without stiffening them.
        components : str or list of str, optional
            Components tied: letters of ``"xyz"`` and rotations ``"rx"``, ``"ry"``, ``"rz"`` (e.g. ``"xyz"``). Default
            None: every translation, and the rotations.
        weights : {"area"} or array [n_nodes], optional
            Weights of ``kind="mean"``: equal by default, ``"area"`` or one positive value per node.

        Notes
        -----
        Small rotations only. In plane only ``"mean"`` works. See ``docs/guide/setup.md#setupconnection``.

        Examples
        --------
        >>> setup.connection("grip", nodes="TOP", reference="RP")
        >>> setup.connection("load", nodes="x1", reference="TIP", kind="mean")
        """
        owner = _owner("connection", name)
        if kind not in _CONNECTIONS:
            raise ValueError(f"{owner}: kind={kind!r} is one of {list(_CONNECTIONS)} (rigid: the nodes follow the "
                             "rigid motion of the reference node; mean: the reference node follows their weighted "
                             "mean motion)")
        found = self._regions.nodes(nodes, f"{owner}: nodes")
        self._not_empty(owner, "nodes", nodes, found, "node")
        reference_found = self._regions.nodes(reference, f"{owner}: reference")
        self._not_empty(owner, "reference", reference, reference_found, "node")
        if reference_found.size != 1:
            raise ValueError(f"{owner}: reference is the region of one node, {reference!r} has {reference_found.size}"
                             " (Mesh.with_points adds a node in no cell)")
        if np.isin(reference_found, found).any():
            raise ValueError(f"{owner}: the reference node {int(reference_found[0])} is among the nodes of the region: "
                             "leave it out (np.setdiff1d), it is the master of the others")
        letters = _connection_components(owner, components, self._dim)
        if kind == "rigid" and weights is not None:
            raise ValueError(f"{owner}: weights= weighs the mean motion of kind='mean'; kind='rigid' ties every node "
                             "of the region to the reference one")
        table = None
        if isinstance(weights, str):
            if weights != "area":
                raise ValueError(f"{owner}: weights is None (equal), 'area' or one value per node [n_nodes], got "
                                 f"{weights!r}")
            numbers = self._regions.items(nodes, "nodes", f"{owner}: nodes")[0][0] == "numbers"
            facets = self._regions._skin_within(found) if numbers else \
                self._regions.facets(nodes, f"{owner}: the facets of nodes")
            if not facets.size:
                raise ValueError(f"{owner}: weights='area' integrates over the facets of the region, which has none "
                                 "(a facet set, or the nodes of a face of the skin): name a region of facets")
            bare = np.setdiff1d(found, _facet_nodes(self._mesh.cells, facets))
            if bare.size:
                raise ValueError(f"{owner}: weights='area': {bare.size} of its {found.size} nodes are on no facet of "
                                 f"the skin whose nodes are all in the region, e.g. nodes {bare[:5].tolist()}: they "
                                 "would weigh nothing; leave them out, name a region of facets, or give one weight per "
                                 "node")
            table = _connections.area(self._mesh, facets, found, self._dim)
        elif weights is not None:
            array = np.array(weights, dtype=np.float64)
            if array.shape != (self._mesh.n_nodes,) or not np.isfinite(array).all():
                raise ValueError(f"{owner}: weights is None, 'area' or one finite value per node "
                                 f"[{self._mesh.n_nodes}], got shape {list(array.shape)}")
            table = array[found]
            weights = array.tolist()
        if table is not None and not isinstance(weights, str) and not (table > 0.0).all():
            raise ValueError(f"{owner}: the weights are positive on the region, got a minimum "
                             f"{float(table.min()):g} (nodes {found[table <= 0][:5].tolist()})")
        if table is not None and not table.sum() > 0.0:
            raise ValueError(f"{owner}: the weights of the region sum to {float(table.sum()):g}: they are positive")
        self._declare("connection", name, {"nodes": nodes, "reference": reference, "kind": kind,
                                           "components": letters if components is not None else None,
                                           "weights": weights},
                      {"nodes": found, "reference": reference_found, "weights": table}, {})

    def bond(self, name: str, slave: str | Sequence, master: str | Sequence, *, components: str | None = None) -> None:
        """Tie two surfaces whose meshes do not match.

        Each slave node follows the point of the master facets it projects on, exactly.

        Parameters
        ----------
        name : str
            Name of the bond.
        slave : str or list
            Facet region(s) of the slave surface. Take the finer mesh.
        master : str or list
            Facet region(s) of the master surface, without a node in common with ``slave``.
        components : str, optional
            Components tied, letters of ``"xyz"`` (``"xy"`` in plane). Default None: all.

        Notes
        -----
        Slave nodes that overhang the master are not tied (a WARNING). For two shells, the coarser one is the slave. See
        ``docs/guide/setup.md#setupbond``.

        Examples
        --------
        >>> setup.bond("glue", slave="PAD_BACK", master="PLATE_FRONT")
        """
        owner = _owner("bond", name)
        found = {}
        for argument, region in (("slave", slave), ("master", master)):
            facets = self._facets(owner, argument, region)
            self._not_empty(owner, argument, region, facets, "facet")
            _contact._facet_surface(self._mesh.cells, facets, owner, argument)              # one facet type
            found[argument] = facets
        shared = np.intersect1d(*(_facet_nodes(self._mesh.cells, facets) for facets in found.values()))
        if shared.size:
            raise ValueError(f"{owner}: the slave and master facets share {shared.size} nodes, e.g. "
                             f"{shared[:5].tolist()}: these nodes are tied already; a bond joins two surfaces meshed "
                             "apart")
        given = {"slave": slave, "master": master}
        if components is not None:
            letters = "".join(_TRANSLATIONS[:self._dim])
            if not isinstance(components, str) or not components or not set(components) <= set(letters) or \
                    len(set(components)) < len(components):
                raise ValueError(f"{owner}: components= is a string of distinct letters of {letters!r} (None: all), "
                                 f"got {components!r}")
            given["components"] = components
        self._declare("bond", name, given, found, {})

    # -- the structure ----------------------------------------------------------------------------------------
    def frame(self, name: str, *, axes: _Value | None = None, origin: _Value | None = None,
              axis: str | _Value | None = None, shape: str = "rectangular") -> None:
        """Declare a local frame for the components of other declarations, or for the axes of a material.

        Parameters
        ----------
        name : str
            Name of the frame.
        axes : array [d, d] or [n_nodes, d, d], optional
            Axes of a rectangular frame, as rows in global components: orthonormal and right-handed.
        origin : array [d], optional
            A point of the axis of a cylindrical frame. Default: the origin.
        axis : {"x", "y", "z"} or array [3], optional
            Axis of a cylindrical frame (3D only; z in plane).
        shape : {"rectangular", "cylindrical"}, default "rectangular"
            Constant axes, or radial, tangential and axial directions at each node.

        Notes
        -----
        A frame is used by name: ``frame=`` of `displacement`, `force`, `initial_velocity` and `assign`. See
        ``docs/guide/setup.md#setupframe``.

        Examples
        --------
        >>> setup.frame("shaft", shape="cylindrical", axis="z")
        >>> setup.frame("ramp", axes=[[0.8, 0.0, -0.6], [0.0, 1.0, 0.0], [0.6, 0.0, 0.8]])
        """
        owner = _owner("frame", name)
        if not isinstance(shape, str) or shape not in _frames.SHAPES:
            raise ValueError(f"{owner}: shape= is one of {list(_frames.SHAPES)}, got {shape!r}")
        if any(self._regions.has(kind, name) for kind in ("part", "cell", "node", "facet")):
            raise ValueError(f"{owner}: a region of the mesh has this name: give the frame another name")
        given = {"shape": shape}
        if shape == "rectangular":
            wrong = [k for k, v in (("origin", origin), ("axis", axis)) if v is not None]
            if wrong:
                raise TypeError(f"{owner}: {wrong[0]}= is that of a cylindrical frame (shape='cylindrical'); a "
                                "rectangular one takes axes= alone")
            if axes is None:
                raise TypeError(f"{owner}: a rectangular frame needs axes=, its axes as rows [{self._dim}, "
                                f"{self._dim}]")
            axes = _frames.checked_axes(owner, axes, self._dim, self._mesh.n_nodes)
            given["axes"] = axes.tolist() if axes.ndim == 2 else axes
        else:
            if axes is not None:
                raise TypeError(f"{owner}: axes= is that of a rectangular frame; a cylindrical one takes origin=" +
                                (" and axis=" if self._dim == 3 else ""))
            origin = np.zeros(self._dim) if origin is None else origin
            given["origin"] = self._value(owner, "origin", origin, "vector").tolist()
            if self._dim == 3:
                if axis is None:
                    raise TypeError(f"{owner}: a cylindrical frame in 3D needs axis=, one of {list(_TRANSLATIONS)} or "
                                    "a vector [3]")
                value = self._axis(owner, axis)
                given["axis"] = axis if isinstance(axis, str) else value.tolist()
            elif axis is not None:
                raise TypeError(f"{owner}: axis= in a planar model, where the axis of a cylindrical frame is z: leave "
                                f"it out, got {axis!r}")
        self._declare("frame", name, given, {}, {})

    def build(self) -> "_structure.Structure":
        """Build the `model.Structure` of these declarations.

        Runs the checks of the whole model (an error names the declaration to fix), numbers the dofs and finds the
        contact pairs. The structure keeps a frozen copy: declaring afterwards changes nothing in it.

        Returns
        -------
        Structure
            The built model. Its ``values`` are the named values declared here; every analysis takes them, optional and
            partial.

        Notes
        -----
        See ``docs/guide/setup.md#setupbuild``.

        Examples
        --------
        >>> structure = setup.build()
        """
        checked = self._checked()
        laws = {d.name: _law(d) for d in self._declarations.values() if d.kind == "material"}
        declarations = dict(self._declarations)
        axisymmetric = any(g.formulation == "axisymmetric" for g in checked.groups)
        for name in checked.frames:                          # the frames of the materials: their named values
            framed = self._frame_values(declarations[name], axisymmetric)
            if name in checked.frame_supports:               # the nodes take it too: its numbers, no named value
                checked.frame_numbers[name] = dict(framed.values)
            else:
                declarations[name] = framed
        places = {f"{d.name}.{keyword}": _place(d, keyword) for d in declarations.values() for keyword in d.values}
        return _structure._build(self._mesh, self._tree, declarations, checked, laws, places, self._dim)

    def _frame_values(self, frame: _Declaration, axisymmetric: bool) -> _Declaration:
        """The frame ``frame`` with the named values of the axes of a material (task T03.4), in the order of
        `model._frames.material_axes`: ``axes`` [d, d] (rectangular); ``origin`` [d] and, in 3D, ``axis`` [3] (the
        letter of a global axis turned into its vector); none for a cylindrical frame in axisymmetry (the axis of
        revolution). Its descriptors stay those declared (`to_mapping` writes them)."""
        if frame.given["shape"] == "rectangular":
            values = {"axes": np.asarray(frame.given["axes"], dtype=np.float64)}
        elif axisymmetric:
            values = {}
        else:
            values = {"origin": np.asarray(frame.given["origin"], dtype=np.float64)}
            if self._dim == 3:
                values["axis"] = self._axis(_owner("frame", frame.name), frame.given["axis"])
        for value in values.values():
            value.setflags(write=False)
        return _Declaration("frame", frame.name, frame.given, frame.found, values)

    # -- variants and files -----------------------------------------------------------------------------------
    def copy(self) -> "Setup":
        """Return an independent variant: the same mesh and tree, the declarations copied.

        Returns
        -------
        Setup
            Declaring in one changes nothing in the other.
        """
        other = object.__new__(Setup)
        other.__dict__.update(self.__dict__)
        other._declarations = dict(self._declarations)          # declarations are frozen, their arrays read-only
        return other

    def to_mapping(self) -> dict:
        """Return the declarations as plain data, for JSON or YAML.

        Returns
        -------
        dict
            ``{"schema": SCHEMA, "declarations": [...]}``, each declaration ``{"kind", "name", <its descriptors>,
            "values"}`` in declaration order. Regions are written as given; fields as lists.

        Notes
        -----
        `from_mapping` reads it back on the same mesh. See ``docs/guide/setup.md#setupto_mapping``. """
        out = []
        for d in self._declarations.values():
            body = {"kind": d.kind, "name": d.name}
            for key, value in d.given.items():
                if value is None or (key == "total" and value is False) or (key == "kind" and value == "rigid"):
                    continue
                key = "tie" if key == "kind" else key               # "kind" of the mapping is the declaration's
                body[key] = _encode(value) if key in _REGIONS[d.kind] else \
                    _encode_terms(value) if (d.kind, key) == ("constraint", "terms") else \
                    value.tolist() if d.kind == "frame" and isinstance(value, np.ndarray) else value
            body["values"] = {key: value.tolist() for key, value in d.values.items()
                              if not (d.kind == "damping" and key == "ratio" and value == 0.0)}
            out.append(body)
        return {"schema": SCHEMA, "declarations": out}

    @classmethod
    def from_mapping(cls, mapping: dict, mesh: Mesh, tree: ProductTree | None = None) -> "Setup":
        """Declare again what `to_mapping` wrote.

        Parameters
        ----------
        mapping : dict
            A mapping of the current schema (older forms are refused).
        mesh : Mesh
            The mesh the regions are found in, by name.
        tree : ProductTree, optional
            The product tree, if the setup had one.

        Returns
        -------
        Setup
            Each declaration goes through its checks again.
        """
        unknown = sorted(set(mapping) - {"schema", "declarations"})
        if unknown:
            raise ValueError(f"Setup.from_mapping: unknown keys {unknown}; expected 'schema' and 'declarations'")
        setup = cls(mesh, tree)
        _declare_bodies(setup, mapping["declarations"], DECLARATIONS, f"the schema {SCHEMA!r}")
        return setup

    @classmethod
    def from_deck(cls, deck: DeckData, mesh: Mesh | None = None, tree: ProductTree | None = None, *,
                  step: int | None = None) -> "Setup":
        """Declare what a model file declares.

        Parameters
        ----------
        deck : DeckData
            A deck read by ``exchange.read_deck(path, ..., setup=True)``.
        mesh : Mesh, optional
            Default: ``Mesh.from_deck(deck)``. A mesh made from it keeps the set names of the deck.
        tree : ProductTree, optional
            The product tree.
        step : int, optional
            Index in ``deck.setup["steps"]`` whose supports and loads are declared. Default None: the step of a file
            that has one; required for a file of several steps.

        Returns
        -------
        Setup
            The model data of the file, then the supports and loads of the step.

        Notes
        -----
        The path of the step stays in the deck: ``deck.setup["steps"][k]["path"]``. See
        ``docs/guide/setup.md#setupfrom_deck``.

        Examples
        --------
        >>> deck = dj.exchange.read_deck("bolt.inp", units="mm", setup=True)
        >>> setup = dj.model.Setup.from_deck(deck, step=0)
        """
        data = getattr(deck, "setup", None)
        if data is None:
            raise ValueError("Setup.from_deck: the deck was read without its model setup (DeckData.setup is None): "
                             "read it with dyna_jax.exchange.read_deck(path, ..., setup=True)")
        if not isinstance(data, dict) or data.get("schema") != SETUP_SCHEMA:
            got = data.get("schema") if isinstance(data, dict) else type(data).__name__
            raise ValueError(f"Setup.from_deck: DeckData.setup of the schema {SETUP_SCHEMA!r} is expected, got {got!r}")
        steps = data["steps"]
        names = [s["name"] for s in steps]
        if step is None:
            if len(steps) > 1:
                raise ValueError(f"Setup.from_deck: the file has {len(steps)} steps {names}: give step= the index of "
                                 "one (its supports and loads are declared with the model data)")
            if steps:
                _log.info("Setup.from_deck: the step %r of the file (its one step)", names[0])
            index = 0 if steps else None
        elif isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)) \
                or not 0 <= step < len(steps):
            raise ValueError(f"Setup.from_deck: step= is an index of the steps of the file {names} (0 to "
                             f"{len(steps) - 1}), got {step!r}" if steps else
                             f"Setup.from_deck: step={step!r}, but the file has no step: give step=None")
        else:
            index = int(step)
        mesh = Mesh.from_deck(deck) if mesh is None else mesh
        bodies = list(data["declarations"])
        if index is not None:
            inactive = set(steps[index]["inactive"])
            bodies = [body for body in bodies if body["name"] not in inactive] + list(steps[index]["declarations"])

        def convert(kind, name, values):
            return {key: _field_by_id(value, kind, f"{kind} {name!r}: {key}", mesh) if isinstance(value, dict)
                    else value for key, value in values.items()}

        setup = cls(mesh, tree)
        _declare_bodies(setup, bodies, DECLARATIONS, f"the schema {SETUP_SCHEMA!r}", convert=convert)
        return setup

    def __repr__(self) -> str:
        tree = f", tree {self._tree.root.name!r}" if self._tree is not None else ""
        lines = [f"Setup of a mesh of {self._mesh.n_nodes} nodes and {self._mesh.n_cells} cells{tree}: "
                 f"{len(self._declarations)} declarations"]
        for d in self._declarations.values():
            given = ", ".join(f"{k}=" + (f"[{len(v)} values]" if k == "weights" and isinstance(v, list) else _listed(v))
                              for k, v in d.given.items() if v is not None and v is not False)
            values = ", ".join(f"{d.name}.{k}" for k in d.values)
            lines.append(f"  {d.kind} {d.name!r}" + (f" ({given})" if given else "")
                         + (f": {values}" if values else ""))
        return "\n".join(lines)

    # -- the checks of the whole model (the build) ------------------------------------------------------------
    def _checked(self) -> "_Checked":
        """The checks that need every declaration, run by the build (an error names the declaration to fix): the
        elements of every cell (a declaration, else a solid for a solid cell; a planar cell needs a formulation), no
        axisymmetric formulation beside another; the material of every cell (`_materials`), declared by `material`;
        rho for the cells of a gravity, and no radial gravity in axisymmetry; the rigid master of each contact declared,
        no contact driven by a rotation in axisymmetry; the frame of each declaration that names one (`_turned`); a
        force, a pressure and a gravity on at least one free dof. Says at INFO level the dofs that two displacements
        prescribe (the first one holds them) and the nodes in no cell (dropped)."""
        mesh, declarations = self._mesh, list(self._declarations.values())
        by_kind = {kind: [d for d in declarations if d.kind == kind] for kind in DECLARATIONS}
        groups, group = self._groups(by_kind["elements"])
        self._file_formulations(groups, group)
        formulations = list(dict.fromkeys(g.formulation for g in groups if g.formulation not in discrete.CELLS
                                          and g.formulation not in _LINES and g.formulation != _SHELL))
        if "axisymmetric" in formulations and len(formulations) > 1:
            raise ValueError(f"Setup: the elements mix the formulations {formulations}; an axisymmetric model is "
                             "axisymmetric everywhere")
        names, material = self._materials(by_kind["material"], by_kind["assign"])
        declared = {d.name: d for d in by_kind["material"]}
        frames, cell_frame, frame_owners, frame_supports = self._material_frames(by_kind, declared,
                                                                                  "axisymmetric" in formulations)
        for g in groups:                        # trusses, beams and shells: an isotropic material (E, nu, rho)
            if g.formulation in _LINES or g.formulation == _SHELL:
                other = sorted({names[i] for i in np.unique(material[g.cells])
                                if _law(declared[names[i]]) is not materials.isotropic_elastic})
                if other:
                    laws = sorted({declared[n].given["law"] for n in other})
                    kind, why = ("shells", " (an orthotropic shell, in the axes of its surface, is not in "
                                           "dyna_jax: the composite shells are the task T04.4)") \
                        if g.formulation == _SHELL else ("trusses and beams", "")
                    raise ValueError(f"elements {g.name!r}: {kind} take an isotropic elastic material (E, "
                                     f"nu, rho; law=None), and their cells have the materials {other} of the laws "
                                     f"{laws}{why}; give them an isotropic material, setup.material(name, E=..., "
                                     "nu=..., rho=...) and setup.assign(name, cells=...)")
        for d in by_kind["material"]:            # a law in the global axes; the checks of the values of a law
            law = _law(d)
            if d.name not in names or (law is not materials.orthotropic_elastic and law not in materials._REFUSALS):
                continue
            cells = np.flatnonzero(material == names.index(d.name))
            bare = cells[cell_frame[cells] < 0]
            if bare.size and law in materials._ANISOTROPIC and "axisymmetric" in formulations:
                raise ValueError(f"material {d.name!r}: the law {d.given['law']!r} is in the axes of its material, and "
                                 f"{bare.size} of its cells are in an axisymmetric model without a frame ("
                                 f"{self._where(bare)}): its third direction is the hoop one (x the radius, y the "
                                 "axis), not z; give their assignment the axes of the material, a cylindrical frame "
                                 "(x_m the radius, y_m the hoop direction, z_m the axis: Ey along the hoop), "
                                 "setup.frame('revolution', shape='cylindrical'), or a rectangular one in the plane "
                                 "(r, axis), its z_m the hoop direction, setup.frame('ply', axes=[[c, s], [-s, c]]) "
                                 "(the identity puts Ey along the axis and Ez along the hoop: not the cylindrical "
                                 "frame, the displacements of a wound tube differ by 16 %); then "
                                 f"setup.assign({d.name!r}, cells=..., frame='revolution')")
            if cells.size and any(d.values[p].ndim for p in materials._parameters(law)):  # a field
                _refuse_law(f"material {d.name!r}", d.given["law"], d.values, cells)  # on all its cells, tree too
        for d in by_kind["gravity"]:
            cells = d.found["cells"]
            weighed = ~self._discrete[cells]                          # a spring has no weight, a point mass its own
            masses = np.concatenate([g.cells for g in groups if g.formulation == "point_mass"] or [cells[:0]])
            if not (weighed | np.isin(cells, masses)).any():
                raise ValueError(f"gravity {d.name!r}: its cells are springs alone, which have no weight: it loads "
                                 "no dof; give it solid or planar cells, or point masses")
            used = sorted({names[i] for i in material[cells[weighed]]})
            dry = [n for n in used if "rho" not in declared[n].values]
            if dry:
                raise ValueError(f"gravity {d.name!r}: the materials {dry} of its cells have no rho "
                                 "(setup.material(name, ..., rho=...))")
            if "x" in d.values and "axisymmetric" in formulations:
                raise ValueError(f"gravity {d.name!r}: x= in an axisymmetric model, where x is the radius: an "
                                 "acceleration of a body of revolution is along its axis, y")
        spinning = self._spins(by_kind, groups, group, names, material, declared, formulations)
        rigids = {d.name for d in by_kind["rigid"]}
        turning = [d.name for d in by_kind["rigid"] if "angle" in d.values]
        if turning and "axisymmetric" in formulations:
            raise ValueError(f"rigid {turning[0]!r}: angle= in an axisymmetric model, whose plane (x the radius, y the "
                             "axis) a rotation about its axis leaves (a torsion) and one about z breaks its symmetry "
                             "(a cone of another angle: give its normal=); leave angle= out, or model the bodies in "
                             "3D")
        for d in by_kind["contact"]:
            if d.given.get("drive") == "rotation" and "axisymmetric" in formulations:
                raise ValueError(f"contact {d.name!r}: drive='rotation' in an axisymmetric model, whose plane (x the "
                                 "radius, y the axis) a rotation about its axis leaves (a hoop velocity) and one "
                                 "about z breaks its symmetry; give the velocity of the master along its meridian, "
                                 "drive= a vector [2] or one per node, or model the bodies in 3D")
            if d.found["rigid"] is not None and d.found["rigid"] not in rigids:
                regions = [n for kind in ("part", "cell", "node", "facet") for n in self._regions.names(kind)]
                raise ValueError(
                    f"contact {d.name!r}: master {d.found['rigid']!r} is no rigid declared and no region"
                    f"{close_names(d.found['rigid'], sorted(rigids) + regions, f'the rigids {sorted(rigids)}')}")
        used = np.zeros(mesh.n_nodes, dtype=bool)
        used[mesh.used_nodes()] = True
        rotating = np.zeros(mesh.n_nodes, dtype=bool)         # the nodes that have rotations (task T04.3)
        for g in groups:                              # the springs and masses that turn, the beams and the shells
            if g.turns:
                rotating[mesh.nodes_of(g.cells)] = True
        mode = "axisymmetric" if "axisymmetric" in formulations else "planar" if self._dim == 2 else "solid"
        axes = [self._axes(d, mode) for d in by_kind["connection"]]
        for d, (_, _, own) in zip(by_kind["connection"], axes):
            rotating[d.found["reference"]] |= own            # the reference node of a connection has rotations
        width = 6 if rotating.any() else self._dim              # the dofs of a node: 6 with rotations
        contacts = [d.name for d in by_kind["contact"]]
        if rotating.any() and contacts:
            tied = [d.name for d, (_, _, own) in zip(by_kind["connection"], axes) if own]
            who = (f", or the reference node of the connections {tied}" if tied else "")
            raise ValueError(f"Setup: the model has rotational dofs (springs with rx=, ry=, rz=, masses with "
                             f"inertia_x=, inertia_y=, inertia_z=, beams or shells{who}) and the contacts {contacts}: "
                             "the contact reads the dofs of a node as its displacement, a model with rotations has no "
                             "contact yet (a task to come); remove the contacts, or the rotational stiffnesses, "
                             "inertias, beams and shells" + (" and the connections that give a node rotations (a mean "
                                                            "connection with components='xyz' gives it none)"
                                                            if tied else ""))
        prescribed = np.full((mesh.n_nodes, width), -1, dtype=np.int64)
        displacements = by_kind["displacement"]
        for d in (*displacements, *by_kind["force"], *by_kind["initial_velocity"]):
            self._turning(f"{d.kind} {d.name!r}", d.found["nodes"], list(d.values), rotating, groups)
        turned = self._turned(by_kind, axes, used, rotating, mode)
        for i, d in enumerate(displacements):
            nodes = d.found["nodes"]
            if d.name in turned:                          # in a frame: linear relations (`_supports`)
                continue
            for component in _structure._amplitudes(d):
                if component in _DRIVEN:                             # a support driven by a force: its relations
                    continue
                column = _COMPONENTS.index(component)
                holders = prescribed[nodes, column]
                for j in np.unique(holders[holders >= 0]):
                    _log.info("displacement %r: %d dofs %s are already prescribed by %r, which holds them",
                              d.name, int((holders == j).sum()), component, displacements[j].name)
                prescribed[nodes[holders < 0], column] = i
        relations, named, slave, supported = self._relations(by_kind["constraint"], displacements, prescribed,
                                                             by_kind["connection"], axes, rotating, mode, turned)
        alive = used[:, None] | named
        if width == 6:
            alive[:, 3:] = rotating[:, None]
        self._unreached(by_kind["connection"], [d for d in by_kind["force"] + displacements if d.name not in turned],
                        alive)
        bonds, asked = (), None
        if by_kind["bond"]:
            bonds, tied, asked = self._bonds(by_kind["bond"], relations, displacements, prescribed, rotating,
                                             supported)
            relations = relations + tied
            for r in tied:
                slave[r.nodes[:, 0], r.columns[:, 0]] = True
        for d in by_kind["force"]:
            nodes, loaded = self._loaded(d, turned, width)
            if not ((prescribed[nodes] < 0) & alive[nodes] & loaded).any():
                raise ValueError(f"force {d.name!r}: every dof it loads is prescribed by a displacement or on a node "
                                 "in no cell; the force would only go to the reactions")
        velocities = by_kind["initial_velocity"]
        velocity = np.full((mesh.n_nodes, width), -1, dtype=np.int64)
        started = self._started(velocities, turned, supported, prescribed, slave, alive)
        for i, d in enumerate(velocities):
            nodes = d.found["nodes"] if started is None else d.found["nodes"][~started.nodes[d.found["nodes"]]]
            columns = [_COMPONENTS.index(c) for c in d.values]
            for column, component in zip(columns, d.values):
                holders = velocity[nodes, column]
                for j in np.unique(holders[holders >= 0]):
                    _log.info("initial_velocity %r: %d dofs %s are already given by %r, which holds them", d.name,
                              int((holders == j).sum()), component, velocities[j].name)
                velocity[nodes[holders < 0], column] = i
            mine = (velocity[nodes][:, columns] == i) & alive[nodes][:, columns]
            unheld = mine & (prescribed[nodes][:, columns] < 0)
            free = unheld & ~slave[nodes][:, columns]
            if not free.any() and (started is None or i not in started.moving):
                slaves = ", the slave of a relation" if slave.any() else ""
                raise ValueError(f"initial_velocity {d.name!r}: every dof it gives is prescribed by a displacement"
                                 f"{slaves}, given by an earlier initial velocity or on a node in no cell; it would "
                                 "start nothing")
            if (mine & ~unheld).any():
                _log.info("initial_velocity %r: %d of its dofs are prescribed by a displacement, which imposes their "
                          "motion: left out", d.name, int((mine & ~unheld).sum()))
            if (unheld & ~free).any():
                _log.info("initial_velocity %r: %d of its dofs are slaves of relations, which follow their masters: "
                          "left out", d.name, int((unheld & ~free).sum()))
        if velocities:
            velocity_of = velocity if started is None else started.marked(velocity)
            for d, (translations, _, _) in zip(by_kind["connection"], axes):
                if d.given["kind"] != "rigid":
                    continue
                tied, reference = d.found["nodes"], int(d.found["reference"][0])
                late = [c for c in translations if (velocity_of[tied, c] >= 0).any() and velocity_of[reference, c] < 0
                        and prescribed[reference, c] < 0]
                if late:
                    given = velocity_of[tied][:, late]
                    _log.warning("initial_velocity %s: the nodes of the rigid connection %r follow its reference node "
                                 "%d, to which no initial velocity gives %s: they start at rest along it; give the "
                                 "velocity to the reference node too (setup.initial_velocity(name, nodes=[%d], ...))",
                                 sorted({velocities[i].name for i in np.unique(given[given >= 0])}), d.name, reference,
                                 ", ".join(_COMPONENTS[c] for c in late), reference)
        for d in by_kind["pressure"] + by_kind["gravity"]:
            if d.kind == "pressure":
                nodes, columns = _facet_nodes(mesh.cells, d.found["facets"]), list(range(self._dim))
            else:
                nodes = mesh.nodes_of(d.found["cells"])
                columns = [_COMPONENTS.index(c) for c in _structure._amplitudes(d)]
            if (prescribed[nodes][:, columns] >= 0).all():
                raise ValueError(f"{d.kind} {d.name!r}: every dof it loads is prescribed by a displacement; its load "
                                 "would only go to the reactions")
        orphans = np.flatnonzero(~used & ~named.any(axis=1))
        if orphans.size:
            _log.info("Setup: %d nodes are in no cell, dropped from the model, e.g. %s", orphans.size,
                      orphans[:5].tolist())
        contributors, damping = self._dampings(by_kind["damping"], by_kind["material"], names, material)
        lines = np.concatenate([np.zeros(0, np.int64)] + [g.cells for g in groups if g.formulation in _LINES or
                                                          g.formulation == _SHELL])
        regional = damping[:, [i for i, d in enumerate(contributors) if d.kind == "material"]]
        if lines.size and regional[lines].any() and not (regional == regional[:1]).all():
            damped = [contributors[i].name for i in np.flatnonzero(damping[lines].any(axis=0))
                      if contributors[i].kind == "material"]
            raise ValueError(f"material {damped[0]!r}: the damping of a material on trusses, beams or shells is not "
                             "computed when the other cells of the model are damped otherwise (their cells take one "
                             "damping, C = mass M + stiffness K, only when every cell of the model has the same "
                             "dampings); declare the damping of the whole structure, setup.damping(mass=..., "
                             "stiffness=...), or leave damping_mass= and damping_stiffness= out of the materials of "
                             "the trusses, beams and shells")
        return _Checked(groups, group, names, material, displacements, prescribed, orphans, velocities, velocity,
                        contributors, damping, relations, named, rotating, bonds, asked, turned, supported,
                        started, frames, cell_frame, frame_owners, frame_supports, spinning)

    def _material_frames(self, by_kind: dict, declared: dict, axisymmetric: bool) -> tuple:
        """``(frames, cell_frame, owners, supports)`` of the axes of the materials (``assign(..., frame=)``, T03.4):
        the names of the frames that the assignments name, in their order; the position in ``frames`` of the frame of
        every cell [n_cells] (-1: none), that of the assignment that gives the cell its material (an assignment of a
        deck gives way to the tree and to an earlier deck, as in `_materials`); {frame: [its assignments]}; {frame:
        [the displacements, forces and initial velocities that name it too]}, whose axes are numbers of the build, so
        that the frame keeps the numbers of its declaration (`build`: no named value). Refused: a frame not declared,
        one on a law that is not anisotropic (`elements.materials._ANISOTROPIC`: a material declared again), one of
        axes per node, a cylindrical one in axisymmetry whose ``origin`` is off the axis of revolution (x = 0, within
        `model._frames._ON_AXIS` of the size of the mesh)."""
        cell_frame = np.full(self._mesh.n_cells, -1, dtype=np.int64)
        assigned = [a for a in by_kind["assign"] if a.name.endswith(_DECK)] + \
            [a for a in by_kind["assign"] if not a.name.endswith(_DECK)]          # the order of `_materials`
        framed = [a for a in assigned if a.given.get("frame") is not None]
        if not framed:
            return (), cell_frame, {}, {}
        known = {d.name: d for d in by_kind["frame"]}
        mesh = self._mesh
        on_axis = _frames._ON_AXIS * float(np.ptp(mesh.nodes[mesh.used_nodes(), :self._dim], axis=0).max())
        owners = {}
        for a in framed:
            owner, name = f"assign {a.name!r}", a.given["frame"]
            frame = known.get(name)
            if frame is None:
                other = self._declarations.get(name)
                what = f"the {other.kind} {name!r}, not" if other is not None else "not declared as"
                raise ValueError(f"{owner}: frame={name!r} is {what} a frame: setup.frame({name!r}, axes=...)"
                                 f"{close_names(name, sorted(known), f'the frames {sorted(known)}')}")
            material = declared.get(a.given["material"])
            if material is not None and _law(material) not in materials._ANISOTROPIC:
                raise ValueError(_isotropic_frame(owner, name, material.name, material.given["law"]))
            if frame.given["shape"] == "rectangular" and np.ndim(frame.given["axes"]) == 3:
                raise ValueError(f"{owner}: the frame {name!r} has axes per node, and the axes of a material are those "
                                 "of its cells: give the frame one set of axes [d, d] (axes per cell are not in "
                                 "dyna_jax: one assignment, and its frame, per direction)")
            if axisymmetric and frame.given["shape"] == "cylindrical" and abs(frame.given["origin"][0]) > on_axis:
                raise ValueError(f"{owner}: the cylindrical frame {name!r} in an axisymmetric model has its origin at "
                                 f"x = {frame.given['origin'][0]:g}, and its axis is the axis of revolution, x = 0 "
                                 "(x the radius): leave origin= out")
            owners.setdefault(name, []).append(a.name)
        frames = tuple(owners)
        tree = self._tree_materials[1]
        taken = np.zeros(mesh.n_cells, dtype=bool) if tree is None else np.asarray(tree) >= 0
        taken[self._discrete] = False
        for a in assigned:
            cells = a.found["cells"]
            if a.name.endswith(_DECK):            # as `_materials`: the tree, then the first deck of a cell, wins
                cells = cells[~taken[cells]]
                taken[cells] = True
            cell_frame[cells] = frames.index(a.given["frame"]) if a.given.get("frame") is not None else -1
        supports = {}
        for kind in _FRAMED:
            for d in by_kind[kind]:
                if d.given.get("frame") in owners:
                    supports.setdefault(d.given["frame"], []).append(f"{d.kind} {d.name!r}")
        return frames, cell_frame, owners, supports

    def _spins(self, by_kind: dict, groups: list, group: np.ndarray, names: list, material: np.ndarray, declared: dict,
               formulations: list):
        """The spin of every cell [n_cells] (its index among the spins of ``by_kind``, -1 for a cell of none; None
        without a spin), after the checks of the spins (`spin`): their cells solid or planar (springs left out: they
        have no mass), their materials with rho, no node shared by the cells of two frames (two spins, or a spin and no
        spin), no spring nor relation between two frames (`_framed_links`), a gravity on their cells along their axis
        (`_spun_gravity`), and in axisymmetry no point but the origin."""
        spins = by_kind["spin"]
        if not spins:
            return None
        massless = np.zeros(self._mesh.n_cells, dtype=bool)             # the springs: no mass, no frame of their own
        lumps = np.zeros(self._mesh.n_cells, dtype=bool)                # point masses, trusses, beams, shells
        for g in groups:
            if g.formulation == "spring":
                massless[g.cells] = True
            elif g.formulation in discrete.CELLS or g.formulation in _LINES or g.formulation == _SHELL:
                lumps[g.cells] = True
        index = np.full(self._mesh.n_cells, -1, dtype=np.int64)
        for i, d in enumerate(spins):
            owner, cells = f"spin {d.name!r}", d.found["cells"]
            if "axisymmetric" in formulations and d.given.get("axis") is not None:
                raise ValueError(f"{owner}: axis= in an axisymmetric model, whose axis is that of the model (y, at x = "
                                 f"0; 'z' would be the normal of a plane model): leave axis= out")
            if "axisymmetric" in formulations and np.any(d.values["point"] != 0.0):
                raise ValueError(f"{owner}: point= in an axisymmetric model, whose axis is that of the model (y, at x "
                                 f"= 0): leave point= out, got {d.values['point'].tolist()}")
            refused = cells[lumps[cells]]
            if refused.size:
                kinds = sorted({groups[k].formulation for k in np.unique(group[refused])})
                raise ValueError(f"{owner}: {refused.size} of its cells are {kinds} (e.g. {refused[:5].tolist()}): a "
                                 "spin of point masses, trusses, beams or shells is not in dyna_jax (the inertia of "
                                 "their rotations would need its own gyroscopic terms); model these parts with solid "
                                 "or planar cells (a point mass on the body: a small solid of its mass). Leaving them "
                                 "out of the spin (cells=) holds only for parts that share no node with it: a node of "
                                 "a spin and of a cell of no spin is refused (two frames)")
            cells = cells[~massless[cells]]
            if not cells.size:
                raise ValueError(f"{owner}: its cells are springs alone, which have no mass: it turns nothing; give "
                                 "it solid or planar cells")
            dry = sorted({names[k] for k in material[cells] if k >= 0 and "rho" not in declared[names[k]].values})
            if dry:
                raise ValueError(f"{owner}: the materials {dry} of its cells have no rho (setup.material(name, ..., "
                                 "rho=...)): the centrifugal and Coriolis forces are rho times the accelerations of "
                                 "the frame")
            index[cells] = i
        lowest = np.full(self._mesh.n_nodes, np.iinfo(np.int64).max, dtype=np.int64)
        highest = np.full(self._mesh.n_nodes, np.iinfo(np.int64).min, dtype=np.int64)
        springs = []
        for cell_type, start, end in self._ranges():
            conn = self._mesh.cells[cell_type]
            ids = np.arange(start, end)
            weighed = ~massless[ids]
            np.minimum.at(lowest, conn[weighed], index[ids[weighed]][:, None])
            np.maximum.at(highest, conn[weighed], index[ids[weighed]][:, None])
            if conn.shape[1] == 2 and (~weighed).any():
                springs.append(conn[~weighed])
        names_of = lambda k: f"the spin {spins[k].name!r}" if k >= 0 else "no spin"
        joined = np.flatnonzero((lowest != highest) & (highest > np.iinfo(np.int64).min))
        if joined.size:
            node = int(joined[0])
            first, second = int(highest[node]), int(lowest[node])
            raise ValueError(f"spin {spins[first].name!r}: {joined.size} nodes (e.g. {joined[:5].tolist()}) join its "
                             f"cells to cells of {names_of(second)}: two frames that turn differently do not join; put "
                             "the whole body in the spin (its cells=), or model the interface by a contact whose "
                             "master turns, in the fixed frame (Setup.contact(..., drive='rotation'))")
        frame = np.where(highest > np.iinfo(np.int64).min, highest, -2)          # -2: no cell with a mass
        self._framed_links(by_kind, frame, springs, spins)
        self._spun_gravity(by_kind, index, formulations)
        return index

    def _framed_links(self, by_kind: dict, frame: np.ndarray, springs: list, spins: list) -> None:
        """Refuse a spring of two nodes or a relation between the nodes of two frames (task T06.1): the springs
        ``springs`` (their connectivities [k, 2]), the terms of each equation of a `constraint`, the nodes of the
        facets of a `bond`, the nodes and the reference of a `connection`. ``frame`` [n_nodes]: the spin of each node
        (`_spins`), -1 for no spin, -2 for a node of no cell with a mass (a pilot, a node of springs alone). Such a node
        takes the frame of the first spring or relation that reaches it (the springs first, then the relations, each in
        its order), until none changes: a chain through pilots (the rotor connected to a pilot, the pilot on a spring
        to the stator) is a link between two frames too; a node that none reaches keeps no frame."""
        relations = [(f"constraint {d.name!r}", d.found["nodes"]) for d in by_kind["constraint"]]
        relations += [(f"bond {d.name!r}", np.concatenate([_facet_nodes(self._mesh.cells, d.found[side])
                                                           for side in ("slave", "master")])[None, :])
                      for d in by_kind["bond"]]
        relations += [(f"connection {d.name!r}", np.concatenate([np.ravel(d.found["nodes"]),
                                                                np.ravel(d.found["reference"])])[None, :])
                      for d in by_kind["connection"]]
        links = [(None, conn) for conn in springs] + relations         # one row per spring and equation
        links = [(owner, np.asarray(table, dtype=np.int64)) for owner, table in links]
        known = frame.copy()
        changed = True
        while changed:                                                  # the frames of the pilots, link by link
            changed = False
            for _, table in links:
                ends = known[table]
                have = ends >= -1
                rows = have.any(axis=1) & ~have.all(axis=1)
                if not rows.any():
                    continue
                reached, given = ends[rows], have[rows]
                first = reached[np.arange(reached.shape[0]), given.argmax(axis=1)]
                nodes = table[rows][~given]
                values = np.broadcast_to(first[:, None], reached.shape)[~given]
                nodes, at = np.unique(nodes, return_index=True)            # the first row that reaches a node
                known[nodes] = values[at]
                changed = True
        names_of = lambda k: f"the spin {spins[k].name!r}" if k >= 0 else "no spin"
        top = np.iinfo(np.int64).max
        for owner, table in links:
            ends = known[table]
            low = np.where(ends >= -1, ends, top).min(axis=1)
            high = np.where(ends >= -1, ends, -top).max(axis=1)
            apart = np.flatnonzero((high >= -1) & (low < high))
            if not apart.size:
                continue
            row = table[apart[0]]
            a, b = int(low[apart[0]]), int(high[apart[0]])
            example = [int(row[np.flatnonzero(known[row] == b)[0]]), int(row[np.flatnonzero(known[row] == a)[0]])]
            pilots = [k for k in example if frame[k] == -2]
            reached = "" if not pilots else (
                f" (node {pilots[0]} has no cell with a mass: it takes the frame of the first spring or relation that "
                f"reaches it, {names_of(int(known[pilots[0]]))})")
            if owner is None:
                raise ValueError(f"spin {spins[b].name!r}: a spring of two nodes joins a node of {names_of(a)} to a "
                                 f"node of {names_of(b)} (nodes {row.tolist()}){reached}: two frames that turn "
                                 "differently do not join; put both nodes in the spin, or tie the spring to the ground "
                                 "(a spring of one node is a support in the frame of its node)")
            raise ValueError(f"{owner}: it ties nodes of {names_of(b)} to nodes of {names_of(a)} (e.g. nodes "
                             f"{example}){reached}: two frames that turn differently do not join, by a relation either "
                             "(a node of the fixed part would turn with the spin); put all its nodes in one frame, or "
                             "model the interface by a contact whose master turns, in the fixed frame "
                             "(Setup.contact(..., drive='rotation'))")

    def _spun_gravity(self, by_kind: dict, index: np.ndarray, formulations: list) -> None:
        """Refuse a gravity across the axis of a spin on its cells (task T06.1): in the rotating frame it turns at
        -speed, a load of one period per turn, which is not a static load (its part across the axis above 1e-10 of
        it, cell by cell). In plane the axis is z: the whole gravity is across it; in axisymmetry it is along y
        already (x refused by the build)."""
        if "axisymmetric" in formulations:
            return
        spins = by_kind["spin"]
        n, d = self._mesh.n_cells, self._dim
        for gravity in by_kind["gravity"]:
            cells = gravity.found["cells"]
            g = np.stack([np.broadcast_to(gravity.values.get(c, np.zeros(())), (n,))
                          for c in _TRANSLATIONS[:d]], axis=1)                                     # [n_cells, d]
            for i, spin in enumerate(spins):
                mine = cells[index[cells] == i]
                if not mine.size:
                    continue
                if d == 2:
                    across = g[mine]
                else:
                    e = spin.values["axis"] / np.linalg.norm(spin.values["axis"])
                    across = g[mine] - np.outer(g[mine] @ e, e)
                size, total = np.linalg.norm(across, axis=1), np.linalg.norm(g[mine], axis=1)
                bad = np.flatnonzero(size > 1e-10 * total)
                if bad.size:
                    k = int(bad[0])
                    raise ValueError(f"gravity {gravity.name!r}: an acceleration across the axis of the spin "
                                     f"{spin.name!r} on {bad.size} of its cells (e.g. cell {int(mine[k])}: g = "
                                     f"{g[mine[k]].tolist()}, its part across the axis {size[k]:.3g}): in the rotating "
                                     "frame it turns at -speed, a load of one period per turn, not a static one, and "
                                     "dyna_jax does not compute it (the loads given to a spin turn with it); give the "
                                     "spin a gravity along its axis, the gravity to the cells of no spin alone "
                                     "(gravity(..., cells=<the fixed part>)), or model the body in the fixed frame")

    def _turning(self, owner: str, nodes: np.ndarray, components: list, rotating: np.ndarray, groups: list) -> None:
        """Refuse the rotations among ``components`` (the keywords of a declaration of ``owner``) on ``nodes`` that
        have none: the model has no element that turns its nodes, or some of the nodes are in none of them."""
        asked = [c for c in components if c in _ROTATIONS]
        if not asked:
            return
        gives = [g.name for g in groups if g.turns]
        how = ("the elements that give rotations are the springs with rx=, ry=, rz=, the masses with inertia_x=, "
               "inertia_y=, inertia_z=, the beams (formulation='beam') and the shells (formulation='shell')")
        if not rotating.any():
            raise ValueError(f"{owner}: {asked[0]}= needs nodes with rotations, and no element of the model has any; "
                             f"{how}")
        bare = nodes[~rotating[nodes]]
        if bare.size:
            raise ValueError(f"{owner}: {asked[0]}= on {bare.size} of its {nodes.size} nodes that have no rotations, "
                             f"e.g. nodes {bare[:5].tolist()}; {how}; the elements of the model that give them: "
                             f"{gives}")

    def _turned(self, by_kind: dict, axes: list, used: np.ndarray, rotating: np.ndarray, mode: str) -> dict:
        """``{name: _Turned}`` of the displacements, forces and initial velocities that name a frame: the nodes of each
        in the model and the axes of its frame there ({} without any). ``axes`` those of the connections (`_axes`),
        ``used`` bool [n_nodes] the nodes of the cells, ``rotating`` those that have rotations. Refused: a frame that is
        not declared, a cylindrical one in axisymmetry, a node on its axis where a radial or tangential component is
        given, a direction along which a node of no cell has no dof, a displacement on nodes without any dof."""
        framed = [d for kind in _FRAMED for d in by_kind[kind] if d.given.get("frame") is not None]
        if not framed:
            return {}
        frames = {d.name: d for d in by_kind["frame"]}
        live = np.repeat(used[:, None], self._dim, axis=1)          # the dofs of the cells and of the relations
        for d in by_kind["constraint"]:
            live[d.found["nodes"], [_COMPONENTS.index(c) for _, c, _ in d.given["terms"]]] = True
        for d, (translations, _, _) in zip(by_kind["connection"], axes):
            live[np.ix_(np.append(d.found["nodes"], d.found["reference"]), translations)] = True
        for d in by_kind["displacement"]:
            for key in set(d.values) & set(_DRIVEN):
                live[d.found["nodes"], _COMPONENTS.index(_DRIVEN[key])] = True
        out = {}
        for d in framed:
            owner, name = f"{d.kind} {d.name!r}", d.given["frame"]
            frame = frames.get(name)
            if frame is None:
                other = self._declarations.get(name)
                what = f"the {other.kind} {name!r}, not" if other is not None else "not declared as"
                raise ValueError(f"{owner}: frame={name!r} is {what} a frame: setup.frame({name!r}, axes=...)"
                                 f"{close_names(name, sorted(frames), f'the frames {sorted(frames)}')}")
            if mode == "axisymmetric" and frame.given["shape"] == "cylindrical":
                raise ValueError(f"{owner}: the cylindrical frame {name!r} in an axisymmetric model, whose x and y are "
                                 "the radius and the axis of revolution already: give x= and y= without frame=, or a "
                                 "rectangular frame (an inclined face)")
            nodes = d.found["nodes"][(live.any(axis=1) | rotating)[d.found["nodes"]]]
            if not nodes.size and d.kind == "displacement":
                raise ValueError(f"{owner}: none of its nodes has a dof, e.g. node {int(d.found['nodes'][0])}: they "
                                 "are in no cell and no relation names them; it would do nothing")
            turned = _Turned(frame, nodes, _frames.axes_at(frame, nodes, self._mesh.nodes[:, :self._dim]))
            for component in _structure._amplitudes(d):
                e = turned.directions(component)
                centre = np.flatnonzero(np.isnan(e).any(axis=1))
                if centre.size:
                    raise ValueError(f"{owner}: {component}= in the cylindrical frame {name!r}, and {centre.size} of "
                                     f"its nodes are on its axis, where the radial and tangential directions do not "
                                     f"exist: nodes {nodes[centre][:10].tolist()}; leave them out (np.setdiff1d), or "
                                     "give them their components in the global axes")
                if component in _TRANSLATIONS:
                    dead = np.argwhere((e != 0.0) & ~live[nodes])
                    if dead.size:
                        raise ValueError(f"{owner}: {component}= in the frame {name!r} is also along "
                                         f"{_COMPONENTS[dead[0, 1]]} at the node {int(nodes[dead[0, 0]])}, which is in "
                                         "no cell and to which no relation gives this dof: leave the node out, or tie "
                                         "it along this component too")
            out[d.name] = turned
        return out

    @staticmethod
    def _loaded(d, turned: dict, width: int) -> tuple:
        """``(nodes, loaded)`` of a force ``d``: its nodes and, bool [nodes, width], the global dofs that it loads."""
        if d.name not in turned:
            loaded = np.zeros(width, dtype=bool)
            loaded[[_COMPONENTS.index(c) for c in _structure._amplitudes(d)]] = True
            return d.found["nodes"], loaded[None]
        nodes = turned[d.name].nodes
        loaded = np.zeros((nodes.size, width), dtype=bool)
        for component in _structure._amplitudes(d):
            e = turned[d.name].directions(component)
            first = 3 * (component in _ROTATIONS)
            loaded[:, first:first + e.shape[1]] |= e != 0.0
        return nodes, loaded

    def _started(self, velocities: list, turned: dict, supported, prescribed: np.ndarray, slave: np.ndarray,
                 alive: np.ndarray):
        """What the initial velocities give at the nodes of those in a frame and at the nodes held in a frame
        (`_frames.Started`; None without such a node): `_checked` treats the others, dof by dof."""
        special = np.zeros(prescribed.shape[0], dtype=bool)
        for d in velocities:
            if d.name in turned:
                special[turned[d.name].nodes] = True
                special[d.found["nodes"]] = True                    # (those in no cell give nothing)
        if supported is not None and velocities:
            special[supported.tangent[0][:, 0] // prescribed.shape[1]] = True
        if not special.any() or not velocities:
            return None
        given = []
        for i, d in enumerate(velocities):
            nodes = turned[d.name].nodes if d.name in turned else d.found["nodes"]
            nodes = nodes[special[nodes]]
            for component in d.values:
                c = _COMPONENTS.index(component)
                if d.name in turned:
                    e, mine = turned[d.name].directions(component), nodes
                else:
                    mine = nodes[alive[nodes, c]]
                    e = np.repeat(np.eye(min(prescribed.shape[1], 3))[c % 3][None], mine.size, axis=0)
                given.append(_frames.Given(i, f"initial_velocity {d.name!r}", f"{d.name}.{component}", 3 * (c // 3),
                                           mine, e))
        return _frames.started(given, special, prescribed >= 0, slave, None if supported is None else supported.tangent)

    def _unreached(self, connections: list, loads: list, alive: np.ndarray) -> None:
        """Refuse a force or a displacement of ``loads`` on a component of the reference node of a connection that no
        declaration gives it (``alive`` bool [n_nodes, d]: ``components="x"`` on a node of no cell): it would do
        nothing."""
        for d in connections:
            reference = int(d.found["reference"][0])
            for load in loads:
                if reference not in load.found["nodes"]:
                    continue
                dead = [c for c in _structure._amplitudes(load) if c in _COMPONENTS
                        and not alive[reference, _COMPONENTS.index(c)]]
                if dead:
                    raise ValueError(f"{load.kind} {load.name!r}: {dead[0]}= on the reference node {reference} of the "
                                     f"connection {d.name!r}, which is in no cell and which the connection does not "
                                     f"tie along {dead[0]} (components={d.given['components']!r}): it would do "
                                     "nothing; add this component to the connection, or remove it here")

    def _axes(self, d, mode: str) -> tuple:
        """``(translations, rotations, own)`` of a connection ``d``: the columns (0, 1, 2) and (3, 4, 5) it ties, and
        whether it gives its reference node rotations (``own``: always for ``"rigid"`` in 3D, for ``"mean"``
        unless ``components`` leaves the rotations out). Refused (the build): ``"rigid"`` in a planar model, a
        component along which the model cannot tie, a node out of the plane z = 0 of a planar model."""
        owner = f"connection {d.name!r}"
        kind, letters = d.given["kind"], d.given["components"]
        names = None if letters is None else _components_of(letters)
        off = self._mesh.nodes[np.append(d.found["nodes"], d.found["reference"]), 2]
        if mode != "solid" and off.any():
            z = float(off[np.argmax(np.abs(off))])
            raise ValueError(f"{owner}: the model is planar (z = 0) and its reference node, or one of its nodes, is at "
                             f"z = {z:g}, which no equation would see: put it in z = 0")
        if mode == "axisymmetric":
            if (names or ["y"]) != ["y"]:
                raise ValueError(f"{owner}: components={letters!r} in an axisymmetric model, whose only rigid motion "
                                 "is the translation along the axis y (the radial and the hoop motions deform the "
                                 "body of revolution); give components='y' (the default)")
            if d.given["weights"] == "area":
                raise ValueError(f"{owner}: weights='area' in an axisymmetric model is not computed (the measure "
                                 "2 pi r of the revolution is not in the area weights); give equal weights or "
                                 "one value per node")
            return [1], [], False
        if mode == "planar":
            if kind == "rigid":
                raise ValueError(f"{owner}: kind='rigid' in a planar model needs the rotation of the reference node "
                                 "about z, and a planar model has no rotational dof yet (decision "
                                 "2026-12-11-rotational-dofs.md); take kind='mean' (the reference node follows the "
                                 "mean motion of the nodes, its force and moment spread over them), or model in 3D")
            return [_COMPONENTS.index(c) for c in names or ("x", "y")], [], False
        translations = [_COMPONENTS.index(c) for c in names or _TRANSLATIONS if c in _TRANSLATIONS]
        rotations = [_COMPONENTS.index(c) for c in (names or ()) if c in _ROTATIONS]
        if names is None:
            rotations = [3, 4, 5]
        return translations, rotations, kind == "rigid" or bool(rotations)

    def _relations(self, constraints: list, displacements: list, prescribed: np.ndarray, connections=(), axes=(),
                   rotating=None, mode: str = "solid", turned: dict | None = None) -> tuple:
        """``(relations, named, slave, supported)``: the equations of the linear relations, one `_Relation` per
        constraint declaration, then one per component of a displacement driven by a force (each node of its region
        equal to its first node, the master), then those of the rigid connections (`_connections`: one per component
        tied), of the displacements in a frame (``turned``: `_turned`; one per component, ``supported`` the
        `_frames.Held`, None without any) and of the mean connections (one per equation); ``named`` bool [n_nodes, d]
        the dofs that they name (they keep their unknowns, a node of no cell too), ``slave`` bool [n_nodes, d] their
        slaves. Refused: a slave prescribed by a displacement, a dof slave of two equations, a node of a support driven
        by a force prescribed along its component, a node of a rigid connection prescribed along a component it ties, a
        node of two rigid connections of different reference nodes, rigid connections that tie their reference nodes in
        a loop, a node held in a frame whose dofs all follow others. The rigid connections come first, whatever the
        order of the declarations, then the supports in a frame, which take their slaves among the dofs that these leave
        at each node: the equations of the mean connections take theirs among the dofs that remain, knowing the
        equations before them (`_connections.mean`), so that every relation holds and that the order changes nothing.
        ``rotating`` bool [n_nodes]: the nodes that have rotations, the reference nodes of the connections included (a
        rigid connection ties them: a chain)."""
        relations = []
        for d in constraints:
            terms = d.given["terms"]
            relations.append(_Relation(f"constraint {d.name!r}", d.found["nodes"],
                                       np.asarray([_COMPONENTS.index(c) for _, c, _ in terms]),
                                       np.asarray([c for *_, c in terms], dtype=np.float64), f"{d.name}.value"))
        for d in displacements:
            for key in d.values:
                if key not in _DRIVEN:
                    continue
                column = _COMPONENTS.index(_DRIVEN[key])
                nodes = d.found["nodes"]
                holders = prescribed[nodes, column]
                if (holders >= 0).any():
                    holder = displacements[int(holders[holders >= 0][0])].name
                    raise ValueError(f"displacement {d.name!r}: {key}= moves the nodes of its region together along "
                                     f"{_DRIVEN[key]}, and {int((holders >= 0).sum())} of them are prescribed along it "
                                     f"by the displacement {holder!r}, e.g. node {int(nodes[holders >= 0][0])}: leave "
                                     "them out of one of the two regions")
                table = np.stack([nodes[1:], np.full(nodes.size - 1, nodes[0])], axis=1)
                relations.append(_Relation(f"displacement {d.name!r} ({key}=)", table, np.asarray([column, column]),
                                           np.asarray([1.0, -1.0]), None, master=int(nodes[0]),
                                           force=f"{d.name}.{key}"))
        n = self._mesh.n_nodes
        width = prescribed.shape[1]
        named = np.zeros((n, width), dtype=bool)
        holder = np.full((n, width), -1, dtype=np.int64)

        def register(i: int, r) -> None:
            named[r.nodes, r.columns] = True
            if r.master is not None:
                named[r.master, r.columns[0]] = True
            nodes, column = r.nodes[:, 0], r.columns[0]
            held = prescribed[nodes, column]
            if (held >= 0).any():
                k = int(np.flatnonzero(held >= 0)[0])
                raise ValueError(f"{r.owner}: the slave of its equation at node {int(nodes[k])} "
                                 f"({_COMPONENTS[column]}, its first term) is prescribed by the displacement "
                                 f"{displacements[int(held[k])].name!r}: prescribe its master, or remove the relation")
            taken = holder[nodes, column]
            if (taken >= 0).any():
                k = int(np.flatnonzero(taken >= 0)[0])
                raise ValueError(f"{r.owner}: the dof {_COMPONENTS[column]} of node {int(nodes[k])} is the slave of an "
                                 f"equation of {relations[int(taken[k])].owner} too: a dof is the slave of one "
                                 "equation (make another dof the first term of one of them)")
            holder[nodes, column] = i

        def support():
            """The displacements in a frame (`_frames.eliminated`), their relations registered."""
            supports = [_frames.Support(f"displacement {d.name!r} ({c}= in the frame {d.given['frame']!r})",
                                        f"{d.name}.{c}", 3 * (c in _ROTATIONS), turned[d.name].nodes,
                                        turned[d.name].directions(c), turned[d.name].axes)
                        for d in displacements if d.name in turned for c in _structure._amplitudes(d)]
            supports = [s for s in supports if s.nodes.size]
            if not supports:
                return None
            held = _frames.eliminated(supports, prescribed >= 0, holder >= 0, lambda node, column: (
                f"{displacements[prescribed[node, column]].name}.{_COMPONENTS[column]}"),
                lambda node, column: relations[holder[node, column]].owner)
            for s, nodes, columns, coefficients in held.equations:
                holder[nodes, columns[:, 0]] = len(relations)
                relations.append(_Relation(s.owner, np.repeat(nodes[:, None], columns.shape[1], axis=1), columns,
                                           coefficients, s.key, support=True, follows=False))
            asked = None
            if held.asked is not None:
                conditions, sources = held.asked
                values = {f"{d.name}.{k}": v for d in displacements for k, v in d.values.items()}
                asked = _bond.named(conditions, sources.__getitem__, values, supports=True)
            return held._replace(asked=asked)

        for i, r in enumerate(relations):
            register(i, r)
        self._refuse_loops([d for d in connections if d.given["kind"] == "rigid"])
        declared = list(zip(connections, axes))
        supported, waiting = None, bool(turned)
        for d, (translations, rotations, _) in sorted(declared, key=lambda item: item[0].given["kind"] != "rigid"):
            if waiting and d.given["kind"] != "rigid":                 # after the rigid ones, before the mean ones
                supported, waiting = support(), False
            owner = f"connection {d.name!r}"
            nodes, ref = d.found["nodes"], int(d.found["reference"][0])
            if d.given["kind"] == "rigid":
                groups = self._rigid_rows(d, translations, rotations, rotating, mode, displacements, prescribed)
            else:
                weights = d.found["weights"]
                weights = np.ones(nodes.size) if weights is None else weights
                busy = (prescribed >= 0) | (holder >= 0)
                earlier = _structure._equations(relations, n, width)[:2] if (holder[nodes] >= 0).any() and \
                    busy[ref, translations + rotations].any() else None
                try:
                    groups, singular = _connections.mean(
                        self._mesh.nodes[:, :self._dim], nodes, ref, translations, rotations, weights,
                        planar=mode == "planar", axisymmetric=mode == "axisymmetric", busy=busy, earlier=earlier)
                except ValueError as error:
                    raise ValueError(f"{owner}: {error}") from None
                if singular:
                    raise ValueError(f"{owner}: kind='mean' needs the rotation of its nodes (the reference node "
                                     f"turns, or is off the centre of the weights) and {singular}: take more nodes "
                                     "not on one line, or put the reference node at their centre without rotations")
                meshed = np.isin(ref, self._mesh.used_nodes())
                filled = [(width * rows + columns)[rows != ref] for rows, columns, _ in groups
                          if meshed or rows[0, 0] != ref]                    # the slave: a dof with a stiffness
                tied = np.unique(np.concatenate(filled)).size if filled else 0
                if tied ** 2 > _connections.FILL:
                    _log.warning("%s: its reference node is prescribed, tied by another relation or in a cell: this "
                                 "ties %d dofs of its nodes together: about %.2g nonzeros more in K (a dense block, "
                                 "slow to factorize); to impose a motion, take kind='rigid' (no such block) or fewer "
                                 "nodes", owner, tied, float(tied) ** 2)
            for rows, columns, coefficients in groups:
                if d.given["kind"] == "rigid":
                    rows, coefficients = self._once(owner, ref, rows, columns[0], coefficients, holder, relations)
                    if not rows.shape[0]:
                        continue
                relation = _Relation(owner, rows, columns, coefficients, None, reference=ref,
                                     follows=d.given["kind"] == "rigid" or rows[0, 0] == ref)
                relations.append(relation)
                register(len(relations) - 1, relation)
        if waiting:
            supported = support()
        return relations, named, holder >= 0, supported

    @staticmethod
    def _refuse_loops(rigid: list) -> None:
        """Refuse the rigid connections whose reference nodes follow each other in a loop (that of each one among the
        nodes of the next): none of them is the master of the others."""
        follows = {d.name: next((o.name for o in rigid if int(d.found["reference"][0]) in o.found["nodes"]), None)
                   for d in rigid}
        for name in follows:
            path = [name]
            while (after := follows[path[-1]]) is not None and after not in path:
                path.append(after)
            if after == name:
                raise ValueError(f"connections {path}: the reference node of each one is among the nodes of the next, "
                                 "in a loop: each would follow the others, and none carries the motion; leave the "
                                 "reference node of one of them out of the nodes of the next (np.setdiff1d), or tie "
                                 "the regions to one reference node")

    def _rigid_rows(self, d, translations: list, rotations: list, rotating: np.ndarray, mode: str,
                    displacements: list, prescribed: np.ndarray) -> list:
        """The groups of rows of the rigid connection ``d`` (`_connections.rigid`), after its refusals: rotations asked
        by ``components=`` on nodes that have none, a node prescribed along a component that it ties."""
        owner, nodes, ref = f"connection {d.name!r}", d.found["nodes"], int(d.found["reference"][0])
        bare = nodes[~rotating[nodes]]
        if d.given["components"] is not None and rotations and bare.size:
            raise ValueError(f"{owner}: components={d.given['components']!r} ties rotations, and {bare.size} of its "
                             f"nodes have none, e.g. nodes {bare[:5].tolist()}: the elements that give rotations are "
                             "the springs with rx=, ry=, rz=, the masses with inertia_x=, ... and the beams; tie the "
                             "translations only (components='xyz')")
        tied = translations + (rotations if mode == "solid" else [])
        held = prescribed[nodes][:, tied] >= 0
        if held.any():
            k, c = np.argwhere(held)[0]
            raise ValueError(f"{owner}: the node {int(nodes[k])} of its region is prescribed by the displacement "
                             f"{displacements[int(prescribed[nodes[k], tied[c]])].name!r} along "
                             f"{_COMPONENTS[tied[c]]}, a component that the rigid connection ties to its reference "
                             "node: remove the node from nodes (np.setdiff1d), or prescribe the reference node instead")
        return _connections.rigid(self._mesh.nodes, nodes, ref, translations, rotations, rotating,
                                  mode == "axisymmetric")

    @staticmethod
    def _once(owner: str, reference: int, rows: np.ndarray, column: int, coefficients: np.ndarray, holder: np.ndarray,
              relations: list) -> tuple:
        """``(rows, coefficients)`` of a rigid connection without the equations that another rigid connection of the
        same reference node writes already (the same equation); a node that one of another reference node ties is
        refused: it would follow one of the two rigid motions only."""
        other = holder[rows[:, 0], column]
        tied = np.asarray([k >= 0 and relations[k].reference is not None for k in other], dtype=bool)
        for k in np.unique(other[tied]):
            if relations[k].reference != reference:
                nodes = rows[other == k, 0]
                raise ValueError(f"{owner}: {nodes.size} of its nodes are tied along {_COMPONENTS[column]} by the "
                                 f"{relations[k].owner} too, whose reference node is another one, e.g. nodes "
                                 f"{nodes[:5].tolist()}: a node follows the rigid motion of one reference node; leave "
                                 "them out of one of the two connections (np.setdiff1d)")
        return rows[~tied], coefficients[~tied]

    def _bonds(self, declared: list, relations: list, displacements: list, prescribed: np.ndarray,
               rotating: np.ndarray, supported=None) -> tuple:
        """``(bonds, tied, asked)``: the pairing of each bond (`_bond.projected`), their equations as `_Relation` (after
        every other relation of the model, ``relations``: what they leave free decides which dof each one eliminates,
        `_bond.relations`; ``supported`` the supports in a frame, `_relations`) and what they ask of the named values
        (`_bond.Asked`, None: nothing), checked on the declared ones."""
        mesh, width = self._mesh, prescribed.shape[1]
        nodes = mesh.nodes[:, :self._dim]
        scale = float(np.ptp(nodes[mesh.used_nodes()], axis=0).max())
        bonds = _bond.settled(tuple(_bond.projected(d, mesh.cells, nodes, scale, _structure._reference)
                                    for d in declared))
        half = np.zeros(mesh.n_nodes)                                  # half the thickness of the shells of each node
        for d in self._declarations.values():
            if d.kind == "elements" and d.given["formulation"] == _SHELL:
                cells = d.found["cells"]
                thickness = np.broadcast_to(np.asarray(d.values["thickness"]), mesh.n_cells)[cells]
                faces = np.stack([cells, np.full(cells.size, -1)], axis=1)
                for _, facets, index in _contact._facet_blocks(mesh.cells, faces):
                    np.maximum.at(half, facets, thickness[index, None] / 2.0)
        for bond in bonds:
            _bond.said(bond, rotating, half)
        others = _structure._equations(relations, mesh.n_nodes, width) or \
            (np.zeros((0, mesh.n_nodes * width)), np.zeros(0, dtype=np.int64), [])
        seconds = [(r.value, int(node)) for r in relations for node in r.nodes[:, 0]]       # of each equation
        valued = np.asarray([key is not None for key, _ in seconds], dtype=bool)
        local = None
        if supported is not None and supported.tangent is not None:
            support = np.concatenate([np.full(r.nodes.shape[0], r.support) for r in relations])
            axes, holds = supported.local
            local = functools.partial(_frames.Local, support=support, dofs=supported.tangent[0], axes=axes, holds=holds)
        groups_of, conditions = _bond.relations(bonds, (*others, valued), prescribed >= 0, width, (nodes, mesh.cells),
                                                local)
        tied = [_Relation(owner, *terms, None, follows=follows) for owner, *terms, follows in groups_of]

        def source(dof: int):
            if dof >= prescribed.size:
                return seconds[dof - prescribed.size]
            node, column = divmod(dof, width)
            return f"{displacements[prescribed[node, column]].name}.{_COMPONENTS[column]}", node

        declared_values = {f"{d.name}.{k}": v for d in self._declarations.values() for k, v in d.values.items()}
        return bonds, tied, _bond.named(conditions, source, declared_values)

    def _file_formulations(self, groups: list, group: np.ndarray) -> None:
        """Say at INFO level the cells read from a file (`Mesh.from_deck`) whose integration here is not the
        formulation that the file gives them: the cells whose ``integration=`` differs from the one that reproduces
        it, with the line that does; or, when dyna_jax has no such formulation, all its cells. Nothing else."""
        if not self._mesh._formulations:
            return
        rules = np.asarray([g.integration for g in groups])
        for cell_type, source, words, integration, cells in self._mesh._formulations:
            here = rules[group[cells]]
            for rule in dict.fromkeys(here.tolist()):
                if rule == integration:
                    continue
                n = int((here == rule).sum())
                count = f"{n} {cell_type} cells" + (f" (of {cells.size})" if n < cells.size else "")
                if integration is None:
                    _log.info("Setup: %s are %s elements of the file (%s), a formulation that dyna_jax does not "
                              "have: they are integrated %r here, and their stiffness differs from that of the file",
                              count, source, words, rule)
                else:
                    _log.info("Setup: %s are %s elements of the file (%s) and are integrated %r here: "
                              "setup.elements(name, cells, integration=%r) gives them the formulation of the file",
                              count, source, words, rule, integration)

    def _dampings(self, declared: list, defined: list, names: list, material: np.ndarray) -> tuple:
        """The dampings that add on every cell: ``(contributors, taken)``, the contributing declarations (the damping
        of the structure, then the materials ``defined`` that have a ``damping_mass`` or a ``damping_stiffness``, in
        their order) and ``taken`` [n_cells, r] (bool: the contributors that each cell has; C = sum over them). The
        damping of the structure takes every cell, a material the cells that it takes (``names`` and ``material``
        of `_materials`: its assignments, the tree, a deck). Said at INFO level: the cells of no damping."""
        contributors = [*declared, *(d for d in defined if any(k in d.values for k in _DAMPED))]
        taken = np.zeros((self._mesh.n_cells, len(contributors)), dtype=bool)
        for i, d in enumerate(contributors):
            if d.kind == "damping":
                taken[:, i] = True
            elif d.name in names:
                taken[:, i] = material == names.index(d.name)
        if contributors and not taken.any(axis=1).all():
            none = np.flatnonzero(~taken.any(axis=1))
            _log.info("Setup: %d cells are in no damping, not damped (%s; the damping of the structure, "
                      "setup.damping(mass=..., stiffness=...), would take them)", none.size, self._where(none))
        return contributors, taken

    def _groups(self, declared: list) -> tuple:
        """``(groups, group)``: the `_Group` of every elements declaration, in their order, then that of the solid
        cells that none covers (a solid, the default); and the group of every cell [n_cells]. A planar cell or a shell
        without a declaration is refused, with the line to write."""
        group = np.full(self._mesh.n_cells, -1, dtype=np.int64)
        groups = []
        for i, d in enumerate(declared):
            group[d.found["cells"]] = i
            groups.append(_Group(d.name, d.given["formulation"], d.found["cells"],
                                 f"{d.name}.thickness" if d.given["formulation"] in solid.HYPOTHESES and
                                 "thickness" in d.values else None, d.given["integration"],
                                 () if d.given["formulation"] in _FORMULATIONS else tuple(d.values)))
        rest = np.flatnonzero(group < 0)
        lines = rest[self._lines[rest]]
        if lines.size:
            raise ValueError(f"Setup: {lines.size} {'/'.join(self._types(lines))} cells are in no elements "
                             f"declaration, e.g. {lines[:5].tolist()}: say what they compute, setup.elements(name, "
                             "cells=..., formulation='truss', area=...) for trusses, or formulation='beam', area=..., "
                             "inertia_y=..., inertia_z=..., torsion=..., orientation=(...) for beams")
        loose = rest[self._discrete[rest]]
        rest = rest[~self._discrete[rest]]                  # the springs and point masses have no default
        if loose.size:
            types = self._types(loose)
            raise ValueError(f"Setup: {loose.size} {'/'.join(types)} cells are in no elements declaration, e.g. "
                             f"{loose[:5].tolist()}: give their values, setup.elements(name, cells=..., "
                             "formulation='spring', axial=... or x=, y=, z=...) for the springs, "
                             "setup.elements(name, cells=..., formulation='point_mass', mass=...) for the masses")
        surfaces = rest[self._surfaces[rest]]
        if surfaces.size and self._dim == 3:
            types = self._types(surfaces)
            raise ValueError(f"Setup: {surfaces.size} {'/'.join(types)} cells of a 3D model ({self._reason_3d()}) "
                             f"are in no elements declaration, e.g. {surfaces[:5].tolist()}: they are shells, "
                             f"setup.elements(name, cells=..., formulation='shell', thickness=...); "
                             "surfaces that are no part of the structure (rigid ones, a skin for the output) are "
                             "dropped at reading, read_deck(..., skip_elements=...)")
        if rest.size and self._dim == 2:
            if not declared:
                raise ValueError(f"Setup: planar cells need a formulation, and no elements declares one: "
                                 f"setup.elements(name, formulation=...) with one of {solid.HYPOTHESES}, or "
                                 "formulation='shell' with thickness= for the shells of a 3D model")
            raise ValueError(f"Setup: {rest.size} planar cells are in no elements declaration, e.g. "
                             f"{rest[:5].tolist()}; give them a formulation: setup.elements(name, cells=..., "
                             f"formulation=...) with one of {solid.HYPOTHESES}")
        if rest.size:
            group[rest] = len(groups)
            groups.append(_Group(None, "solid", rest, None, "full"))
        return groups, group

    def _materials(self, declared: list, assigned: list = ()) -> tuple:
        """``(names, material)``: the names of the materials of the cells and the material of every cell [n_cells],
        resolved in this order: the tree (the material of the part of each cell); the assignments of a deck on the
        cells that the tree leaves; the assignments (`assign`: they do not overlap, checked at their line, and win
        over the tree and the deck); then, in a model without an explicit ``assign`` (a deck's alone, or none), for
        the cells that remain, the one material whose name the tree does not give and no assignment names, on
        any of its parts, those without cells in the mesh too (said at INFO level when a tree or another material is
        there). Refused: cells without material (listed by part; with an ``assign``, always), a material used and not
        declared (the close names). Said at WARNING level: a material that no cell takes, and not named by the
        tree."""
        tree_names, tree_index = self._tree_materials
        named = set() if self._tree is None else \
            {self._tree.material(path) for path in self._tree.paths("part")} - {None}     # the tree's materials
        names = list(tree_names)
        material = np.array(tree_index) if tree_index is not None else np.full(self._mesh.n_cells, -1, np.int64)
        given = material[self._discrete] >= 0
        if given.any():
            _log.info("Setup: %d springs or point masses are in parts of the tree that have a material, which does not "
                      "apply to them (their values are those of their elements declaration)", int(given.sum()))
        material[self._discrete] = -1                                    # no material for the discrete cells
        decks = [(a.given["material"], a.found["cells"]) for a in assigned if a.name.endswith(_DECK)]
        owners = [(a.given["material"], a.found["cells"]) for a in assigned if not a.name.endswith(_DECK)]
        for name, cells in decks:                    # the deck gives way to the tree, then to every explicit one
            cells = cells[material[cells] < 0]
            if name not in names:
                names.append(name)
            material[cells] = names.index(name)
        for name, cells in owners:
            if name not in names:
                names.append(name)
            material[cells] = names.index(name)
        assigned_names = {name for name, _ in decks + owners}
        explicit = len(owners) > 0                       # one explicit `assign`
        rest = np.flatnonzero(material < 0)
        rest = rest[~self._discrete[rest]]
        others = [d.name for d in declared if d.name not in assigned_names and d.name not in named]
        if explicit:                                     # no material takes the cells that remain
            if rest.size:
                source = "their part in the tree has none" if self._tree is not None else "there is no tree"
                forgotten = f"; the materials {others} are defined and assigned to nothing" if others else ""
                raise ValueError(f"Setup: {rest.size} cells have no material ({self._where(rest)}; {source}); give "
                                 f"them one: setup.assign(name, cells=...){forgotten}; once a model has an assign, "
                                 "no material takes the cells that remain")
            others = []
        if rest.size and len(others) == 1:
            name, = others
            if self._tree is not None or len(declared) > 1:
                source = "the tree or " if self._tree is not None else ""
                _log.info("material %r: assigned to nothing, it takes the %d cells that have no material from "
                          "%san assignment", name, rest.size, source)
            if name not in names:
                names.append(name)
            material[rest] = names.index(name)
        elif rest.size:
            source = "their part in the tree has none" if self._tree is not None else "there is no tree"
            where = f"{self._where(rest)}; {source}"
            if others:
                raise ValueError(f"Setup: {rest.size} cells have no material ({where}), and the materials {others} "
                                 "are assigned to nothing: one of them only takes the cells that remain; assign "
                                 "each of them cells, setup.assign(name, cells=...)")
            raise ValueError(f"Setup: {rest.size} cells have no material ({where}); give them one: "
                             "setup.assign(name, cells=...), or define a single material, setup.material(name, ...), "
                             "for every cell that remains")
        known = {d.name for d in declared}
        unknown = [names[i] for i in np.unique(material[material >= 0]) if names[i] not in known]
        if unknown:
            raise ValueError(f"Setup: the materials {unknown} are used and not declared (setup.material(name, ...))"
                             f"{close_names(unknown[0], sorted(known))}")
        used = {names[i] for i in np.unique(material[material >= 0])}
        for d in declared:
            if d.name not in used:
                if d.name in named:
                    _log.info("material %r is given to no cell (the parts of the tree that name it have no cell in "
                              "the mesh): its values change nothing, their derivatives are zero", d.name)
                elif d.name in assigned_names:
                    _log.warning("material %r: its assignment (a deck's) is replaced, on every cell, by the material "
                                 "of the tree of the user or by an explicit assignment: its values change nothing, "
                                 "their derivatives are zero", d.name)
                else:
                    _log.warning("material %r is defined and assigned to no cell (setup.assign(%r, cells=...)): its "
                                 "values change nothing, their derivatives are zero", d.name, d.name)
        return names, material

    def _where(self, cells: np.ndarray) -> str:
        """Where ``cells`` are, for a message: by part of the tree (the cells in none apart), else a few of them."""
        if self._tree is None:
            return f"e.g. {cells[:5].tolist()}"
        paths, part = self._tree.part_index(self._mesh)
        counts = np.bincount(part[cells] + 1, minlength=len(paths) + 1)
        pieces = [f"{paths[i - 1]!r} {n}" for i, n in enumerate(counts) if n and i] + \
            ([f"in no part {counts[0]}"] if counts[0] else [])
        return "by part: " + ", ".join(pieces)

    # -- helpers ----------------------------------------------------------------------------------------------
    def _declare(self, kind: str, name: str, given: dict, found: dict, values: dict) -> None:
        former = self._declarations.get(name)
        if former is not None and former.kind != kind:
            raise ValueError(f"{kind} {name!r}: the name is already that of the {former.kind} {name!r}; names are "
                             "unique among the declarations")
        for array in [*found.values(), *values.values()]:
            if isinstance(array, np.ndarray):
                array.setflags(write=False)
        kept = {k: _kept_terms(v) if (kind, k) == ("constraint", "terms") else v if kind == "frame" else _kept(v)
                for k, v in given.items()}                       # (those of a frame: numbers copied by `frame`)
        new = _Declaration(kind, name, kept, found, values)
        if kind == "elements":
            self._refuse_change(new)
        if former is not None:
            _log.info("%s %r declared again: the new declaration replaces the former one, at its place", kind, name)
        self._declarations[name] = new

    def _value(self, owner: str, keyword: str, value, where: str, *, minimum=None, positive=None) -> np.ndarray:
        """A value as a float64 array, checked: finite, a number or one value per cell or node (``where``: "cell",
        "node"), a number only ("number"), a vector [d] ("vector"), a vector or one per node [n_nodes, d]
        ("node_vector"); >= ``minimum``; > 0 on the indices ``positive``."""
        if value is None or isinstance(value, (bool, np.bool_, str)):
            raise TypeError(f"{owner}: {keyword}= is a number or an array of numbers, got {value!r}")
        try:
            array = np.array(value, dtype=np.float64)
        except (TypeError, ValueError):
            raise TypeError(f"{owner}: {keyword}= is a number or an array of numbers, got {type(value).__name__} "
                            "(a setup is on the host: give numbers; a traced value goes to the values of the built "
                            "structure)") from None
        size = {"cell": self._mesh.n_cells, "node": self._mesh.n_nodes}.get(where)
        expected = {"vector": [(self._dim,)], "number": [()],
                    "node_vector": [(self._dim,), (self._mesh.n_nodes, self._dim)]}.get(where, [(), (size,)])
        if array.shape not in expected:
            total = " (total=True splits it over the nodes)" if owner.startswith("force") else ""
            wanted = {"vector": f"a vector [{self._dim}]", "number": f"a number{total}",
                      "node_vector": f"a vector [{self._dim}] or one vector per node [{self._mesh.n_nodes}, "
                                     f"{self._dim}]"}
            raise ValueError(f"{owner}: {keyword}= is "
                             f"{wanted.get(where, f'a number or one value per {where} [{size}]')}"
                             f", got shape {list(array.shape)}")
        if not np.isfinite(array).all():
            raise ValueError(f"{owner}: {keyword}= has values that are not finite")
        if minimum is not None and (array < minimum).any():
            raise ValueError(f"{owner}: {keyword}= is >= {minimum:g}, got {array.min():g}")
        checked = array if positive is None or array.ndim == 0 else array[positive]
        if positive is not None and not (checked > 0.0).all():
            raise ValueError(f"{owner}: {keyword}= is positive, got {checked.min():g}")
        return array

    def _slave_field(self, owner: str, keyword: str, value, slave: np.ndarray):
        """A value of a contact given on its slave nodes ``slave`` (sorted) put on the nodes of the mesh [n_nodes], 0
        elsewhere: a function of their coordinates (called once, [n_slave, d] -> [n_slave] or a number) or one value
        per slave node [n_slave]; any other value as given (a number, one per node [n_nodes]: checked by `_value`). When
        every node of the mesh is a slave node, both forms are the same ([n_nodes] in the order of the nodes)."""
        if callable(value):
            x = np.array(self._mesh.nodes[slave, :self._dim])
            x.setflags(write=False)
            try:
                got = value(x)
            except Exception as error:                      # the error of the function itself, with where it came
                error.add_note(f"{owner}: {keyword}= is a function of the coordinates of the slave nodes, x "
                               f"[{slave.size}, {self._dim}] -> [{slave.size}]; calling it raised the error above")
                raise
            try:
                got = np.array(got, dtype=np.float64)
            except (TypeError, ValueError):
                raise TypeError(f"{owner}: {keyword}= gives numbers for the slave nodes, its function gave "
                                f"{type(got).__name__}") from None
            if got.shape not in ((), (slave.size,)):
                raise ValueError(f"{owner}: the function of {keyword}= gives one value per slave node [{slave.size}] "
                                 f"(or a number) for x [{slave.size}, {self._dim}], got shape {list(got.shape)}")
            value = got
        elif isinstance(value, (bool, np.bool_, str)) or np.ndim(value) != 1 or len(value) != slave.size or \
                slave.size == self._mesh.n_nodes:
            return value
        field = np.zeros(self._mesh.n_nodes)
        field[slave] = value
        return field

    def _rotation(self, owner: str, omega, axis, centre) -> dict:
        """The values of a drive by rotation (``Setup.contact(..., drive="rotation")``): ``omega`` (a number, rad/s),
        ``axis`` in 3D (``"x"``, ``"y"``, ``"z"`` or a nonzero vector [3]; in plane left out or ``"z"``, no value) and
        ``centre`` (a point [d], None: the origin)."""
        if omega is None:
            raise TypeError(f"{owner}: drive='rotation' needs omega=, the angular velocity of the master in rad/s "
                            "(right-hand rule about axis=: positive counterclockwise seen from its tip)")
        values = {"omega": self._value(owner, "omega", omega, "number")}
        if self._dim == 2:
            if axis is not None and not (isinstance(axis, str) and axis == "z"):
                raise ValueError(f"{owner}: in a planar model the master turns about z, the normal of the plane: leave "
                                 f"axis= out (or 'z'), got {axis!r}")
        else:
            if axis is None:
                raise TypeError(f"{owner}: drive='rotation' in 3D needs axis=, one of {list(_TRANSLATIONS)} or a "
                                "vector [3]")
            values["axis"] = self._axis(owner, axis)
        values["centre"] = self._value(owner, "centre", np.zeros(self._dim) if centre is None else centre, "vector")
        return values

    def _axis(self, owner: str, axis, keyword: str = "axis") -> np.ndarray:
        """The value of an ``axis`` in 3D given as ``keyword`` (that of a contact driven by a rotation, `contact`, of a
        rigid cylinder and of the rotation of a rigid, `rigid`): ``"x"``, ``"y"``, ``"z"`` (a unit vector) or a nonzero
        vector [3], checked."""
        named = isinstance(axis, str)
        if named and axis not in _TRANSLATIONS:
            raise ValueError(f"{owner}: {keyword}= is one of {list(_TRANSLATIONS)} or a vector [3], got {axis!r}")
        value = self._value(owner, keyword, np.eye(3)[_TRANSLATIONS.index(axis)] if named else axis, "vector")
        if not np.linalg.norm(value) > 0.0:
            raise ValueError(f"{owner}: {keyword}= is a nonzero vector, got {value.tolist()}")
        return value

    def _phase(self, owner: str, phase, where: str, values: dict) -> None:
        """The phase of a load (radians) in ``values`` under `model.structure._PHASE`, at the place ``where`` of its
        amplitudes; nothing for None (no named value)."""
        if phase is not None:
            values[_structure._PHASE] = self._value(owner, _structure._PHASE, phase, where)

    def _components(self, owner: str, **components) -> dict:
        given = {c: v for c, v in components.items() if v is not None}
        if not given:
            raise TypeError(f"{owner}: give at least one of {', '.join(c + '=' for c in components)}")
        rotations = [c for c in given if c in _ROTATIONS]
        if rotations and self._dim == 2:
            raise ValueError(f"{owner}: {rotations[0]}= in a planar model: a planar model has no rotations (their dofs "
                             "come with the elements of the 3D model: springs with rx=, ry=, rz=, masses with "
                             f"inertia_x=, inertia_y=, inertia_z=, beams and shells){_SHELLS_FIRST}")
        if "z" in given and self._dim == 2:
            raise ValueError(f"{owner}: z= in a planar model, whose components are x and y (in axisymmetry, x is the "
                             f"radius and y the axis){_SHELLS_FIRST}")
        return given

    def _facets(self, owner: str, argument: str, region) -> np.ndarray:
        """The facets (cell, side) of ``region`` for the ``argument`` of ``owner``: in a planar model the edges of its
        cells, in a 3D one the faces of its solids and those of its shells (the sides -1 and -2)."""
        found = self._regions.facets(region, f"{owner}: {argument}")
        on = self._surfaces[found[:, 0]]
        if self._dim == 2 and (found[:, 1] < 0).any():
            raise ValueError(f"{owner}: {argument}= holds the sides -1 or -2 of planar cells, the faces of shells, and "
                             f"the model is planar (its facets are the edges of the cells){_SHELLS_FIRST}")
        edges = found[on & (found[:, 1] >= 0)]
        if self._dim == 3 and edges.size:
            raise ValueError(f"{owner}: {argument}= holds {edges.shape[0]} edges of shells, e.g. (cell, side) "
                             f"{edges[0].tolist()}: the facets of a shell are its faces, the sides -1 (the side of its "
                             "normal) and -2; a load on an edge is a force on its nodes (setup.force)")
        return found

    def _not_empty(self, owner: str, argument: str, region, found: np.ndarray, what: str) -> None:
        if found.shape[0] == 0:
            raise ValueError(f"{owner}: {argument}={_short(region)} gives no {what}")

    def _integration(self, owner: str, integration, found: np.ndarray, types: list) -> str:
        """``integration=`` of an elements declaration on the cells ``found`` (of the types ``types``), normalized:
        ``"full"`` (None); ``"reduced"``, which needs hex20 or quad8 cells and refuses hex8 and quad4, the simplices
        keeping their one rule (said at INFO level); ``"bbar"``, on hex8 cells only."""
        if integration is None:
            return _INTEGRATIONS[0]
        if not isinstance(integration, str) or integration not in _INTEGRATIONS:
            raise ValueError(f"{owner}: integration= is one of {_INTEGRATIONS} (None: 'full'), got {integration!r}")
        if integration == "full":
            return integration
        if integration == "bbar":
            other = [t for t in types if t not in _MEAN_DILATATION]
            if other:
                raise ValueError(f"{owner}: integration='bbar' is the mean dilatation of the hex8 cells, and the "
                                 f"declaration holds {other} cells: give cells= the hex8 only (the other cells keep "
                                 "their rule in their own elements declaration)")
            return integration
        linear = [t for t in types if t in _ONE_POINT]
        if linear:
            raise ValueError(f"{owner}: integration='reduced' on {linear} cells, whose reduced rule (one point) has "
                             "spurious zero-energy modes that dyna_jax does not stabilize; the reduced rule is that of "
                             "the hex20 (2x2x2) and the quad8 (2x2): give cells= those cells only, or make the mesh "
                             "quadratic, mesh.with_degree(2)")
        if not any(t in _structure._REDUCED for t in types):
            raise ValueError(f"{owner}: integration='reduced' on {types} cells, which have one quadrature rule; the "
                             "reduced rule is that of the hex20 (2x2x2) and the quad8 (2x2)")
        starts = np.cumsum([0] + [conn.shape[0] for conn in self._mesh.cells.values()])
        for t, a, b in zip(self._mesh.cells, starts[:-1], starts[1:]):
            if t not in _structure._REDUCED and t in types:
                _log.info("%s: its %d %s cells keep their one quadrature rule (%d points); integration='reduced' is "
                          "that of its hex20 and quad8 cells", owner, int(((found >= a) & (found < b)).sum()), t,
                          reference_element(t).n_points)
        return integration

    def _refuse_overlap(self, owner: str, name: str, found: np.ndarray) -> None:
        """Refuse the cells ``found`` of the elements ``name`` that another elements declaration has."""
        for other in self._declarations.values():
            if other.kind == "elements" and other.name != name:
                shared = np.intersect1d(found, other.found["cells"])
                if shared.size:
                    raise ValueError(f"{owner}: {shared.size} of its cells are in the elements {other.name!r}, e.g. "
                                     f"{shared[:5].tolist()}; the elements declarations do not overlap")

    def _segments(self, found: np.ndarray) -> tuple:
        """``(ordered, delta, short)`` of the two-node cells ``found`` (springs, trusses, beams): their indices in
        order, x_b - x_a of each [n, 3] and the positions of those of zero length (<= 1e-12 of the size of the
        mesh), whose direction is undefined."""
        nodes, ordered = self._mesh.nodes, np.sort(found)
        conn = np.concatenate([self._mesh.cells[t][ordered[(ordered >= lo) & (ordered < hi)] - lo]
                               for t, lo, hi in self._ranges() if ((ordered >= lo) & (ordered < hi)).any()])
        delta = nodes[conn[:, 1]] - nodes[conn[:, 0]]
        size = float(np.ptp(nodes[self._mesh.used_nodes()], axis=0).max())
        return ordered, delta, np.flatnonzero(np.linalg.norm(delta, axis=1) <= 1e-12 * size)

    def _ranges(self) -> list:
        """``(cell type, first cell, end)`` of each block of the mesh, in the global cell order."""
        starts = np.cumsum([0] + [conn.shape[0] for conn in self._mesh.cells.values()])
        return list(zip(self._mesh.cells, starts[:-1].tolist(), starts[1:].tolist()))

    def _types(self, cells: np.ndarray) -> list:
        starts = np.cumsum([0] + [conn.shape[0] for conn in self._mesh.cells.values()])
        return [t for t, a, b in zip(self._mesh.cells, starts[:-1], starts[1:]) if ((cells >= a) & (cells < b)).any()]


@dataclass(frozen=True)
class _Group:
    """The cells of one elements declaration (``name``; None: the solid cells that none covers), their
    ``formulation``, the named value of their thickness (None: without one), their ``integration`` (``"full"``,
    ``"reduced"`` or ``"bbar"``) and, for springs, point masses, trusses, beams and shells, the keywords given
    (``values``)."""

    name: str | None
    formulation: str
    cells: np.ndarray
    thickness: str | None
    integration: str
    values: tuple = ()

    @property
    def turns(self) -> bool:
        """Whether they give their nodes the three rotations: the beams, the shells, a spring or a mass that turns."""
        return self.formulation in ("beam", _SHELL) or (self.formulation in discrete.CELLS and
                                                        any(k in discrete.ROTATIONS for k in self.values))


class _Checked:
    """What `Setup._checked` found: the groups of the elements (`_Group`, the declarations then the solid default)
    and the group of every cell [n_cells]; the material names and the material of every cell [n_cells]; the
    displacements and, per node and component, the displacement that holds the dof [n_nodes, d] (-1: free); the
    nodes in no cell; the initial velocities and, per node and component, the one that gives the dof [n_nodes, d]
    (-1: none; the prescribed dofs and the nodes in no cell included, which the build leaves out); the contributors to
    the damping (the damping of the structure and the materials with a damping) and those that each cell has [n_cells,
    r] (bool; `Setup._dampings`); the linear relations, those of the bonds last, the dofs that they name and the nodes
    with rotations; the pairings of the bonds (`_bond.Bond`) and what they ask of the values (`_bond.Asked` or None);
    the declarations in a frame (``turned``: {name: `_Turned`}), their supports (``supported``: `_frames.Held` or None)
    and the initial velocities at their nodes (``started``: `_frames.Started` or None); the frames of the materials
    (``frames``, their names), the frame of every cell (``cell_frame`` [n_cells], its position in ``frames``, -1: none),
    the assignments of each frame (``frame_owners``: `Setup._material_frames`), the supports of those that the nodes
    take too (``frame_supports``) and their numbers (``frame_numbers`` {frame: {keyword: array}}, `Setup.build`: no
    named value); the spin of every cell (``spinning`` [n_cells], its index among the spins, -1 for none; None without a
    spin: `Setup._spins`)."""

    def __init__(self, groups, group, materials, material, displacements, prescribed, orphans, velocities, velocity,
                 dampings=(), damping=None, relations=(), named=None, rotating=None, bonds=(), asked=None, turned=None,
                 supported=None, started=None, frames=(), cell_frame=None, frame_owners=None,
                 frame_supports=None, spinning=None):
        self.groups, self.group = groups, group
        self.materials, self.material = materials, material
        self.displacements, self.prescribed, self.orphans = displacements, prescribed, orphans
        self.velocities, self.velocity = velocities, velocity
        self.dampings, self.damping = dampings, damping
        self.relations = relations
        self.named = np.zeros(prescribed.shape, dtype=bool) if named is None else named
        self.rotating = np.zeros(prescribed.shape[0], dtype=bool) if rotating is None else rotating
        self.bonds, self.asked = bonds, asked
        self.turned, self.supported, self.started = turned or {}, supported, started
        self.frames, self.frame_owners = frames, frame_owners or {}
        self.frame_supports, self.frame_numbers = frame_supports or {}, {}
        self.cell_frame = np.full(group.shape[0], -1, dtype=np.int64) if cell_frame is None else cell_frame
        self.spinning = spinning


@dataclass(frozen=True, eq=False)
class _Turned:
    """The frame of a declaration (``Setup.displacement(..., frame=)``, `Setup._turned`): the ``frame`` declaration, the
    ``nodes`` [m] of the declaration that are in the model, and the ``axes`` [m, d, d] of the frame there (rows)."""

    frame: _Declaration
    nodes: np.ndarray
    axes: np.ndarray

    def directions(self, component: str) -> np.ndarray:
        """[m, d]: the direction of the ``component`` (a keyword) at each node, in global components."""
        return _frames.directions(self.axes, _COMPONENTS.index(component))


@dataclass(frozen=True, eq=False)
class _Relation:
    """The equations of one constraint declaration, of one component of a displacement driven by a force or of a
    connection (`Setup._relations`), or of a bond (`Setup._bonds`): ``owner`` (the start of its messages), ``nodes``
    [equations, terms] the node of each term of each equation (the first term the slave), ``columns`` [terms] their
    components (0, 1, 2), ``coefficients`` [terms], ``value`` the key of the named value of its second member (None:
    zero), ``master`` the node of the master of a support driven by a force and ``force`` the key of its force (None for
    the others); ``coefficients`` is [equations, terms] for a connection and a bond, whose coefficients differ per
    equation, ``columns`` too for a bond, and ``reference`` the reference node of a connection (None for the others),
    whose free dofs the build checks (`_connections.determined`). ``support``: one component of a displacement in a
    frame (`Setup.frame`), whose forces are reactions (`model.structure.Structure._reactions`), not those of a tie.
    ``follows``: the slaves are the dofs that the declaration makes follow the others (False: a support, an equation of
    a bond that eliminates its master, of a mean connection that eliminates its nodes; `_frames.settling`)."""

    owner: str
    nodes: np.ndarray
    columns: np.ndarray
    coefficients: np.ndarray
    value: str | None
    master: int | None = None
    force: str | None = None
    reference: int | None = None
    support: bool = False
    follows: bool = True


def _connection_components(owner: str, components, dim: int) -> str | None:
    """The components of a connection as a string of names joined (``"xyzrx"``), checked: a string of ``x``, ``y``,
    ``z``, ``rx``, ``ry``, ``rz`` or a list of names, each once; in plane ``x`` and ``y`` only. None stays None."""
    if components is None:
        return None
    if isinstance(components, str):
        names = _components_of(components)
    elif isinstance(components, (list, tuple)) and all(isinstance(c, str) for c in components):
        names = list(components)
    else:
        raise TypeError(f"{owner}: components is a string such as 'xyz' or 'xrx', or a list of names, got "
                        f"{components!r}")
    allowed = _COMPONENTS[:dim] if dim == 2 else _COMPONENTS
    if not names or any(c not in allowed for c in names) or len(set(names)) < len(names):
        planar = " (a planar model has no rotations and no z)" if dim == 2 else ""
        raise ValueError(f"{owner}: components has each of {list(allowed)} at most once{planar}, got {components!r}")
    return "".join(names)


def _components_of(letters: str) -> list:
    """The names of a string of components made by `_connection_components`: ``"xrxz"`` -> ``["x", "rx", "z"]``."""
    names, i = [], 0
    while i < len(letters):
        size = 2 if letters[i] == "r" and letters[i + 1:i + 2] in ("x", "y", "z") else 1
        names.append(letters[i:i + size])
        i += size
    return names


def _owner(kind: str, name) -> str:
    """The start of the messages of a declaration, after the check of its name: a non-empty str without "/", "\\"
    or a leading "." (the rule of the names of the DOE, which stores the values in files named after them)."""
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"{kind}: the name is a non-empty str without '/', '\\' or a leading '.' (it names the values "
                         f"'<name>.<keyword>'), got {name!r}")
    return f"{kind} {name!r}"


def _checked_frame(owner: str, frame) -> None:
    """Refuse a ``frame=`` that is no name (its declaration is looked up by the build: `Setup._turned`,
    `Setup._material_frames`)."""
    if frame is not None and (not isinstance(frame, str) or not frame):
        raise TypeError(f"{owner}: frame= is the name of a frame, setup.frame(name, axes=...), got "
                        f"{type(frame).__name__ if not isinstance(frame, str) else frame!r}")


def _isotropic_frame(owner: str, frame: str, material: str, law) -> str:
    """The message that refuses the frame ``frame`` of an assignment of ``material``, of the law ``law``, which is
    the same in every axis (not in `elements.materials._ANISOTROPIC`)."""
    anisotropic = [name for name, density in _LAWS.items() if density in materials._ANISOTROPIC]
    return (f"{owner}: frame={frame!r} gives the axes of an anisotropic material (the laws {anisotropic}), and the "
            f"material {material!r} has the law {law or next(iter(_LAWS))!r}, the same in every axis: leave frame= "
            "out")


def _checked_mesh(mesh: Mesh) -> tuple:
    """``(dim, why)`` of ``mesh``, after the checks of a mesh that enters a model whole, in this order: every cell type
    has an element (`_CELLS`), no linear cell shares an edge with a quadratic one
    (`model.mesh._refuse_mixed_degrees`). ``dim`` is 2 for planar cells, alone or with springs and masses, whose nodes
    are all in z = 0, which a shell declaration makes 3D, else 3, and ``why`` then says it of a mesh that has planar
    cells (shells)."""
    missing = [cell_type for cell_type in mesh.cells if cell_type not in _CELLS]
    if missing:
        segments = " (segments are facets, not cells)" if any(t.startswith("line") for t in missing) else ""
        if "beam3" in missing:
            segments += ("; the beam3 cells (quadratic beams) are not computed: their node order is not checked "
                         "(their middle node is not known to be the third one), the two-node bar2 and beam2 are")
        raise ValueError(f"Setup: the {', '.join(missing)} cells have no element in dyna_jax ({', '.join(_CONTINUOUS)})"
                         f"{segments}; every cell of the mesh enters the model: drop them at reading, read_deck(..., "
                         "skip_elements=...)")
    try:
        _refuse_mixed_degrees(mesh)
    except ValueError as error:
        raise ValueError(f"Setup: {error}") from None
    planar = [t for t in mesh.cells if t in _SURFACES]
    if not planar:                                  # solids, or springs, masses, trusses and beams alone
        return 3, ""
    solids = [t for t in mesh.cells if t in _CONTINUOUS and t not in _SURFACES]
    if solids:
        return 3, f"the mesh has the solid cells {solids}"
    z = np.abs(mesh.nodes[np.unique(np.concatenate([mesh.cells[t].ravel() for t in planar])), 2]).max(initial=0.0)
    if z != 0.0:
        return 3, f"its planar cells are not in z = 0: their nodes have |z| up to {z:g}"
    z = np.abs(mesh.nodes[mesh.used_nodes(), 2]).max(initial=0.0)
    if z != 0.0:                                    # a spring read in the plane would lose its third direction
        others = [t for t in mesh.cells if t not in _SURFACES]
        return 3, f"its planar cells are in z = 0, but not the nodes of its {others} cells, with |z| up to {z:g}"
    lines = [t for t in mesh.cells if t in beam.TYPES]
    if lines:                                       # stiffeners, or the segments of a planar mesh (a gmsh line)
        return 3, (f"the mesh has the trusses or beams {lines}, which a planar model does not compute; drop the "
                   "segments of a planar mesh at reading, read_deck(..., skip_elements=...) with their type in the "
                   "file, {'line'} for a gmsh file")
    return 2, ""


def _place(declaration: _Declaration, keyword: str) -> str:
    """The place of the value ``keyword`` of ``declaration`` (`PLACES`; a number for a total force, for the radius
    of a rigid sphere or cylinder, the angle of a rigid and the angular velocity of a contact driven by a rotation, a
    vector for its axis and its centre and for the orientation of beams, a vector or one per node for the drive of a
    contact given as a velocity, the axes [d, d] of a frame that gives those of a material)."""
    if declaration.kind == "material" and keyword in _DAMPED:           # damping_mass, damping_stiffness (MD8)
        return "number"
    total = declaration.kind == "force" and declaration.given["total"]
    driven = declaration.kind == "displacement" and keyword in _DRIVEN
    if total or driven or (declaration.kind, keyword) in (("rigid", "radius"), ("rigid", "angle"),
                                                          ("contact", "omega")):
        return "number"
    if (declaration.kind, keyword) == ("contact", "drive"):
        return "node_vector"
    if declaration.kind == "contact" and keyword in ("axis", "centre"):
        return "vector"
    if (declaration.kind, keyword) == ("elements", "orientation"):         # the orientation of beams (task T04.6)
        return "vector"
    if (declaration.kind, keyword) == ("frame", "axes"):           # the axes of a material (task T03.4): [d, d]
        return "axes"
    if declaration.kind == "spin" and keyword in ("axis", "point"):        # the axis of a spin, a point of it (T06.1)
        return "vector"
    return PLACES[declaration.kind]


def _law_parameters(law) -> list:
    """The parameters of the law named ``law`` (`_LAWS`; None the first), in its order."""
    return list(materials._parameters(_LAWS[law or next(iter(_LAWS))]))


def _law(declaration: _Declaration):
    """The energy density of the law of a material declaration (`_LAWS`; ``law=None`` the first)."""
    return _LAWS[declaration.given["law"] or next(iter(_LAWS))]


def _refuse_law(owner: str, law, values: dict, cells=None) -> None:
    """Refuse the values of a material whose law has a check (`elements.materials._REFUSALS`: the orthotropic
    stiffness positive definite), on ``cells`` for a field (None: a material whose
    values are all numbers)."""
    density = _LAWS[law or next(iter(_LAWS))]
    refusal = materials._REFUSALS.get(density)
    if refusal is None:
        return
    host = [values[p] if values[p].ndim == 0 or cells is None else values[p][cells]
            for p in materials._parameters(density)]
    why = refusal(*host)
    if why is not None:
        raise ValueError(f"{owner}: {why}")


def _kept(value):
    """A descriptor as given, copied: a string, a tuple, a list, numbers (a read-only int64 array), a bool."""
    if isinstance(value, list):
        return [_kept(v) for v in value]
    if isinstance(value, (np.ndarray, range)) or (isinstance(value, tuple)
                                                  and not all(isinstance(v, str) for v in value)):
        array = np.array(value, dtype=np.int64)
        array.setflags(write=False)
        return array
    return _copy.copy(value)


def _kept_terms(terms) -> tuple:
    """The terms of a constraint as given, copied: ``((region, component, coefficient), ...)``, each region kept as
    `_kept` keeps a descriptor."""
    return tuple((_kept(region), component, float(coefficient)) for region, component, coefficient in terms)


def _declare_bodies(setup: Setup, bodies, kinds, schema: str, *, convert=None) -> None:
    """Declare each body of ``bodies`` (``{"kind", "name", the descriptors, "values"}``, the declarations of
    `Setup.to_mapping`) in ``setup``, in their order: the loop of `Setup.from_mapping` and `Setup.from_deck`.
    ``convert(kind, name, values)`` gives the values to declare. A body with a ``source`` (`Setup.from_deck`:
    ``{"file", "line", ...}``) is declared without it, and an error of its declaration is raised again prefixed by
    ``<file name>:<line>``; a material of a deck holds its ``cells``, declared as the assignment
    ``"<material>@deck"``."""
    owner = "Setup.from_deck" if convert is not None else "Setup.from_mapping"
    for body in bodies:
        if not isinstance(body, dict) or body.get("kind") not in kinds or "name" not in body:
            raise ValueError(f"{owner}: a declaration of {schema} is {{'kind': one of {kinds}, 'name', ...}}, "
                             f"got {body!r}")
        kind, name = body["kind"], body["name"]
        source = body.get("source") if convert is not None else None
        where = f"{_Path(str(source.get('file', ''))).name}:{source.get('line')}" if isinstance(source, dict) else None
        try:
            descriptors = {key: _decode(value) if key in _REGIONS[kind] else
                           _decode_terms(value) if (kind, key) == ("constraint", "terms") else value
                           for key, value in body.items()
                           if key not in ("kind", "name", "values") and not (key == "source" and convert)}
            if kind == "connection" and "tie" in descriptors:         # the kind of a connection (`Setup.to_mapping`)
                descriptors["kind"] = descriptors.pop("tie")
            values = body.get("values") or {}
            clash = sorted(set(descriptors) & set(values))
            if clash:
                raise ValueError(f"{owner}: {kind} {name!r}: {clash} are both descriptors and values")
            if convert is not None:
                values = convert(kind, name, values)
            if kind == "assign":                         # its name is a keyword: assign(material, cells, name=)
                setup._assign(descriptors.pop("material", None), descriptors.pop("cells", None), name, **descriptors,
                              **values)
            elif kind == "material" and convert is not None:     # a deck: the material and its cells, if any
                cells = descriptors.pop("cells", None)
                setup.material(name, **descriptors, **values)
                if cells is not None:
                    setup._assign(name, cells, f"{name}{_DECK}")
            elif kind == "damping" and name == _GLOBAL:          # the damping of the structure: no name
                setup.damping(**descriptors, **values)
            else:
                getattr(setup, kind)(name, **descriptors, **values)
        except (ValueError, TypeError) as error:
            if where is None:
                raise
            raise type(error)(f"{where}: {error}") from None


def _field_by_id(value, kind: str, owner: str, mesh: Mesh) -> np.ndarray:
    """A field by id of a deck (``{"ids": file ids, "values": numbers}``) as the array of the mesh: one value per
    node [n_nodes] or per cell [n_cells], as `PLACES` places the values of ``kind``, zero off its ids."""
    place = PLACES[kind]
    if place not in ("node", "cell") or set(value) != {"ids", "values"}:
        raise ValueError(f"{owner}: a field by id {{'ids', 'values'}} gives one value per node or per cell, and the "
                         f"values of a {kind} are placed {place!r}")
    file_ids = mesh.node_ids if place == "node" else mesh.cell_ids
    if file_ids is None:
        raise ValueError(f"{owner}: a field by id of the file, and the mesh has no {place} ids (give the mesh of "
                         "Mesh.from_deck, or one made from it)")
    out = np.zeros(mesh.n_nodes if place == "node" else mesh.n_cells, dtype=np.float64)
    out[_indices(np.asarray(file_ids), value["ids"], f"{owner}: its ids")] = np.asarray(value["values"], np.float64)
    return out


def _encode_terms(terms) -> list:
    """The terms of a constraint as plain data: ``[{"nodes": region, "component", "coefficient"}, ...]``."""
    return [{"nodes": _encode(region), "component": component, "coefficient": coefficient}
            for region, component, coefficient in terms]


def _decode_terms(terms) -> list:
    """The inverse of `_encode_terms`."""
    if not isinstance(terms, list) or not all(isinstance(t, dict) and set(t) == {"nodes", "component", "coefficient"}
                                              for t in terms):
        raise ValueError("Setup.from_mapping: the terms of a constraint are [{'nodes': ..., 'component': ..., "
                         f"'coefficient': ...}}, ...], got {_short(terms)}")
    return [(_decode(t["nodes"]), t["component"], t["coefficient"]) for t in terms]


def _encode(region):
    """A region as plain data: a name, ``{"kind", "name"}`` for an explicit form, a list, numbers as lists."""
    if region is None or isinstance(region, str):
        return region
    if isinstance(region, tuple):
        return {"kind": region[0], "name": region[1]}
    if isinstance(region, np.ndarray):
        return region.tolist()
    if isinstance(region, list) and all(isinstance(r, (str, tuple)) for r in region):
        return [_encode(r) for r in region]
    return np.asarray(region).tolist()


def _decode(region):
    """The inverse of `_encode`."""
    if isinstance(region, dict):
        if set(region) != {"kind", "name"}:
            raise ValueError(f"Setup.from_mapping: an explicit region is {{'kind': ..., 'name': ...}}, got {region!r}")
        return region["kind"], region["name"]
    if isinstance(region, list) and region and all(isinstance(r, (str, dict)) for r in region):
        return [_decode(r) for r in region]
    if isinstance(region, list):
        return np.asarray(region, dtype=np.int64) if region else np.zeros(0, np.int64)
    return region


def _listed(value) -> str:
    """A descriptor in the ``repr`` of a setup: numbers as their count."""
    if isinstance(value, np.ndarray) and value.size > 10:
        return f"<{value.shape[0]} {'rows' if value.ndim > 1 else 'numbers'}>"
    if isinstance(value, tuple) and any(isinstance(v, tuple) for v in value):
        return "(" + ", ".join(_listed(v) for v in value) + ")"
    return repr(value)


def _short(region) -> str:
    text = repr(region.tolist() if isinstance(region, np.ndarray) else region)
    return text if len(text) <= 60 else text[:57] + "..."
